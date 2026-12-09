// ============================================================================
// loader.s -- streaming model loader.
//
// Reads an .asmbin file (v1, v2, both v3 layouts) through three functions of
// the platform -- read a byte range, allocate, free (LD_OPS_* in
// constants.inc) -- and leaves every tensor at its final address in the
// layout its kernel reads. The file is never in memory as a whole:
//
//   header, layer table     read first; same checks, order and messages as
//                           the x86 engine (model_check, model_check_v3)
//   matmul matrices         the fused projections, o_proj, gate|up, down_proj
//                           of every layer and the tied embedding. A matrix
//                           whose kernel reads the file layout is read
//                           straight into place. For an interleaved kernel
//                           (q8_layout names its repack function) rows come
//                           through a scratch buffer, LD_SCRATCH_BYTES at a
//                           time, and are written in the kernel's layout;
//                           the matrix is entered in the kernel's table under
//                           its own address.
//   everything else         norm vectors, tokenizer tables, the small
//                           tensors of a Qwen3.5 layer ("items"): each is a
//                           byte range of known length, read as it is into
//                           one block. Nothing else of the file is read.
//
// Every offset and length taken from the file is checked against the file
// size before it is used; matrices may not overlap.
//
// Nothing here makes a system call, so the bare-metal image can run it
// before it leaves the firmware (engine_load, baremetal/engine/asmllm.s).
// The Linux side (pread, mmap) is ld_linux_load at the end of the file,
// called by model_init.
//
// A platform with demand paging may pass a fourth function, map(offset,
// length) -> address or 0: an item of LD_MAP_MIN bytes or more (the
// tokenizer's merge table) is then mapped from the file instead of read, so
// only the pages the engine touches become resident. Same bytes either way.
//
//   model_load(x0 ops, x1 file size, x2 map or 0) -> 0, or the codes of model_init:
//       -2 the header cannot be read, -3 bad magic / version,
//       -5 with g_model_err = one "error: ...\n" line
//   On success g_ctx holds the dimensions and every pointer except the arena
//   (model_init allocates that), and g_ld.LD_STATE is 1.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .text
        .global model_load
        .global ld_linux_load
        .global g_ld
        // for gguf.s
        .global ld_read, ld_alloc, ld_free, ld_add_item, ld_add_citem, ld_scratch, ld_mats, ld_msg, ld_desc

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

        // item list entry (ld_items)
        .equ    IT_OFF,     0                   // file offset
        .equ    IT_LEN,     8
        .equ    IT_POS,     16                  // offset in the small block
        .equ    IT_SLOT,    24                  // where the engine keeps its pointer
        .equ    IT_KIND,    32                  // 0: the file's bytes; else gg_item makes IT_LEN bytes
        .equ    IT_SRC,     40                  //   of the IT_SRC bytes in the file (GI_* in gguf.s),
        .equ    IT_AUX,     48                  //   with this parameter
        .equ    IT_SIZE,    64
        .equ    LD_MAX_ITEMS, 12 * MODEL_MAX_LAYERS + 8

// ----------------------------------------------------------------------------
// int64 model_load(x0 ops, x1 file size, x2 map function or 0)
// x19 = g_ctx, x21 = g_ld, x22 = file size, x23 = header copy, x24 = layer
// table (v3), x20 = 0 (the context length is model_init's business).
// ----------------------------------------------------------------------------
        .type model_load, %function
        .equ    L_SEG, 96                       // locals of the matrix loop
        .equ    L_SROW, 104
        .equ    L_CNT, 112
        .equ    L_CONV, 120                     // function that turns file rows into engine rows
model_load:
        stp     x29, x30, [sp, #-128]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, g_ctx
        ADDR    x21, g_ld
        mov     x22, x1
        ldp     x9, x10, [x0, #LD_OPS_READ]
        ldr     x11, [x0, #LD_OPS_FREE]
        stp     x9, x10, [x21, #LD_READ]
        str     x11, [x21, #LD_FREE]
        str     x22, [x21, #LD_SIZE]
        add     x9, x21, #LD_STATE
        add     x10, x21, #LD_MAP
1:
        str     xzr, [x9], #8
        cmp     x9, x10
        b.lo    1b
        str     x2, [x21, #LD_MAP]
        add     x23, x21, #LD_HDR
        mov     x20, #0
        mov     x24, #0

        // The header: ASMBIN_V3_HEADER bytes, zero behind the end of a
        // shorter file (what a mapping shows there).
        cbz     x22, .Lml_err_io
        mov     x0, #0
        mov     x1, #ASMBIN_V3_HEADER
        cmp     x22, x1
        csel    x1, x22, x1, lo
        mov     x2, x23
        bl      ld_read
        cbnz    x0, .Lml_err_io
        // The whole fixed header must be there before any field is read
        ADDR    x0, me_short
        cmp     x22, #ASMBIN_HEADER_BYTES
        b.lo    .Lml_err_shape

        // A GGUF container (gguf.s): its metadata and tensor table are parsed,
        // then the header copy is rewritten as the .asmbin v2 header of the
        // same model, so the checks and fields below are the same code. The
        // section offsets in it mean nothing; the checks get a file size
        // that lets them pass.
        ldr     w9, [x23]
        movz    w10, #0x4747
        movk    w10, #0x4655, lsl #16           // "GGUF"
        cmp     w9, w10
        b.eq    21f
        ldr     w9, [x23, #HDR_FLAGS]           // gg_parse's flag means nothing in an .asmbin
        bic     w9, w9, #HDR_FLAG_GG_ARCH
        str     w9, [x23, #HDR_FLAGS]
        b       1f
21:
        mov     x9, #1
        str     x9, [x21, #LD_GGUF]
        bl      gg_parse
        cmp     x0, #1
        b.eq    .Lml_err_bad_hdr
        cbnz    x0, .Lml_err_shape
        mov     x22, #(1 << 62)
1:

        // ---- header (x23 = its copy, x24 = the layer table of a v3 file).
        // Checks, order and messages as shared/transformer.asm.
        // Verify header magic and version: v1 fp32 scales, v2 fp16 scales,
        // v4 = v2 + Q4 tensors (HDR_FLAG_Q4_*, projection mask at 120). In
        // these three offset 112 is the offset of an untied output head, 0
        // when tied (model_check). Version 3 is two layouts, told apart by the layer stride:
        //   stride == 0: Qwen3.5, layers through the descriptor table
        //   stride != 0: Qwen3 with Q4 tensors as this tree wrote them before
        //                version 4 (the v4 fields, projection mask at 112)
        // Same rules as shared/transformer.asm.
        // x25 = layout (1, 2, 3; a Q4 file counts as 2), w26 = Q4C_* groups,
        // w27 = Q4 embedding, w28 = Q4 type.
        ldr     w9, [x23, #HDR_MAGIC]
        movz    w10, #(ASMBIN_MAGIC & 0xFFFF)
        movk    w10, #(ASMBIN_MAGIC >> 16), lsl #16
        cmp     w9, w10
        b.ne    .Lml_err_bad_hdr
        mov     w26, #0
        mov     w27, #0
        mov     w28, #0
        ldr     w25, [x23, #HDR_VERSION]
        cmp     w25, #ASMBIN_VERSION
        b.lo    .Lml_err_bad_hdr
        cmp     w25, #ASMBIN_VERSION_V4
        b.hi    .Lml_err_bad_hdr
        ldr     w10, [x23, #HDR_FLAGS]
        mov     w13, #HDR_Q4_MASK_V3            // where the projection mask is
        cmp     w25, #ASMBIN_VERSION_V3
        b.eq    3f
        cmp     w25, #ASMBIN_VERSION_V4
        b.ne    1f
        mov     w13, #HDR_Q4_MASK               // v4: Q4 tensors, mask at 120
        b       4f
3:
        ldr     x9, [x23, #HDR_LAYER_STRIDE]
        cbnz    x9, 4f
        // Qwen3.5 layout: no Q4 tensors
        ADDR    x0, me_v3_q35q4
        mov     w11, #(HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4_EMBED | HDR_FLAG_Q4K)
        tst     w10, w11
        b.ne    .Lml_err_shape
        b       1f
4:
        // Q4 layout: the 128-byte header, so no layer table behind it
        ADDR    x0, me_v3_q4tab
        ldr     x9, [x23, #HDR_OFF_TOKENIZER]
        cmp     x9, #ASMBIN_V3_HEADER
        b.hs    .Lml_err_shape
        mov     w25, #ASMBIN_VERSION_V2         // from here on a v2 file with Q4 info
        tst     w10, #HDR_FLAG_FP16_SCALES
        b.eq    .Lml_err_bad_hdr                // Q4 always uses fp16 block scales
        tst     w10, #HDR_FLAG_Q4_EMBED
        cset    w27, ne
        tst     w10, #HDR_FLAG_Q4K
        mov     w28, #1                         // 1 = Q4_0, 2 = Q4_K
        cinc    w28, w28, ne
        tst     w10, #HDR_FLAG_Q4_PL            // groups Q4_K in some layers only: Q4_K
        b.eq    8f                              // (the x86 loader's layout of a Q4_K_M file)
        tst     w10, #HDR_FLAG_Q4K
        b.eq    .Lml_err_bad_hdr
        orr     w26, w26, #Q4C_PL
8:
        tst     w10, #HDR_FLAG_Q4_LAYERS
        b.eq    1f
        ldr     w11, [x23, x13]                 // bit i: q,k,v,o,gate,up,down
        ands    w11, w11, #0x7F
        b.ne    9f
        tbnz    w26, #5, 9f                     // 0 = all seven, unless groups are per layer
        mov     w11, #0x7F
9:
        ands    w12, w11, #0x07                 // q|k|v are one fused matmul: all or none
        b.eq    5f
        cmp     w12, #0x07
        b.ne    .Lml_err_bad_hdr
        orr     w26, w26, #Q4C_QKV
5:
        tbz     w11, #3, 6f
        orr     w26, w26, #Q4C_O
6:
        ands    w12, w11, #0x30                 // gate|up fused as well
        b.eq    7f
        cmp     w12, #0x30
        b.ne    .Lml_err_bad_hdr
        orr     w26, w26, #Q4C_GU
7:
        tbz     w11, #6, 1f
        orr     w26, w26, #Q4C_DOWN
1:
        str     w26, [x19, #CTX_Q4_LAYERS]
        str     w27, [x19, #CTX_Q4_EMBED]
        str     w28, [x19, #CTX_Q4_TYPE]
        // Shape / layout checks (same order and messages as shared/transformer.asm)
        orr     w2, w26, w27, lsl #4
        orr     w2, w2, w28, lsl #8             // Q4 info: groups | embed << 4 | type << 8
        mov     x0, x23
        mov     x1, x22
        cmp     w25, #ASMBIN_VERSION_V3
        b.eq    1f
        bl      model_check
        b       2f
1:
        mov     x2, #0                          // header, and the layer table inside the file
        bl      model_check_v3
        cbnz    x0, .Lml_err_shape
        ldr     x0, [x23, #HDR_OFF_LAYER_TABLE] // the table: n_layers descriptors
        ldr     w1, [x23, #HDR_N_LAYERS]
        mov     x9, #DESC_STRIDE
        mul     x1, x1, x9
        ADDR    x24, ld_desc
        ldr     x9, [x21, #LD_GGUF]             // (gg_parse wrote the layer types of a GGUF file there)
        cbnz    x9, 11f
        mov     x2, x24
        bl      ld_read
        cbnz    x0, .Lml_err_read
11:
        mov     x0, x23
        mov     x1, x22
        mov     x2, x24
        bl      model_check_v3
2:
        cbnz    x0, .Lml_err_shape
        str     x25, [x19, #CTX_VERSION]
        ldr     w10, [x23, #HDR_FLAGS]
        tst     w10, #HDR_FLAG_FP16_SCALES
        cset    w0, ne
        cmp     w25, #ASMBIN_VERSION_V2         // v2 always has fp16 scales
        b.ne    2f
        mov     w0, #1
2:
        str     w0, [x19, #CTX_FP16_SCALES]
        add     w10, w0, #3                     // 3 for fp32 (K>>3), 4 for fp16 (K>>4)
        str     w10, [x19, #CTX_SCALE_SHIFT]
        bl      matmul_set_fp16
        mov     x0, #0
        bl      matmul_set_wq4                  // until transformer_forward selects per tensor

        str     xzr, [x19, #CTX_MMAP_BASE]      // nothing is mapped
        str     xzr, [x19, #CTX_MMAP_SIZE]

        // Load scalar dimensions from header (u32 -> u64)
        ldr     w9, [x23, #HDR_DIM]
        str     x9, [x19, #CTX_DIM]
        ldr     w9, [x23, #HDR_HIDDEN_DIM]
        str     x9, [x19, #CTX_HIDDEN_DIM]
        ldr     w9, [x23, #HDR_N_LAYERS]
        str     x9, [x19, #CTX_N_LAYERS]
        ldr     w9, [x23, #HDR_N_HEADS]
        str     x9, [x19, #CTX_N_HEADS]
        ldr     w10, [x23, #HDR_N_KV_HEADS]
        str     x10, [x19, #CTX_N_KV_HEADS]
        ldr     w11, [x23, #HDR_HEAD_DIM]
        str     x11, [x19, #CTX_HEAD_DIM]

        // q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
        mul     x12, x9, x11
        str     x12, [x19, #CTX_Q_DIM]
        mul     x12, x10, x11
        str     x12, [x19, #CTX_KV_DIM]

        ldr     w9, [x23, #HDR_VOCAB_SIZE]
        str     x9, [x19, #CTX_VOCAB_SIZE]
        ldr     w9, [x23, #HDR_MAX_SEQ_LEN]
        cbz     x20, 3f
        cmp     x20, x9
        b.hi    3f
        mov     x9, x20
3:
        str     x9, [x19, #CTX_MAX_SEQ]

        ldr     x9, [x23, #HDR_LAYER_STRIDE]
        str     x9, [x19, #CTX_LAYER_STRIDE]
        ldr     w9, [x23, #HDR_HT_MASK]
        str     x9, [x19, #CTX_HT_MASK]
        ldr     w9, [x23, #HDR_EOS_1]
        str     x9, [x19, #CTX_EOS_1]
        ldr     w9, [x23, #HDR_EOS_2]
        str     x9, [x19, #CTX_EOS_2]
        ldr     w9, [x23, #HDR_RMS_EPS]
        str     w9, [x19, #CTX_RMS_EPS]
        ldr     w9, [x23, #HDR_ROPE_THETA]
        str     w9, [x19, #CTX_ROPE_THETA]

        // What v3 adds. v1 / v2 (the header ends at 128): Qwen3 values, i.e.
        // rotary dims = head_dim, no output gate, no DeltaNet layers, every
        // token id may be picked, the Qwen3 template ids.
        ldr     x9, [x19, #CTX_HEAD_DIM]
        str     x9, [x19, #CTX_ROT_DIM]
        str     xzr, [x19, #CTX_FLAGS2]
        str     xzr, [x19, #CTX_GATE_DIM]
        str     xzr, [x19, #CTX_LIN_HEADS]
        str     xzr, [x19, #CTX_LIN_DIM]
        str     xzr, [x19, #CTX_VAL_DIM]
        str     xzr, [x19, #CTX_CONV_DIM]
        str     xzr, [x19, #CTX_KEY_DIM]
        str     xzr, [x19, #CTX_LIN_GROUP]
        str     xzr, [x19, #CTX_N_LIN]
        str     xzr, [x19, #CTX_N_SSM]          // no Mamba-2 layers (gg_plan says otherwise)
        str     xzr, [x19, #CTX_SSM_INNER]
        str     xzr, [x19, #CTX_TPL_THINK_NL]
        str     xzr, [x19, #CTX_ARCH]           // (CTX_AFLAGS too) Qwen3 / Qwen3.5; gg_plan says otherwise
        str     xzr, [x19, #CTX_ROPE_FF]
        str     xzr, [x19, #CTX_LM_PTR]
        str     xzr, [x19, #CTX_MOE_E]          // (CTX_MOE_K too) a dense FFN
        str     xzr, [x19, #CTX_MOE_F]          // (CTX_LIN_TILED too) Hugging Face head order
        str     xzr, [x19, #CTX_TOK_WHOLE]
        str     xzr, [x19, #CTX_EMB_MUL]        // (CTX_LOGIT_MUL too) no Granite scales
        str     wzr, [x19, #CTX_ATT_SCALE]
        str     wzr, [x19, #CTX_ROPE_AF]
        str     xzr, [x19, #CTX_YARN_S]         // (CTX_YARN_OCTX too) no YaRN
        ADDR    x13, g_tok_num3                 // \p{N} one at a time (pretok.s)
        str     xzr, [x13]
        ADDR    x13, g_tok_gpt2                 // Qwen's expression, not GPT-2's (pretok.s)
        str     xzr, [x13]
        ADDR    x13, g_tok_gpt4o                // nor gpt-4o's (pretok.s)
        str     xzr, [x13]
        ADDR    x13, g_tok_tpl                  // the built-in Qwen template (tokenizer.s)
        str     xzr, [x13]
        ADDR    x13, g_bpe_bos                  // no BOS before --raw text (tokenizer.s)
        str     xzr, [x13]
        ldr     x9, [x19, #CTX_N_LAYERS]
        str     x9, [x19, #CTX_N_FULL]
        ldr     x9, [x19, #CTX_VOCAB_SIZE]
        str     x9, [x19, #CTX_SAMPLE_N]
        add     x12, x23, #HDR_TOK_IM_START     // v3: header ids (0 -> Qwen3 id)
        cmp     w25, #ASMBIN_VERSION_V3
        cset    x9, eq                          // Qwen3.5's pre-tokenizer takes combining marks
        ADDR    x13, g_tok_marks                // as letters (pretok.s); .asmbin and GGUF alike
        str     x9, [x13]
        b.eq    4f
        ADDR    x12, mi_tok_zero                // v1 / v2: every id is the Qwen3 one
4:
        ADDR    x13, mc_tok_default
        add     x13, x13, #4                    // from im_start on
        add     x14, x19, #CTX_TOK_IM_START
        mov     x15, #8                         // im_start .. nl2, same order in all three
5:
        ldr     w9, [x12], #4
        ldr     w10, [x13], #4
        cmp     w9, #0
        csel    w9, w10, w9, eq
        str     x9, [x14], #8
        subs    x15, x15, #1
        b.ne    5b
        cmp     w25, #ASMBIN_VERSION_V3
        b.ne    .Lml_v3_done

        ldr     w9, [x23, #HDR_ROT_DIM]
        cbz     w9, 6f
        str     x9, [x19, #CTX_ROT_DIM]
6:
        ldr     w9, [x23, #HDR_FLAGS2]
        str     x9, [x19, #CTX_FLAGS2]
        tbz     w9, #0, 7f                      // HDR_FLAG2_ATTN_OUT_GATE
        ldr     x10, [x19, #CTX_Q_DIM]
        str     x10, [x19, #CTX_GATE_DIM]
7:
        ldr     w9, [x23, #HDR_ARGMAX_LIMIT]
        cbz     w9, 8f
        str     x9, [x19, #CTX_SAMPLE_N]
8:
        ldr     w9, [x23, #HDR_TOK_IM_START]
        cmp     w9, #0
        cset    x9, ne
        ldr     w10, [x23, #HDR_FLAGS2]         // 2: the template opens no think block
        tst     w10, #HDR_FLAG2_NO_THINK
        mov     x10, #2
        csel    x9, x10, x9, ne
        str     x9, [x19, #CTX_TPL_THINK_NL]
        // layer types (model_check_v3 allowed only 0 and 1)
        mov     x9, x24
        ldr     x10, [x19, #CTX_N_LAYERS]
        mov     x11, #0                         // DeltaNet layers
9:
        ldr     w12, [x9], #DESC_STRIDE
        add     x11, x11, x12
        subs    x10, x10, #1
        b.ne    9b
        str     x11, [x19, #CTX_N_LIN]
        ldr     x10, [x19, #CTX_N_LAYERS]
        sub     x10, x10, x11
        str     x10, [x19, #CTX_N_FULL]
        cbz     x11, .Lml_v3_done
        ldr     w9, [x23, #HDR_N_LIN_V_HEADS]
        str     x9, [x19, #CTX_LIN_HEADS]
        ldr     w10, [x23, #HDR_LIN_V_DIM]
        str     x10, [x19, #CTX_LIN_DIM]
        mul     x9, x9, x10
        str     x9, [x19, #CTX_VAL_DIM]         // Hv * Dv
        ldr     w10, [x23, #HDR_N_LIN_K_HEADS]
        ldr     w11, [x23, #HDR_LIN_K_DIM]
        ldr     w12, [x23, #HDR_N_LIN_V_HEADS]
        udiv    x12, x12, x10                   // value heads per key head (model_check: Hk divides Hv)
        str     x12, [x19, #CTX_LIN_GROUP]
        mul     x10, x10, x11
        str     x10, [x19, #CTX_KEY_DIM]        // Hk * Dk
        add     x9, x9, x10, lsl #1
        str     x9, [x19, #CTX_CONV_DIM]        // 2*Hk*Dk + Hv*Dv
.Lml_v3_done:

        ldr     x22, [x21, #LD_SIZE]
        ldr     x9, [x21, #LD_GGUF]
        cbz     x9, 1f
        bl      gg_plan                         // layer table, matrices, items of a GGUF file
        cbnz    x0, .Lml_err_shape
        b       .Lml_planned
1:
        // ---- the layer table, in file offsets ----
        ADDR    x9, ld_layer_tab
        str     x9, [x19, #CTX_LAYER_TAB]
        ldr     x9, [x23, #HDR_OFF_LAYERS]
        str     x9, [x19, #CTX_LAYERS_PTR]
        mov     x0, x19
        mov     x1, x24
        mov     x2, #0
        bl      model_layer_table
        str     xzr, [x19, #CTX_LAYERS_PTR]
        // weight types per layer: an .asmbin has one set for all of them
        ldr     x9, [x19, #CTX_LAYER_TAB]
        ldr     x10, [x19, #CTX_N_LAYERS]
        ldr     w11, [x19, #CTX_Q4_LAYERS]
        ldr     w12, [x19, #CTX_Q4_TYPE]
        mov     w15, #LT_WT_FUSED
0:
        tst     w11, #Q4C_QKV
        csel    w13, w12, wzr, ne
        strb    w13, [x9, #LT_WT_PROJ]
        tst     w11, #Q4C_O
        csel    w13, w12, wzr, ne
        strb    w13, [x9, #LT_WT_OUT]
        tst     w11, #Q4C_GU
        csel    w13, w12, wzr, ne
        strb    w13, [x9, #LT_WT_GU]
        tst     w11, #Q4C_DOWN
        csel    w13, w12, wzr, ne
        strb    w13, [x9, #LT_WT_DOWN]
        strb    w15, [x9, #LT_WT_V]
        str     xzr, [x9, #LT_NPC]
        add     x9, x9, #LT_STRIDE
        subs    x10, x10, #1
        b.ne    0b
        // HDR_FLAG_Q4_PL: each layer's groups also from its tail word
        ldr     w11, [x19, #CTX_Q4_LAYERS]
        tbz     w11, #5, 9f
        ldr     x25, [x19, #CTX_LAYER_TAB]
        ldr     x26, [x19, #CTX_N_LAYERS]
        ldr     x27, [x23, #HDR_OFF_LAYERS]
        ldr     x9, [x23, #HDR_LAYER_STRIDE]
        add     x27, x27, x9
        sub     x27, x27, #Q4_PL_TAIL           // the first layer's tail word
1:
        mov     x0, x27
        mov     x1, #4
        ADDR    x2, ld_pl_word
        bl      ld_read
        cbnz    x0, .Lml_err_io
        ADDR    x9, ld_pl_word
        ldr     w11, [x9]
        ldr     w12, [x19, #CTX_Q4_TYPE]
        tbz     w11, #0, 2f                     // Q4C_QKV
        strb    w12, [x25, #LT_WT_PROJ]
2:
        tbz     w11, #1, 3f                     // Q4C_O
        strb    w12, [x25, #LT_WT_OUT]
3:
        tbz     w11, #2, 4f                     // Q4C_GU
        strb    w12, [x25, #LT_WT_GU]
4:
        tbz     w11, #3, 5f                     // Q4C_DOWN
        strb    w12, [x25, #LT_WT_DOWN]
5:
        ldr     x9, [x23, #HDR_LAYER_STRIDE]
        add     x27, x27, x9
        add     x25, x25, #LT_STRIDE
        subs    x26, x26, #1
        b.ne    1b
9:
        // .asmbin v3 with HDR_FLAG2_EXT_QUANT: each descriptor's Q4_0 slots
        // (DESC_QTYPES, checked by model_check_v3), groups per layer as
        // HDR_FLAG_Q4_PL (the matrices below)
        ldr     x9, [x19, #CTX_FLAGS2]
        tbz     x9, #2, 22f                     // HDR_FLAG2_EXT_QUANT
        ldr     x9, [x19, #CTX_LAYER_TAB]
        ldr     x10, [x19, #CTX_N_LAYERS]
        mov     x11, x24                        // descriptors (ld_desc)
        mov     w14, #0                         // groups with a Q4_0 slot
20:
        ldr     w12, [x11, #DESC_QTYPES]
        ubfx    w13, w12, #4, #2
        strb    w13, [x9, #LT_WT_PROJ]
        cmp     w13, #0
        cset    w15, ne
        orr     w14, w14, w15                   // Q4C_QKV
        ubfx    w13, w12, #6, #2
        strb    w13, [x9, #LT_WT_OUT]
        cmp     w13, #0
        cset    w15, ne
        orr     w14, w14, w15, lsl #1           // Q4C_O
        ubfx    w13, w12, #8, #2
        strb    w13, [x9, #LT_WT_GU]
        cmp     w13, #0
        cset    w15, ne
        orr     w14, w14, w15, lsl #2           // Q4C_GU
        ubfx    w13, w12, #10, #2
        strb    w13, [x9, #LT_WT_DOWN]
        cmp     w13, #0
        cset    w15, ne
        orr     w14, w14, w15, lsl #3           // Q4C_DOWN
        add     x11, x11, #DESC_STRIDE
        add     x9, x9, #LT_STRIDE
        subs    x10, x10, #1
        b.ne    20b
        cbz     w14, 22f
        orr     w14, w14, #Q4C_PL
        str     w14, [x19, #CTX_Q4_LAYERS]
        mov     w9, #1                          // Q4_0
        str     w9, [x19, #CTX_Q4_TYPE]
22:

        // slot lengths of a v1 / v2 layer (model_check_v3 left a v3 file's)
        ldr     x9, [x19, #CTX_VERSION]
        cmp     x9, #ASMBIN_VERSION_V3
        b.eq    2f
        ADDR    x9, g_slot_len
        mov     x10, #0
1:
        str     xzr, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #24
        b.lo    1b
        ldr     x10, [x19, #CTX_DIM]
        lsl     x10, x10, #2
        str     x10, [x9, #0*8]                 // in_norm
        str     x10, [x9, #1*8]                 // post_norm
        ldr     x10, [x19, #CTX_HEAD_DIM]
        lsl     x10, x10, #2
        str     x10, [x9, #6*8]                 // q_norm
        str     x10, [x9, #7*8]                 // k_norm
2:
        // ---- the matrices: what the transformer passes to tp_matmul_q8_0 ----
        ldr     w9, [x19, #CTX_Q4_LAYERS]       // kept while the loop below sets it per layer
        ADDR    x10, ld_pl_word
        str     w9, [x10, #4]
        ldr     x25, [x19, #CTX_LAYER_TAB]
        ldr     x26, [x19, #CTX_N_LAYERS]
        ldr     x27, [x19, #CTX_DIM]
        ldr     x28, [x19, #CTX_HIDDEN_DIM]
3:
        ldr     w9, [x19, #CTX_Q4_LAYERS]       // HDR_FLAG_Q4_PL: this layer's groups
        tbz     w9, #5, 13f                     // (from the weight types set above) for
        and     w9, w9, #~Q4C_ALL               // ld_add_mat
        ldrb    w10, [x25, #LT_WT_PROJ]
        cmp     w10, #0
        cset    w10, ne
        orr     w9, w9, w10
        ldrb    w10, [x25, #LT_WT_OUT]
        cmp     w10, #0
        cset    w10, ne
        orr     w9, w9, w10, lsl #1
        ldrb    w10, [x25, #LT_WT_GU]
        cmp     w10, #0
        cset    w10, ne
        orr     w9, w9, w10, lsl #2
        ldrb    w10, [x25, #LT_WT_DOWN]
        cmp     w10, #0
        cset    w10, ne
        orr     w9, w9, w10, lsl #3
        str     w9, [x19, #CTX_Q4_LAYERS]
13:
        ldr     x0, [x25, #LT_SLOT + 2*8]       // W_proj: [q | k | v | gate] or [qkv | z]
        ldr     x1, [x25, #LT_PROJ_M]
        mov     x2, x27
        mov     w3, #Q4C_QKV
        add     x4, x25, #LT_SLOT + 2*8
        bl      ld_add_mat
        ldr     x0, [x25, #LT_SLOT + 3*8]       // W_out [dim, q_dim or DeltaNet value width]
        mov     x1, x27
        ldr     x2, [x25, #LT_OUT_K]
        mov     w3, #Q4C_O
        add     x4, x25, #LT_SLOT + 3*8
        bl      ld_add_mat
        ldr     x0, [x25, #LT_SLOT + 4*8]       // gate_proj rows, then up_proj rows
        lsl     x1, x28, #1
        mov     x2, x27
        mov     w3, #Q4C_GU
        add     x4, x25, #LT_SLOT + 4*8
        bl      ld_add_mat
        ldr     x0, [x25, #LT_SLOT + 5*8]       // down_proj [dim, hidden]
        mov     x1, x27
        mov     x2, x28
        mov     w3, #Q4C_DOWN
        add     x4, x25, #LT_SLOT + 5*8
        bl      ld_add_mat
        add     x25, x25, #LT_STRIDE
        subs    x26, x26, #1
        b.ne    3b
        ADDR    x10, ld_pl_word
        ldr     w9, [x10, #4]
        str     w9, [x19, #CTX_Q4_LAYERS]
        ldr     x0, [x23, #HDR_OFF_EMBED]       // embedding (the LM head when tied)
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        mov     x2, x27
        mov     w3, #0
        add     x4, x19, #CTX_EMB_PTR
        bl      ld_add_mat
        ldr     w9, [x23, #HDR_FLAGS]           // untied: the Q8_0 lm_head at off_lm_head
        tbnz    w9, #0, 7f                      // (HDR_FLAG_TIED_EMB; model_check: no Q4 embedding)
        ldr     x0, [x23, #HDR_OFF_LM_HEAD]
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        mov     x2, x27
        mov     w3, #0x100                      // no Q4 group's bit: Q8_0, no embedding rows
        add     x4, x19, #CTX_LM_PTR
        bl      ld_add_mat
7:
        bl      ld_sort_mats
.Lml_planned:

        // ---- every matrix inside the file, none overlapping another.
        // x12 = end of the previous matrix, x15 = bytes of the weights block.
        ADDR    x9, ld_mats
        ldr     x10, [x21, #LD_NMAT]
        mov     x12, #0
        mov     x15, #0
        mov     x5, #0                          // huge pages wanted
4:
        cbz     x10, 6f
        ldr     x16, [x21, #LD_GGUF]            // (gg_plan checked every tensor's place)
        cbnz    x16, 5f
        ldp     x16, x17, [x9, #ME_OFF]         // offset, bytes
        cmp     x16, x12
        b.lo    .Lml_err_overlap
        cmp     x16, x22
        b.hi    .Lml_err_range
        sub     x0, x22, x16
        cmp     x17, x0
        b.hi    .Lml_err_range
        add     x12, x16, x17
        ldp     x0, x1, [x9, #ME_M]             // (the rows behind an embedding belong to what follows)
        udiv    x17, x17, x0
        ldr     x0, [x9, #ME_XROWS]
        msub    x12, x17, x0, x12
5:
        str     x15, [x9, #ME_DST]
        ldr     x0, [x9, #ME_DBYTES]
        add     x0, x0, #63
        and     x0, x0, #~63
        add     x15, x15, x0
        ldr     x0, [x9, #ME_THP]
        orr     x5, x5, x0
        add     x9, x9, #ME_SIZE
        sub     x10, x10, #1
        b       4b
6:
        mov     x25, x15                        // weights bytes
        mov     x26, x5

        ldr     x9, [x21, #LD_GGUF]             // (its items are listed; the tokenizer is built)
        cbnz    x9, .Lml_items_done
        // ---- everything else the engine reads: the items. Tokenizer
        // section: header, byte table, merges, offsets, token bytes ----
        ldr     x27, [x23, #HDR_OFF_TOKENIZER]
        mov     x0, x27
        mov     x1, #TOK_HEADER_BYTES
        add     x2, x21, #LD_TOKH
        bl      ld_read
        cbnz    x0, .Lml_err_tokhdr
        // the four tables the header points to (offsets relative to the
        // section start): the x86 engine's checks and lines (model_check)
        ldr     x0, [x21, #LD_TOKH + TOKH_OFF_B2T]
        adds    x0, x0, x27
        b.cs    .Lml_err_toktab
        mov     x1, #TOK_B2T_BYTES              // u32 byte_to_tok[256]
        add     x2, x19, #CTX_B2T_PTR
        bl      ld_add_item
        cbnz    x0, .Lml_err_toktab
        ldr     x0, [x21, #LD_TOKH + TOKH_OFF_HT]
        adds    x0, x0, x27
        b.cs    .Lml_err_toktab
        ldr     x1, [x19, #CTX_HT_MASK]
        add     x1, x1, #1
        lsl     x1, x1, #4                      // 16-byte merge entries
        add     x2, x19, #CTX_HT_PTR
        bl      ld_add_item
        cbnz    x0, .Lml_err_toktab
        ldr     x28, [x21, #LD_TOKH + TOKH_OFF_OFFSETS]
        adds    x28, x28, x27
        b.cs    .Lml_err_toktab
        mov     x0, x28
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        add     x1, x1, #1
        lsl     x1, x1, #2                      // u32 offsets[vocab + 1]
        add     x2, x19, #CTX_TOK_OFFS_PTR
        bl      ld_add_item
        cbnz    x0, .Lml_err_toktab
        ldr     x0, [x21, #LD_TOKH + TOKH_OFF_BYTES]
        adds    x0, x0, x27
        b.cs    .Lml_err_toktab
        cmp     x0, x22
        b.hi    .Lml_err_toktab
        // the last offset (the length of the token bytes) must fit behind
        // the start of the bytes; that the offsets do not descend is checked
        // once they are read (below)
        ldr     x0, [x19, #CTX_VOCAB_SIZE]
        add     x0, x28, x0, lsl #2
        mov     x1, #4
        add     x2, x21, #LD_TOKLEN
        bl      ld_read
        cbnz    x0, .Lml_err_read
        ldr     x0, [x21, #LD_TOKH + TOKH_OFF_BYTES]
        add     x0, x0, x27
        ldr     w1, [x21, #LD_TOKLEN]
        add     x2, x19, #CTX_TOK_BYTES_PTR
        bl      ld_add_item
        cbnz    x0, .Lml_err_tok

        // ---- final norm, and the small tensors of every layer ----
        ldr     x0, [x23, #HDR_OFF_FINAL_NORM]
        ldr     x1, [x19, #CTX_DIM]
        lsl     x1, x1, #2
        add     x2, x19, #CTX_FINAL_NORM_PTR
        bl      ld_add_item
        cbnz    x0, .Lml_err_range
        ldr     x24, [x19, #CTX_LAYER_TAB]
        ldr     x20, [x19, #CTX_N_LAYERS]
11:
        ldr     x9, [x24, #LT_TYPE]
        mov     x10, #96
        mul     x9, x9, x10
        ADDR    x27, g_slot_len
        add     x27, x27, x9                    // this type's slot lengths
        mov     x28, #0                         // slot
12:
        sub     x9, x28, #2                     // 2..5: the matrices
        cmp     x9, #4
        b.lo    13f
        ldr     x1, [x27, x28, lsl #3]
        cbz     x1, 13f
        add     x2, x24, x28, lsl #3
        add     x2, x2, #LT_SLOT
        ldr     x0, [x2]
        bl      ld_add_item
        cbnz    x0, .Lml_err_range
13:
        add     x28, x28, #1
        cmp     x28, #N_DESC_SLOTS
        b.lo    12b
        add     x24, x24, #LT_STRIDE
        subs    x20, x20, #1
        b.ne    11b

.Lml_items_done:
        // ---- memory: the small block, the weights block ----
        ldr     x27, [x21, #LD_SMALL_BYTES]     // (the items' bytes so far)
        mov     x0, x27
        mov     x1, #0
        bl      ld_alloc
        cbz     x0, .Lml_err_mem
        str     x0, [x21, #LD_SMALL]
        mov     x0, x25
        mov     x1, x26
        bl      ld_alloc
        cbz     x0, .Lml_err_mem
        stp     x0, x25, [x21, #LD_WBLK]

        // ---- read the items; each pointer goes where the engine keeps it ----
        ADDR    x25, ld_items
        ldr     x26, [x21, #LD_NITEM]
        ldr     x27, [x21, #LD_SMALL]
8:
        cbz     x26, 9f
        ldr     x9, [x25, #IT_KIND]
        cbz     x9, 80f
        bl      ld_scratch                      // made from the file's bytes, which come through the scratch buffer
        cbz     x0, .Lml_err_mem
        mov     x2, x0
        ldr     x0, [x25, #IT_OFF]
        ldr     x1, [x25, #IT_SRC]
        cmp     x1, #LD_SCRATCH_BYTES
        b.hi    .Lml_err_range
        bl      ld_read
        cbnz    x0, .Lml_err_read
        ldp     x2, x9, [x25, #IT_POS]
        add     x2, x2, x27
        str     x2, [x9]
        ldr     x0, [x25, #IT_KIND]
        ldr     x1, [x21, #LD_SCR]
        ldr     x3, [x25, #IT_SRC]
        ldr     x4, [x25, #IT_AUX]
        bl      gg_item
        b       82f
80:
        ldp     x0, x1, [x25, #IT_OFF]
        ldr     x9, [x21, #LD_MAP]
        cbz     x9, 81f
        cmp     x1, #LD_MAP_MIN
        b.lo    81f
        blr     x9                              // a large item: mapped, if the platform can
        cbz     x0, 81f
        ldr     x9, [x25, #IT_SLOT]
        str     x0, [x9]
        b       82f
81:
        ldp     x0, x1, [x25, #IT_OFF]
        ldp     x2, x9, [x25, #IT_POS]
        add     x2, x2, x27
        str     x2, [x9]
        bl      ld_read
        cbnz    x0, .Lml_err_read
82:
        add     x25, x25, #IT_SIZE
        sub     x26, x26, #1
        b       8b
9:
        ldr     x9, [x21, #LD_GGUF]
        cbz     x9, 91f
        bl      gg_tokenizer                    // the tables, from the file's tokens and merges
        cbnz    x0, .Lml_err_shape
        b       92f
91:
        ldr     x0, [x19, #CTX_TOK_OFFS_PTR]    // token offsets do not descend
        ldr     x9, [x19, #CTX_VOCAB_SIZE]
        mov     w10, #0
10:
        ldr     w1, [x0], #4
        cmp     w1, w10
        b.lo    .Lml_err_tok
        mov     w10, w1
        subs    x9, x9, #1
        b.pl    10b
        // token ids stored in the tables: every byte's token and every
        // merged token below vocab_size (they index the embedding and the
        // offsets), and one empty merge slot at least, or a probe for an
        // absent pair never ends
        ldr     x0, [x19, #CTX_B2T_PTR]
        ldr     x9, [x19, #CTX_VOCAB_SIZE]
        mov     x10, #256
.Lml_tk_b2t:
        ldr     w1, [x0], #4
        cmp     x1, x9
        b.hs    .Lml_err_tokids
        subs    x10, x10, #1
        b.ne    .Lml_tk_b2t
        ldr     x0, [x19, #CTX_HT_PTR]
        ldr     x10, [x19, #CTX_HT_MASK]
        add     x10, x10, #1
        mov     x11, #0                         // empty slots
.Lml_tk_ht:
        ldp     w1, w2, [x0, #HT_MERGED]        // merged id, rank
        cmn     w2, #1
        b.ne    .Lml_tk_used
        add     x11, x11, #1
        b       .Lml_tk_next
.Lml_tk_used:
        cmp     x1, x9
        b.hs    .Lml_err_tokids
.Lml_tk_next:
        add     x0, x0, #16
        subs    x10, x10, #1
        b.ne    .Lml_tk_ht
        cbz     x11, .Lml_err_tokids

92:
        // ---- the matrices, in file order. A matrix in the .asmbin layout
        // whose kernel reads that layout is read straight into place. The
        // others come through the scratch buffer a piece at a time: GGUF
        // blocks are turned into engine rows (gg_conv: gg_q8_rows ...), in place for a
        // plain kernel; an interleaved kernel's repack function writes its
        // layout. x24 = row of the matrix, x28 = row stride, x20 = rows per
        // piece, x27 = destination. ----
        ADDR    x25, ld_mats
        ldr     x26, [x21, #LD_NMAT]
14:
        cbz     x26, 19f
        ldr     x27, [x21, #LD_WBLK]
        ldr     x9, [x25, #ME_DST]
        add     x27, x27, x9
        ldr     x9, [x25, #ME_RP]
        ldr     x10, [x25, #ME_FMT]
        orr     x11, x9, x10
        cbnz    x11, 15f
        ldp     x0, x1, [x25, #ME_OFF]
        mov     x2, x27
        bl      ld_read
        cbnz    x0, .Lml_err_read
        b       18f
15:
        bl      ld_scratch
        cbz     x0, .Lml_err_mem
        ldp     x9, x10, [x25, #ME_BYTES]       // bytes, M
        udiv    x28, x9, x10                    // row stride in the engine (at most 17408 bytes)
        mov     x20, #LD_SCRATCH_BYTES
        ldr     x9, [x25, #ME_FMT]
        ldr     x11, [x25, #ME_RP]
        cbz     x9, 151f
        cbz     x11, 151f
        lsr     x20, x20, #1                    // converted, then repacked: half the buffer each
151:
        ldr     x12, [x25, #ME_SRS]             // (the longer of the row's two forms)
        cmp     x12, x28
        csel    x12, x12, x28, hi
        udiv    x20, x20, x12
        cbz     x11, 161f
        tst     x10, #3                         // the last group's padding rows are zero
        b.eq    161f
        ldr     x1, [x25, #ME_DBYTES]
        add     x10, x10, #3
        lsr     x10, x10, #2
        udiv    x10, x1, x10                    // group stride
        add     x0, x27, x1
        sub     x0, x0, x10
        mov     x1, x10
        bl      ld_zero
161:
        mov     x24, #0
        str     xzr, [sp, #L_SEG]
16:
        ldr     x9, [sp, #L_SEG]
        ldr     x10, [x25, #ME_NSEG]
        cmp     x9, x10
        b.hs    175f
        str     xzr, [sp, #L_SROW]
17:
        ldr     x9, [sp, #L_SEG]
        add     x11, x25, x9, lsl #5            // SEG_SIZE
        ldp     x12, x13, [x11, #ME_SEG]        // file offset, rows of this run
        ldr     x14, [sp, #L_SROW]
        subs    x15, x13, x14
        b.eq    173f
        cmp     x15, x20
        csel    x15, x15, x20, lo
        ldr     x16, [x25, #ME_GMASK]           // a run of blocks of ME_GRP rows, one every
        ldr     x9, [sp, #L_SEG]                // ME_GMASK >> 16 rows (0: every other block);
        lsr     x10, x16, x9                    // ME_GRP above 16 bits: a block size per run,
        tbz     x10, #0, 170f                   // 16 bits each
        ldr     x10, [x25, #ME_GRP]
        lsr     x11, x10, #16
        cbz     x11, 168f
        lsl     x11, x9, #4
        lsr     x10, x10, x11
        and     x10, x10, #0xFFFF
168:
        lsr     x16, x16, #16
        cbnz    x16, 169f
        lsl     x16, x10, #1
169:
        udiv    x9, x14, x10                    // block of the run's row
        msub    x11, x9, x10, x14               // row in the block
        sub     x17, x10, x11
        cmp     x15, x17                        // up to the end of the block
        csel    x15, x15, x17, lo
        madd    x14, x9, x16, x11               // its row in the file
170:
        str     x15, [sp, #L_CNT]
        ldr     x9, [sp, #L_SEG]
        add     x9, x25, x9, lsl #5
        ldr     x9, [x9, #ME_SEG + SEG_SRS]
        madd    x0, x14, x9, x12
        mul     x1, x15, x9
        ldr     x2, [x21, #LD_SCR]
        bl      ld_read
        cbnz    x0, .Lml_err_read
        ldr     x0, [x21, #LD_SCR]
        ldr     x9, [sp, #L_SEG]
        add     x9, x25, x9, lsl #5
        ldr     x9, [x9, #ME_SEG + SEG_FMT]
        cbz     x9, 172f
        ADDR    x10, gg_conv                    // the run's rows into engine rows
        ldr     x10, [x10, x9, lsl #3]
        str     x10, [sp, #L_CONV]
        ldr     x10, [x25, #ME_RP]
        cbnz    x10, 171f
        madd    x1, x24, x28, x27               // plain kernel: rows straight into place
        ldr     x2, [sp, #L_CNT]
        ldr     x3, [x25, #ME_K]
        ldr     x9, [sp, #L_CONV]
        blr     x9
        b       174f
171:
        add     x1, x0, #(LD_SCRATCH_BYTES / 2)
        ldr     x2, [sp, #L_CNT]
        ldr     x3, [x25, #ME_K]
        ldr     x9, [sp, #L_CONV]
        blr     x9
        ldr     x0, [x21, #LD_SCR]
        add     x0, x0, #(LD_SCRATCH_BYTES / 2)
172:
        msub    x0, x24, x28, x0                // where row 0 would be
        mov     x1, x24
        ldr     x9, [sp, #L_CNT]
        add     x2, x24, x9
        ldr     x3, [x25, #ME_K]
        mov     x4, x27
        mov     x5, #0
        ldr     x9, [x25, #ME_RP]
        blr     x9
174:
        ldr     x9, [sp, #L_CNT]
        add     x24, x24, x9
        ldr     x10, [sp, #L_SROW]
        add     x10, x10, x9
        str     x10, [sp, #L_SROW]
        b       17b
173:
        ldr     x9, [sp, #L_SEG]
        add     x9, x9, #1
        str     x9, [sp, #L_SEG]
        b       16b
175:
        ldr     x9, [x25, #ME_RP]
        cbz     x9, 18f
        mov     x0, x27                         // the kernel finds it under its own address
        mov     x1, x27
        bl      q8_tab_add
        cbnz    x0, .Lml_err_mem
18:
        ldr     x9, [x25, #ME_SLOT]
        str     x27, [x9]
        add     x25, x25, #ME_SIZE
        sub     x26, x26, #1
        b       14b
19:
        bl      ld_free_scratch
        bl      q8_layout_id
        str     x0, [x21, #LD_LAYOUT]
        mov     x9, #1
        str     x9, [x21, #LD_STATE]
        mov     x0, #0
        b       .Lml_done

.Lml_err_io:
        mov     x0, #-2
        b       .Lml_ret
.Lml_err_bad_hdr:
        bl      ld_release
        mov     x0, #-3
        b       .Lml_ret
.Lml_err_overlap:
        ADDR    x0, ld_e_overlap
        b       .Lml_err_shape
.Lml_err_tok:
        ADDR    x0, me_tokoffs
        b       .Lml_err_shape
.Lml_err_tokids:
        ADDR    x0, me_tokids
        b       .Lml_err_shape
.Lml_err_tokhdr:
        ADDR    x0, me_tokhdr
        b       .Lml_err_shape
.Lml_err_toktab:
        ADDR    x0, me_tok
        b       .Lml_err_shape
.Lml_err_mem:
        ADDR    x0, ld_e_mem
        b       .Lml_err_shape
.Lml_err_read:
        ADDR    x0, ld_e_read
        b       .Lml_err_shape
.Lml_err_range:
        ADDR    x0, me_range
.Lml_err_shape:
        adrp    x9, g_model_err
        str     x0, [x9, :lo12:g_model_err]
        bl      ld_release
        mov     x0, #-5
.Lml_ret:
.Lml_done:
        stp     xzr, xzr, [x21, #LD_READ]       // the caller's functions end with the load
        str     xzr, [x21, #LD_FREE]
        str     xzr, [x21, #LD_MAP]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #128
        ret
        .size model_load, . - model_load

// ----------------------------------------------------------------------------
// ld_add_mat(x0 file offset, x1 M, x2 K, w3 Q4C_* group bit or 0 for the
// embedding (0x100: a Q8_0 matrix of no group), x4 address of the engine's pointer): append to ld_mats with the
// weight type of the group, the file bytes and the kernel layout (q8_layout).
// ----------------------------------------------------------------------------
        .type ld_add_mat, %function
ld_add_mat:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x9, g_ld
        ldr     x10, [x9, #LD_NMAT]
        add     x11, x10, #1
        str     x11, [x9, #LD_NMAT]
        mov     x11, #ME_SIZE
        ADDR    x19, ld_mats
        madd    x19, x10, x11, x19
        ADDR    x9, g_ctx
        ldr     w10, [x9, #CTX_Q4_EMBED]
        cbz     w3, 1f
        ldr     w11, [x9, #CTX_Q4_LAYERS]
        ldr     w10, [x9, #CTX_Q4_TYPE]
        tst     w11, w3
        csel    w10, w10, wzr, ne
1:
        str     xzr, [x19, #ME_XROWS]
        stp     x0, xzr, [x19, #ME_OFF]
        stp     x1, x2, [x19, #ME_M]
        stp     x10, x4, [x19, #ME_TYPE]
        ldr     w11, [x9, #CTX_SCALE_SHIFT]     // row stride: (K >> q4) + (K >> shift)
        mov     w12, #4
        cmp     w10, #0
        csel    w11, w12, w11, ne               // Q4: fp16 data, 16 bytes per 256 weights
        lsr     x12, x2, x11
        cset    w11, ne
        lsr     x13, x2, x11
        add     x12, x12, x13
        // The embedding takes up to LD_EMB_EXTRA rows of whatever follows it
        // in the file along: the x86 engine, which maps the file, reads those
        // bytes for a token id just past the vocabulary (--tokens), and the
        // output for such ids stays the same. Ids past them get a zero row
        // (transformer_forward) where a mapping would read on or fault.
        cbnz    w3, 11f
        ADDR    x13, g_ld
        ldr     x13, [x13, #LD_SIZE]
        subs    x13, x13, x0
        b.lo    11f
        udiv    x13, x13, x12                   // rows from the offset to the end of the file
        subs    x13, x13, x1
        b.lo    11f
        mov     x14, #LD_EMB_EXTRA
        cmp     x13, x14
        csel    x13, x13, x14, lo
        str     x13, [x19, #ME_XROWS]
        add     x1, x1, x13
        str     x1, [x19, #ME_M]
11:
        cbnz    w3, 12f
        str     x1, [x9, #CTX_EMB_ROWS]
12:
        mul     x12, x12, x1
        str     x12, [x19, #ME_BYTES]
        mov     x0, x1
        mov     x1, x2
        mov     x2, x10
        bl      q8_layout
        cbnz    x0, 2f
        ldr     x1, [x19, #ME_BYTES]
        mov     x2, #0
2:
        stp     x1, x0, [x19, #ME_DBYTES]
        str     x2, [x19, #ME_THP]
        ldp     x9, x10, [x19, #ME_BYTES]
        udiv    x9, x9, x10
        str     x9, [x19, #ME_SRS]
        mov     x9, #1                          // .asmbin rows, one run: all M rows at ME_OFF
        stp     xzr, x9, [x19, #ME_FMT]
        stp     xzr, xzr, [x19, #ME_GRP]
        ldr     x9, [x19, #ME_OFF]
        ldr     x10, [x19, #ME_M]
        stp     x9, x10, [x19, #ME_SEG]
        ldr     x9, [x19, #ME_SRS]
        stp     xzr, x9, [x19, #ME_SEG + SEG_FMT]
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ld_add_mat, . - ld_add_mat

// ----------------------------------------------------------------------------
// ld_sort_mats(): ld_mats by file offset (insertion sort; a v1 / v2 file is
// in order but for the embedding). Leaf.
// ----------------------------------------------------------------------------
        .type ld_sort_mats, %function
ld_sort_mats:
        ADDR    x9, g_ld
        ldr     x10, [x9, #LD_NMAT]
        ADDR    x11, ld_mats
        ADDR    x14, ld_mat_tmp
        mov     x12, #1                         // entry to insert
1:
        cmp     x12, x10
        b.hs    9f
        mov     x13, #ME_SIZE
        madd    x13, x12, x13, x11              // entry
        mov     x15, #0
11:
        ldr     x16, [x13, x15]
        str     x16, [x14, x15]
        add     x15, x15, #8
        cmp     x15, #ME_SIZE
        b.lo    11b
        ldr     x0, [x14, #ME_OFF]
2:
        cmp     x13, x11
        b.ls    3f
        sub     x17, x13, #ME_SIZE
        ldr     x16, [x17, #ME_OFF]
        cmp     x16, x0
        b.ls    3f
        mov     x15, #0
21:
        ldr     x16, [x17, x15]
        str     x16, [x13, x15]
        add     x15, x15, #8
        cmp     x15, #ME_SIZE
        b.lo    21b
        mov     x13, x17
        b       2b
3:
        mov     x15, #0
31:
        ldr     x16, [x14, x15]
        str     x16, [x13, x15]
        add     x15, x15, #8
        cmp     x15, #ME_SIZE
        b.lo    31b
        add     x12, x12, #1
        b       1b
9:
        ret
        .size ld_sort_mats, . - ld_sort_mats

// ----------------------------------------------------------------------------
// ld_add_item(x0 file offset, x1 length, x2 address of the engine's pointer)
// -> 0, or nonzero if the bytes are not all inside the file: a place in the
// small block (at the file's alignment modulo 64) for a range the engine
// reads as it is. Leaf; clobbers x9-x13.
// ----------------------------------------------------------------------------
        .type ld_add_item, %function
ld_add_item:
        ADDR    x9, g_ld
        ldr     x10, [x9, #LD_SIZE]
        cmp     x0, x10
        b.hi    8f
        sub     x10, x10, x0
        cmp     x1, x10
        b.hi    8f
        ldr     x10, [x9, #LD_NITEM]
        cmp     x10, #LD_MAX_ITEMS
        b.hs    8f
        add     x11, x10, #1
        str     x11, [x9, #LD_NITEM]
        ADDR    x11, ld_items
        add     x11, x11, x10, lsl #6           // IT_SIZE
        ldr     x12, [x9, #LD_SMALL_BYTES]
        sub     x13, x0, x12
        and     x13, x13, #63
        add     x12, x12, x13                   // position
        stp     x0, x1, [x11, #IT_OFF]
        stp     x12, x2, [x11, #IT_POS]
        str     xzr, [x11, #IT_KIND]
        add     x12, x12, x1
        str     x12, [x9, #LD_SMALL_BYTES]
        mov     x0, #0
        ret
8:
        mov     x0, #-1
        ret
        .size ld_add_item, . - ld_add_item

// ----------------------------------------------------------------------------
// ld_add_citem(x0 file offset, x1 length, x2 address of the engine's pointer,
// x3 kind (GI_*, gguf.s), x4 bytes in the file, x5 parameter) -> 0, or
// nonzero: an item of x1 bytes that gg_item makes from x4 bytes of the file.
// 64-byte aligned in the small block. Leaf; clobbers x9-x13.
// ----------------------------------------------------------------------------
        .type ld_add_citem, %function
ld_add_citem:
        ADDR    x9, g_ld
        ldr     x10, [x9, #LD_SIZE]
        cmp     x0, x10
        b.hi    8f
        sub     x10, x10, x0
        cmp     x4, x10
        b.hi    8f
        ldr     x10, [x9, #LD_NITEM]
        cmp     x10, #LD_MAX_ITEMS
        b.hs    8f
        add     x11, x10, #1
        str     x11, [x9, #LD_NITEM]
        ADDR    x11, ld_items
        add     x11, x11, x10, lsl #6           // IT_SIZE
        ldr     x12, [x9, #LD_SMALL_BYTES]
        add     x12, x12, #63
        and     x12, x12, #~63
        stp     x0, x1, [x11, #IT_OFF]
        stp     x12, x2, [x11, #IT_POS]
        stp     x3, x4, [x11, #IT_KIND]
        str     x5, [x11, #IT_AUX]
        add     x12, x12, x1
        str     x12, [x9, #LD_SMALL_BYTES]
        mov     x0, #0
        ret
8:
        mov     x0, #-1
        ret
        .size ld_add_citem, . - ld_add_citem

// ----------------------------------------------------------------------------
// ld_read(x0 offset, x1 length, x2 dst) -> 0, or nonzero: outside the file,
// or the platform's read failed.
// ----------------------------------------------------------------------------
        .type ld_read, %function
ld_read:
        ADDR    x9, g_ld
        ldr     x10, [x9, #LD_SIZE]
        cmp     x0, x10
        b.hi    8f
        sub     x10, x10, x0
        cmp     x1, x10
        b.hi    8f
        cbz     x1, 7f
        ldr     x10, [x9, #LD_FILE_BYTES]
        add     x10, x10, x1
        str     x10, [x9, #LD_FILE_BYTES]
        ldr     x9, [x9, #LD_READ]
        br      x9
7:
        mov     x0, #0
        ret
8:
        mov     x0, #-1
        ret
        .size ld_read, . - ld_read

// ld_alloc(x0 bytes, x1 LD_ALLOC_* flags) -> block or 0 (0 bytes: 0)
        .type ld_alloc, %function
ld_alloc:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        cbz     x0, 1f
        ADDR    x9, g_ld
        ldr     x9, [x9, #LD_ALLOC]
        blr     x9
        cbz     x0, 1f
        ADDR    x9, g_ld
        ldr     x10, [x9, #LD_BYTES]
        add     x10, x10, x19
        str     x10, [x9, #LD_BYTES]
1:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ld_alloc, . - ld_alloc

// ld_free(x0 block or 0, x1 bytes)
        .type ld_free, %function
ld_free:
        cbz     x0, 1f
        ADDR    x9, g_ld
        ldr     x10, [x9, #LD_BYTES]
        sub     x10, x10, x1
        str     x10, [x9, #LD_BYTES]
        ldr     x9, [x9, #LD_FREE]
        br      x9
1:
        ret
        .size ld_free, . - ld_free

// ld_scratch() -> x0 = the scratch buffer (allocated on first use), or 0
        .type ld_scratch, %function
ld_scratch:
        ADDR    x9, g_ld
        ldr     x0, [x9, #LD_SCR]
        cbnz    x0, 1f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x0, #LD_SCRATCH_BYTES
        mov     x1, #0
        bl      ld_alloc
        ADDR    x9, g_ld
        str     x0, [x9, #LD_SCR]
        ldp     x29, x30, [sp], #16
1:
        ret
        .size ld_scratch, . - ld_scratch

// ld_free_scratch(): give the scratch buffer back
        .type ld_free_scratch, %function
ld_free_scratch:
        ADDR    x9, g_ld
        ldr     x0, [x9, #LD_SCR]
        str     xzr, [x9, #LD_SCR]
        mov     x1, #LD_SCRATCH_BYTES
        b       ld_free
        .size ld_free_scratch, . - ld_free_scratch

// ld_release(): after a failed load, give everything back
        .type ld_release, %function
ld_release:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      ld_free_scratch
        ADDR    x9, g_ld
        ldp     x0, x1, [x9, #LD_SMALL]
        stp     xzr, xzr, [x9, #LD_SMALL]
        bl      ld_free
        ADDR    x9, g_ld
        ldp     x0, x1, [x9, #LD_WBLK]
        stp     xzr, xzr, [x9, #LD_WBLK]
        bl      ld_free
        ADDR    x9, g_ld
        ldp     x0, x1, [x9, #LD_TOKBLK]
        stp     xzr, xzr, [x9, #LD_TOKBLK]
        bl      ld_free
        ADDR    x9, g_ld
        ldp     x0, x1, [x9, #LD_TMP]
        stp     xzr, xzr, [x9, #LD_TMP]
        bl      ld_free
        ldp     x29, x30, [sp], #16
        ret
        .size ld_release, . - ld_release

// ld_zero(x0 dst, x1 bytes). Leaf; clobbers x0, x1.
        .type ld_zero, %function
ld_zero:
        cmp     x1, #16
        b.lo    2f
1:
        stp     xzr, xzr, [x0], #16
        sub     x1, x1, #16
        cmp     x1, #16
        b.hs    1b
2:
        cbz     x1, 3f
        strb    wzr, [x0], #1
        sub     x1, x1, #1
        b       2b
3:
        ret
        .size ld_zero, . - ld_zero

// ============================================================================
// Linux: the file is an open descriptor, memory comes from mmap.
// ============================================================================
        .equ    LDL_MADVISE,        233         // include/uapi/asm-generic/unistd.h
        .equ    LDL_MADV_HUGEPAGE,  14          // include/uapi/asm-generic/mman-common.h

// ----------------------------------------------------------------------------
// int64 ld_linux_load(x0 fd, x1 file size): model_load with pread and mmap.
// With the NUMA copy on (q8_load_policy), the weights are allocated under the
// interleave policy.
// ----------------------------------------------------------------------------
        .type ld_linux_load, %function
ld_linux_load:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x1
        ADDR    x9, ld_linux_fd
        str     x0, [x9]
        mov     x0, #1
        bl      q8_load_policy
        ADDR    x0, ld_linux_ops
        mov     x1, x19
        ADDR    x2, ld_linux_map
        bl      model_load
        mov     x19, x0
        mov     x0, #0
        bl      q8_load_policy
        mov     x0, x19
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ld_linux_load, . - ld_linux_load

// read(x0 offset, x1 length, x2 dst): pread until all of it is there
ld_linux_read:
        mov     x9, x0                          // offset
        mov     x10, x1                         // left
        mov     x11, x2
        ADDR    x12, ld_linux_fd
        ldr     x12, [x12]
1:
        cbz     x10, 2f
        mov     x0, x12
        mov     x1, x11
        mov     x2, x10
        mov     x3, x9
        mov     x8, #SYS_pread64
        svc     #0
        cmp     x0, #0
        b.le    3f                              // error, or the file ends early
        add     x9, x9, x0
        add     x11, x11, x0
        sub     x10, x10, x0
        b       1b
2:
        mov     x0, #0
        ret
3:
        mov     x0, #-1
        ret

// alloc(x0 bytes, x1 flags) -> block or 0
ld_linux_alloc:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        bl      sys_mmap_anon
        tbnz    x0, #63, 8f
        tbz     x20, #0, 9f                     // LD_ALLOC_HUGE
        mov     x20, x0
        mov     x1, x19
        mov     x2, #LDL_MADV_HUGEPAGE
        mov     x8, #LDL_MADVISE
        svc     #0                              // advisory: result ignored
        mov     x0, x20
        b       9f
8:
        mov     x0, #0
9:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

ld_linux_free:
        b       sys_munmap

// map(x0 offset, x1 length) -> address of those file bytes, or 0. The mapping
// starts on a 64 KiB boundary of the file (a multiple of every page size).
ld_linux_map:
        and     x9, x0, #0xFFFF                 // bytes before the offset
        sub     x5, x0, x9                      // file offset of the mapping
        add     x1, x1, x9                      // length
        mov     x0, #0
        mov     x2, #PROT_READ
        mov     x3, #MAP_PRIVATE
        ADDR    x4, ld_linux_fd
        ldr     x4, [x4]
        mov     x8, #SYS_mmap
        svc     #0
        cmn     x0, #4096
        b.hi    1f                              // -errno
        add     x0, x0, x9
        ret
1:
        mov     x0, #0
        ret

        .section .rodata
ld_e_overlap:   .asciz "error: tensors in the model file overlap\n"
ld_e_mem:       .asciz "error: not enough memory for the model\n"
ld_e_read:      .asciz "error: cannot read the model file\n"
        .balign 8
ld_linux_ops:
        .quad   ld_linux_read, ld_linux_alloc, ld_linux_free

        .bss
        .balign 64
g_ld:
        .skip   LD_END
ld_linux_fd:
        .skip   8
        .balign 64
        .global ld_layer_tab
ld_layer_tab:                                   // CTX_LAYER_TAB of a loaded model
        .skip   MODEL_MAX_LAYERS * LT_STRIDE
ld_desc:                                        // layer table of a v3 file
        .skip   MODEL_MAX_LAYERS * DESC_STRIDE
ld_mats:
        .skip   LD_MAX_MATS * ME_SIZE
ld_items:
        .skip   LD_MAX_ITEMS * IT_SIZE
ld_mat_tmp:
        .skip   ME_SIZE
ld_pl_word:                                     // a layer's HDR_FLAG_Q4_PL tail word
        .skip   8
ld_msg:                                         // an error line put together at run time
        .skip   256
