// ============================================================================
// constants.inc -- Linux AArch64 syscalls, .asmbin header layout, Runtime struct
// Port of shared/constants.inc (x86-64 NASM) to GAS .equ syntax.
// Pure A64 assembly (zero libc). Must assemble with both GNU as and clang -cc1as.
// ============================================================================

// --- Linux AArch64 syscall numbers (asm-generic table) ---
// Number in x8, args x0..x5, `svc #0`, result in x0 (-errno on failure).
.equ SYS_read,              63
.equ SYS_write,             64
.equ SYS_close,             57
.equ SYS_fstat,             80
.equ SYS_mmap,              222
.equ SYS_munmap,            215
.equ SYS_madvise,           233
.equ MADV_DONTNEED,         4
.equ SYS_clone,             220     // (flags, stack, parent_tid, tls, child_tid)
.equ SYS_exit,              93
.equ SYS_futex,             98
.equ SYS_clock_gettime,     113
.equ SYS_exit_group,        94
.equ SYS_openat,            56
.equ SYS_sched_getaffinity, 123     // not in the x86 file; listed in DESIGN.md
.equ SYS_pread64,           67      // (fd, buf, count, offset); loader.s under Linux

// --- Linux file / mmap / clone / futex constants (same values as x86-64) ---
.equ AT_FDCWD,              -100
.equ O_RDONLY,              0
.equ O_WRONLY_CREAT_TR,     0x241   // O_WRONLY | O_CREAT | O_TRUNC (asm-generic)
.equ MODE_0644,             0644
.equ PROT_READ,             1
.equ PROT_RW,               3       // PROT_READ | PROT_WRITE
.equ MAP_PRIVATE,           2
.equ MAP_PRIV_ANON,         0x22    // MAP_PRIVATE | MAP_ANONYMOUS
.equ CLOCK_MONOTONIC,       1

// CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD
.equ CLONE_THREAD_FLAGS,    0x00010F00
.equ FUTEX_WAIT_PRIVATE,    128
.equ FUTEX_WAKE_PRIVATE,    129
.equ FUTEX_WAKE_ALL,        0x7FFFFFFF

// struct stat (asm-generic, AArch64): st_size at offset 48, total size 128
.equ STAT_SIZE,             128
.equ STAT_ST_SIZE,          48

// --- .asmbin Header Offsets (128 bytes) ---
.equ ASMBIN_MAGIC,          0x4C4D5341  // "ASML"
.equ ASMBIN_VERSION,        1
.equ ASMBIN_VERSION_V2,     2
.equ HDR_FLAG_TIED_EMB,     1
.equ HDR_FLAG_QK_NORM,      2
.equ HDR_FLAG_FP16_SCALES,  4
.equ ASMBIN_VERSION_V4,     4           // v2 + Q4 tensors (HDR_FLAG_Q4_*, HDR_Q4_MASK)
.equ HDR_FLAG_Q4_LAYERS,    8           // v4, Q4 v3: per-layer projections are Q4 (HDR_Q4_MASK)
.equ HDR_FLAG_Q4_EMBED,     16          // v4, Q4 v3: tied embedding / LM head is Q4_0
.equ HDR_FLAG_Q4K,          32          // v4, Q4 v3: the Q4 projections use the Q4_K layout
.equ HDR_FLAG_Q4_PL,        128         // v4, Q4 v3: a group may be Q4_K in some layers only: the Q8_0 slot in
                                        // every layer, Q4_K rows from its start where the layer's tail u32
                                        // (Q4C_* groups, the first word of its last Q4_PL_TAIL bytes) says so
.equ Q4_PL_TAIL,            64
.equ HDR_FLAG_GG_ARCH,      64          // set by gg_parse only (the loader clears it in an .asmbin):
                                        // not a Qwen3 vocabulary, the template ids come from gg_tokenizer

.equ HDR_MAGIC,             0
.equ HDR_VERSION,           4
.equ HDR_DIM,               8
.equ HDR_HIDDEN_DIM,        12
.equ HDR_N_LAYERS,          16
.equ HDR_N_HEADS,           20
.equ HDR_N_KV_HEADS,        24
.equ HDR_HEAD_DIM,          28
.equ HDR_VOCAB_SIZE,        32
.equ HDR_MAX_SEQ_LEN,       36
.equ HDR_RMS_EPS,           40
.equ HDR_ROPE_THETA,        44
.equ HDR_EOS_1,             48
.equ HDR_EOS_2,             52
.equ HDR_HT_MASK,           56
.equ HDR_FLAGS,             60
.equ HDR_OFF_TOKENIZER,     64
.equ HDR_OFF_EMBED,         72
.equ HDR_OFF_LAYERS,        80
.equ HDR_LAYER_STRIDE,      88
.equ HDR_OFF_FINAL_NORM,    96
.equ HDR_FILE_SIZE,         104
.equ HDR_OFF_LM_HEAD,       112         // v1, v2, v4 u64: an untied output head (0 = tied; refused otherwise)
.equ HDR_Q4_MASK,           120         // v4 u32: bit i = projection i (q,k,v,o,gate,up,down) is Q4; 0 = all
.equ HDR_Q4_MASK_V3,        112         // the same in a version 3 file with Q4 tensors (this tree's earlier
                                        // files, from before upstream gave Q4 version 4)

// --- .asmbin v3 (Qwen3.5; scripts/ASMBIN_V3.md): 256-byte header, same fields
// up to 111, then the extension below; layers are found through a table of
// per-layer descriptors instead of a uniform stride ---
.equ ASMBIN_VERSION_V3,     3           // two layouts: layer stride 0 = Qwen3.5, else the earlier Q4 files
.equ HDR_OFF_LAYER_TABLE,   128         // u64 file offset of the descriptor table
.equ HDR_LAYER_TYPE_MASK,   136         // u64 bit l = 1 -> layer l is type 1 (info only)
.equ HDR_N_LIN_K_HEADS,     144         // u32 Gated DeltaNet dims
.equ HDR_N_LIN_V_HEADS,     148
.equ HDR_LIN_K_DIM,         152
.equ HDR_LIN_V_DIM,         156
.equ HDR_CONV_K,            160         // u32 DeltaNet conv kernel size
.equ HDR_ROT_DIM,           164         // u32 rotary dims per head (0 = head_dim)
.equ HDR_FLAGS2,            168         // u32, HDR_FLAG2_*
.equ HDR_FLAG2_ATTN_OUT_GATE, 1         // attention W_proj also carries the sigmoid output gate rows
.equ HDR_FLAG2_NORMS_1PW_BAKED, 2       // norm vectors already hold 1 + w
.equ HDR_FLAG2_EXT_QUANT,   4           // DESC_QTYPES gives the weight type of slots 2..5 (else it is 0)
.equ HDR_FLAG2_NO_THINK,    8           // the chat template opens no think block (GGUF qwen3next)
// template token ids and sampling limit (0 = the Qwen3 id below / vocab_size)
.equ HDR_TOK_ENDOFTEXT,     176
.equ HDR_TOK_IM_START,      180
.equ HDR_TOK_IM_END,        184
.equ HDR_TOK_THINK_START,   188
.equ HDR_TOK_THINK_END,     192
.equ HDR_TOK_USER,          196
.equ HDR_TOK_ASSISTANT,     200
.equ HDR_TOK_NL,            204
.equ HDR_TOK_NL2,           208
.equ HDR_ARGMAX_LIMIT,      212         // token ids below this may be picked
.equ ASMBIN_HEADER_BYTES,   128
.equ ASMBIN_V3_HEADER,      256

// Descriptor: u32 type, u32 reserved, 16 x u64 absolute file offsets (0 = unused)
.equ DESC_STRIDE,           136
.equ DESC_TYPE,             0
.equ DESC_QTYPES,           4           // 2 bits per slot i at bit 2i (slots 2..5): 0 Q8_0, 1 Q4_0
.equ DESC_OFFS,             8
.equ LAYER_TYPE_FULL_ATTN,  0           // full attention (Qwen3; Qwen3.5 with gate / partial RoPE)
.equ LAYER_TYPE_LINEAR_ATTN, 1          // Gated DeltaNet
.equ LAYER_TYPE_MAMBA2,     2           // Mamba-2 (GGUF granitehybrid; prompt chunks off)
.equ N_DESC_SLOTS,          12          // slots in use
// slot: 0 in_norm, 1 post_norm, 2 W_proj, 3 W_out, 4 W_gateup, 5 W_down;
// type 0: 6 q_norm, 7 k_norm; type 1: 6 conv_w, 7 negExpA, 8 dt_bias,
// 9 gnorm_w, 10 W_b, 11 W_a
.equ LIN_DIM,               128         // DeltaNet key / value head dim (deltanet_head_avx2)
.equ LIN_MAX_HEADS,         64          // a / b scratch in CTX_BUF_MISC
.equ LIN_CONV_K,            4           // conv4_step_avx2

// --- Tokenizer Section Header Offsets (relative to base + off_tokenizer) ---
.equ TOKH_OFF_B2T,          0
.equ TOKH_OFF_OFFSETS,      8
.equ TOKH_OFF_BYTES,        16
.equ TOKH_OFF_HT,           24

// Merge hash table entry (16 bytes): { uint64 key, uint32 merged_id, uint32 rank }
.equ HT_KEY,                0
.equ HT_MERGED,             8
.equ HT_RANK,               12
.equ HT_EMPTY_RANK,         0xFFFFFFFF
.equ HT_SHIFT,              45          // 64 - 19 (524,288 slots)
// FIB_MULT_64 = 0x9E3779B97F4A7C15 (build with movz/movk; too wide for most immediates)
.equ FIB_MULT_64,           0x9E3779B97F4A7C15

// --- Qwen3 Chat Template Special Token IDs ---
.equ TOK_ENDOFTEXT,         151643
.equ TOK_IM_START,          151644
.equ TOK_IM_END,            151645
.equ TOK_THINK_START,       151667
.equ TOK_THINK_END,         151668
.equ TOK_USER,              872
.equ TOK_ASSISTANT,         77091
.equ TOK_NL,                198
.equ TOK_NL2,               271

// --- Model shape limits (model_check in transformer.s) ---
.equ MODEL_MAX_K,           32768       // = Q8_MAX_K in matmul.s (q8_xq size)
.equ MODEL_MAX_LAYERS,      255         // q8il.inc copy table: 4 matrices per layer + LM head <= Q8_TAB_MAX
.equ MODEL_HT_MASK,         0x7FFFF     // 2^19 - 1 (HT_SHIFT)
.equ TOK_HEADER_BYTES,      64          // tokenizer section header
.equ TOK_B2T_BYTES,         1024        // u32 byte_to_tok[256]

// --- Prompt chunks (tfb_prefill in transformer.s) ---
.ifndef TFB_PF_MAX
.equ TFB_PF_MAX,            128         // tokens per chunk = Q8B_MAX
.endif
.equ WS_PF_SHARED,          32          // --slots: chunk while another slot is busy

// --- Streaming loader (loader.s). The platform's side is three functions:
// read a byte range of the model file, allocate memory, give it back ---
.equ LD_OPS_READ,           0           // int64 read(x0 offset, x1 length, x2 dst): 0, or nonzero
.equ LD_OPS_ALLOC,          8           // void *alloc(x0 bytes, x1 LD_ALLOC_* flags): memory or 0
.equ LD_OPS_FREE,           16          // void free(x0 block, x1 bytes)
.equ LD_ALLOC_HUGE,         1           // weights of an interleaved kernel: huge pages welcome
.equ LD_MAP_MIN,            0x100000    // items from this size on are mapped where the platform can
.equ LD_SCRATCH_BYTES,      0x800000    // rows on their way into a kernel layout
.equ LD_EMB_EXTRA,          64          // rows read behind an .asmbin embedding, see ld_add_mat
// g_ld (loader state)
.equ LD_READ,               0           // the three functions above
.equ LD_ALLOC,              8
.equ LD_FREE,               16
.equ LD_SIZE,               24          // file size
.equ LD_STATE,              32          // 1: a model is loaded (model_init skips the file)
.equ LD_LAYOUT,             40          // q8_layout_id() the weights were laid out for
.equ LD_BYTES,              48          // bytes allocated and kept
.equ LD_SCR,                56          // scratch buffer or 0
.equ LD_SMALL,              64          // block of everything that is not a matmul matrix
.equ LD_SMALL_BYTES,        72
.equ LD_WBLK,               80          // block of the matrices, in their kernel layouts
.equ LD_WBLK_BYTES,         88
.equ LD_NMAT,               96
.equ LD_NITEM,              104
.equ LD_FILE_BYTES,         112         // bytes read from the file
.equ LD_TOKLEN,             120         // length of the token bytes (last token offset)
.equ LD_HDR,                128         // copy of the file header (ASMBIN_V3_HEADER bytes)
.equ LD_TOKH,               384         // copy of the tokenizer section header
.equ LD_GGUF,               448         // 1: the file is a GGUF container (gguf.s)
.equ LD_TOKBLK,             456         // tokenizer tables built from a GGUF file, and their size
.equ LD_TOKBLK_BYTES,       464
.equ LD_TMP,                472         // working memory of the tokenizer build, and its size
.equ LD_TMP_BYTES,          480
.equ LD_MAP,                488         // optional: void *map(x0 offset, x1 length), or 0
.equ LD_END,                496
// matrix list entry (ld_mats): one matrix the transformer passes to a matmul
.equ ME_OFF,                0           // file offset (of the first segment)
.equ ME_BYTES,              8           // bytes in the file: M * row stride
.equ ME_M,                  16
.equ ME_K,                  24
.equ ME_TYPE,               32          // 0 Q8_0, 1 Q4_0, 2 Q4_K
.equ ME_SLOT,               40          // where the engine keeps its pointer
.equ ME_DBYTES,             48          // bytes in the kernel layout
.equ ME_RP,                 56          // repack function, 0: file layout
.equ ME_DST,                64          // offset in the weights block
.equ ME_THP,                72
.equ ME_FMT,                80          // 0: rows as the engine has them (.asmbin); 1: a GGUF file, see the runs
.equ ME_NSEG,               88          // 1 to 4 runs of rows (a fused matrix is several GGUF tensors)
.equ ME_SEG,                96          // per run SEG_SIZE bytes:
.equ SEG_OFF,               0           //   file offset
.equ SEG_ROWS,              8
.equ SEG_FMT,               16          //   MF_*: what the rows are in the file
.equ SEG_SRS,               24          //   bytes of a row in the file
.equ SEG_SIZE,              32
.equ ME_XROWS,              224         // rows read behind the matrix's own (embedding only)
.equ ME_SRS,                232         // the longest file row of the runs
.equ ME_GRP,                240         // a run in ME_GMASK takes ME_GRP rows, leaves ME_GRP out, and so on
.equ ME_GMASK,              248         //   (Qwen3.5 attn_q: per head the q rows, then the output gate rows)
.equ ME_SIZE,               256
.equ MF_ASMBIN,             0           // SEG_FMT: rows as the engine has them
.equ MF_GG_Q8_0,            1           //   GGUF Q8_0 blocks
.equ MF_GG_Q4_K,            2           //   GGUF Q4_K super-blocks -> Q4_K rows (the same values)
.equ MF_GG_Q6_K,            3           //   Q6_K -> Q8_0 rows (requantized in integers)
.equ MF_GG_Q3_K,            4           //   Q3_K -> Q8_0 rows (requantized in integers)
.equ MF_GG_Q5_K,            5           //   Q5_K -> float32 -> Q8_0 rows
.equ MF_GG_Q2_K,            6           //   Q2_K -> float32 -> Q8_0 rows
.equ MF_GG_Q4K_Q8,          7           //   Q4_K -> float32 -> Q8_0 rows (a Qwen3.5 embedding; ffn_gate | ffn_up of two types)
.equ MF_GG_F32,             8           //   F32 -> Q8_0 rows (the exporter's rule)
.equ MF_GG_F16,             9           //   F16 -> float32 -> Q8_0 rows
.equ MF_GG_BF16,            10          //   BF16 -> float32 -> Q8_0 rows
.equ MF_GG_Q6_KEEP,         11          //   Q6_K rows as the file has them (fast mode's copies, engine type 3)
.equ MF_GG_MXFP4,           12          //   MXFP4 blocks -> MXFP4 rows (gpt-oss's experts, engine type 5; mx.inc)
.equ MF_GG_Q5_0,            13          //   Q5_0 -> Q8_0 rows: q - 16 and the block's scale (no arithmetic)
.equ LD_MAX_MATS,           11 * MODEL_MAX_LAYERS + 2 // q|k, v, o, gate|up, down per layer, fast mode's 4 Q6_K copies and q|k + v copy; embedding, untied LM head

// --- Limits ---
.equ MAX_THREADS,           64
.equ DEFAULT_MAX_THREADS,   MAX_THREADS // cap of the automatic -t: every usable CPU (shared/threads.asm)
.equ WORKER_STACK_SIZE,     0x50000
.equ MAX_PROMPT_TOKENS,     8192
.equ MAX_GEN_TOKENS,        8192
.equ TOK_WORK_SLOTS,        131072  // BPE buffer for a piece longer than its room (shared/constants.inc)

// --- Prompt-chunk trace (A64_TRACE build only: trace.s, threads.s, transformer.s) ---
.equ TRC_KINDS,             16      // per thread: busy ticks[16], then rows[16]
.equ TRC_ROWS,              128     // offset of rows[] in a thread's slot
.equ TRC_THR_SHIFT,         8       // 256 bytes per thread
.equ TRC_MAXT,              64      // = MAX_THREADS
.equ TRC_K_QKV,             0       // job kinds: the four layer matmuls, LM head,
.equ TRC_K_O,               1       // attention, then phase PH_* at TRC_K_PH + PH_*
.equ TRC_K_GU,              2
.equ TRC_K_DOWN,            3
.equ TRC_K_LM,              4
.equ TRC_K_ATTN,            5
.equ TRC_K_PH,              6       // .. 12 (PH_IN .. PH_RES_FIN)
.equ TRC_K_DN,              13      // DeltaNet layers of a prompt chunk: their phases and head jobs
.equ TRC_K_SERIAL,          14      // main thread only: embeddings, RoPE tables
.equ TRC_K_NONE,            15      // outside a traced window

// --- Attention over long contexts ---
// Positions are split into chunks of 2^ATT_CHUNK_SHIFT; with more than one
// chunk each (head, chunk) is its own work item and the per-chunk results are
// merged in a fixed order (ga_combine), so the bits do not depend on threads.
.equ ATT_CHUNK_SHIFT,       9
.equ ATT_CHUNK,             1 << ATT_CHUNK_SHIFT

// --- Runtime Context Struct (g_ctx, CTX_SIZE bytes in .bss) ---
.equ CTX_MMAP_BASE,         0
.equ CTX_MMAP_SIZE,         8
.equ CTX_ARENA_BASE,        16
.equ CTX_ARENA_SIZE,        24

.equ CTX_B2T_PTR,           32
.equ CTX_TOK_OFFS_PTR,      40
.equ CTX_TOK_BYTES_PTR,     48
.equ CTX_HT_PTR,            56
.equ CTX_EMB_PTR,           64
.equ CTX_LAYERS_PTR,        72
.equ CTX_FINAL_NORM_PTR,    80

.equ CTX_DIM,               88
.equ CTX_HIDDEN_DIM,        96
.equ CTX_N_LAYERS,          104
.equ CTX_N_HEADS,           112
.equ CTX_N_KV_HEADS,        120
.equ CTX_HEAD_DIM,          128
.equ CTX_Q_DIM,             136
.equ CTX_KV_DIM,            144
.equ CTX_VOCAB_SIZE,        152
.equ CTX_MAX_SEQ,           160
.equ CTX_LAYER_STRIDE,      168
.equ CTX_HT_MASK,           176
.equ CTX_EOS_1,             184
.equ CTX_EOS_2,             192
.equ CTX_RMS_EPS,           200         // float32 (4B)
.equ CTX_ROPE_THETA,        204         // float32 (4B)

// Scratch & KV-cache pointers (inside mmap arena)
.equ CTX_BUF_X,             208
.equ CTX_BUF_XB,            216
.equ CTX_BUF_Q,             224
.equ CTX_BUF_K,             232
.equ CTX_BUF_V,             240
.equ CTX_BUF_ATT_OUT,       248
.equ CTX_BUF_ATT_SCR,       256
.equ CTX_BUF_GATE,          264
.equ CTX_BUF_UP,            272
.equ CTX_BUF_LOGITS,        280
.equ CTX_BUF_XQ,            288
.equ CTX_BUF_XS,            296
.equ CTX_BUF_INV_FREQ,      304
.equ CTX_BUF_COS,           312
.equ CTX_BUF_SIN,           320
.equ CTX_BUF_K_CACHE,       328
.equ CTX_BUF_V_CACHE,       336
.equ CTX_BUF_PROMPT,        344
.equ CTX_BUF_GEN,           352
.equ CTX_BUF_PROBS,         360
.equ CTX_FP16_SCALES,       368         // uint32: 0 = v1 fp32 scales, 1 = v2 fp16 scales
.equ CTX_SCALE_SHIFT,       372         // uint32: 3 = fp32 (K>>3), 4 = fp16 (K>>4)
.equ CTX_EMB_ROWS,          376         // rows of the embedding in memory (the loader reads a few past the vocabulary)
// Second group of arena pointers (relocated like the first):
.equ CTX_BUF_DN_STATE,      384         // DeltaNet S [n_lin][H][128][128] f32 (zeroed at pos 0)
.equ CTX_BUF_DN_CONV,       392         // conv history [n_lin][3][conv_dim] f32, right after DN_STATE
.equ CTX_BUF_MISC,          400         // 1 KiB scratch: +0 a[H], +256 b[H]
.equ CTX_BUF_ONES,          408         // conv_dim x 1.0f (silu(x) = silu_mul(x, ones))
.equ CTX_LAYER_TAB,         416         // n_layers x LT_STRIDE bytes, see LT_* below
.equ CTX_N_RELOC2,          4           // (CTX_LAYER_TAB is the loader's, not in the arena)
.equ CTX_N_FULL,            424         // full-attention layers (KV cache layers)
.equ CTX_N_LIN,             432         // DeltaNet layers
.equ CTX_ROT_DIM,           440         // rotary dims per head
.equ CTX_FLAGS2,            448
.equ CTX_LIN_HEADS,         456         // Hv (value heads; Hk divides it)
.equ CTX_LIN_DIM,           464         // Dk == Dv == LIN_DIM
.equ CTX_CONV_DIM,          472         // 2*Hk*Dk + Hv*Dv
.equ CTX_VAL_DIM,           480         // Hv*Dv
.equ CTX_GATE_DIM,          488         // q_dim with the attention output gate, else 0
.equ CTX_SAMPLE_N,          496         // argmax / sampling limit
.equ CTX_DN_ZERO_BYTES,     504         // DN_STATE + DN_CONV bytes
.equ CTX_TOK_IM_START,      512         // template ids: header (v3) or the Qwen3 ids
.equ CTX_TOK_IM_END,        520
.equ CTX_TOK_THINK_START,   528
.equ CTX_TOK_THINK_END,     536
.equ CTX_TOK_USER,          544
.equ CTX_TOK_ASSISTANT,     552
.equ CTX_TOK_NL,            560
.equ CTX_TOK_NL2,           568
.equ CTX_TPL_THINK_NL,      576         // 1: --think appends "<think>\n" (Qwen3.5), 0: nothing (Qwen3)
.equ CTX_VERSION,           584         // layout: 1, 2 (also a Q4 v3 file), 3 = layer table (Qwen3.5)
// Q4 (uniform-stride v3): row_stride(K) = (K >> q4) + (K >> scale_shift), q4 = 1 for Q4_0 / Q4_K
.equ CTX_Q4_LAYERS,         592         // uint32: Q4C_* mask of the Q4 projection groups
.equ Q4C_QKV,               1           //   fused q|k|v
.equ Q4C_O,                 2           //   o_proj
.equ Q4C_GU,                4           //   fused gate|up
.equ Q4C_DOWN,              8           //   down_proj
.equ Q4C_ALL,               15
.equ Q4C_PL,                32          //   HDR_FLAG_Q4_PL: groups per layer (the layer's tail word)
.equ CTX_Q4_EMBED,          596         // uint32: 1 = tied embedding / LM head is Q4_0
.equ CTX_Q4_TYPE,           600         // uint32: weight type of the Q4 projections (1 Q4_0, 2 Q4_K)
.equ CTX_KEY_DIM,           608         // Hk*Dk: the q and k widths of a DeltaNet layer
.equ CTX_LIN_GROUP,         616         // Hv / Hk: value heads per key head (value head h reads key head h / group)
.equ CTX_ARCH,              640         // uint32 ARCH_*: what a GGUF file is (0 for every .asmbin)
.equ CTX_AFLAGS,            644         // uint32 AF_*: how its attention differs from Qwen3's
.equ CTX_ROPE_FF,           648         // f32[rot_dim / 2] RoPE frequency divisors (Llama 3 rope_freqs), 0: none
.equ CTX_LM_PTR,            656         // untied LM head (GGUF output.weight), 0: the embedding is the head
.equ CTX_TOK_WHOLE,         664         // u32[2^TOK_WHOLE_BITS] token bytes -> 1 + id (llama-bpe ignore_merges), 0: none
.equ CTX_EMB_MUL,           672         // f32 bits: the embedding row times this (Granite), 0: as it is
.equ CTX_LOGIT_MUL,         676         // f32 bits: the logits times this (Granite 1 / logit_scale), 0: as they are
.equ CTX_ATT_SCALE,         680         // f32 bits: attention scores times this (Granite), 0: 1 / sqrt(head_dim)
.equ CTX_ROPE_AF,           684         // f32 bits: RoPE cos / sin times this (phi3 rope.scaling.attn_factor), 0: none
// Mixture of experts (GGUF qwen35moe; moe.s): 0 experts = a dense FFN. The shared expert is the
// layer's dense FFN (slots 4, 5; hidden_dim = its width).
.equ CTX_MOE_E,             688         // u32 experts per layer
.equ CTX_MOE_K,             692         // u32 experts per token (top-k)
.equ CTX_MOE_F,             696         // u32 width of an expert
.equ CTX_LIN_TILED,         700         // u32 1: DeltaNet value head h reads key head h % Hk (llama.cpp's
                                        // GGUF order), 0: h / (Hv / Hk) (Hugging Face, .asmbin)
// Mamba-2 layers (GGUF granitehybrid: Granite 4.0-H; LAYER_TYPE_MAMBA2). The state and the
// conv history use CTX_BUF_DN_STATE / CTX_BUF_DN_CONV; CTX_CONV_DIM is the conv channels
// (x | B | C) and CTX_VAL_DIM = inner + heads (z and dt around them in the projection).
.equ CTX_N_SSM,             704         // Mamba-2 layers
.equ CTX_SSM_HEADS,         712         // H
.equ CTX_SSM_HDIM,          720         // P: channels of a head (a multiple of 16)
.equ CTX_SSM_STATE,         728         // N: state size (a multiple of 4)
.equ CTX_SSM_GROUPS,        736         // G: B / C groups (head h reads group h / (H / G))
.equ CTX_SSM_INNER,         744         // H * P
.equ CTX_SSM_EPS,           752         // f32 bits: epsilon of the grouped RMSNorm (the file's)
.equ CTX_SSM_GSIZE,         760         // inner / G: channels of a norm group
.equ CTX_YARN_S,            768         // f32 bits: YaRN factor (GGUF rope.scaling.type yarn), 0: none
.equ CTX_YARN_OCTX,         772         // u32: YaRN rope.scaling.original_context_length
.equ CTX_SIZE,              776
.equ MOE_MAX_E,             512         // limits of moe.s (gguf.s refuses more)
.equ MOE_MAX_K,             16
.equ MOE_MAX_F,             2048
.equ MOE_MAX_DIM,           8192
.equ ARCH_QWEN3,            0           // Qwen3, Qwen3.5 (.asmbin or GGUF)
.equ ARCH_LLAMA,            1           // GGUF general.architecture llama
.equ ARCH_QWEN2,            2           // GGUF general.architecture qwen2
.equ ARCH_GRANITE,          3           // GGUF general.architecture granite
.equ ARCH_PHI3,             4           // GGUF general.architecture phi3 (Phi-4-mini)
.equ ARCH_GPTOSS,           5           // GGUF general.architecture gpt-oss (gptoss.inc)
.equ AF_NO_QKNORM,          1           // no per-head QK RMSNorm
.equ AF_QKV_BIAS,           2           // q, k, v biases: layer slots 6, 7, 9
.equ AF_ROPE_PAIRS,         4           // RoPE on adjacent pairs (llama.cpp's q / k row order)
.equ AF_NO_ROPE,            8           // no position encoding in attention (Granite 4.0-H)
.equ AF_RELU2,              16          // FFN: up, relu(x)^2, down, no gate (Nemotron-H; slot 4 = up rows)
.equ TOK_WHOLE_BITS,        19          // slots of the whole-token hash (CTX_TOK_WHOLE)
.equ TPL_ITEMS,             12          // items per chat template sequence (arch.s g_tpl_seq)
.equ TPL_SEQS,              5           // sequences per template: start, user prefix, generation
                                        // prompt, end of an assistant turn, more tokens (READY)
.equ LT_BQ_SLOT,            6           // AF_QKV_BIAS: slots of the q, k and v biases
.equ LT_BK_SLOT,            7
.equ LT_BV_SLOT,            9
// SentencePiece vocabulary (GGUF tokenizer.ggml.model llama): tokenizer.s g_spm,
// filled by gguf.s gg_spm_post
.equ SPM_ON,                0           // 1: the loaded file's vocabulary is SentencePiece
.equ SPM_TOFF,              8           // u32[vocab + 1] offsets of the token texts as the file has them
.equ SPM_TXT,               16          //   and the texts
.equ SPM_KEY,               24          // u32[vocab] scores as unsigned keys: a higher score, a larger key
.equ SPM_HASH,              32          // u32[2^TOK_WHOLE_BITS] token text -> 1 + id (FNV-1a, the later id wins)
.equ SPM_SYM,               40          // scratch (tok_spm): SPM_MAX_SYM symbols {u32 off, n; i32 prev, next}
.equ SPM_HEAP,              48          //   3 * SPM_MAX_SYM pairs {u64 key, u32 right, u32 size}
.equ SPM_BUF,               56          //   the text, U+2581 for each space: 3 * SPM_MAX_SYM bytes
.equ SPM_BOS,               64          // 1 + BOS id when add_bos_token (default yes), 0: none
.equ SPM_PFX,               72          // add_space_prefix (default yes)
.equ SPM_STRIP,             80          // tok_write_stdout drops a leading space of the next piece
.equ SPM_HMASK,             88          // slots of SPM_HASH - 1 (2^TOK_WHOLE_BITS, 2^SPM_HBITS_BIG for a large vocabulary)
.equ SPM_RANK,              96          // Gemma 4 (tokenizer.ggml.model gemma4): merges by token pair,
                                        //   {u32 left, u32 right, u32 1 + rank, u32 0} [SPM_RSLOTS]; 0: none
.equ SPM_SIZE,              104
.equ SPM_HBITS_BIG,         21          // a vocabulary of 2^(TOK_WHOLE_BITS - 1) tokens or more
.equ SPM_RBITS,             20          // slots of SPM_RANK: 2^20 (at most 3/4 of them in use)
.equ SPM_RSLOTS,            (1 << SPM_RBITS)
.equ SPM_MAX_IN,            32768       // bytes of text tok_spm reads in one call (the rest is cut)
.equ SPM_MAX_SYM,           SPM_MAX_IN + 8

// Layer table entry (built by model_init for every file version): absolute
// pointers of the layer's tensors and the two shapes that depend on its type.
.equ LT_STRIDE,             400
.equ LT_TYPE,               0           // LAYER_TYPE_*
.equ LT_SLOT,               8           // 12 pointers, descriptor slot order
.equ LT_PROJ_M,             104         // rows of W_proj
.equ LT_OUT_K,              112         // columns of W_out
.equ LT_WT,                 120         // weight types (0 Q8_0, 1 Q4_0, 2 Q4_K), one byte each:
.equ LT_WT_PROJ,            120         //   W_proj (q | k | v, or q | k when v is apart)
.equ LT_WT_OUT,             121         //   W_out
.equ LT_WT_GU,              122         //   gate | up
.equ LT_WT_DOWN,            123         //   down_proj
.equ LT_WT_V,               124         //   v_proj when it is a matrix of its own (slot LT_V_SLOT), else LT_WT_FUSED
.equ LT_WT_FUSED,           0xFF
.equ LT_NOFFN,              125         // byte: 1 = no FFN block after the mixer (Nemotron-H)
.equ LT_V_SLOT,             8           // slot of a separate v_proj (free in a full-attention layer)
// W_proj of a Qwen3.5 layer in a GGUF file whose runs have different weight types in the engine
// (attn_qkv with attn_gate; attn_q with attn_k, attn_v): the first run(s) are W_proj, each further
// group of one type is a piece, a matrix of its own for its rows of the projection buffer
.equ LT_NPC,                128         // pieces after W_proj (0: W_proj is the whole projection)
.equ LT_PC,                 136         // LT_PC_MAX pieces of LT_PC_SIZE bytes:
.equ LT_PC_PTR,             0           //   the matrix
.equ LT_PC_ROW,             8           //   u32: its first row in the projection buffer
.equ LT_PC_M,               12          //   u32: its rows
.equ LT_PC_WT,              16          //   weight type
.equ LT_PC_SIZE,            24
.equ LT_PC_MAX,             3
.equ LT_Q6,                 208         // fast mode: Q6_K copies of W_proj, W_out, gate | up, down_proj (0: none)
.equ LT_QKM,                240         // --fast-native, q | k Q4_K and v Q6_K: q | k as Q4_K, then v as Q6_K (0: none)
// mixture of experts (CTX_MOE_E not 0): the router, the shared expert's gate and the experts' rows
.equ LT_MOE_ROUTER,         256         // f32 [E][dim]
.equ LT_MOE_SHG,            264         // f32 [dim]: the shared expert's output is times sigmoid(this . x)
.equ LT_MOE_GU,             272         // the experts' gate rows (E x F, expert-major), then their up rows
.equ LT_MOE_DOWN,           280         // the experts' down rows (E x dim, expert-major), K = F
.equ LT_MOE_WT_GU,          288         // byte: weight type of LT_MOE_GU (0 Q8_0, 2 Q4_K)
.equ LT_MOE_WT_DOWN,        289         // byte: of LT_MOE_DOWN
.equ LT_GM_FL,              296         // Gemma 4 (gemma.inc): GMF_* of the layer
.equ GMF_SWA,               1           //   a sliding-window layer (its head_dim, KV heads, RoPE)
.equ GMF_V,                 2           //   attn_v present (else v is the raw k projection)
.equ GMF_SH,                4           //   reads another layer's KV (no k, v of its own)
.equ GMF_MOE,               8           //   experts beside the dense feed-forward (26B-A4B:
                                        //   LT_MOE_ROUTER, LT_MOE_GU (E x 2F: an expert's F gate
                                        //   rows, then its F up rows), LT_MOE_DOWN, their types)
.equ LT_GM_HID,             304         // the layer's feed-forward width
.equ LT_GM_KVL,             312         // the layer whose KV cache it reads (itself, or S - 2 / S - 1)
.equ LT_GM_P2,              320         // 26B-A4B: pre_ffw_norm_2 [dim] (the experts' input norm)
.equ LT_GM_P1,              328         //   post_ffw_norm_1 [dim] (the shared expert's output norm)
.equ LT_GM_PO2,             336         //   post_ffw_norm_2 [dim] (the experts' output norm)
.equ LT_GM_RS,              344         //   ffn_gate_inp.scale [dim] (the router's input scale)
.equ LT_GM_DS,              352         //   ffn_down_exps.scale [E] (an expert's output scale)
.equ LT_GM_PG,              360         // E2B / E4B: inp_gate rows (ple x dim)
.equ LT_GM_PP,              368         //   proj rows (dim x ple)
.equ LT_GM_PN,              376         //   post_norm [dim]
.equ LT_GM_WT_PG,           384         //   bytes: the weight types of inp_gate, proj
.equ LT_GM_WT_PP,           385
.equ LT_GO_FL,              392         // gpt-oss (gptoss.inc): GOF_* of the layer
.equ GOF_SWA,               1           //   a sliding-window layer
.equ GM_CB_SHIFT,           7           // gemma_chunk (gemma.inc): up to GM_CB prompt tokens
.equ GM_CB,                 128
.equ GMP_NQ,                1           // gm_phase steps (gemma.inc)
.equ GMP_AO,                2
.equ GMP_PN,                3
.equ GMP_GE,                4
.equ GMP_PS,                5
.equ GMP_RP,                6
.equ GMP_XQ,                7           // (E2B / E4B: x quantized; gelu(gate) * input quantized;
.equ GMP_PG,                8           // the layer's last step with its per-layer embedding;
.equ GMP_PL,                9           // a row's per-layer inputs; post_ffw_norm and the
.equ GMP_PF,                10          // residual without layer_output_scale)
.equ GMP_PA,                11
.equ GMP_MR,                12          // (26B-A4B: a row's route; its experts' sum)
.equ GMP_MC,                13
