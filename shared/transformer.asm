; ============================================================================
%ifdef QWEN35
; transformer.asm: Qwen3 / Qwen3.5 Transformer Forward Pass & Model Loader
%else
; transformer.asm — Full Qwen3-0.6B Transformer Forward Pass & Model Loader
%endif
;
%ifdef QWEN35
; Qwen3.5 (hybrid) additions, all selected by the .asmbin v3 header / per-layer descriptor:
;   - layer type 1 = Gated DeltaNet (deltanet_layer), full-attn layers with output gate and partial RoPE
;   - KV cache only for full-attention layers; DeltaNet S + conv state zeroed when pos == 0
;   - optional per-layer debug taps (CTX_TAP_FN)
;
; Qwen3 architecture (all-full-attention path, unchanged math):
%else
; Implements exact Qwen3 architecture:
%endif
;   - Q8_0 tied embeddings + LM head
;   - 28 layers: RMSNorm -> Q/K/V (shared Q8_0 activation quant) -> per-head
;     QK-Norm -> split-half NeoX RoPE -> KV-cache -> GQA Attention (16Q/8KV)
;     -> O-proj + residual -> RMSNorm -> SwiGLU MLP + residual
;   - Final RMSNorm -> tied LM head logits
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "isa.inc"
%ifndef SSE2
%define SSE2 0
%endif
%if SSE2
%include "sse2_compat.inc"
%endif

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

; Batched prefill needs the AVX2 INT8 kernels of matmul.asm (FAST_Q8=1, not SSE2=1)
; and Qwen3 layers (QWEN35: descriptor-table layers, recurrent DeltaNet: per token)
%ifdef QWEN35
%define PREFILL_BATCHED 0
%elif FAST_Q8 && SSE2 == 0
%define PREFILL_BATCHED 1
%else
%define PREFILL_BATCHED 0
%endif
%define Q35B_JDN    0x100               ; Q35B job parks (q35b_jpark): the DeltaNet heads
%define Q35B_JATT   0x101               ; ... the attention
%define Q35B_JMOE   0x102               ; ... a mixture of experts' FFN (moe.inc moe_chunk)
%define Q35B_QMAIN  8                   ; (q35b_qmain)
%define MOE_BDIM    4096                ; widest model a mixture's prompt chunk takes (moe.inc)
; Q35B: Qwen3.5 prompt chunks with batched matmuls (q35b_chunk, Linux build)
%define Q35B 0
%ifdef QWEN35
%ifndef BARE_METAL
%if FAST_Q8 && SSE2 == 0 && AVX1 == 0
%ifndef NO_Q35B
%undef Q35B
%define Q35B 1
%endif
%endif
%endif
%endif

%ifndef BARE_METAL
extern q8_prompt
extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern gguf_load
%endif
extern sys_mmap_anon
extern sys_munmap
%if ARCH_GG
extern arch_reset
extern arch_qk
extern arch_qk_group
extern arch_rope_freqs
extern arch_rope_yarn
extern arch_rope_cs
extern g_arch_flags
extern g_arch_rot
extern g_arch_lm
extern g_arch_attsc
extern g_arch_logit
extern arch_emb
extern arch_logits
%endif

extern init_rope_freqs
%ifndef BARE_METAL
extern mem_avail
%endif
global g_mem_div
global g_mem_low
; q8_scores_zq's record (--kv q8 prompt scores on AVX-512 VNNI)
%define Q8Z_NQ      0
%define Q8Z_T0      8
%define Q8Z_TL      16
%define Q8Z_TAB     24
%define Q8Z_OFF     32
%define Q8Z_SCALE   40
%define Q8Z_Q       48
%define Q8Z_SC      176
%define Q8Z_T1      304
%define Q8Z_SIZE    432
extern compute_rope_cs
extern rope_apply_avx2
extern rmsnorm_avx2
extern softmax_avx2
%if SSE2 == 0
extern softmax_ml_avx2
extern fast_expf_scalar
%endif
extern silu_mul_avx2
extern relu2_f32
extern vec_add_avx2
%ifdef QWEN35
extern sigmoid_mul_avx2
extern scale_f32_avx2
extern conv4_step_avx2
extern conv4_step_ld
extern deltanet_head_avx2
extern exp_f64
extern log_f64
%if FAST_Q8
extern matmul_set_wq4
%endif
global q35_lt
%if Q35B
extern q8v_quant
extern q8b_xq
extern q8b_xs
extern q8b_xsum
extern q8b_n
extern q8b_out_stride
extern q4kf_quant
extern q4kf_nf
extern q35_kf_on
extern g_q35f_on
extern g_q35vnni
extern g_q4kf_off
extern g_wq4
global g_q35b_off
extern tp_run
extern tp_chunk_align
extern g_q8amx
%endif
%endif

extern matmul_set_fp16
extern dequant_row_q8_0
%if Q4_ON
extern dequant_row_q4_0
extern matmul_set_wq4
%endif
extern dot_f32_avx2
extern saxpy_f32_avx2
extern dot_f32h_avx2
extern saxpy_f32h_avx2
%if AVX1 == 0
extern saxpy_f32q_avx2
%endif

extern tp_matmul_q8_0
%ifdef QWEN35
%ifdef BARE_METAL
extern tp_deltanet
%endif
%endif
%if PREFILL_BATCHED
extern quantize_x_q8_0_to
; bb_quant goes through matmul.asm's q8v_quant where that file has the
; AVX-512 VNNI kernel (Q8V there: Linux, not AVX1)
%define Q8V_QUANT 0
%if AVX1 == 0
%ifndef BARE_METAL
%undef Q8V_QUANT
%define Q8V_QUANT 1
extern q8v_quant
extern matmul_q4kf_set
extern g_q8f_on
extern g_q4f_on
extern g_q4kf_off
extern tp_chunk_align
extern g_q8amx
extern g_q4kf_on
extern g_cpu_intel
%endif
%endif
; Q6_ON: fast mode keeps Q6_K matrices as the file's rows (matmul_q6k.inc)
%define Q6_ON 0
%if Q8V_QUANT
%ifndef QWEN35
%undef Q6_ON
%define Q6_ON 1
extern q6_dequant_row
extern g_q6w
extern g_q6nq8
extern g_gg_q6grp
extern g_gg_q4any
extern g_gg_q6r
extern g_q8fast
extern g_gg_q6
extern g_gg_embq6
extern g_gg_lmq6
extern g_gg_qkvmix
extern g_gg_mixa
extern g_gg_mixr
extern g_gg_cstride
extern g_gg_cdelta
extern g_gg_coff
extern g_q4mw
extern g_q6split
extern g_q6mode
%endif
%endif
extern q8b_xq
extern q8b_xs
extern q8b_xsum
extern q8b_n
extern q8b_out_stride
%endif
%if FAST_Q8
extern tp_gqa_attn
%endif
%if PREFILL_BATCHED
%ifndef BARE_METAL
extern tp_run
%endif
%endif

%ifndef Q6_ON
%define Q6_ON 0
%endif

section .text

global g_ctx
global g_model_err
global model_init
global model_free
global transformer_forward
%ifdef QWEN35
global deltanet_heads_range
%endif
%if PREFILL_BATCHED
global transformer_forward_batch
global transformer_decode_batch
%endif
global transformer_prefill
global transformer_q4kf_ok
global g_prefill_batch
global g_kv_f16
global g_kv_f16_ok
global g_prompt_cap
global msg_err_kv16
global msg_err_kvq8
global kv_reserve
global kv_trim
%ifndef BARE_METAL
global kv_discard
%endif
global g_kv_pool_blocks
global g_kv_free_blocks
%if FAST_Q8
global gqa_attn_range
%endif

; Select the weight type (Q4_0 / Q8_0) of the next layer matmul from CTX_Q4_CUR
; (the groups of the layer LAYER_PTRS computed last)
%macro SET_WQ4 1
%if Q4_ON
    xor     edi, edi                    ; 0 = Q8_0
    test    dword [rbx + CTX_Q4_CUR], %1
    jz      %%q6
    mov     edi, [rbx + CTX_Q4_TYPE]    ; 1 = Q4_0, 2 = Q4_K
    jmp     %%set
%%q6:
%if Q6_ON
%if (%1) == Q4C_QKV
    ; --fast-native, q|k Q4_K and v Q6_K in this layer: 4 = generating reads
    ; the group's copy (gguf.asm gg_e_qkvmix): rows below g_q6split as Q4_K
    ; at g_q4mw, the rest as Q6_K (g_q6w: row r at g_q6w + r * row bytes)
    test    dword [rbx + CTX_Q4_CUR], Q4C_QKV << 12
    jz      %%nmix
    mov     edi, 4
    mov     rax, [rel q6m_ptr]
    mov     [rel g_q4mw], rax
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    mov     [rel g_q6split], rcx
    add     rax, [rel g_gg_mixa]
    mov     rdx, [rbx + CTX_DIM]
    shr     rdx, 8
    imul    rdx, rdx, 210
    imul    rdx, rcx
    sub     rax, rdx
    mov     [rel g_q6w], rax
    mov     dword [rel g_q6nq8], 0
    jmp     %%set
%%nmix:
%endif
    test    dword [rbx + CTX_Q4_CUR], (%1) << 8
    jz      %%set
    mov     edi, 3                      ; 3 = Q6_K: generating reads the group's copy
%if (%1) == Q4C_QKV
    mov     rax, [rel q6_ptrs]
%elif (%1) == Q4C_O
    mov     rax, [rel q6_ptrs + 8]
%elif (%1) == Q4C_GU
    mov     rax, [rel q6_ptrs + 16]
%else
    mov     rax, [rel q6_ptrs + 24]
%endif
    mov     [rel g_q6w], rax
    mov     dword [rel g_q6nq8], 0
%endif
%%set:
    call    matmul_set_wq4
%endif
%endmacro

; %1 = dst (not rcx/rdx) = row_stride(K = %2) for projection group %3 (Q4C_*)
; Clobbers rcx, rdx. Needs rbx = g_ctx.
%macro ROW_STRIDE 3
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     %1, %2
    mov     rdx, %1
    shr     rdx, cl
    xor     ecx, ecx
    test    dword [rbx + CTX_Q4_LAYERS], %3
    setnz   cl
    shr     %1, cl
    add     %1, rdx
%endmacro

; model_check: %1 = row_stride(K = %2) for the Q4 info bit(s) %3 in ebp;
; cl = scale shift. Clobbers rsi.
%macro MC_STRIDE 3
    mov     %1, %2
    shr     %1, cl
    mov     rsi, %2
    test    ebp, %3
    jz      %%q8
    shr     rsi, 1
%%q8:
    add     %1, rsi
%endmacro

; transformer_forward_batch: %1 (not %2, not rax unless %2 is rax) = the
; position of row %2 (a register): [%3 + 0] + %2, or row %2 of the
; positions array at [%3 + 208] (several sequences); %3 = its frame
%macro BB_POS 3
    mov     %1, [%3 + 208]
    test    %1, %1
    jz      %%seq
    mov     %1, [%1 + %2 * 8]
    jmp     %%done
%%seq:
    mov     %1, [%3 + 0]
    add     %1, %2
%%done:
%endmacro

; Helper macro: align reg up to 64 bytes
%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

%ifdef QWEN35
; Debug tap: if CTX_TAP_FN != 0 call it as tap(layer=%1 (-1 embed, -2 final norm), pos, buf_x, dim, token)
%macro TAP_CALL 1
    cmp     qword [rbx + CTX_TAP_FN], 0
    je      %%skip
    mov     rdi, %1
    mov     rsi, [rsp + 0]
    mov     rdx, [rbx + CTX_BUF_X]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rsp + 128]
    call    [rbx + CTX_TAP_FN]
%%skip:
%endmacro

; ctx[%2] = header[%1] if non-zero else the legacy Qwen3 constant %3
%macro LOAD_TOK 3
    mov     eax, [r15 + %1]
    test    eax, eax
    jnz     %%ok
    mov     eax, %3
%%ok:
    mov     [rbx + %2], rax
%endmacro

%endif
%ifndef QWEN35
; LAYER_PTRS: rax = layer index l -> the 11 tensor pointers of layer l at
; [rsp + 24 .. rsp + 104] (layout of export_weights.py). rbx = &g_ctx.
; Clobbers rax, rcx, rdx, r12, r13. Shared by the 1-token and batched forward.
%macro LAYER_PTRS 0
    ; Compute all 11 tensor pointers for layer l (matching export_weights.py layout)
%if Q6_ON
    ; --fast-native: the layer's copies, in the region after the image's
    ; other bytes (gguf.asm gg_copy_layout), so the layers keep main's layout
    mov     rcx, rax
    imul    rcx, [rel g_gg_cstride]
    add     rcx, [rel g_gg_cdelta]
    add     rcx, [rbx + CTX_LAYERS_PTR]
    mov     rdx, rcx
    add     rcx, [rel g_gg_coff + 0]
    mov     [rel q6_ptrs + 0], rcx
    lea     rcx, [rdx]
    add     rcx, [rel g_gg_coff + 8]
    mov     [rel q6m_ptr], rcx
    lea     rcx, [rdx]
    add     rcx, [rel g_gg_coff + 16]
    mov     [rel q6_ptrs + 8], rcx
    lea     rcx, [rdx]
    add     rcx, [rel g_gg_coff + 24]
    mov     [rel q6_ptrs + 16], rcx
    lea     rcx, [rdx]
    add     rcx, [rel g_gg_coff + 32]
    mov     [rel q6_ptrs + 24], rcx
%endif
    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbx + CTX_LAYERS_PTR]

    mov     [rsp + 24], rax             ; in_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 32], rax             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 40], rax             ; k_norm
    add     rax, rcx
    mov     [rsp + 48], rax             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; row_stride(K) = (K >> q4) + (K >> scale_shift)
    ;   [scale_shift 3 for v1 fp32, 4 for fp16; q4 = 1 if that projection group is Q4_0]
    ROW_STRIDE r12, [rbx + CTX_DIM], Q4C_QKV   ; 1152 v1 / 1088 v2 / 576 Q4_0 (0.6B)

    ALIGN64 rax
    mov     [rsp + 56], rax             ; q_proj [q_dim, dim]
    mov     rcx, [rbx + CTX_Q_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 64], rax             ; k_proj [kv_dim, dim]
    mov     rcx, [rbx + CTX_KV_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 72], rax             ; v_proj [kv_dim, dim]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 80], rax             ; o_proj [dim, q_dim]
    ROW_STRIDE r13, [rbx + CTX_Q_DIM], Q4C_O   ; 2304 v1 / 2176 v2 / 1152 Q4_0
    imul    r13, [rbx + CTX_DIM]
    add     rax, r13

    ALIGN64 rax
    mov     [rsp + 88], rax             ; gate_proj [hidden_dim, dim]
    ROW_STRIDE r12, [rbx + CTX_DIM], Q4C_GU
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 96], rax             ; up_proj [hidden_dim, dim]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 104], rax            ; down_proj [dim, hidden_dim]
%if Q4_ON
    ; this layer's Q4 groups: the file's, and with HDR_FLAG_Q4_PL the groups
    ; of the layer's tail word (Q4_K rows from the start of a Q8_0 slot)
    mov     eax, [rbx + CTX_Q4_LAYERS]
    test    eax, Q4C_PL
    jz      %%q4cur
    mov     rcx, [rsp + 24]
    add     rcx, [rbx + CTX_LAYER_STRIDE]
    mov     edx, [rcx - Q4_PL_TAIL]
    mov     ecx, edx
    and     edx, Q4C_ALL                ; Q4_K groups
    or      eax, edx
    and     ecx, (Q4C_ALL << 4) | (Q4C_QKV << 8)  ; Q6_K groups, at bits 8 .. 11;
    shl     ecx, 4                      ; mixed q|k|v (gg_e_qkvmix) at bit 12
    or      eax, ecx
%%q4cur:
    mov     [rbx + CTX_Q4_CUR], eax
%endif
%endmacro
%endif

; ----------------------------------------------------------------------------
; Linux:      int64 model_init(const char *path, uint64 max_seq_override)
; Bare-Metal: int64 model_init(const void *base, uint64 size, uint64 max_seq_override)
; Returns 0 on success, negative error code on failure.
; ----------------------------------------------------------------------------
model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8          ; 6 pushes (48) + 152 + 8(ret) = 208 (16B aligned)

    lea     rbx, [rel g_ctx]
%ifdef BARE_METAL
    mov     r15, rdi                    ; base ptr in physical RAM
    mov     r14, rsi                    ; size
    mov     r12, rdx                    ; max_seq_override
%else
    mov     r12, rsi                    ; max_seq_override
%if ARCH_GG
    push    rdi
    call    arch_reset                  ; Qwen3 until gguf_load says otherwise
    pop     rdi
%endif

    ; Open .asmbin read-only
    call    sys_openat_ro
    test    rax, rax
    js      .err
    mov     r13, rax                    ; fd

    ; fstat to get file size
    mov     rdi, r13
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r14, [rsp + STAT_ST_SIZE]   ; file size

    ; mmap entire .asmbin read-only
    mov     rdi, r14
    mov     rsi, r13
    call    sys_mmap_file
    mov     r15, rax                    ; mmap_base

    ; Close fd (mmap keeps mapping alive)
    mov     rdi, r13
    call    sys_close

    test    r15, r15
    js      .err_mmap

%ifdef QWEN35
    mov     dword [rel q35_moe_e], 0    ; an .asmbin: a dense FFN, Hugging Face's
    mov     dword [rel q35_tiled], 0    ; head order (gguf_load sets them for a GGUF file)
%endif
    ; A GGUF file: the .asmbin image of the same model, built in memory
    ; (gguf.asm), takes the mapped file's place from here on
    cmp     r14, 4
    jb      .not_gguf
    cmp     dword [r15], GGUF_MAGIC
    jne     .not_gguf
%if Q6_ON
    xor     eax, eax                    ; --fast-native: Q6_K matrices as the file's rows
    cmp     dword [rel g_q8fast], 0
    setne   al
    and     eax, [rel g_q6mode]
    mov     [rel g_gg_q6], eax
%endif
    mov     rdi, r15
    mov     rsi, r14
    mov     edx, 1                      ; its pages may be dropped as tensors are converted
    call    gguf_load                   ; -> rax image or 0, rdx size or error line
    mov     [rsp], rax
    mov     [rsp + 8], rdx
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     r15, [rsp]
    mov     r14, [rsp + 8]
    test    r15, r15
    jnz     .not_gguf
    mov     rax, -3                     ; not GGUF version 3: as a bad header
    test    r14, r14
    jz      .ret
    mov     [rel g_model_err], r14
    mov     rax, -5
    jmp     .ret
.not_gguf:
%endif

    ; The whole fixed header must be there before any field is read
    lea     rax, [rel me_short]
    cmp     r14, ASMBIN_HEADER_BYTES
    jb      .err_shape

%ifdef QWEN35
    ; Verify header magic and version (v3 only; fp16 vs fp32 scales from HDR_FLAGS)
    cmp     dword [r15 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_bad_hdr
    cmp     dword [r15 + HDR_VERSION], ASMBIN_VERSION_V3
    jne     .err_bad_hdr
%ifndef BARE_METAL
    ; version 3 is also the Q4 layout (128-byte header, layer_stride != 0,
    ; Q4 flags): that one needs the default build
    lea     rax, [rel me_v3_q4]
    cmp     qword [r15 + HDR_LAYER_STRIDE], 0
    jne     .err_shape
    lea     rax, [rel me_v3_q35q4]
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4_EMBED | HDR_FLAG_Q4K
    jnz     .err_shape
    ; Shape / layout checks (same order and messages as aarch64/transformer.s, v3 part)
    mov     rdi, r15
    mov     rsi, r14
    call    model_check
    test    rax, rax
    jnz     .err_shape
%endif
%endif
%ifndef QWEN35
    ; Verify header magic and version:
    ;   v1 = Q8_0 + fp32 scales, v2 = Q8_0 + fp16 scales,
    ;   v4 = v2 + Q4 tensors (HDR_FLAG_Q4_LAYERS / HDR_FLAG_Q4_EMBED, projection
    ;        mask at 120; FAST_Q8=1 only). In these three offset 112 is the
    ;        offset of an untied output head, 0 when tied (model_check).
    ;   v3 with a layer stride = the Q4 files this tree wrote before version 4:
    ;        the v4 fields with the projection mask at 112.
    cmp     dword [r15 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_bad_hdr
    xor     r8d, r8d                    ; q4_layers = 0
    xor     r9d, r9d                    ; q4_embed  = 0
    xor     r11d, r11d                  ; q4_type   = 0
    mov     eax, [r15 + HDR_VERSION]
    cmp     eax, ASMBIN_VERSION
    jb      .err_bad_hdr
    cmp     eax, ASMBIN_VERSION_V4
    ja      .err_bad_hdr
    mov     r10d, HDR_Q4_MASK_V3        ; where the projection mask is
    cmp     eax, ASMBIN_VERSION_V3
    je      .ver_v3
    cmp     eax, ASMBIN_VERSION_V4
    jne     .ver_ok
%if Q4_ON
    mov     r10d, HDR_Q4_MASK
    jmp     .ver_q4
%else
    jmp     .err_bad_hdr
%endif
.ver_v3:
%if Q4_ON
    ; version 3 is also the Qwen3.5 layout (256-byte header, layer table,
    ; layer_stride == 0): that one needs the qwen35 build
    lea     rax, [rel me_v3_q35]
    cmp     qword [r15 + HDR_LAYER_STRIDE], 0
    je      .err_shape
    lea     rax, [rel me_v3_q4tab]
    cmp     qword [r15 + HDR_OFF_TOKENIZER], 256
    jae     .err_shape
.ver_q4:
    mov     edx, [r15 + HDR_FLAGS]
    test    edx, HDR_FLAG_FP16_SCALES
    jz      .err_bad_hdr                ; Q4_0 always uses fp16 block scales
    test    edx, HDR_FLAG_Q4_EMBED
    setnz   r9b
    mov     r11d, 1                     ; Q4 layer type: 1 = Q4_0
    test    edx, HDR_FLAG_Q4K
    jz      .q4_type
    mov     r11d, 2                     ;                2 = Q4_K
.q4_type:
    test    edx, HDR_FLAG_Q4_LAYERS
    jz      .ver_ok
    mov     ecx, [r15 + r10]            ; per-projection Q4 mask (q,k,v,o,gate,up,down)
    and     ecx, 0x7F
    jnz     .q4_mask_ok
    test    edx, HDR_FLAG_Q4_PL         ; 0 = all seven, unless groups are Q4_K per layer
    jnz     .q4_mask_ok
    mov     ecx, 0x7F
.q4_mask_ok:
    test    edx, HDR_FLAG_Q4_PL
    jz      .q4_pl_no
    test    edx, HDR_FLAG_Q4K           ; per-layer groups are Q4_K
    jz      .err_bad_hdr
    or      r8d, Q4C_PL
.q4_pl_no:
    mov     r10d, ecx
    and     r10d, 0x07                  ; q|k|v run as one fused matmul: all or none
    jz      .q4_o
    cmp     r10d, 0x07
    jne     .err_bad_hdr
    or      r8d, Q4C_QKV
.q4_o:
    test    ecx, 0x08
    jz      .q4_gu
    or      r8d, Q4C_O
.q4_gu:
    mov     r10d, ecx
    and     r10d, 0x30                  ; gate|up fused as well
    jz      .q4_down
    cmp     r10d, 0x30
    jne     .err_bad_hdr
    or      r8d, Q4C_GU
.q4_down:
    test    ecx, 0x40
    jz      .ver_ok
    or      r8d, Q4C_DOWN
%else
    jmp     .err_bad_hdr                ; legacy FP32-activation path has no Q4_0 kernel
%endif
.ver_ok:
    mov     [rbx + CTX_Q4_LAYERS], r8d
    mov     [rbx + CTX_Q4_EMBED], r9d
    mov     [rbx + CTX_Q4_TYPE], r11d
    ; Shape / layout checks (same order and messages as aarch64/transformer.s)
    mov     edx, r11d
    shl     edx, 8
    shl     r9d, 4
    or      edx, r9d
    or      edx, r8d                    ; Q4 info: groups | embed << 4 | type << 8
    mov     rdi, r15
    mov     rsi, r14
    call    model_check
    test    rax, rax
    jnz     .err_shape
    mov     eax, [r15 + HDR_VERSION]
%endif
    xor     ecx, ecx
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_FP16_SCALES
    setnz   cl
%ifndef QWEN35
    cmp     eax, ASMBIN_VERSION_V2
    jb      .store_scale_mode
    mov     ecx, 1
.store_scale_mode:
%endif
    mov     [rbx + CTX_FP16_SCALES], ecx
    mov     edx, 3
    add     edx, ecx                    ; 3 for fp32 (K>>3), 4 for fp16 (K>>4)
    mov     [rbx + CTX_SCALE_SHIFT], edx
    mov     edi, ecx
    call    matmul_set_fp16
%if Q4_ON
    xor     edi, edi
    call    matmul_set_wq4              ; until transformer_forward selects per tensor
%endif

    mov     [rbx + CTX_MMAP_BASE], r15
    mov     [rbx + CTX_MMAP_SIZE], r14

    ; Load scalar dimensions from header
    mov     eax, [r15 + HDR_DIM]
    mov     [rbx + CTX_DIM], rax
    mov     eax, [r15 + HDR_HIDDEN_DIM]
    mov     [rbx + CTX_HIDDEN_DIM], rax
    mov     eax, [r15 + HDR_N_LAYERS]
    mov     [rbx + CTX_N_LAYERS], rax
    mov     eax, [r15 + HDR_N_HEADS]
    mov     [rbx + CTX_N_HEADS], rax
    mov     eax, [r15 + HDR_N_KV_HEADS]
    mov     [rbx + CTX_N_KV_HEADS], rax
    mov     eax, [r15 + HDR_HEAD_DIM]
    mov     [rbx + CTX_HEAD_DIM], rax

    ; q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_Q_DIM], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_KV_DIM], rax

    mov     eax, [r15 + HDR_VOCAB_SIZE]
    mov     [rbx + CTX_VOCAB_SIZE], rax
    mov     eax, [r15 + HDR_MAX_SEQ_LEN]
    test    r12, r12
    jz      .use_hdr_seq
    cmp     r12, rax
    ja      .use_hdr_seq
    mov     rax, r12
.use_hdr_seq:
    mov     [rbx + CTX_MAX_SEQ], rax

%ifndef QWEN35
    mov     rax, [r15 + HDR_LAYER_STRIDE]
    mov     [rbx + CTX_LAYER_STRIDE], rax
%endif
    mov     eax, [r15 + HDR_HT_MASK]
    mov     [rbx + CTX_HT_MASK], rax
    mov     eax, [r15 + HDR_EOS_1]
    mov     [rbx + CTX_EOS_1], rax
    mov     eax, [r15 + HDR_EOS_2]
    mov     [rbx + CTX_EOS_2], rax
    mov     eax, [r15 + HDR_RMS_EPS]
    mov     [rbx + CTX_RMS_EPS], eax
    mov     eax, [r15 + HDR_ROPE_THETA]
    mov     [rbx + CTX_ROPE_THETA], eax
%ifdef QWEN35

    ; Qwen3.5 header extras (0 in Qwen3 files -> legacy defaults)
    mov     eax, [r15 + HDR_ROT_DIM]
    test    eax, eax
    jnz     .rot_ok
    mov     eax, [r15 + HDR_HEAD_DIM]
.rot_ok:
    mov     [rbx + CTX_ROT_DIM], rax
    mov     eax, [r15 + HDR_FLAGS2]
    mov     [rbx + CTX_FLAGS2], rax
    xor     eax, eax
    test    dword [r15 + HDR_FLAGS2], HDR_FLAG2_ATTN_OUT_GATE
    jz      .no_gate_dim
    mov     rax, [rbx + CTX_Q_DIM]
.no_gate_dim:
    mov     [rbx + CTX_GATE_DIM], rax
    mov     eax, [r15 + HDR_N_LIN_V_HEADS]
    mov     [rbx + CTX_LIN_HEADS], rax
    mov     ecx, [r15 + HDR_LIN_V_DIM]
    mov     [rbx + CTX_LIN_DIM], rcx
    imul    rax, rcx
    mov     [rbx + CTX_VAL_DIM], rax            ; Hv * Dv
    mov     edx, [r15 + HDR_N_LIN_K_HEADS]
    imul    edx, [r15 + HDR_LIN_K_DIM]          ; Hk * Dk
    mov     [rbx + CTX_KEY_DIM], rdx
    lea     rdx, [rax + rdx*2]
    mov     [rbx + CTX_CONV_DIM], rdx           ; 2*Hk*Dk + Hv*Dv
    ; value heads per key head (model_check: Hk divides Hv; 1 for a pure full-attention model)
    mov     edx, [r15 + HDR_N_LIN_V_HEADS]
    mov     r8d, [r15 + HDR_N_LIN_K_HEADS]
    xor     r9d, r9d
    test    r8d, r8d
    jz      .grp_done
.grp_lp:
    cmp     edx, r8d
    jb      .grp_done
    sub     edx, r8d
    inc     r9d
    jmp     .grp_lp
.grp_done:
    mov     [rbx + CTX_LIN_GROUP], r9
    mov     eax, [r15 + HDR_ARGMAX_LIMIT]
    test    eax, eax
    jnz     .samp_ok
    mov     eax, [r15 + HDR_VOCAB_SIZE]
.samp_ok:
    mov     [rbx + CTX_SAMPLE_N], rax
    xor     eax, eax
    cmp     dword [r15 + HDR_TOK_IM_START], 0
    setnz   al
    test    dword [r15 + HDR_FLAGS2], HDR_FLAG2_NO_THINK ; 2: the template opens no think block
    jz      .think_set
    mov     eax, 2
.think_set:
    mov     [rbx + CTX_TPL_THINK_NL], rax
    LOAD_TOK HDR_TOK_IM_START,    CTX_TOK_IM_START,    TOK_IM_START
    LOAD_TOK HDR_TOK_IM_END,      CTX_TOK_IM_END,      TOK_IM_END
    LOAD_TOK HDR_TOK_THINK_START, CTX_TOK_THINK_START, TOK_THINK_START
    LOAD_TOK HDR_TOK_THINK_END,   CTX_TOK_THINK_END,   TOK_THINK_END
    LOAD_TOK HDR_TOK_USER,        CTX_TOK_USER,        TOK_USER
    LOAD_TOK HDR_TOK_ASSISTANT,   CTX_TOK_ASSISTANT,   TOK_ASSISTANT
    LOAD_TOK HDR_TOK_NL,          CTX_TOK_NL,          TOK_NL
    LOAD_TOK HDR_TOK_NL2,         CTX_TOK_NL2,         TOK_NL2
%endif

    ; Resolve pointers into mmap'd .asmbin
    mov     rax, [r15 + HDR_OFF_TOKENIZER]
    add     rax, r15                    ; tok_base
    mov     rcx, [rax + TOKH_OFF_B2T]
    add     rcx, rax
    mov     [rbx + CTX_B2T_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_OFFSETS]
    add     rcx, rax
    mov     [rbx + CTX_TOK_OFFS_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_BYTES]
    add     rcx, rax
    mov     [rbx + CTX_TOK_BYTES_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_HT]
    add     rcx, rax
    mov     [rbx + CTX_HT_PTR], rcx

    mov     rax, [r15 + HDR_OFF_EMBED]
    add     rax, r15
    mov     [rbx + CTX_EMB_PTR], rax
    mov     [rbx + CTX_LMHEAD_PTR], rax ; tied: the embedding is the LM head
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_TIED_EMB
    jnz     .lm_hdr_tied
    mov     rcx, [r15 + HDR_OFF_LM_HEAD] ; untied: Q8_0 rows at off_lm_head (model_check; v3 too)
    add     rcx, r15
    mov     [rbx + CTX_LMHEAD_PTR], rcx
.lm_hdr_tied:
%if ARCH_GG
    mov     rcx, [rel g_arch_lm]        ; a GGUF file's output.weight (llama, qwen2)
    test    rcx, rcx
    jz      .lm_tied
    mov     [rbx + CTX_LMHEAD_PTR], rcx
.lm_tied:
%endif
%ifdef QWEN35
    mov     rax, [r15 + HDR_OFF_LAYER_TABLE]
%else
    mov     rax, [r15 + HDR_OFF_LAYERS]
%endif
    add     rax, r15
%ifdef QWEN35
    mov     [rbx + CTX_LAYER_TABLE], rax
%else
    mov     [rbx + CTX_LAYERS_PTR], rax
%endif
    mov     rax, [r15 + HDR_OFF_FINAL_NORM]
    add     rax, r15
    mov     [rbx + CTX_FINAL_NORM_PTR], rax

%ifdef QWEN35
    ; Count full-attention / DeltaNet layers; refuse unknown types and unsupported DeltaNet shapes
    mov     rcx, [rbx + CTX_N_LAYERS]
    mov     rdx, [rbx + CTX_LAYER_TABLE]
    xor     r12d, r12d                  ; n_full
    xor     r13d, r13d                  ; n_lin
.type_chk_lp:
    test    rcx, rcx
    jz      .type_chk_done
    mov     eax, [rdx + DESC_TYPE]
    cmp     eax, LAYER_TYPE_FULL_ATTN
    jne     .t_not_full
    inc     r12
    jmp     .t_next
.t_not_full:
    cmp     eax, LAYER_TYPE_LINEAR_ATTN
    jne     .err_layer_type
    inc     r13
.t_next:
    add     rdx, DESC_STRIDE
    dec     rcx
    jmp     .type_chk_lp
.type_chk_done:
    mov     [rbx + CTX_N_FULL], r12
    mov     [rbx + CTX_N_LIN], r13
    test    r13, r13
    jz      .lin_cfg_ok
    ; DeltaNet kernel assumptions: Hv in 1..64, Hk divides Hv, Dk == Dv == 128, conv kernel 4
    mov     eax, [r15 + HDR_N_LIN_V_HEADS]
    cmp     eax, 64
    ja      .err_layer_type
    test    eax, eax
    jz      .err_layer_type
    mov     edx, [r15 + HDR_N_LIN_K_HEADS]
    test    edx, edx
    jz      .err_layer_type
    cmp     edx, eax
    ja      .err_layer_type
.lin_mod:
    cmp     eax, edx
    jb      .lin_mod_done
    sub     eax, edx
    jmp     .lin_mod
.lin_mod_done:
    test    eax, eax
    jnz     .err_layer_type
    cmp     dword [r15 + HDR_LIN_K_DIM], 128
    jne     .err_layer_type
    cmp     dword [r15 + HDR_LIN_V_DIM], 128
    jne     .err_layer_type
    cmp     dword [r15 + HDR_CONV_K], 4
    jne     .err_layer_type
.lin_cfg_ok:

%endif
    ; Compute single anonymous mmap arena size for all activation buffers + KV cache
    ; No sum or product below can wrap: model_check bounds dim, hidden_dim, q_dim
    ; and kv_dim by MODEL_MAX_K (2^15) and n_layers by 255, and vocab_size and
    ; max_seq are 32-bit, so the largest term (one KV cache) is below 2^56 bytes.
    ; An arena the machine cannot provide fails in sys_mmap_anon (-4).
    ; First pass: compute exact aligned offsets (stored temporarily as relative offsets!)
    xor     rbp, rbp                    ; running offset = 0

    %macro ALLOC_BUF 2
        ALIGN64 rbp
        mov     [rbx + %1], rbp
        add     rbp, %2
    %endmacro

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2                      ; dim * 4
    ALLOC_BUF CTX_BUF_X, rax
    ALLOC_BUF CTX_BUF_XB, rax

%ifdef QWEN35
    ; One projection region, contiguous so each layer's projections run as ONE fused matmul:
    ;   full attn: [q | k | v | gate]    DeltaNet: [qkv | z]   (sized for the larger)
%else
    ; Place buf_q, buf_k, buf_v CONTIGUOUSLY so Q+K+V execute in ONE fused matmul!
%endif
    mov     rax, [rbx + CTX_Q_DIM]
%ifdef QWEN35
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_GATE_DIM]
    mov     rcx, [rbx + CTX_CONV_DIM]
    add     rcx, [rbx + CTX_VAL_DIM]
    cmp     rax, rcx
    jae     .proj_sz
    mov     rax, rcx
.proj_sz:
    shl     rax, 2
%else
    shl     rax, 2                      ; q_dim * 4
%endif
    ALLOC_BUF CTX_BUF_Q, rax
%ifdef QWEN35
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    add     rax, [rbx + CTX_BUF_Q]
    mov     [rbx + CTX_BUF_K], rax      ; (still an arena-relative offset here)
%endif
    mov     rax, [rbx + CTX_KV_DIM]
%ifdef QWEN35
    shl     rax, 2
    add     rax, [rbx + CTX_BUF_K]
    mov     [rbx + CTX_BUF_V], rax
%else
    shl     rax, 2                      ; kv_dim * 4
    ALLOC_BUF CTX_BUF_K, rax
    ALLOC_BUF CTX_BUF_V, rax
%endif

    mov     rax, [rbx + CTX_Q_DIM]
%ifdef QWEN35
    cmp     rax, [rbx + CTX_VAL_DIM]
    jae     .att_out_sz
    mov     rax, [rbx + CTX_VAL_DIM]
.att_out_sz:
    shl     rax, 2                      ; max(q_dim, Hv*Dv) * 4
%else
    shl     rax, 2                      ; q_dim * 4
%endif
    ALLOC_BUF CTX_BUF_ATT_OUT, rax

    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2                      ; n_heads * max_seq * 4 (private per-head scores)
%if SSE2 == 0
    ; then per (head, chunk) of positions: head_dim floats, max and sum (ga_merge)
    mov     rcx, [rbx + CTX_MAX_SEQ]
    shr     rcx, ATT_CHUNK_SHIFT
    inc     rcx
    imul    rcx, [rbx + CTX_N_HEADS]
    mov     rdx, [rbx + CTX_HEAD_DIM]
    lea     rdx, [rdx * 4 + 64]
    imul    rcx, rdx
    add     rax, rcx
%endif
    ALLOC_BUF CTX_BUF_ATT_SCR, rax

    ; Place buf_gate and buf_up CONTIGUOUSLY so gate+up execute in ONE fused matmul!
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2                      ; hidden_dim * 4
    ALLOC_BUF CTX_BUF_GATE, rax
    ALLOC_BUF CTX_BUF_UP, rax

    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2                      ; vocab_size * 4
    ALLOC_BUF CTX_BUF_LOGITS, rax
    ALLOC_BUF CTX_BUF_PROBS, rax

    ; Activation Q8_0 buffers (max K = max(dim, q_dim, hidden_dim) <= hidden_dim + 4096)
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    cmp     rax, [rbx + CTX_Q_DIM]
    jae     .kmax_ok
    mov     rax, [rbx + CTX_Q_DIM]
.kmax_ok:
%if GH_ON
    cmp     qword [rel g_gh_on], 0      ; Granite 4.0-H: and ssm_out's K (inner)
    je      .kmax_gh
    cmp     rax, [rel g_gh_inner]
    jae     .kmax_gh
    mov     rax, [rel g_gh_inner]
.kmax_gh:
%endif
    ALLOC_BUF CTX_BUF_XQ, rax           ; max_K int8
    mov     rcx, rax
    shr     rcx, 3                      ; (max_K / 32) * 4
    ALLOC_BUF CTX_BUF_XS, rcx

    ; RoPE buffers: inv_freq (head_dim/2 * 8), cos (head_dim/2 * 4), sin (head_dim/2 * 4)
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2                      ; (head_dim/2) * 8 = head_dim * 4
    ALLOC_BUF CTX_BUF_INV_FREQ, rax
    shr     rax, 1                      ; (head_dim/2) * 4
    ALLOC_BUF CTX_BUF_COS, rax
    ALLOC_BUF CTX_BUF_SIN, rax

    ; Prompt & gen token buffers (prompt: the larger of MAX_PROMPT_TOKENS
    ; and the context, g_prompt_cap)
    mov     rax, [rbx + CTX_MAX_SEQ]
    mov     ecx, MAX_PROMPT_TOKENS
    cmp     rax, rcx
    cmovb   rax, rcx
    mov     [rel g_prompt_cap], rax
    shl     rax, 2
    ALLOC_BUF CTX_BUF_PROMPT, rax
    ALLOC_BUF CTX_BUF_GEN,    MAX_GEN_TOKENS * 4

    ; Paged KV-cache geometry. Only the block table lives in this arena; the
    ; blocks themselves come from the global pool on demand (kv_reserve).
    ; Linux lays the whole context out as one mapping instead (see
    ; kv_reserve): there the stride between kv heads is a full context of
    ; positions, so a head's positions stay contiguous across blocks.
%ifndef BARE_METAL
    ; KV cache precision (g_kv_f16: 0 f32, 1 f16 by default, 2 --kv f16,
    ; 3 --kv q8 -> 0 f32, 1 f16, 2 q8): head_dim > 256 keeps 32 bits; q8
    ; needs head_dim <= 128 and not Gemma 4, as on ARM
    mov     eax, [rel g_kv_f16]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    cmp     rcx, 256
    jbe     .kv_hd
    cmp     eax, 2
    je      .err_kv16
    ja      .err_kvq8
    xor     eax, eax
.kv_hd:
    cmp     eax, 3
    jne     .kv_h16
    cmp     rcx, 128
    ja      .err_kvq8
%if ARCH_GG
    cmp     qword [rel g_gm_on], 0      ; Gemma 4: its own KV store (gemma.inc), f32 and f16
    jne     .err_kvq8
%endif
    mov     eax, 2
    jmp     .kv_hs
.kv_h16:
    test    eax, eax
    setnz   al
    movzx   eax, al
.kv_hs:
    mov     [rel g_kv_f16], rax
%if SSE2 == 0 && AVX1 == 0 && PREFILL_BATCHED
    ; attention on AVX-512 where it applies (gbz_on)
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    call    gbz_on
    mov     [rel g_gbz_dec], eax
    call    q8z_detect                  ; --kv q8 prompt scores on AVX-512 VNNI
    mov     [rel g_q8z], eax
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
%endif
%endif
%ifndef BARE_METAL
    push    rcx
    push    rdx
    call    ctx_mem_cap                 ; as much context as memory holds
    pop     rdx
    pop     rcx
%endif
    mov     rax, [rbx + CTX_MAX_SEQ]
    add     rax, KV_BLOCK_MASK
    shr     rax, KV_BLOCK_SHIFT
    mov     [rbx + CTX_KV_MAX_BLOCKS], rax
    ; bytes of a cached row (g_kv_rb): head_dim * 4, half with --kv f16,
    ; head_dim + head_dim / 16 with --kv q8 (32 int8 and a 16-bit scale a block)
    mov     rax, [rbx + CTX_HEAD_DIM]
    cmp     dword [rel g_kv_f16], 2
    je      .rb_q8
    shl     rax, 2
    mov     ecx, [rel g_kv_f16]
    shr     rax, cl
    jmp     .rb_set
.rb_q8:
    mov     rcx, rax
    shr     rcx, 4
    add     rax, rcx
.rb_set:
    mov     [rel g_kv_rb], rax
    shl     rax, KV_BLOCK_SHIFT         ; row bytes * KV_BLOCK_TOKENS
%ifndef BARE_METAL
    imul    rax, [rbx + CTX_KV_MAX_BLOCKS]
%endif
    mov     [rbx + CTX_KV_HEAD_BYTES], rax
%if ARCH_GG
    cmp     qword [rel g_gm_on], 1      ; Gemma 4: a layer's place holds a global
    jne     .kv_lb                      ; layer's wider rows too (g_gm_kva), and
    imul    rax, [rel g_gm_kva]         ; only layers 0 .. S - 1 have one (the
    mov     [rbx + CTX_KV_LAYER_BYTES], rax ; rest read theirs: gemma.inc)
    imul    rax, [rel g_gm_s]
    jmp     .kv_vo
.kv_lb:
%endif
    imul    rax, [rbx + CTX_N_KV_HEADS]
    mov     [rbx + CTX_KV_LAYER_BYTES], rax
%ifdef QWEN35
    imul    rax, [rbx + CTX_N_FULL]     ; only full-attention layers have a KV-cache
%else
    imul    rax, [rbx + CTX_N_LAYERS]
%endif
.kv_vo:
    mov     [rbx + CTX_KV_V_OFF], rax
    shl     rax, 1
%ifndef BARE_METAL
    xor     edx, edx
    div     qword [rbx + CTX_KV_MAX_BLOCKS] ; bytes one block of positions holds
%endif
    mov     [rbx + CTX_KV_BLOCK_BYTES], rax
    mov     rax, [rbx + CTX_KV_MAX_BLOCKS]
    mov     qword [rbx + CTX_KV_NBLK], 0
    shl     rax, 3                      ; max_blocks * 8
    ALLOC_BUF CTX_KV_TABLE, rax

%ifdef QWEN35
    ; DeltaNet recurrent state S [n_lin][Hv][128][128] f32 + conv state [n_lin][3][conv_dim] f32,
    ; adjacent so ONE memset at pos == 0 clears both
    mov     rax, [rbx + CTX_LIN_HEADS]
    shl     rax, 16                     ; Hv * 128*128*4
    imul    rax, [rbx + CTX_N_LIN]
    ALLOC_BUF CTX_BUF_DN_STATE, rax
    mov     rax, [rbx + CTX_CONV_DIM]
    imul    rax, [rbx + CTX_N_LIN]
    imul    rax, 12                     ; 3 rows * 4 B
    ALLOC_BUF CTX_BUF_DN_CONV, rax
%endif
    ALIGN64 rbp
%ifdef QWEN35
    mov     rax, rbp
    sub     rax, [rbx + CTX_BUF_DN_STATE]
    mov     [rbx + CTX_DN_ZERO_BYTES], rax
    mov     eax, 1024
    ALLOC_BUF CTX_BUF_MISC, rax
    mov     rax, [rbx + CTX_CONV_DIM]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_ONES, rax

    ALIGN64 rbp
%endif
    mov     [rbx + CTX_ARENA_SIZE], rbp

    ; Allocate arena via anonymous mmap
    mov     rdi, rbp
    call    sys_mmap_anon
    test    rax, rax
    js      .err_arena
    mov     [rbx + CTX_ARENA_BASE], rax

    ; Relocate arena offsets -> absolute pointers: CTX_BUF_X .. CTX_KV_TABLE
    ; (16 fields), then CTX_BUF_PROMPT .. CTX_BUF_PROBS (3 fields). CTX_KV_NBLK
    ; sits between them and is a count, not a pointer.
    lea     rcx, [rbx + CTX_BUF_X]
    mov     edx, (CTX_KV_TABLE - CTX_BUF_X) / 8 + 1
.reloc_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc_lp
    lea     rcx, [rbx + CTX_BUF_PROMPT]
    mov     edx, (CTX_BUF_PROBS - CTX_BUF_PROMPT) / 8 + 1
.reloc_lp2:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc_lp2
%ifdef QWEN35
    lea     rcx, [rbx + CTX_BUF_DN_STATE]
    mov     edx, CTX_N_RELOC2
.reloc2_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc2_lp
%endif

%ifdef QWEN35
    ; ones[conv_dim] = 1.0f (silu(x) == silu_mul(x, ones))
    cld
    mov     rdi, [rbx + CTX_BUF_ONES]
    mov     rcx, [rbx + CTX_CONV_DIM]
    mov     eax, 0x3F800000
    rep stosd

    ; Precompute exact FP64 RoPE inverse frequencies (over the rotary dims only)
%else
    ; Precompute exact FP64 RoPE inverse frequencies
%endif
    mov     rdi, [rbx + CTX_BUF_INV_FREQ]
%ifdef QWEN35
    mov     rsi, [rbx + CTX_ROT_DIM]
%else
    mov     rsi, [rbx + CTX_HEAD_DIM]
%if ARCH_GG
    mov     rax, [rel g_arch_rot]       ; phi3: over the first g_arch_rot dims (arch.asm)
    test    rax, rax
    cmovnz  rsi, rax
%endif
%endif
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs
%if ARCH_GG
    call    arch_rope_freqs             ; Llama 3 frequency divisors (arch.asm)
    call    arch_rope_yarn              ; YaRN (arch.asm)
%endif

%if PREFILL_BATCHED
    ; Batched-prefill activation buffers (PREFILL_BATCH_MAX tokens), separate
    ; allocation; on failure CTX_BB_X stays 0 and prefill runs per token.
    mov     qword [rbx + CTX_BB_X], 0
    mov     rdi, [rbx + CTX_DIM]
    shl     rdi, 3                      ; 2 x dim x 4 (X, XB)
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    add     rdi, rax                    ; + (q + 2kv) x 4
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    add     rdi, rax                    ; + q x 4
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3
    add     rdi, rax                    ; + 2 x hidden x 4
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    add     rdi, rax                    ; + 2 x (head_dim / 2) x 4
    imul    rdi, rdi, PREFILL_BATCH_MAX
    call    sys_mmap_anon
    test    rax, rax
    js      .bb_skip
    mov     [rbx + CTX_BB_X], rax
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_XB], rax
    add     rax, rcx
    mov     [rbx + CTX_BB_QKV], rax
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_ATT], rax
    mov     rcx, [rbx + CTX_Q_DIM]
    shl     rcx, 2
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_GU], rax
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    shl     rcx, 3
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_COS], rax
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 1                      ; (head_dim / 2) x 4
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_SIN], rax
.bb_skip:
%endif

%ifndef BARE_METAL
    ; Linux keeps the old behaviour: map the whole context up front (the
    ; kernel faults pages in lazily). Bare metal reserves blocks on demand.
    mov     rdi, [rbx + CTX_MAX_SEQ]
    call    kv_reserve
    test    rax, rax
    js      .err_arena
%endif

    xor     eax, eax                    ; success!
    jmp     .ret

.err_arena:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -4
    jmp     .ret
%ifndef BARE_METAL
.err_kvq8:
    lea     rax, [rel msg_err_kvq8]
    jmp     .err_shape
.err_kv16:
    lea     rax, [rel msg_err_kv16]
%endif
.err_shape:
    mov     [rel g_model_err], rax
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -5
    jmp     .ret
.err_bad_hdr:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -3
    jmp     .ret
%ifdef QWEN35
.err_layer_type:
%ifndef BARE_METAL
    lea     rax, [rel me_lin]
    mov     [rel g_model_err], rax
%endif
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -5                     ; unsupported layer type (callers print a message)
    jmp     .ret
%endif
%ifndef BARE_METAL
.err_mmap:
    mov     rax, -2
    jmp     .ret
.err_close:
    mov     rdi, r13
    call    sys_close
.err:
    mov     rax, -1
%endif
.ret:
    add     rsp, STAT_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifndef QWEN35
; ----------------------------------------------------------------------------
; const char *model_check(const void *base, uint64 size, uint64 q4)
; rdi = mapped .asmbin (magic and version already checked), rsi = file size,
; rdx = Q4 info from the header: bits 0-3 Q4C_* groups, bit 4 embedding is
; Q4_0, bits 8-9 type of the Q4 groups (1 Q4_0, 2 Q4_K).
; Returns 0 if the engine supports the header's shape and every tensor and
; tokenizer table lies inside the file, else a NUL-terminated "error: ...\n"
; line (model_init then returns -5 and main prints it). All arithmetic is
; 64-bit. Offsets and lengths read from the file are never added before they
; are checked: a length is compared with what is left after its offset.
; Same checks, order and text as aarch64/transformer.s model_check.
; ----------------------------------------------------------------------------
model_check:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r14, rsi                    ; file size
    mov     ebp, edx                    ; Q4 info

    lea     rax, [rel me_trunc]
    cmp     [rdi + HDR_FILE_SIZE], r14
    ja      .mc_ret
    mov     edx, [rdi + HDR_FLAGS]
    ; Output projection. Tied: the embedding matrix is the LM head and
    ; off_lm_head must be 0. Untied: off_lm_head locates a Q8_0 [vocab, dim]
    ; lm_head with the embedding's row layout, 64-byte aligned and past the
    ; header (its extent is checked with the other tensors below); a Q4_0
    ; embedding is for a tied head only. Upstream's rules and lines. (A
    ; version 3 file with Q4 tensors has the projection mask at that offset:
    ; tied only.)
    cmp     dword [rdi + HDR_VERSION], ASMBIN_VERSION_V3
    je      .mc_tied
    mov     rcx, [rdi + HDR_OFF_LM_HEAD]
    test    edx, HDR_FLAG_TIED_EMB
    jz      .mc_untied
    lea     rax, [rel me_tiedhead]
    test    rcx, rcx
    jnz     .mc_ret
    jmp     .mc_head
.mc_untied:
    lea     rax, [rel me_nohead]
    test    rcx, rcx
    jz      .mc_ret
    lea     rax, [rel me_lmhead]
    test    ecx, 63
    jnz     .mc_ret
    cmp     rcx, ASMBIN_HEADER_BYTES
    jb      .mc_ret
    lea     rax, [rel me_q4embed]
    test    edx, HDR_FLAG_Q4_EMBED
    jnz     .mc_ret
    jmp     .mc_head
.mc_tied:
    lea     rax, [rel me_nohead]
    test    edx, HDR_FLAG_TIED_EMB
    jz      .mc_ret
.mc_head:
    lea     rax, [rel me_qknorm]
    test    edx, HDR_FLAG_QK_NORM
    jz      .mc_ret
    lea     rax, [rel me_ht]
    cmp     dword [rdi + HDR_HT_MASK], MODEL_HT_MASK
    jne     .mc_ret
    ; dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab, max_seq
    lea     rax, [rel me_zero]
    xor     ecx, ecx
.mc_zero:
    cmp     dword [rdi + HDR_DIM + rcx*4], 0
    je      .mc_ret
    inc     ecx
    cmp     ecx, 8
    jb      .mc_zero

    mov     r9d, [rdi + HDR_DIM]
    mov     r10d, [rdi + HDR_HIDDEN_DIM]
    mov     r11d, [rdi + HDR_HEAD_DIM]
    mov     r12d, [rdi + HDR_N_LAYERS]
    lea     rax, [rel me_layers]
    cmp     r12, MODEL_MAX_LAYERS
    ja      .mc_ret
    lea     rax, [rel me_mul32]
    test    r9d, 31
    jnz     .mc_ret
    test    r10d, 31
    jnz     .mc_ret
    lea     rax, [rel me_hd]
    test    r11d, 31
    jnz     .mc_ret
    mov     eax, [rdi + HDR_N_HEADS]
    xor     edx, edx
    div     dword [rdi + HDR_N_KV_HEADS]
    lea     rax, [rel me_gqa]
    test    edx, edx
    jnz     .mc_ret
    mov     ebx, [rdi + HDR_N_HEADS]
    imul    rbx, r11                    ; q_dim (64-bit)
    mov     r13d, [rdi + HDR_N_KV_HEADS]
    imul    r13, r11                    ; kv_dim
    lea     rax, [rel me_maxk]
    cmp     r9, MODEL_MAX_K
    ja      .mc_ret
    cmp     r10, MODEL_MAX_K
    ja      .mc_ret
    cmp     rbx, MODEL_MAX_K
    ja      .mc_ret
    lea     rax, [rel me_vocab]
    mov     edx, [rdi + HDR_VOCAB_SIZE]
%if ARCH_GG
    cmp     qword [rel g_arch_flags], 0 ; a GGUF file of another family: its template
    jne     .mc_vocab_ok                ; ids were found by text (gguf.asm)
    cmp     qword [rel g_gm_on], 0      ; (Gemma 4 too)
    jne     .mc_vocab_ok
%endif
    cmp     edx, TOK_THINK_END
    jbe     .mc_ret
.mc_vocab_ok:
    cmp     [rdi + HDR_EOS_1], edx
    jae     .mc_ret
    cmp     [rdi + HDR_EOS_2], edx
    jae     .mc_ret

    ; Q4 rows: 64-weight groups (Q4_0) or 256-weight super-blocks (Q4_K)
    lea     rax, [rel me_q4k]
    mov     edx, 63
    mov     ecx, ebp
    shr     ecx, 8
    cmp     ecx, 2
    jne     .mc_q4m
    mov     edx, 255
.mc_q4m:
    mov     r15d, ebp
    test    ebp, Q4C_PL                 ; any group may be Q4_K in a layer
    jz      .mc_q4g
%if Q6_ON
    cmp     dword [rel g_gg_q6grp], 0   ; a GGUF file in fast mode: the groups that
    jne     .mc_q6pl                    ; are Q4_K somewhere (the others are per
    cmp     dword [rel g_gg_qkvmix], 0  ; layer for their Q6_K copies only)
    je      .mc_q4all
.mc_q6pl:
    or      r15d, [rel g_gg_q4any]
    jmp     .mc_q4g
.mc_q4all:
%endif
%if GH_ON
    test    qword [rel g_arch_flags], AF_RELU2 ; Nemotron-H (dim 3136, 2688): the groups
    jz      .mc_q4all2                  ; that are Q4_K somewhere
    or      r15d, [rel g_gg_q4any]
    jmp     .mc_q4g
.mc_q4all2:
%endif
    or      r15d, Q4C_ALL
.mc_q4g:
    test    r15d, Q4C_QKV | Q4C_GU
    jz      .mc_q4o
    test    r9d, edx
    jnz     .mc_ret
.mc_q4o:
    test    r15d, Q4C_O
    jz      .mc_q4d
    test    ebx, edx
    jnz     .mc_ret
.mc_q4d:
    test    r15d, Q4C_DOWN
    jz      .mc_q4e
    test    r10d, edx
    jnz     .mc_ret
.mc_q4e:
    test    ebp, 16
    jz      .mc_q4ok
    test    r9d, 63
    jnz     .mc_ret
.mc_q4ok:

    ; scale shift: v2, v3, v4 or the fp16 flag -> 4, else 3 (as model_init)
    mov     ecx, 3
    cmp     dword [rdi + HDR_VERSION], ASMBIN_VERSION_V2
    jae     .mc_sh4
    test    dword [rdi + HDR_FLAGS], HDR_FLAG_FP16_SCALES
    jz      .mc_sh
.mc_sh4:
    mov     ecx, 4
.mc_sh:
    ; one layer, same pointer walk as transformer_forward (every factor is at
    ; most MODEL_MAX_K + MODEL_MAX_K/8, so the sum stays below 2^34)
    MC_STRIDE r8, r9, Q4C_QKV           ; r8 = row_stride(dim) of q|k|v
    lea     rax, [r9 + r11]
    shl     rax, 3                      ; 4 norms: (2*dim + 2*head_dim) * 4
    ALIGN64 rax
    mov     rdx, rbx
    imul    rdx, r8
    add     rax, rdx                    ; q_proj
    ALIGN64 rax
    mov     rdx, r13
    imul    rdx, r8
    add     rax, rdx                    ; k_proj
    ALIGN64 rax
    add     rax, rdx                    ; v_proj
    ALIGN64 rax
    MC_STRIDE r8, rbx, Q4C_O
    mov     rdx, r8
    imul    rdx, r9
    add     rax, rdx                    ; o_proj [dim, q_dim]
    ALIGN64 rax
    MC_STRIDE r8, r9, Q4C_GU
    mov     rdx, r10
    imul    rdx, r8
    add     rax, rdx                    ; gate_proj
    ALIGN64 rax
    add     rax, rdx                    ; up_proj
    ALIGN64 rax
    MC_STRIDE r8, r10, Q4C_DOWN
    mov     rdx, r8
    imul    rdx, r9
    add     rax, rdx                    ; down_proj [dim, hidden_dim]
    test    ebp, Q4C_PL
    jz      .mc_nopl
    ALIGN64 rax
    add     rax, Q4_PL_TAIL             ; the layer's tail word
.mc_nopl:
    MC_STRIDE r8, r9, 16                ; r8 = row_stride(dim) of the embedding
%if ARCH_GG
    cmp     qword [rel g_gm_on], 0      ; Gemma 4: its own layer layout, checked
    jne     .mc_gm_stride               ; as gguf.asm lays it out
%endif
    cmp     rax, [rdi + HDR_LAYER_STRIDE]
    lea     rax, [rel me_stride]
    ja      .mc_ret
%if ARCH_GG
.mc_gm_stride:
%endif

    ; every section inside the file: off <= size && len <= size - off
    mov     r15, r14                    ; .mc_in bound = file size
    lea     rax, [rel me_range]
    xor     esi, esi
    mov     rdx, [rdi + HDR_OFF_LAYERS]
    call    .mc_in                      ; rcx = size - off_layers
    mov     rax, rcx
    xor     edx, edx
    div     r12                         ; room per layer (n_layers != 0)
    cmp     [rdi + HDR_LAYER_STRIDE], rax
    lea     rax, [rel me_range]
    ja      .mc_ret
    mov     esi, [rdi + HDR_VOCAB_SIZE]
    imul    rsi, r8                     ; vocab * row_stride(dim) < 2^32 * 2^16
    mov     rdx, [rdi + HDR_OFF_EMBED]
    call    .mc_in
    test    dword [rdi + HDR_FLAGS], HDR_FLAG_TIED_EMB
    jnz     .mc_no_lmh                  ; (untied implies not version 3)
    mov     rdx, [rdi + HDR_OFF_LM_HEAD] ; untied lm_head: the embedding's size
    call    .mc_in                      ; (rsi unchanged by .mc_in)
.mc_no_lmh:
    lea     rsi, [r9 * 4]
    mov     rdx, [rdi + HDR_OFF_FINAL_NORM]
    call    .mc_in

    ; Tokenizer section: its fixed header first, then the four tables the
    ; header points to (offsets relative to the section start), bounded by
    ; what is left of the file after the section start.
    lea     rax, [rel me_tokhdr]
    mov     esi, TOK_HEADER_BYTES
    mov     rdx, [rdi + HDR_OFF_TOKENIZER]
    call    .mc_in
    mov     r15, rcx                    ; .mc_in bound = size - off_tokenizer
    lea     r12, [rdi + rdx]            ; tok_base
    lea     rax, [rel me_tok]
    mov     esi, TOK_B2T_BYTES
    mov     rdx, [r12 + TOKH_OFF_B2T]
    call    .mc_in
    mov     esi, TOK_HT_BYTES
    mov     rdx, [r12 + TOKH_OFF_HT]
    call    .mc_in
    mov     ebx, [rdi + HDR_VOCAB_SIZE]
    lea     rsi, [rbx*4 + 4]            ; uint32 tok_offsets[vocab + 1]
    mov     rdx, [r12 + TOKH_OFF_OFFSETS]
    call    .mc_in
    lea     r13, [r12 + rdx]            ; tok_offsets
    xor     esi, esi
    mov     rdx, [r12 + TOKH_OFF_BYTES]
    call    .mc_in                      ; rcx = room for tok_bytes
    ; tok_offsets must not descend, and the last one (the length of
    ; tok_bytes) must fit: then every token's bytes lie inside the file
    lea     rax, [rel me_tokoffs]
    mov     edx, [r13]
    xor     esi, esi
.mc_offs:
    inc     rsi
    mov     r8d, [r13 + rsi*4]
    cmp     r8d, edx
    jb      .mc_ret
    mov     edx, r8d
    cmp     rsi, rbx
    jb      .mc_offs
    cmp     rdx, rcx
    ja      .mc_ret
    ; token ids stored in the tables: every byte's token and every merged
    ; token below vocab_size (they index the embedding and the offsets), and
    ; one empty merge slot at least, or a probe for an absent pair never ends
    lea     rax, [rel me_tokids]
    mov     rdx, [r12 + TOKH_OFF_B2T]
    lea     r13, [r12 + rdx]
    xor     esi, esi
.mc_b2t:
    mov     edx, [r13 + rsi*4]
    cmp     edx, -1                     ; a byte without a token (GGUF: dropped, tok_bpe_piece)
    je      .mc_b2t_next
    cmp     edx, ebx
    jae     .mc_ret
.mc_b2t_next:
    inc     esi
    cmp     esi, 256
    jb      .mc_b2t
    mov     rdx, [r12 + TOKH_OFF_HT]
    lea     r13, [r12 + rdx]
    mov     esi, MODEL_HT_MASK + 1
    xor     ecx, ecx                    ; empty slots
.mc_ht:
    cmp     dword [r13 + HT_RANK], HT_EMPTY_RANK
    jne     .mc_ht_used
    inc     ecx
    jmp     .mc_ht_next
.mc_ht_used:
    cmp     [r13 + HT_MERGED], ebx
    jae     .mc_ret
.mc_ht_next:
    add     r13, 16
    dec     esi
    jnz     .mc_ht
    test    ecx, ecx
    jz      .mc_ret
    xor     eax, eax
.mc_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; rdx = offset, rsi = length, r15 = bound, rax = error message. Returns with
; rcx = bound - offset if offset <= bound and length <= bound - offset;
; otherwise drops its return address and leaves model_check through .mc_ret
; with rax unchanged.
.mc_in:
    cmp     rdx, r15
    ja      .mc_out
    mov     rcx, r15
    sub     rcx, rdx
    cmp     rsi, rcx
    ja      .mc_out
    ret
.mc_out:
    add     rsp, 8
    jmp     .mc_ret

%endif
%ifdef QWEN35
%ifndef BARE_METAL
; ----------------------------------------------------------------------------
; const char *model_check(const void *base, uint64 size)        (.asmbin v3)
; rdi = mapped .asmbin (magic and version already checked), rsi = file size.
; Returns 0 if the engine supports the header's shape and every tensor of the
; layer table lies inside the file, else a NUL-terminated "error: ...\n" line
; (model_init then returns -5 and main prints it). Same checks, order and text
; as the v3 part of aarch64/transformer.s model_check. 64-bit arithmetic.
; Frame: [rsp + 0..95] byte length of slots 0..11 of a type 0 layer (0 = slot
; not used), [rsp + 96..191] the same for a type 1 layer, [rsp + 192..223]
; the Q4_0 length of slots 2..5 of a type 0 layer (HDR_FLAG2_EXT_QUANT),
; [rsp + 224..255] of a type 1 layer, [rsp + 256] 1 when dim, hidden_dim and
; q_dim are multiples of 64 (what Q4_0 slots need).
; ----------------------------------------------------------------------------
%define MC_FRAME 264
%define Q35_Q4_0 (FAST_Q8 && SSE2 == 0 && AVX1 == 0)   ; Q4_0 slots: the AVX2 Q4 kernels
model_check:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, MC_FRAME
    mov     r14, rsi                    ; file size

    lea     rax, [rel me_trunc]
    cmp     [rdi + HDR_FILE_SIZE], r14
    ja      .mc_ret
    mov     edx, [rdi + HDR_FLAGS]
    ; Output projection, as for v1/v2/v4: tied (off_lm_head 0), or an untied
    ; Q8_0 [vocab, dim] lm_head at off_lm_head, 64-byte aligned and past the
    ; 256-byte header (its extent is checked with the embedding's below)
    mov     rcx, [rdi + HDR_OFF_LM_HEAD]
    test    edx, HDR_FLAG_TIED_EMB
    jz      .mc_untied
    lea     rax, [rel me_tiedhead]
    test    rcx, rcx
    jnz     .mc_ret
    jmp     .mc_head
.mc_untied:
    lea     rax, [rel me_nohead]
    test    rcx, rcx
    jz      .mc_ret
    lea     rax, [rel me_lmhead]
    test    ecx, 63
    jnz     .mc_ret
    cmp     rcx, ASMBIN_V3_HEADER_BYTES
    jb      .mc_ret
.mc_head:
    lea     rax, [rel me_qknorm]
    test    edx, HDR_FLAG_QK_NORM
    jz      .mc_ret
    mov     ebp, 3                      ; scale shift: 3 fp32, 4 fp16
    test    edx, HDR_FLAG_FP16_SCALES
    jz      .mc_sh
    inc     ebp
.mc_sh:
    lea     rax, [rel me_ht]
    cmp     dword [rdi + HDR_HT_MASK], MODEL_HT_MASK
    jne     .mc_ret
    ; dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab, max_seq
    lea     rax, [rel me_zero]
    xor     ecx, ecx
.mc_zero:
    cmp     dword [rdi + HDR_DIM + rcx*4], 0
    je      .mc_ret
    inc     ecx
    cmp     ecx, 8
    jb      .mc_zero

    mov     r9d, [rdi + HDR_DIM]
    mov     r10d, [rdi + HDR_HIDDEN_DIM]
    mov     r11d, [rdi + HDR_HEAD_DIM]
    mov     r12d, [rdi + HDR_N_LAYERS]
    lea     rax, [rel me_layers]
    cmp     r12, MODEL_MAX_LAYERS
    ja      .mc_ret
    lea     rax, [rel me_mul32]
    test    r9d, 31
    jnz     .mc_ret
    test    r10d, 31
    jnz     .mc_ret
    lea     rax, [rel me_hd]
    test    r11d, 31
    jnz     .mc_ret
    mov     eax, [rdi + HDR_N_HEADS]
    xor     edx, edx
    div     dword [rdi + HDR_N_KV_HEADS]
    lea     rax, [rel me_gqa]
    test    edx, edx
    jnz     .mc_ret
    mov     ebx, [rdi + HDR_N_HEADS]
    imul    rbx, r11                    ; q_dim (64-bit)
    mov     r13d, [rdi + HDR_N_KV_HEADS]
    imul    r13, r11                    ; kv_dim
    lea     rax, [rel me_maxk]
    cmp     r9, MODEL_MAX_K
    ja      .mc_ret
    cmp     r10, MODEL_MAX_K
    ja      .mc_ret
    cmp     rbx, MODEL_MAX_K
    ja      .mc_ret
    ; rotary dims per head (0 = head_dim): whole 8-float steps of each half
    lea     rax, [rel me_rot]
    mov     edx, [rdi + HDR_ROT_DIM]
    test    edx, edx
    jnz     .mc_rot
    mov     edx, r11d
.mc_rot:
    test    edx, 15
    jnz     .mc_ret
    cmp     edx, r11d
    ja      .mc_ret
    ; EOS ids, sampling limit and the template ids (0 = Qwen3 id) inside the vocabulary
    lea     rax, [rel me_tokid]
    mov     edx, [rdi + HDR_VOCAB_SIZE]
    cmp     [rdi + HDR_EOS_1], edx
    jae     .mc_ret
    cmp     [rdi + HDR_EOS_2], edx
    jae     .mc_ret
    cmp     [rdi + HDR_ARGMAX_LIMIT], edx
    ja      .mc_ret
    xor     ecx, ecx
    lea     r8, [rel mc_tok_default]
.mc_tok:
    mov     esi, [rdi + HDR_TOK_ENDOFTEXT + rcx*4]
    test    esi, esi
    jnz     .mc_tok_cmp
    mov     esi, [r8 + rcx*4]
.mc_tok_cmp:
    cmp     esi, edx
    jae     .mc_ret
    inc     ecx
    cmp     ecx, 9
    jb      .mc_tok

    mov     ecx, ebp
    mov     r8, r9
    shr     r8, cl
    add     r8, r9                      ; r8 = row_stride(dim)

    ; layer table inside the file, then its layer types
    lea     rax, [rel me_range]
    mov     rdx, [rdi + HDR_OFF_LAYER_TABLE]
    imul    rsi, r12, DESC_STRIDE
    call    .mc_in_file
    mov     rsi, [rdi + HDR_OFF_LAYER_TABLE]
    add     rsi, rdi
    mov     rdx, r12
    xor     r15d, r15d                  ; number of DeltaNet layers
    lea     rax, [rel me_ltype]
.mc_type:
    mov     ecx, [rsi + DESC_TYPE]
    cmp     ecx, LAYER_TYPE_LINEAR_ATTN
    ja      .mc_ret
    add     r15, rcx
    add     rsi, DESC_STRIDE
    dec     rdx
    jnz     .mc_type

    ; slot lengths, type 0 at [rsp], type 1 at [rsp + 96]
    xor     ecx, ecx
.mc_clr:
    mov     qword [rsp + rcx*8], 0
    inc     ecx
    cmp     ecx, 24
    jb      .mc_clr
    lea     rax, [r9*4]                 ; 0 in_norm, 1 post_norm: dim floats
    mov     [rsp + 0], rax
    mov     [rsp + 8], rax
    mov     [rsp + 96 + 0], rax
    mov     [rsp + 96 + 8], rax
    lea     rax, [r10 + r10]            ; 4 W_gateup: 2*hidden rows of dim
    imul    rax, r8
    mov     [rsp + 32], rax
    mov     [rsp + 96 + 32], rax
    mov     ecx, ebp
    mov     rax, r10                    ; 5 W_down: dim rows of hidden
    shr     rax, cl
    add     rax, r10
    imul    rax, r9
    mov     [rsp + 40], rax
    mov     [rsp + 96 + 40], rax
    lea     rax, [rbx + r13*2]          ; type 0, 2 W_proj: q + k + v (+ gate) rows of dim
    test    dword [rdi + HDR_FLAGS2], HDR_FLAG2_ATTN_OUT_GATE
    jz      .mc_nogate
    add     rax, rbx
.mc_nogate:
    imul    rax, r8
    mov     [rsp + 16], rax
    mov     rax, rbx                    ; type 0, 3 W_out: dim rows of q_dim
    shr     rax, cl
    add     rax, rbx
    imul    rax, r9
    mov     [rsp + 24], rax
    lea     rax, [r11*4]                ; type 0, 6 q_norm, 7 k_norm: head_dim floats
    mov     [rsp + 48], rax
    mov     [rsp + 56], rax
    ; Q4_0 lengths (rows * (K/2 + K/16)) of slots 2..5, and whether every K is
    ; a multiple of 64
    mov     eax, r9d
    or      eax, r10d
    or      eax, ebx
    test    eax, 63
    setz    al
    movzx   eax, al
    mov     [rsp + 256], rax
    mov     rdx, r9
    shr     rdx, 1
    mov     rax, r9
    shr     rax, 4
    add     rdx, rax                    ; rdx = Q4_0 row of dim
    lea     rax, [r10 + r10]            ; 4 W_gateup
    imul    rax, rdx
    mov     [rsp + 192 + 16], rax
    mov     [rsp + 224 + 16], rax
    lea     rax, [rbx + r13*2]          ; type 0, 2 W_proj
    test    dword [rdi + HDR_FLAGS2], HDR_FLAG2_ATTN_OUT_GATE
    jz      .mc_nogate4
    add     rax, rbx
.mc_nogate4:
    imul    rax, rdx
    mov     [rsp + 192], rax
    mov     rax, r10                    ; 5 W_down: dim rows of hidden
    shr     rax, 1
    mov     rdx, r10
    shr     rdx, 4
    add     rax, rdx
    imul    rax, r9
    mov     [rsp + 192 + 24], rax
    mov     [rsp + 224 + 24], rax
    mov     rax, rbx                    ; type 0, 3 W_out: dim rows of q_dim
    shr     rax, 1
    mov     rdx, rbx
    shr     rdx, 4
    add     rax, rdx
    imul    rax, r9
    mov     [rsp + 192 + 8], rax

    test    r15, r15
    jz      .mc_layers
    ; DeltaNet shape the kernels implement: 1..64 value heads, a whole number of value heads
    ; per key head (each key head serves Hv / Hk consecutive value heads), Dk == Dv == 128,
    ; conv kernel 4
    lea     rax, [rel me_lin]
    mov     edx, [rdi + HDR_N_LIN_V_HEADS]
    test    edx, edx
    jz      .mc_ret
    cmp     edx, 64
    ja      .mc_ret
    mov     ebp, [rdi + HDR_N_LIN_K_HEADS]
    test    ebp, ebp
    jz      .mc_ret
    cmp     ebp, edx
    ja      .mc_ret
    mov     esi, edx
.mc_lin_mod:
    cmp     esi, ebp
    jb      .mc_lin_mod_done
    sub     esi, ebp
    jmp     .mc_lin_mod
.mc_lin_mod_done:
    test    esi, esi
    jnz     .mc_ret
    cmp     dword [rdi + HDR_LIN_K_DIM], 128
    jne     .mc_ret
    cmp     dword [rdi + HDR_LIN_V_DIM], 128
    jne     .mc_ret
    cmp     dword [rdi + HDR_CONV_K], 4
    jne     .mc_ret
    mov     rsi, rdx
    shl     rsi, 7                      ; val_dim = Hv * 128
    shl     rbp, 7                      ; key_dim = Hk * 128 (conv_dim = 2 * key_dim + val_dim)
    lea     rax, [rsi + rbp]
    add     rax, rax                    ; type 1, 2 W_proj: conv_dim + val_dim = 2 * (key_dim + val_dim) rows of dim
    imul    rax, r8
    mov     [rsp + 96 + 16], rax
    mov     rax, rsi                    ; type 1, 3 W_out: dim rows of val_dim
    shr     rax, cl
    add     rax, rsi
    imul    rax, r9
    mov     [rsp + 96 + 24], rax
    mov     rax, r9                     ; their Q4_0 lengths
    shr     rax, 1
    mov     r8, r9
    shr     r8, 4
    add     r8, rax                     ; Q4_0 row of dim
    lea     rax, [rsi + rbp]
    add     rax, rax
    imul    rax, r8
    mov     [rsp + 224], rax
    mov     rax, rsi
    shr     rax, 1
    mov     r8, rsi
    shr     r8, 4
    add     rax, r8
    imul    rax, r9
    mov     [rsp + 224 + 8], rax
    mov     r8, r9
    shr     r8, cl
    add     r8, r9                      ; r8 = row_stride(dim) again
    lea     rax, [rsi + rbp*2]          ; type 1, 6 conv_w: 4 taps * conv_dim floats
    shl     rax, 4
    mov     [rsp + 96 + 48], rax
    lea     rax, [rdx*4]                ; type 1, 7 negExpA, 8 dt_bias: Hv floats
    mov     [rsp + 96 + 56], rax
    mov     [rsp + 96 + 64], rax
    mov     qword [rsp + 96 + 72], 512  ; type 1, 9 gnorm_w: 128 floats
    mov     rax, rdx                    ; type 1, 10 W_b, 11 W_a: Hv rows of dim floats
    imul    rax, r9
    shl     rax, 2
    mov     [rsp + 96 + 80], rax
    mov     [rsp + 96 + 88], rax

.mc_layers:
    mov     r15, [rdi + HDR_OFF_LAYER_TABLE]
    add     r15, rdi                    ; descriptor
.mc_layer:
    mov     eax, [r15 + DESC_TYPE]
    lea     r11, [rax*4]
    lea     r11, [rsp + r11*8 + 192]    ; this type's Q4_0 lengths of slots 2..5
    imul    eax, eax, 96
    lea     rbx, [rsp + rax]            ; this type's slot lengths
    ; weight types: 0 without HDR_FLAG2_EXT_QUANT, else Q8_0 (0) or Q4_0 (1)
    ; on slots 2..5 with every K a multiple of 64; the layer's q35_lt entry
    ; gets 1 for its Q4_0 slots
    mov     edx, [r15 + DESC_QTYPES]
    test    edx, edx
    jz      .mc_qt_ok
    lea     rax, [rel me_qtype]
%if Q35_Q4_0
    test    dword [rdi + HDR_FLAGS2], HDR_FLAG2_EXT_QUANT
    jz      .mc_ret
    test    edx, ~0x550                 ; value 1 at bits 4, 6, 8, 10
    jnz     .mc_ret
    cmp     qword [rsp + 256], 0
    je      .mc_ret
    mov     ecx, [rdi + HDR_N_LAYERS]
    sub     rcx, r12
    imul    rcx, rcx, LT_SZ
    lea     rsi, [rel q35_lt]
    add     rcx, rsi
    shr     edx, 4                      ; slot 2's type in bits 0..1
    xor     esi, esi
.mc_qt:
    mov     eax, edx
    and     eax, 3
    mov     [rcx + LT_WT + rsi], al
    shr     edx, 2
    inc     esi
    cmp     esi, 4
    jb      .mc_qt
%else
    jmp     .mc_ret                     ; no Q4 kernels in this build
%endif
.mc_qt_ok:
    xor     r13d, r13d                  ; slot
.mc_slot:
    mov     rsi, [rbx + r13*8]
    test    rsi, rsi
    jz      .mc_slot_next
    mov     rdx, [r15 + DESC_OFFS + r13*8]
    lea     rax, [rel me_slot]
    test    rdx, rdx
    jz      .mc_ret
    lea     eax, [r13 - 2]
    cmp     eax, 3
    ja      .mc_slot_q8
    ; a matrix of a GGUF file's image with Q4_K rows or pieces (gguf.asm
    ; lays them out; their lengths are not the Q8_0 ones checked here)
    mov     ecx, [rdi + HDR_N_LAYERS]
    sub     rcx, r12
    imul    rcx, rcx, LT_SZ
    lea     rsi, [rel q35_lt]
    add     rcx, rsi
    cmp     byte [rcx + LT_WT + rax], 0
    jne     .mc_slot_q4
    test    eax, eax
    jnz     .mc_slot_q8
    cmp     dword [rcx + LT_NPC], 0
    jne     .mc_slot_next
.mc_slot_q8:
    mov     rsi, [rbx + r13*8]
    lea     rax, [rel me_range]
    call    .mc_in_file
    jmp     .mc_slot_next
.mc_slot_q4:
    ; an .asmbin's Q4_0 slot (DESC_QTYPES): its Q4_0 length; else a GGUF
    ; image's matrix
    lea     ecx, [rax*2 + 4]
    mov     esi, [r15 + DESC_QTYPES]
    shr     esi, cl
    test    esi, 3
    jz      .mc_slot_next
    mov     rsi, [r11 + rax*8]
    lea     rax, [rel me_range]
    call    .mc_in_file
.mc_slot_next:
    inc     r13d
    cmp     r13d, N_DESC_SLOTS
    jb      .mc_slot
    add     r15, DESC_STRIDE
    dec     r12
    jnz     .mc_layer

    lea     rax, [rel me_range]
    mov     esi, [rdi + HDR_VOCAB_SIZE]
    imul    rsi, r8                     ; vocab * row_stride(dim)
    mov     rdx, [rdi + HDR_OFF_EMBED]
    call    .mc_in_file
    test    dword [rdi + HDR_FLAGS], HDR_FLAG_TIED_EMB
    jnz     .mc_tied_v3
    mov     rdx, [rdi + HDR_OFF_LM_HEAD] ; untied lm_head: the embedding's size
    call    .mc_in_file
.mc_tied_v3:
    lea     rsi, [r9 * 4]
    mov     rdx, [rdi + HDR_OFF_FINAL_NORM]
    call    .mc_in_file

    mov     r15, r14                    ; .mc_in bound = file size
    ; Tokenizer section: its fixed header first, then the four tables the
    ; header points to (offsets relative to the section start), bounded by
    ; what is left of the file after the section start.
    lea     rax, [rel me_tokhdr]
    mov     esi, TOK_HEADER_BYTES
    mov     rdx, [rdi + HDR_OFF_TOKENIZER]
    call    .mc_in
    mov     r15, rcx                    ; .mc_in bound = size - off_tokenizer
    lea     r12, [rdi + rdx]            ; tok_base
    lea     rax, [rel me_tok]
    mov     esi, TOK_B2T_BYTES
    mov     rdx, [r12 + TOKH_OFF_B2T]
    call    .mc_in
    mov     esi, TOK_HT_BYTES
    mov     rdx, [r12 + TOKH_OFF_HT]
    call    .mc_in
    mov     ebx, [rdi + HDR_VOCAB_SIZE]
    lea     rsi, [rbx*4 + 4]            ; uint32 tok_offsets[vocab + 1]
    mov     rdx, [r12 + TOKH_OFF_OFFSETS]
    call    .mc_in
    lea     r13, [r12 + rdx]            ; tok_offsets
    xor     esi, esi
    mov     rdx, [r12 + TOKH_OFF_BYTES]
    call    .mc_in                      ; rcx = room for tok_bytes
    ; tok_offsets must not descend, and the last one (the length of
    ; tok_bytes) must fit: then every token's bytes lie inside the file
    lea     rax, [rel me_tokoffs]
    mov     edx, [r13]
    xor     esi, esi
.mc_offs:
    inc     rsi
    mov     r8d, [r13 + rsi*4]
    cmp     r8d, edx
    jb      .mc_ret
    mov     edx, r8d
    cmp     rsi, rbx
    jb      .mc_offs
    cmp     rdx, rcx
    ja      .mc_ret
    ; token ids stored in the tables: every byte's token and every merged
    ; token below vocab_size (they index the embedding and the offsets), and
    ; one empty merge slot at least, or a probe for an absent pair never ends
    lea     rax, [rel me_tokids]
    mov     rdx, [r12 + TOKH_OFF_B2T]
    lea     r13, [r12 + rdx]
    xor     esi, esi
.mc_b2t:
    mov     edx, [r13 + rsi*4]
    cmp     edx, -1                     ; a byte without a token (GGUF: dropped, tok_bpe_piece)
    je      .mc_b2t_next
    cmp     edx, ebx
    jae     .mc_ret
.mc_b2t_next:
    inc     esi
    cmp     esi, 256
    jb      .mc_b2t
    mov     rdx, [r12 + TOKH_OFF_HT]
    lea     r13, [r12 + rdx]
    mov     esi, MODEL_HT_MASK + 1
    xor     ecx, ecx                    ; empty slots
.mc_ht:
    cmp     dword [r13 + HT_RANK], HT_EMPTY_RANK
    jne     .mc_ht_used
    inc     ecx
    jmp     .mc_ht_next
.mc_ht_used:
    cmp     [r13 + HT_MERGED], ebx
    jae     .mc_ret
.mc_ht_next:
    add     r13, 16
    dec     esi
    jnz     .mc_ht
    test    ecx, ecx
    jz      .mc_ret
    xor     eax, eax
.mc_ret:
    add     rsp, MC_FRAME
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; rdx = offset, rsi = length, r14 = file size, rax = me_range. Returns if the
; range lies inside the file; otherwise drops its return address and leaves
; model_check through .mc_ret with rax = me_range. Clobbers rcx.
.mc_in_file:
    cmp     rdx, r14
    ja      .mc_out
    mov     rcx, r14
    sub     rcx, rdx
    cmp     rsi, rcx
    ja      .mc_out
    ret
.mc_out:
    add     rsp, 8
    jmp     .mc_ret

; rdx = offset, rsi = length, r15 = bound, rax = error message. Returns with
; rcx = bound - offset if the range lies inside the bound, otherwise leaves
; model_check as .mc_in_file does.
.mc_in:
    cmp     rdx, r15
    ja      .mc_out
    mov     rcx, r15
    sub     rcx, rdx
    cmp     rsi, rcx
    ja      .mc_out
    ret
%endif
%endif

; ----------------------------------------------------------------------------
; void model_free(void)
; Unmaps arena and .asmbin file cleanly.
; ----------------------------------------------------------------------------
model_free:
    push    rbx
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_ARENA_BASE]
    test    rdi, rdi
    jz      .unmap_model
%ifndef BARE_METAL
    mov     rax, [rbx + CTX_KV_TABLE]   ; Linux: the KV mapping (kv_reserve)
    mov     rdi, [rax]
    test    rdi, rdi
    jz      .no_kv
    mov     qword [rax], 0
    mov     qword [rbx + CTX_KV_NBLK], 0
    mov     rsi, [rbx + CTX_KV_V_OFF]
    shl     rsi, 1
    call    sys_munmap
.no_kv:
    mov     rdi, [rbx + CTX_ARENA_BASE]
%endif
    mov     rsi, [rbx + CTX_ARENA_SIZE]
    call    sys_munmap
.unmap_model:
    mov     rdi, [rbx + CTX_MMAP_BASE]
    test    rdi, rdi
    jz      .done
    mov     rsi, [rbx + CTX_MMAP_SIZE]
    call    sys_munmap
.done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Paged KV-cache block pool (bare metal).
;
; All contexts share one pool of fixed-size blocks (CTX_KV_BLOCK_BYTES each).
; Blocks are carved from the arena allocator on first use and recycled
; through an intrusive free list (the first qword of a free block links to
; the next one). The arena allocator never frees, so blocks returned by
; kv_trim are kept on the free list for any context to reuse.
;
; Like a kernel handing out pages, recycled blocks are zeroed before reuse so
; one session can never observe another session's KV data. (Fresh arena
; memory is already zeroed by sys_mmap_anon.)
;
; NOT thread-safe: call only from the main thread while no forward pass runs.
; ----------------------------------------------------------------------------
%ifdef BARE_METAL

; int64 kv_reserve(uint64 n_tokens) -> 0 on success, -1 if the pool is empty.
; Maps blocks into g_ctx's table until positions [0, n_tokens) are backed.
; Callers must cover every position a forward pass will write before it runs
; (for a batched prefill: the whole chunk, not just its first token).
; n_tokens is clamped to max_seq. On failure, blocks mapped so far are kept.
kv_reserve:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel g_ctx]
    mov     rax, [rbx + CTX_MAX_SEQ]
    cmp     rdi, rax
    jbe     .n_ok
    mov     rdi, rax
.n_ok:
    lea     r12, [rdi + KV_BLOCK_MASK]
    shr     r12, KV_BLOCK_SHIFT          ; blocks needed
.lp:
    mov     r13, [rbx + CTX_KV_NBLK]
    cmp     r13, r12
    jae     .ok
    mov     rax, [rel g_kv_free_head]
    test    rax, rax
    jz      .fresh
    ; Pop from the free list and scrub the previous owner's data.
    mov     rdx, [rax]
    mov     [rel g_kv_free_head], rdx
    dec     qword [rel g_kv_free_blocks]
    mov     rdx, rax                     ; keep block ptr
    mov     rdi, rax
    mov     rcx, [rbx + CTX_KV_BLOCK_BYTES]
    shr     rcx, 3
    xor     eax, eax
    cld
    rep stosq
    mov     rax, rdx
    jmp     .map
.fresh:
    mov     rdi, [rbx + CTX_KV_BLOCK_BYTES]
    call    sys_mmap_anon
    test    rax, rax
    js      .oom
    inc     qword [rel g_kv_pool_blocks]
.map:
    mov     rcx, [rbx + CTX_KV_TABLE]
    mov     [rcx + r13*8], rax
    inc     qword [rbx + CTX_KV_NBLK]
    jmp     .lp
.ok:
    xor     eax, eax
    jmp     .ret
.oom:
    mov     rax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; void kv_trim(uint64 n_tokens)
; Unmaps g_ctx's blocks beyond those needed for positions [0, n_tokens) and
; returns them to the shared free list.
kv_trim:
    lea     rdx, [rel g_ctx]
    lea     r8, [rdi + KV_BLOCK_MASK]
    shr     r8, KV_BLOCK_SHIFT           ; blocks to keep
    mov     r9, [rdx + CTX_KV_TABLE]
.lp:
    mov     rcx, [rdx + CTX_KV_NBLK]
    cmp     rcx, r8
    jbe     .done
    dec     rcx
    mov     [rdx + CTX_KV_NBLK], rcx
    mov     rax, [r9 + rcx*8]
    mov     qword [r9 + rcx*8], 0
    mov     rcx, [rel g_kv_free_head]
    mov     [rax], rcx
    mov     [rel g_kv_free_head], rax
    inc     qword [rel g_kv_free_blocks]
    jmp     .lp
.done:
    ret
%else
; ----------------------------------------------------------------------------
; Paged KV-cache on Linux.
;
; Linux has virtual memory, so each block table (g_ctx's, and one per worker
; slot) gets one anonymous mapping for the whole context, laid out
; [K|V][layer][kv_head][pos][head_dim] f32. Entry i of the table points at
; position i * KV_BLOCK_TOKENS of the first strip, and the usual in-block
; offsets (layer_off, kv_h * CTX_KV_HEAD_BYTES, CTX_KV_V_OFF) reach every
; other strip, so the code that walks the table is the same as on bare metal
; while each head's positions stay contiguous across blocks. The kernel backs
; pages on first write, so memory still grows with the conversation; kv_trim
; and kv_discard hand it back. The table keeps every entry once mapped
; (entry 0 is the mapping's address); CTX_KV_NBLK counts the blocks in use.
; ----------------------------------------------------------------------------

; int64 kv_reserve(uint64 n_tokens) -> 0 on success, -1 if the mapping fails.
; Maps blocks into g_ctx's table until positions [0, n_tokens) are backed.
; n_tokens is clamped to max_seq.
kv_reserve:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     rax, [rbx + CTX_MAX_SEQ]
    cmp     rdi, rax
    jbe     .n_ok
    mov     rdi, rax
.n_ok:
    lea     r12, [rdi + KV_BLOCK_MASK]
    shr     r12, KV_BLOCK_SHIFT          ; blocks needed
    mov     rdx, [rbx + CTX_KV_TABLE]
    cmp     qword [rdx], 0
    jne     .mapped
    mov     rdi, [rbx + CTX_KV_V_OFF]
    shl     rdi, 1                       ; K and V of the whole context
    call    sys_mmap_anon
    test    rax, rax
    js      .oom
    mov     rcx, [rbx + CTX_KV_MAX_BLOCKS]
    add     [rel g_kv_pool_blocks], rcx
    mov     rdx, [rbx + CTX_KV_TABLE]
    mov     r8, [rel g_kv_rb]
    shl     r8, KV_BLOCK_SHIFT           ; bytes of one block inside a strip
    xor     ecx, ecx
.fill:
    mov     [rdx + rcx*8], rax
    add     rax, r8
    inc     rcx
    cmp     rcx, [rbx + CTX_KV_MAX_BLOCKS]
    jb      .fill
.mapped:
    cmp     [rbx + CTX_KV_NBLK], r12
    jae     .ok
    mov     [rbx + CTX_KV_NBLK], r12
.ok:
    xor     eax, eax
    jmp     .ret
.oom:
    mov     rax, -1
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; void kv_trim(uint64 n_tokens)
; Unmaps g_ctx's blocks beyond those needed for positions [0, n_tokens) and
; returns their memory to the kernel (it reads back as zeros).
kv_trim:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    lea     r12, [rdi + KV_BLOCK_MASK]
    shr     r12, KV_BLOCK_SHIFT          ; blocks to keep
    mov     rsi, [rbx + CTX_KV_NBLK]
    cmp     rsi, r12
    jbe     .done
    mov     rdi, [rbx + CTX_KV_TABLE]
    mov     rdx, r12
    call    kv_discard
    mov     [rbx + CTX_KV_NBLK], r12
.done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; void kv_discard(uint64 *table, uint64 n_blocks, uint64 first_block)
; rdi = block table, rsi = end block, rdx = first block. Gives the pages
; behind blocks [first_block, n_blocks) of every strip of that table's
; mapping back to the kernel (madvise MADV_DONTNEED: they read back as
; zeros); the mapping and the table stay as they are.
kv_discard:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    cmp     rsi, rdx
    jbe     .done
    mov     rbp, [rdi]                   ; the mapping
    test    rbp, rbp
    jz      .done
    mov     rax, [rel g_kv_rb]
    shl     rax, KV_BLOCK_SHIFT          ; bytes of one block inside a strip
    mov     r14, rsi
    sub     r14, rdx
    imul    r14, rax                     ; bytes per strip
    mov     r15, [rbx + CTX_KV_V_OFF]
    shl     r15, 1
    add     r15, rbp                     ; end of the mapping
    imul    rax, rdx
    add     rbp, rax                     ; first byte of strip 0
    mov     r12, [rbx + CTX_KV_HEAD_BYTES]
.strip:
    cmp     rbp, r15
    jae     .done
    mov     rdi, rbp
    mov     rsi, r14
    mov     edx, MADV_DONTNEED
    mov     eax, SYS_madvise
    syscall
    add     rbp, r12
    jmp     .strip
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
; rdi = token_id, rsi = pos, rdx = compute_logits (0 during non-final prefill)
; compute_logits = 2 stops after the final RMSNorm and leaves the normed
; vector in buf_x
; ----------------------------------------------------------------------------
transformer_forward:
%if ARCH_GG
    cmp     qword [rel g_gm_on], 0      ; Gemma 4 (gemma.inc), gpt-oss (2: gptoss.inc)
    je      .not_own
    cmp     qword [rel g_gm_on], 2
    je      gptoss_forward
    jmp     gemma_forward
.not_own:
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
%ifdef QWEN35
    ; 6 pushes (48) + 264 + 8 (ret) = 320 -> 16B aligned
    sub     rsp, 264
%else
    ; Reserve 128 bytes of stack locals (6 pushes=48 + 128 + 8(ret)=184 -> use 136 for 16B align!)
    sub     rsp, 136
%endif
    ; Stack locals:
    ;   [rsp + 0]  = pos
    ;   [rsp + 8]  = compute_logits
    ;   [rsp + 16] = layer_idx l
%ifdef QWEN35
    ;   [rsp + 24] = full-attention layer ordinal (KV cache index)
    ;   [rsp + 32] = DeltaNet layer ordinal (state index)
    ;   [rsp + 40] = current layer type
%else
    ;   [rsp + 24] = p_in_norm
    ;   [rsp + 32] = p_q_norm
    ;   [rsp + 40] = p_k_norm
    ;   [rsp + 48] = p_post_norm
    ;   [rsp + 56] = p_q_proj
    ;   [rsp + 64] = p_k_proj
    ;   [rsp + 72] = p_v_proj
    ;   [rsp + 80] = p_o_proj
    ;   [rsp + 88] = p_gate_proj
    ;   [rsp + 96] = p_up_proj
    ;   [rsp + 104]= p_down_proj
%endif
    ;   [rsp + 112]= att_scale (float32)
    ;   [rsp + 116]= gqa_ratio (uint32)
%ifdef QWEN35
    ;   [rsp + 120]= layer_off (full_ord * kv_layer_bytes, offset inside a KV block)
    ;   [rsp + 128]= token id (for taps)
    ;   [rsp + SLOT(i)] = absolute pointer of descriptor slot i (0..11), see constants.inc DSLOT_*
%define SLOT(i) (136 + 8*(i))
%else
    ;   [rsp + 120]= layer_off (l * kv_layer_bytes, offset inside a KV block)
%endif

    mov     [rsp + 0], rsi              ; pos
    mov     [rsp + 8], rdx              ; compute_logits
%ifdef QWEN35
    mov     [rsp + 128], rdi            ; token
%endif
    lea     rbx, [rel g_ctx]
%if GH_ON
    cmp     qword [rel g_gh_on], 0      ; Granite 4.0-H: the Mamba-2 state (granite.inc)
    je      .no_gh
    call    gh_begin
.no_gh:
%endif

%ifdef QWEN35
    ; Start of a sequence: clear the DeltaNet state + conv history (covers /clear, ctx-full, bench)
    test    rsi, rsi
    jnz     .no_state_zero
    mov     rcx, [rbx + CTX_DN_ZERO_BYTES]
    shr     rcx, 3
    jz      .no_state_zero
    cld
    mov     rdi, [rbx + CTX_BUF_DN_STATE]
    xor     eax, eax
    rep stosq
    mov     rdi, [rsp + 128]
.no_state_zero:

%endif
    ; Precompute att_scale = 1.0f / sqrt(head_dim) (or the file's: Granite)
    ; and gqa_ratio = n_heads / n_kv_heads
    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + 112], xmm1
%if ARCH_GG
    mov     eax, [rel g_arch_attsc]
    test    eax, eax
    jz      .att_sc
    mov     [rsp + 112], eax
.att_sc:
%endif

    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 116], eax

    ; 1. Embedding lookup: dequantize row token_id of embed_tokens into buf_x
    ;    emb_row_stride = (dim >> q4_embed) + (dim >> scale_shift)
    mov     rax, [rbx + CTX_DIM]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
%ifdef QWEN35
    add     rdx, rax                    ; emb_row_stride = dim + (dim >> scale_shift)
%else
    mov     ecx, [rbx + CTX_Q4_EMBED]
    mov     r8, rax
    shr     r8, cl
    add     rdx, r8
%endif
%if Q6_ON
    cmp     dword [rel g_gg_embq6], 0
    je      .emb_nq6
    mov     rdx, rax                    ; fast mode, Q6_K rows: dim / 256 * 210 bytes
    shr     rdx, 8
    imul    rdx, rdx, 210
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, rax
    call    q6_dequant_row              ; exact mode's values (its Q8_0 row)
    jmp     .emb_done
.emb_nq6:
%endif
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, rax                    ; dim
%if Q4_ON
    test    ecx, ecx
    jz      .emb_q8
    call    dequant_row_q4_0
    jmp     .emb_done
.emb_q8:
%endif
    call    dequant_row_q8_0
%ifdef QWEN35
    TAP_CALL -1
%endif
.emb_done:
%if ARCH_GG
    mov     rdi, [rbx + CTX_BUF_X]      ; Granite: times its embedding scale (arch.asm)
    call    arch_emb
%endif

%ifdef QWEN35
    ; 2. Compute RoPE cos/sin tables ONCE for this position (reused by all layers!)
%else
    ; 2. Compute RoPE cos/sin tables ONCE for this position (reused by all 28 layers!)
%endif
    mov     rdi, [rbx + CTX_BUF_COS]
    mov     rsi, [rbx + CTX_BUF_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
%ifdef QWEN35
    mov     rcx, [rbx + CTX_ROT_DIM]
    shr     rcx, 1                      ; half_dim of the rotary part
%else
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1                      ; half_dim
%endif
    mov     r8,  [rsp + 0]              ; pos
%if ARCH_GG
    call    arch_rope_cs                ; compute_rope_cs, phi3's attn_factor (arch.asm)
%else
    call    compute_rope_cs
%endif

    ; 3. Transformer Layer Loop (l = 0 .. n_layers - 1)
    mov     qword [rsp + 16], 0
%ifdef QWEN35
    mov     qword [rsp + 24], 0
    mov     qword [rsp + 32], 0
%endif

.layer_lp:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done

%ifdef QWEN35
    ; Load the layer's tensor pointers from its v3 descriptor (absolute = file base + offset)
    mov     [rel q35_l], rax
    imul    rax, rax, DESC_STRIDE
    add     rax, [rbx + CTX_LAYER_TABLE]
    mov     rdx, [rbx + CTX_MMAP_BASE]
    mov     ecx, [rax + DESC_TYPE]
    mov     [rsp + 40], rcx
%assign i 0
%rep N_DESC_SLOTS
    mov     rcx, [rax + DESC_OFFS + 8*i]
    add     rcx, rdx
    mov     [rsp + SLOT(i)], rcx
%assign i i+1
%endrep
%else
    LAYER_PTRS

%endif
    ; --- 3a. Input RMSNorm: buf_xb = rmsnorm(buf_x, in_norm) ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
%ifdef QWEN35
    mov     rdx, [rsp + SLOT(0)]
%else
    mov     rdx, [rsp + 24]
%endif
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

%if GH_ON
    cmp     qword [rel g_gh_on], 0      ; Granite 4.0-H: a Mamba-2 layer's mixer
    je      .gh_attn                    ; (granite.inc) in place of attention
    mov     rax, [rsp + 16]
    imul    rax, rax, GHL_SZ
    add     rax, [rel g_gh_lt]
    cmp     byte [rax + GHL_TYPE], LAYER_TYPE_MAMBA2
    jne     .gh_attn
    mov     rdi, rax
    call    gh_mamba
    jmp     .gh_resid
.gh_attn:
%endif
%ifdef QWEN35
    cmp     qword [rsp + 40], LAYER_TYPE_LINEAR_ATTN
    jne     .full_attn
    ; --- Gated DeltaNet mixer: BUF_XB (normed) -> BUF_XB (out_proj result) ---
    lea     rdi, [rsp + SLOT(0)]
    mov     rsi, [rsp + 32]
    call    deltanet_layer
    inc     qword [rsp + 32]
    jmp     .attn_residual

.full_attn:
    ; --- 3b. Fused Q + K + V (+ output gate) projection in ONE parallel matmul ---
    mov     rdi, [rsp + SLOT(2)]        ; W_proj rows [q | k | v | gate?]
%else
    ; --- 3b. Fused Q + K + V projection in ONE parallel matmul (zero padding between q/k/v!) ---
    SET_WQ4 Q4C_QKV
    mov     rdi, [rsp + 56]             ; q_proj (contiguous with k_proj, v_proj)
%endif
    mov     rsi, [rbx + CTX_BUF_XB]
%ifdef QWEN35
    mov     rdx, [rbx + CTX_BUF_Q]      ; buf_q (contiguous with buf_k, buf_v, gate)
%else
    mov     rdx, [rbx + CTX_BUF_Q]      ; buf_q (contiguous with buf_k, buf_v)
%endif
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
%ifdef QWEN35
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_GATE_DIM]   ; M = q_dim + 2*kv_dim (+ q_dim if output gate)
%else
    add     rcx, [rbx + CTX_KV_DIM]     ; M = q_dim + 2*kv_dim (4096)
%endif
    mov     r8,  [rbx + CTX_DIM]        ; K = dim (1024)
%ifdef QWEN35
    mov     r9d, 2
    call    q35_mm
%else
    call    tp_matmul_q8_0
%endif

%if ARCH_GG
    ; Llama 3, Qwen2 (GGUF): no QK-Norm; biases, RoPE of the family (arch.asm)
    cmp     qword [rel g_arch_flags], 0
    je      .qk_qwen3
    mov     rdi, [rbx + CTX_BUF_Q]      ; (k, v follow)
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, [rsp + 16]             ; l
    call    arch_qk
    jmp     .kv_store
.qk_qwen3:
%endif
    ; --- 3c. Qwen3 QK-Norm (RMSNorm per head over head_dim, in-place) ---
    mov     r12, [rbx + CTX_BUF_Q]
    mov     r13, [rbx + CTX_N_HEADS]
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes
.qnorm_lp:
    mov     rdi, r12
    mov     rsi, r12
%ifdef QWEN35
    mov     rdx, [rsp + SLOT(6)]        ; q_norm
%else
    mov     rdx, [rsp + 32]             ; q_norm
%endif
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .qnorm_lp

    mov     r12, [rbx + CTX_BUF_K]
    mov     r13, [rbx + CTX_N_KV_HEADS]
.knorm_lp:
    mov     rdi, r12
    mov     rsi, r12
%ifdef QWEN35
    mov     rdx, [rsp + SLOT(7)]        ; k_norm
%else
    mov     rdx, [rsp + 40]             ; k_norm
%endif
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .knorm_lp

%ifdef QWEN35
    ; --- 3d. Split-half RoPE on the first rot_dim dims of every Q and K head ---
%else
    ; --- 3d. Split-half RoPE on Q and K ---
%endif
    mov     rdi, [rbx + CTX_BUF_Q]
%ifndef QWEN35
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
%endif
    mov     rcx, [rbx + CTX_N_HEADS]
%ifdef QWEN35
    call    rope_heads
%else
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

%endif
    mov     rdi, [rbx + CTX_BUF_K]
%ifndef QWEN35
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
%endif
    mov     rcx, [rbx + CTX_N_KV_HEADS]
%ifdef QWEN35
    call    rope_heads
%else
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2
%endif

    ; --- 3e. Store K, V into the paged cache ---
.kv_store:
    ; layer_off = l * kv_layer_bytes (offset inside every block); stored in
    ; [rsp + 120] and passed to attention, which walks the block table itself.
%ifdef QWEN35
    ; Qwen3.5: l is the full-attention layer ordinal (DeltaNet layers have no KV).
    mov     rax, [rsp + 24]             ; full-attention layer ordinal
    inc     qword [rsp + 24]
%else
    mov     rax, [rsp + 16]             ; l
%endif
    imul    rax, [rbx + CTX_KV_LAYER_BYTES]
    mov     [rsp + 120], rax

    ; dst = table[pos >> SHIFT] + layer_off + (pos & MASK) * row_bytes
    mov     r14, [rel g_kv_rb]          ; cached row bytes (512; 256 with --kv f16)
    mov     r15, [rbx + CTX_KV_HEAD_BYTES] ; per-kv-head stride inside a block
    mov     rcx, [rsp + 0]              ; pos
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     rdi, [rbx + CTX_KV_TABLE]
    mov     rdi, [rdi + rdx*8]          ; physical block
    add     rdi, rax
    and     ecx, KV_BLOCK_MASK
    imul    rcx, r14
    add     rdi, rcx                    ; K dst for kv_h = 0
    mov     rdx, rdi
    add     rdx, [rbx + CTX_KV_V_OFF]   ; V dst for kv_h = 0
    mov     rsi, [rbx + CTX_BUF_K]
    mov     r8,  [rbx + CTX_BUF_V]
    mov     r12, [rbx + CTX_N_KV_HEADS]
%if SSE2 == 0
    cmp     dword [rel g_kv_f16], 0
    je      .kv_head_lp
%if AVX1 == 0
    cmp     dword [rel g_kv_f16], 2
    je      .kvq_head_lp
%endif
    ; --kv f16: each value rounded to the nearest 16-bit float, ties to even
.kvh_head_lp:
    xor     r9d, r9d
.kvh_lp:
    vmovups ymm0, [rsi + r9*2]
    vmovups ymm1, [r8 + r9*2]
    vcvtps2ph [rdi + r9], ymm0, 0
    vcvtps2ph [rdx + r9], ymm1, 0
    add     r9, 16
    cmp     r9, r14
    jb      .kvh_lp
    lea     rsi, [rsi + r14*2]
    lea     r8,  [r8 + r14*2]
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kvh_head_lp
    jmp     .kv_stored
%if AVX1 == 0
    ; --kv q8: each head's K and V row as llama.cpp's q8_0 (kvq_row)
.kvq_head_lp:
    mov     r10, rsi
    mov     r11, rdi
    call    kvq_row
    mov     r10, r8
    mov     r11, rdx
    call    kvq_row
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    add     rsi, rax
    add     r8, rax
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kvq_head_lp
    jmp     .kv_stored
%endif
%endif
.kv_head_lp:
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, r14
    jae     .kv_head_next
%if SSE2
    movups  xmm0, [rsi + r9]
    movups  xmm2, [rsi + r9 + 16]
    movups  xmm1, [r8 + r9]
    movups  xmm3, [r8 + r9 + 16]
    movups  [rdi + r9], xmm0
    movups  [rdi + r9 + 16], xmm2
    movups  [rdx + r9], xmm1
    movups  [rdx + r9 + 16], xmm3
%else
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
%endif
    add     r9, 32
    jmp     .kv_copy_lp
.kv_head_next:
    add     rsi, r14
    add     r8,  r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kv_head_lp
.kv_stored:

%if FAST_Q8
    ; --- 3f. Parallel GQA Attention over heads h = 0 .. n_heads - 1 ---
    mov     rdi, [rsp + 120]            ; layer_off
    mov     rsi, [rsp + 0]              ; pos
    mov     edx, [rsp + 116]            ; gqa_ratio (upper 32 bits)
    shl     rdx, 32
    mov     eax, [rsp + 112]            ; att_scale float32 bits (lower 32 bits)
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
%if SSE2 == 0
    ; an even GQA ratio: each item is two query heads of one KV head
    mov     eax, [rsp + 116]
    not     eax
    and     eax, 1                      ; 1: pairs
    mov     [rel ga_pair], rax
    jz      .ga_single
    shr     rcx, 1
.ga_single:
%ifdef QWEN35
%if Q35B
    cmp     dword [rel q35b_on], 0
    je      .ga_one
    ; a prompt chunk: the tokens park here once their K and V are stored;
    ; then one job runs the items of every token (q35b_att_run): the same
    ; items, so the same bytes
    mov     [rel q35b_alo], rdi
    mov     [rel q35b_apk], rdx
    mov     [rel q35b_aun], rcx
    mov     rax, [rel q35b_cur]
    lea     r8, [rel q35b_apos]
    mov     [r8 + rax*8], rsi
    mov     edi, Q35B_JATT
    call    q35b_jpark
    jmp     .ga_done
.ga_one:
%endif
%endif
    call    ga_attend
.ga_done:
    mov     qword [rel ga_pair], 0
%else
    call    tp_gqa_attn
%endif
%else
    ; --- 3f. GQA Attention over all heads h = 0 .. n_heads - 1 ---
    xor     r12d, r12d                  ; h = 0
.head_lp:
    cmp     r12, [rbx + CTX_N_HEADS]
    jae     .att_done

    ; kv_h = h / gqa_ratio; r13 = offset of this (layer, kv_h) inside a block
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 116]           ; eax = kv_h
    imul    rax, [rbx + CTX_KV_HEAD_BYTES]
    add     rax, [rsp + 120]            ; + layer_off
    mov     r13, rax

    ; q_head = buf_q + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax                    ; r14 = q_head

    ; Compute attention scores[0..pos]: dot(q_head, K[t]) * att_scale.
    ; Tokens of one head are contiguous inside a block; at every block
    ; boundary the next physical block is looked up in the block table.
    mov     rbp, [rbx + CTX_HEAD_DIM]
    shl     rbp, 2                      ; step per timestep t = head_bytes

    xor     ecx, ecx                    ; t = 0
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.score_lp:
    cmp     rcx, [rsp + 0]
    ja      .scores_done
    test    ecx, KV_BLOCK_MASK
    jnz     .score_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx*8]
    add     r15, r13                    ; K ptr for first token of this block
.score_same_blk:
    push    rcx
    push    r11                         ; 2 pushes -> 16B aligned
    mov     rdi, r14                    ; q_head
    mov     rsi, r15                    ; k_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_avx2                ; xmm0 = dot
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 112]     ; * att_scale
    vmovss  [r11 + rcx*4], xmm0
    add     r15, rbp
    inc     rcx
    jmp     .score_lp

.scores_done:
    ; Softmax scores[0..pos] (length = pos + 1)
    mov     rdi, [rbx + CTX_BUF_ATT_SCR]
    mov     rsi, [rsp + 0]
    inc     rsi
    call    softmax_avx2

    ; Zero att_head = buf_att_out + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax                    ; r14 = att_head

    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
%if SSE2
    xorps   xmm0, xmm0
%else
    vxorps  ymm0, ymm0, ymm0
%endif
    xor     eax, eax
.zero_att:
    cmp     rax, rcx
    jae     .val_accum
%if SSE2
    movups  [r14 + rax], xmm0
    movups  [r14 + rax + 16], xmm0
%else
    vmovups [r14 + rax], ymm0
%endif
    add     rax, 32
    jmp     .zero_att

.val_accum:
    ; Weighted sum of V vectors: att_head += probs[t] * V[t]
    xor     ecx, ecx
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.val_lp:
    cmp     rcx, [rsp + 0]
    ja      .head_next
    test    ecx, KV_BLOCK_MASK
    jnz     .val_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx*8]
    add     r15, r13
    add     r15, [rbx + CTX_KV_V_OFF]   ; V ptr for first token of this block
.val_same_blk:
    vmovss  xmm0, [r11 + rcx*4]         ; prob[t]
    push    rcx
    push    r11
    mov     rdi, r14                    ; att_head
    mov     rsi, r15                    ; v_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_avx2
    pop     r11
    pop     rcx
    add     r15, rbp
    inc     rcx
    jmp     .val_lp

.head_next:
    inc     r12
    jmp     .head_lp
%endif

.att_done:
%ifdef QWEN35
    ; --- 3f'. Output gate (Qwen3.5): att_out *= sigmoid(gate), gate rows follow v in the proj region ---
    cmp     qword [rbx + CTX_GATE_DIM], 0
    je      .no_out_gate
    mov     rdi, [rbx + CTX_BUF_ATT_OUT]
    mov     rsi, [rbx + CTX_KV_DIM]
    shl     rsi, 2
    add     rsi, [rbx + CTX_BUF_V]
    mov     rdx, [rbx + CTX_Q_DIM]
    call    sigmoid_mul_avx2
.no_out_gate:
%endif
    ; --- 3g. Output projection + residual: buf_x += o_proj @ buf_att_out ---
%ifdef QWEN35
    mov     rdi, [rsp + SLOT(3)]        ; o_proj
%else
    SET_WQ4 Q4C_O
    mov     rdi, [rsp + 80]             ; o_proj
%endif
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_Q_DIM]
%ifdef QWEN35
    mov     r9d, 3
    call    q35_mm
%else
    call    tp_matmul_q8_0
%endif

%ifdef QWEN35
.attn_residual:
%endif
%if GH_ON
.gh_resid:
%endif
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
%if GH_ON
    cmp     qword [rel g_gh_on], 0      ; Nemotron-H: a mixer with no FFN block
    je      .gh_ffn
    mov     rax, [rsp + 16]
    imul    rax, rax, GHL_SZ
    add     rax, [rel g_gh_lt]
    cmp     byte [rax + GHL_NOFFN], 0
    jne     .gh_next_layer
.gh_ffn:
%endif

    ; --- 3h. Post-attention RMSNorm + SwiGLU MLP + residual ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
%ifdef QWEN35
    mov     rdx, [rsp + SLOT(1)]        ; post_norm
%else
    mov     rdx, [rsp + 48]             ; post_norm
%endif
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

%ifdef QWEN35
%ifndef BARE_METAL
    cmp     dword [rel q35_moe_e], 0    ; a mixture of experts (moe.inc): buf_xb = its output
    je      .ffn_dense
    mov     rdi, [rsp + 16]
    call    moe_ffn
    jmp     .ffn_residual
.ffn_dense:
%endif
%endif
    ; Fused gate_proj + up_proj in ONE parallel matmul (contiguous in weights & arena!)
%ifdef QWEN35
    mov     rdi, [rsp + SLOT(4)]        ; gate_proj (contiguous with up_proj)
%else
    SET_WQ4 Q4C_GU
    mov     rdi, [rsp + 88]             ; gate_proj (contiguous with up_proj)
%endif
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_GATE]   ; buf_gate (contiguous with buf_up)
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx                    ; M = 2 * hidden_dim (6144)
    mov     r8,  [rbx + CTX_DIM]        ; K = dim (1024)
%if GH_ON
    test    qword [rel g_arch_flags], AF_RELU2 ; Nemotron-H: up only (in gate's place),
    jz      .gu_mm                      ; then relu(x)^2
    shr     rcx, 1
    call    tp_matmul_q8_0
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    call    relu2_f32
    jmp     .swiglu_done
.gu_mm:
%endif
%ifdef QWEN35
    mov     r9d, 4
    call    q35_mm
%else
    call    tp_matmul_q8_0
%endif

    ; SwiGLU: buf_gate = silu(buf_gate) * buf_up
%if Q35B
    cmp     dword [rel q35b_on], 0
    jne     .swiglu_done                ; a prompt chunk: q35b_mm_run did it for every token
%endif
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rsi, [rbx + CTX_BUF_UP]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    silu_mul_avx2
.swiglu_done:

    ; down_proj + residual
%ifdef QWEN35
    mov     rdi, [rsp + SLOT(5)]        ; down_proj
%else
    SET_WQ4 Q4C_DOWN
    mov     rdi, [rsp + 104]            ; down_proj
%endif
    mov     rsi, [rbx + CTX_BUF_GATE]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_HIDDEN_DIM]
%ifdef QWEN35
    mov     r9d, 5
    call    q35_mm
%else
    call    tp_matmul_q8_0
%endif

%ifdef QWEN35
.ffn_residual:
%endif
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2

%if GH_ON
.gh_next_layer:
%endif
%ifdef QWEN35
    TAP_CALL [rsp + 16]
%endif
    inc     qword [rsp + 16]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 8], 0
    je      .done

    ; 4. Final RMSNorm + tied LM-head projection -> buf_logits
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
%ifdef QWEN35
    TAP_CALL -2
%endif

    ; compute_logits = 2: the caller reads the final-norm vector in buf_x
    ; (worker POINT request); no LM head
    cmp     qword [rsp + 8], 2
    je      .done

%if Q4_ON
    mov     edi, [rbx + CTX_Q4_EMBED]   ; LM head uses the embedding weight type
%if Q6_ON
    mov     eax, [rel g_gg_embq6]
    or      eax, [rel g_gg_lmq6]
    mov     ecx, 3                      ; fast mode: Q6_K rows, no Q8_0 copy
    test    eax, eax
    cmovnz  edi, ecx
    mov     rax, [rbx + CTX_LMHEAD_PTR]
    mov     [rel g_q6w], rax
    mov     dword [rel g_q6nq8], 1
%endif
    call    matmul_set_wq4
%endif
    mov     rdi, [rbx + CTX_LMHEAD_PTR] ; the embedding, an untied lm_head or a GGUF file's output.weight
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0
%if ARCH_GG
    mov     rdi, [rbx + CTX_BUF_LOGITS] ; Granite: over its logit scale (arch.asm)
    call    arch_logits
%endif

.done:
%ifdef QWEN35
    add     rsp, 264
%else
    add     rsp, 136
%endif
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
%ifdef QWEN35
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; void rope_heads(float *vec /*rdi*/, uint64 n_heads /*rcx*/)
; Split-half RoPE on the first rot_dim dims of each head (stride head_dim); cos/sin from g_ctx.
; ----------------------------------------------------------------------------
rope_heads:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes + ret = 48 -> 16B aligned
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    mov     r13, rcx
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2
.lp:
    test    r13, r13
    jz      .done
    mov     rdi, r12
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     ecx, 1
    mov     r8,  [rbx + CTX_ROT_DIM]
    call    rope_apply_avx2
    add     r12, r14
    dec     r13
    jmp     .lp
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
%endif
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint32 transformer_q4kf_ok(void): 1 when prompt chunks read g_ctx's Q4_K
; matrices through q4kf (matmul_q4kf.inc): fast kernels on (--fast, or
; --fast-prompt while a prompt is read), Q4_K projections, no
; --no-q4k-batch; 0 in builds without it. Leaf.
; ----------------------------------------------------------------------------
transformer_q4kf_ok:
    xor     eax, eax
%if PREFILL_BATCHED
%if Q8V_QUANT
    cmp     dword [rel g_q4f_on], 0
    je      .r
    cmp     dword [rel g_q4kf_off], 0
    jne     .r
    cmp     dword [rel g_ctx + CTX_Q4_TYPE], 2
    jne     .r
    cmp     dword [rel g_ctx + CTX_Q4_LAYERS], 0
    je      .r
    mov     eax, 1
.r:
%endif
%endif
    ret

; ----------------------------------------------------------------------------
; void transformer_prefill(const uint32 *tokens, uint64 n, uint64 pos0)
; Prefills n prompt tokens at positions pos0 .. pos0+n-1 and computes the
; logits of the last one. Uses transformer_forward_batch in chunks of
; g_prefill_batch tokens (bit-identical to the per-token path), or the
; per-token transformer_forward when batching is off (g_prefill_batch == 1),
; unsupported (FAST_Q8=0, SSE2=1, QWEN35, Q4 weights: the batched matmul is
; Q8_0-only) or its buffers are missing. Every K fits: PREFILL_MAX_K =
; MODEL_MAX_K, which model_init enforces (me_maxk).
; ----------------------------------------------------------------------------
%ifdef QWEN35
%ifndef BARE_METAL
extern g_q35_kftok
%define Q35_PF_CHUNK 128                ; = the ARM engine's TFB_PF_MAX
%endif
%endif
transformer_prefill:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; tokens
    mov     r13, rsi                    ; remaining
    mov     r14, rdx                    ; pos
%ifndef BARE_METAL
    mov     edi, 1
    call    q8_prompt                   ; --fast-prompt: fast kernels from here
    mov     [rel pf_q8prev], eax
%endif
    lea     rbx, [rel g_ctx]
%if ARCH_GG
    cmp     qword [rel g_gm_on], 0      ; Gemma 4: chunks of up to GM_CB tokens
    je      .not_gm                     ; (gemma_chunk), a lone one through
%if PREFILL_BATCHED                     ; transformer_forward
    mov     r15d, [rel g_prefill_batch]
    test    r15, r15
    jz      .gm_max
    cmp     r15, GM_CB
    jbe     .gm_bsz
.gm_max:
    mov     r15, GM_CB
.gm_bsz:
    cmp     r15, 2
    jb      .per_token
.gm_lp:
    cmp     r13, 2
    jb      .per_token
    mov     rsi, r15                    ; c = min(remaining, chunk)
    cmp     r13, rsi
    cmovb   rsi, r13
    xor     ecx, ecx
    cmp     r13, rsi
    sete    cl                          ; logits only for the last chunk
    mov     rdi, r12
    mov     rdx, r14
    push    rsi
    sub     rsp, 8
    cmp     qword [rel g_gm_on], 2      ; 2: gpt-oss (gptoss.inc)
    je      .go_chunk
    call    gemma_chunk
    jmp     .gm_chunk_done
.go_chunk:
    call    gptoss_chunk
.gm_chunk_done:
    add     rsp, 8
    pop     rsi
    lea     r12, [r12 + rsi*4]
    add     r14, rsi
    sub     r13, rsi
    jmp     .gm_lp
%endif
    jmp     .per_token
.not_gm:
%endif
%if PREFILL_BATCHED
    mov     r15d, [rel g_prefill_batch]
    test    r15, r15
    jz      .bsz_max                    ; 0 = default
    cmp     r15, PREFILL_BATCH_MAX
    jbe     .bsz_ok
.bsz_max:
    mov     r15, PREFILL_BATCH_MAX
.bsz_ok:
    cmp     r15, 2
    jb      .per_token
    cmp     qword [rbx + CTX_BB_X], 0
    je      .per_token

.chunk_lp:
    test    r13, r13
    jz      .done
    mov     rdx, r15                    ; c = min(remaining, batch)
    cmp     r13, rdx
    jae     .c_ok
    mov     rdx, r13
.c_ok:
    xor     ecx, ecx
    cmp     r13, rdx
    sete    cl                          ; logits only for the last chunk
    mov     rdi, r12
    mov     rsi, r14
    push    rdx
    sub     rsp, 8
    call    transformer_forward_batch
    add     rsp, 8
    pop     rdx
    lea     r12, [r12 + rdx * 4]
    add     r14, rdx
    sub     r13, rdx
    jmp     .chunk_lp
%endif

%ifdef QWEN35
%ifndef BARE_METAL
    lea     r15, [r13 - 1]
    and     r15, Q35_PF_CHUNK - 1       ; (n - 1) mod the ARM engine's chunk
%endif
%endif
%if Q35B
    ; the ARM engine's chunks (all but the last token, Q35_PF_CHUNK at a
    ; time, a lone remainder on its own) with batched matmuls (q35b_chunk)
.q35b_lp:
    cmp     dword [rel g_q35b_off], 0
    jne     .per_token
    cmp     dword [rel q35_moe_e], 0    ; a mixture of experts: by expert (moe_chunk),
    jne     .q35b_moe                   ; its tiled value heads token by token
    cmp     dword [rel q35_tiled], 0    ; a dense file's tiled value heads: one token
    jne     .per_token                  ; at a time
    jmp     .q35b_w
.q35b_moe:
    cmp     qword [rbx + CTX_DIM], MOE_BDIM
    ja      .per_token
.q35b_w:
    lea     rax, [r13 - 1]
    cmp     rax, 2
    jb      .per_token
    mov     rsi, Q35_PF_CHUNK
    cmp     rax, rsi
    cmovb   rsi, rax
    mov     rdi, r12
    mov     rdx, r14
    push    rsi
    sub     rsp, 8
    call    q35b_chunk
    add     rsp, 8
    pop     rsi
    test    eax, eax
    jz      .per_token
    lea     r12, [r12 + rsi*4]
    add     r14, rsi
    sub     r13, rsi
    jmp     .q35b_lp
%endif
.per_token:
    test    r13, r13
    jz      .done
%ifdef QWEN35
%ifndef BARE_METAL
    ; The ARM engine reads all but the last prompt token in chunks of up to
    ; Q35_PF_CHUNK, a lone remainder on its own; the tokens it reads in a
    ; chunk get its fast Q4_K chunk arithmetic here too (q35_kf_prep), one
    ; token at a time, so the bytes match
    xor     eax, eax
    cmp     r13, 2
    jb      .kf
    ja      .kf1
    cmp     r15, 1
    je      .kf
.kf1:
    mov     eax, 1
.kf:
    mov     [rel g_q35_kftok], eax
%endif
%endif
    mov     edi, [r12]
    mov     rsi, r14
    xor     edx, edx
    cmp     r13, 1
    sete    dl                          ; compute_logits for the last token
    call    transformer_forward
    add     r12, 4
    inc     r14
    dec     r13
    jmp     .per_token

.done:
%ifdef QWEN35
%ifndef BARE_METAL
    mov     dword [rel g_q35_kftok], 0
%endif
%endif
%ifndef BARE_METAL
    mov     edi, [rel pf_q8prev]
    call    q8_prompt
%endif
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%if PREFILL_BATCHED
; ----------------------------------------------------------------------------
; Internal: bb_matmul(W rdi, K rcx, out r8, out_stride r9, M rax)
; One thread-pool matmul over all rows for all bb_n tokens, their activations
; already quantized into the batch slots (bb_quant):
;   out + b*out_stride = W[M x K] @ x_b
; ----------------------------------------------------------------------------
bb_matmul:
    sub     rsp, 8
    mov     [rel q8b_out_stride], r9
    mov     rdx, [rel bb_n]
    mov     [rel q8b_n], rdx            ; workers now run the batched kernel
    mov     rdx, r8                     ; out
    mov     r8,  rcx                    ; K
    mov     rcx, rax                    ; M
    xor     esi, esi                    ; x: unused by the batched kernel
    call    tp_matmul_q8_0
    mov     qword [rel q8b_n], 0
    add     rsp, 8
    ret

; Internal: bb_quant(src rdi, K rsi, b rdx): src quantized into batch slot b
bb_quant:
%if Q8V_QUANT
    jmp     q8v_quant                   ; the same, plus the VNNI kernel's rows
%else
    imul    rcx, rdx, Q8B_XS_STRIDE
    imul    rdx, rdx, Q8B_XQ_STRIDE
    lea     rax, [rel q8b_xq]
    add     rdx, rax
    lea     r8, [rel q8b_xsum]          ; block sums (Q4_K)
    add     r8, rcx
    lea     rax, [rel q8b_xs]
    add     rcx, rax
    jmp     quantize_x_q8_0_to
%endif

%ifdef BARE_METAL
; tp_run(fn, n) on bare metal: the calling core runs every item
tp_run:
    test    rsi, rsi
    jz      .none
    mov     rax, rdi
    xor     edi, edi
    jmp     rax
.none:
    ret
%endif

; ----------------------------------------------------------------------------
; The per-row work of transformer_forward_batch, as thread-pool jobs:
; fn(i0, i1) runs items [i0, i1) (tp_run), reading the caller's frame
; through bb_frame. Each row gets the operations of the 1-token routines in
; their order, so its bytes do not depend on which thread runs it.
; rbx = g_ctx, rbp = frame, r12 = item, r13 = end.
; ----------------------------------------------------------------------------
; BB_RUN_Q K: tp_run (rdi = job, rsi = items) of a job that quantizes tokens
; of K values. q8v_quant then also fills tables that hold 16 tokens per
; cache line when q4kf is on (q4kf_quant) or AMX reads the input (AMX-INT8,
; fast kernels on, K > Q8F_AMX_MIN_K: q8f_amx_prep); its threads then claim
; whole groups of 16 tokens so that they never share those lines. On Intel
; only: on Zen 4 (c7a) the shared lines cost less than the idle threads.
%macro BB_RUN_Q 1
%if Q8V_QUANT
    cmp     dword [rel g_cpu_intel], 0
    je      %%run
    cmp     dword [rel g_q4kf_on], 0
    jne     %%align
    cmp     dword [rel g_q8f_on], 0
    je      %%run
    cmp     dword [rel g_q8amx], 0
    je      %%run
    cmp     qword %1, Q8F_AMX_MIN_K
    jbe     %%run
%%align:
    mov     qword [rel tp_chunk_align], 16
%%run:
    call    tp_run
    mov     qword [rel tp_chunk_align], 0
%else
    call    tp_run
%endif
%endmacro

%macro BB_JOB_ENTER 1
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, %1                     ; 6 pushes + %1 + ret: 16-byte multiple
    lea     rbx, [rel g_ctx]
    mov     rbp, [rel bb_frame]
    mov     r12, rdi
    mov     r13, rsi
%endmacro

%macro BB_JOB_LEAVE 1
    add     rsp, %1
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endmacro

; Rows: embedding row -> BX[b], RoPE cos/sin for the row's position
bb_j_emb:
    BB_JOB_ENTER 8
.lp:
    cmp     r12, r13
    jae     .done
    mov     rax, [rbp + 128]
    mov     edi, [rax + r12 * 4]        ; token id
    mov     rax, [rbx + CTX_DIM]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
%ifdef QWEN35
    add     rdx, rax                    ; emb_row_stride
%else
    mov     ecx, [rbx + CTX_Q4_EMBED]   ; emb_row_stride = (dim >> q4_embed) + (dim >> scale_shift)
    mov     r8, rax
    shr     r8, cl
    add     rdx, r8
%endif
%if Q6_ON
    cmp     dword [rel g_gg_embq6], 0
    je      .emb_nq6
    mov     rdx, rax                    ; fast mode, Q6_K rows (transformer_forward)
    shr     rdx, 8
    imul    rdx, rdx, 210
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, r12
    imul    rsi, [rbp + 152]
    add     rsi, [rbx + CTX_BB_X]
    mov     rdx, rax
    call    q6_dequant_row
    jmp     .emb_done
.emb_nq6:
%endif
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, r12
    imul    rsi, [rbp + 152]
    add     rsi, [rbx + CTX_BB_X]
    mov     rdx, rax
%if Q4_ON
%ifndef QWEN35
    test    ecx, ecx
    jz      .emb_q8
    call    dequant_row_q4_0
    jmp     .emb_done
.emb_q8:
%endif
%endif
    call    dequant_row_q8_0
.emb_done:
%if ARCH_GG
    mov     rdi, r12                    ; Granite: times its embedding scale (arch.asm)
    imul    rdi, [rbp + 152]
    add     rdi, [rbx + CTX_BB_X]
    call    arch_emb
%endif

    mov     rdi, r12
    imul    rdi, [rbp + 184]
    mov     rsi, rdi
    add     rdi, [rbx + CTX_BB_COS]
    add     rsi, [rbx + CTX_BB_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1
    BB_POS  r8, r12, rbp
%if ARCH_GG
    call    arch_rope_cs                ; compute_rope_cs, phi3's attn_factor (arch.asm)
%else
    call    compute_rope_cs
%endif
    inc     r12
    jmp     .lp
.done:
    BB_JOB_LEAVE 8

; Rows: BX[b] += BXB[b] when [frame + 264], then out[b] = rmsnorm(BX[b],
; [frame + 256]) with out = [frame + 272] (BXB, or BX in place), quantized
; into batch slot b
bb_j_norm:
    BB_JOB_ENTER 8
.lp:
    cmp     r12, r13
    jae     .done
    mov     r14, r12
    imul    r14, [rbp + 152]            ; row offset
    cmp     qword [rbp + 264], 0
    je      .norm
    mov     rdi, r14
    add     rdi, [rbx + CTX_BB_X]
    mov     rsi, r14
    add     rsi, [rbx + CTX_BB_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
.norm:
    mov     rdi, r14
    add     rdi, [rbp + 272]
    mov     rsi, r14
    add     rsi, [rbx + CTX_BB_X]
    mov     rdx, [rbp + 256]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, r14
    add     rdi, [rbp + 272]
    mov     rsi, [rbx + CTX_DIM]
    mov     rdx, r12
    call    bb_quant
    inc     r12
    jmp     .lp
.done:
    BB_JOB_LEAVE 8

; Rows: BATT[b] quantized into batch slot b
bb_j_attq:
    BB_JOB_ENTER 8
.lp:
    cmp     r12, r13
    jae     .done
    mov     rdi, r12
    imul    rdi, [rbp + 168]
    add     rdi, [rbx + CTX_BB_ATT]
    mov     rsi, [rbx + CTX_Q_DIM]
    mov     rdx, r12
    call    bb_quant
    inc     r12
    jmp     .lp
.done:
    BB_JOB_LEAVE 8

; Rows: SwiGLU in place (gate_b = silu(gate_b) * up_b), gate_b quantized
; into batch slot b
bb_j_silu:
    BB_JOB_ENTER 8
.lp:
    cmp     r12, r13
    jae     .done
    mov     r14, r12
    imul    r14, [rbp + 176]
    add     r14, [rbx + CTX_BB_GU]      ; gate_b
    mov     rdi, r14
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    shl     rsi, 2
    add     rsi, r14                    ; up_b
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    silu_mul_avx2
    mov     rdi, r14
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    mov     rdx, r12
    call    bb_quant
    inc     r12
    jmp     .lp
.done:
    BB_JOB_LEAVE 8

%if GH_ON
; Rows: Nemotron-H's relu(up_b)^2 in place (gate's place), quantized into batch slot b
bb_j_relu2:
    BB_JOB_ENTER 8
.lp:
    cmp     r12, r13
    jae     .done
    mov     r14, r12
    imul    r14, [rbp + 176]
    add     r14, [rbx + CTX_BB_GU]
    mov     rdi, r14
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    call    relu2_f32
    mov     rdi, r14
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    mov     rdx, r12
    call    bb_quant
    inc     r12
    jmp     .lp
.done:
    BB_JOB_LEAVE 8
%endif

; Items (row b, KV head g), b * n_kv_heads + g: QK-norm and RoPE of the
; query heads of g and of k head g, k and v head g stored into the row's
; KV cache at its position. With one attention job for all rows
; ([frame + 248]), also the row's chunks-left counters of those query heads.
; [rsp] = q_b, [rsp + 8] = head_bytes, [rsp + 16] = count,
; [rsp + 24] = q of the group's first head, [rsp + 32] = cursor, then k_g
bb_j_prep:
    BB_JOB_ENTER 40
.lp:
    cmp     r12, r13
    jae     .done
    mov     rax, r12
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     r14, rax                    ; b
    mov     r15, rdx                    ; g
    mov     rax, r14
    imul    rax, [rbp + 160]
    add     rax, [rbx + CTX_BB_QKV]
    mov     [rsp], rax                  ; q_b (k_b, v_b follow)
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     [rsp + 8], rax              ; head_bytes

%if ARCH_GG
    cmp     qword [rel g_arch_flags], 0 ; Llama 3, Qwen2: arch_qk_group (arch.asm)
    je      .prep_qwen3
    mov     rsi, r14
    imul    rsi, [rbp + 184]
    mov     rdx, rsi
    add     rsi, [rbx + CTX_BB_COS]
    add     rdx, [rbx + CTX_BB_SIN]
    mov     rdi, [rsp]
    mov     rcx, [rbp + 16]             ; l
    mov     r8,  r15                    ; g
    call    arch_qk_group
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    add     rax, [rsp]
    mov     rcx, r15
    imul    rcx, [rsp + 8]
    add     rax, rcx
    mov     [rsp + 32], rax             ; k_g
    jmp     .prep_kv
.prep_qwen3:
%endif
    mov     eax, [rbp + 116]            ; gqa_ratio
    mov     [rsp + 16], rax
    imul    rax, r15
    imul    rax, [rsp + 8]
    add     rax, [rsp]
    mov     [rsp + 24], rax
    mov     [rsp + 32], rax
.qn:
    mov     rdi, [rsp + 32]
    mov     rsi, rdi
    mov     rdx, [rbp + 32]             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rax, [rsp + 8]
    add     [rsp + 32], rax
    dec     qword [rsp + 16]
    jnz     .qn

    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    add     rax, [rsp]
    mov     rcx, r15
    imul    rcx, [rsp + 8]
    add     rax, rcx
    mov     [rsp + 32], rax             ; k_g
    mov     rdi, rax
    mov     rsi, rax
    mov     rdx, [rbp + 40]             ; k_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    mov     rsi, r14
    imul    rsi, [rbp + 184]
    mov     rdx, rsi
    add     rsi, [rbx + CTX_BB_COS]
    add     rdx, [rbx + CTX_BB_SIN]
    mov     rdi, [rsp + 24]
    mov     ecx, [rbp + 116]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2
    mov     rsi, r14
    imul    rsi, [rbp + 184]
    mov     rdx, rsi
    add     rsi, [rbx + CTX_BB_COS]
    add     rdx, [rbx + CTX_BB_SIN]
    mov     rdi, [rsp + 32]
    mov     ecx, 1
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    ; KV store into the paged cache (the caller mapped every position):
    ; dst = table[pos >> SHIFT] + layer_off + (pos & MASK) * head_bytes
    ;       + g * kv_head_stride
.prep_kv:
    BB_POS  rcx, r14, rbp
    mov     rdi, [rbp + 216]            ; several sequences: the row's table
    test    rdi, rdi
    jz      .own_tab
    mov     rdi, [rdi + r14 * 8]
    jmp     .tab
.own_tab:
    mov     rdi, [rbx + CTX_KV_TABLE]
.tab:
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     rdi, [rdi + rdx * 8]        ; physical block
    add     rdi, [rbp + 120]            ; + layer_off
    and     ecx, KV_BLOCK_MASK
    mov     rax, [rel g_kv_rb]          ; bytes of a cached row
    imul    rcx, rax
    add     rdi, rcx
    mov     rax, r15
    imul    rax, [rbx + CTX_KV_HEAD_BYTES]
    add     rdi, rax                    ; K dst
    mov     rdx, rdi
    add     rdx, [rbx + CTX_KV_V_OFF]   ; V dst
    mov     rsi, [rsp + 32]             ; k_g
    mov     r8,  [rbx + CTX_KV_DIM]
    shl     r8,  2
    add     r8,  rsi                    ; v_g
    mov     r9,  [rsp + 8]
    xor     eax, eax
    cmp     dword [rel g_kv_f16], 0
    je      .cp
%if AVX1 == 0
    cmp     dword [rel g_kv_f16], 2
    jne     .cph
    mov     r10, rsi                    ; --kv q8 (kvq_row)
    mov     r11, rdi
    call    kvq_row
    mov     r10, r8
    mov     r11, rdx
    call    kvq_row
    jmp     .cp_done
%endif
    ; --kv f16: each value rounded to the nearest 16-bit float, ties to even
.cph:
    vmovups ymm0, [rsi + rax*2]
    vmovups ymm1, [r8 + rax*2]
    vcvtps2ph [rdi + rax], ymm0, 0
    vcvtps2ph [rdx + rax], ymm1, 0
    add     rax, 16
    lea     rcx, [rax + rax]
    cmp     rcx, r9
    jb      .cph
    jmp     .cp_done
.cp:
    vmovups ymm0, [rsi + rax]
    vmovups ymm1, [r8 + rax]
    vmovups [rdi + rax], ymm0
    vmovups [rdx + rax], ymm1
    add     rax, 32
    cmp     rax, r9
    jb      .cp
.cp_done:

    cmp     qword [rbp + 248], 0
    je      .next
    mov     rax, r14
    imul    rax, rax, CTX_GA_SIZE
    lea     rcx, [rel bb_rctx]
    add     rax, rcx                    ; the row's context
    mov     rcx, [rax + CTX_GA_NCHUNK]
    cmp     rcx, 1
    je      .next
    mov     rdx, [rax + CTX_GA_LEFT]
    mov     eax, [rbp + 116]
    mov     r8, rax
    imul    rax, r15                    ; first query head of g
    shl     rax, 6
    add     rdx, rax
.gl:
    mov     [rdx], ecx
    add     rdx, 64
    dec     r8
    jnz     .gl
.next:
    inc     r12
    jmp     .lp
.done:
    BB_JOB_LEAVE 40

; Items [i0, i1) of the attention of every row in one job (several
; sequences): row r owns items bb_att_first[r] .. bb_att_first[r + 1] - 1,
; gqa_attn_range's items of that row, run in its row context (bb_rctx).
ga_rows:
    BB_JOB_ENTER 8
    lea     r14, [rel bb_att_first]
    xor     r15d, r15d                  ; row
.find:
    cmp     r12, [r14 + r15 * 8 + 8]
    jb      .run
    inc     r15
    jmp     .find
.run:
    cmp     r12, r13
    jae     .done
    mov     rbx, [r14 + r15 * 8 + 8]    ; end of the row's items
    cmp     rbx, r13
    jbe     .end_ok
    mov     rbx, r13
.end_ok:
    mov     rdi, [rbp + 120]            ; layer_off
    mov     rsi, [rbp + 208]
    mov     rsi, [rsi + r15 * 8]        ; the row's position
    mov     edx, [rbp + 116]
    shl     rdx, 32
    mov     eax, [rbp + 112]
    or      rdx, rax
    mov     rcx, r12
    sub     rcx, [r14 + r15 * 8]
    mov     r8,  rbx
    sub     r8,  [r14 + r15 * 8]
    mov     r9,  r15
    imul    r9,  r9, CTX_GA_SIZE
    lea     rax, [rel bb_rctx]
    add     r9,  rax
    call    gqa_attn_ctx
    mov     r12, rbx
    inc     r15
    jmp     .run
.done:
    BB_JOB_LEAVE 8



; ----------------------------------------------------------------------------
; void transformer_forward_batch(const uint32 *tokens, uint64 pos0, uint64 B,
;                                int compute_logits)
; Forward pass for B (<= PREFILL_BATCH_MAX) consecutive tokens at positions
; pos0 .. pos0+B-1, layer by layer: the 7 weight matrices of each layer are
; streamed once for all B tokens (bb_matmul), per-token ops (norms, RoPE,
; KV store, causal attention over 0..pos0+b) reuse the 1-token routines, so
; every token's result is bit-identical to transformer_forward. The per-token
; ops run as thread-pool jobs over the tokens (bb_j_*). Logits are computed
; only for the last token (into CTX_BUF_LOGITS), when requested.
; transformer_decode_batch enters here with bb_pos / bb_kv / bb_logits set.
; ----------------------------------------------------------------------------
transformer_forward_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 296
    ; [rsp + 0]   = pos0             [rsp + 128] = tokens
    ; [rsp + 8]   = compute_logits   [rsp + 136] = B
    ; [rsp + 16]  = layer l          [rsp + 144] = b (token loop)
    ; [rsp + 24 .. 104] = layer ptrs [rsp + 152] = SX   (dim * 4)
    ; [rsp + 112] = att_scale (f32)  [rsp + 160] = SQKV ((q + 2kv) * 4)
    ; [rsp + 116] = gqa_ratio (u32)  [rsp + 168] = SATT (q_dim * 4)
    ; [rsp + 120] = layer_off        [rsp + 176] = SGU  (2 * hidden * 4)
    ;                                [rsp + 184] = SCS  ((head_dim / 2) * 4)
    ;                                [rsp + 192] = saved CTX_BUF_Q
    ;                                [rsp + 200] = saved CTX_BUF_ATT_OUT
    ; Several sequences (transformer_decode_batch), else 0:
    ; [rsp + 208] = positions, u64 per row   [rsp + 232] = position of row b
    ; [rsp + 216] = KV block tables per row  [rsp + 240] = saved CTX_KV_TABLE
    ; [rsp + 224] = logits, vocab floats per row
    ; [rsp + 248] = attention items of all rows (one job, ga_rows), else 0
    ; bb_j_norm: [rsp + 256] = norm weights, [rsp + 264] = add BXB first,
    ; [rsp + 272] = output rows (BXB or BX); [rsp + 280] = the prompt attention job
    mov     [rel bb_frame], rsp
    mov     [rsp + 0], rsi
    mov     [rsp + 8], rcx
    mov     [rsp + 128], rdi
    mov     [rsp + 136], rdx
    mov     [rel bb_n], rdx
    lea     rbx, [rel g_ctx]
%if GH_ON
    cmp     qword [rel g_gh_on], 0      ; Granite 4.0-H: the Mamba-2 state (granite.inc)
    je      .no_gh
    call    gh_begin
.no_gh:
%endif
    mov     rax, [rel bb_pos]
    mov     [rsp + 208], rax
    mov     rax, [rel bb_kv]
    mov     [rsp + 216], rax
    mov     rax, [rel bb_logits]
    mov     [rsp + 224], rax
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     [rsp + 240], rax
    mov     rax, [rel bb_att_items]
    mov     [rsp + 248], rax
%if Q8V_QUANT
    ; A prompt chunk of one sequence with Q4_K matrices under --fast /
    ; --fast-prompt: its rows through q4kf but the one whose logits are taken,
    ; when two or more (matmul_q4kf.inc)
    cmp     qword [rsp + 208], 0
    jne     .kf_set
    call    transformer_q4kf_ok
    test    eax, eax
    jz      .kf_set
    mov     rsi, [rsp + 136]
    cmp     qword [rsp + 8], 0
    je      .kf_n
    dec     rsi
.kf_n:
    ; a lone token is read with the exact kernel, as the ARM engine reads
    ; one on its own (the same bytes on both)
    cmp     rsi, 2
    jb      .kf_set
    mov     edi, 1
    call    matmul_q4kf_set
.kf_set:
%endif
%if SSE2 == 0
%ifndef BARE_METAL
    ; A prompt chunk (positions pos0 .. pos0+B-1 of g_ctx's sequence) gets
    ; row contexts too, so that its attention is one job over every row's
    ; items (ga_rows) instead of one job per row: the same items, so the
    ; same bytes. Without the scratch mapping it stays row by row.
    cmp     qword [rsp + 208], 0
    jne     .rows_set
    mov     rcx, [rsp + 136]
    lea     rdi, [rel bb_ppos]
    lea     rsi, [rel bb_pkv]
    mov     rax, [rsp + 0]
    mov     rdx, [rbx + CTX_KV_TABLE]
    xor     r8d, r8d
.rows_pos:
    mov     [rdi + r8 * 8], rax
    mov     [rsi + r8 * 8], rdx
    inc     rax
    inc     r8
    cmp     r8, rcx
    jb      .rows_pos
    mov     [rel bb_pos], rdi
    mov     [rel bb_kv], rsi
    mov     rdi, rcx
    call    bb_rows_init
    xor     eax, eax
    mov     [rel bb_pos], rax
    mov     [rel bb_kv], rax
    xchg    rax, [rel bb_att_items]
    test    rax, rax
    jz      .rows_set
    mov     [rsp + 248], rax
    lea     rax, [rel bb_ppos]
    mov     [rsp + 208], rax
    lea     rax, [rel bb_pkv]
    mov     [rsp + 216], rax
.rows_set:
%endif
%endif

    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + 112], xmm1           ; att_scale = 1 / sqrt(head_dim)
%if ARCH_GG
    mov     eax, [rel g_arch_attsc]     ; or the file's (Granite)
    test    eax, eax
    jz      .att_sc
    mov     [rsp + 112], eax
.att_sc:
%endif
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 116], eax            ; gqa_ratio

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     [rsp + 152], rax
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     [rsp + 160], rax
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    mov     [rsp + 168], rax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3
    mov     [rsp + 176], rax
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 1
    mov     [rsp + 184], rax
    mov     rax, [rbx + CTX_BUF_Q]
    mov     [rsp + 192], rax
    mov     rax, [rbx + CTX_BUF_ATT_OUT]
    mov     [rsp + 200], rax

    ; 1. Per token: embedding row -> BX[b], RoPE cos/sin for its position
    lea     rdi, [rel bb_j_emb]
    mov     rsi, [rsp + 136]
    call    tp_run

    ; 2. Layers
    mov     qword [rsp + 16], 0
.layer_lp:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done
    LAYER_PTRS
    mov     rax, [rsp + 16]
    imul    rax, [rbx + CTX_KV_LAYER_BYTES]
    mov     [rsp + 120], rax            ; layer_off (offset of layer l inside a KV block)

    ; 2a. BX[b] += BXB[b] (the previous layer's down projection), then
    ; BXB[b] = rmsnorm(BX[b], in_norm), quantized
    mov     rax, [rsp + 24]
    mov     [rsp + 256], rax
    xor     eax, eax
    cmp     qword [rsp + 16], 0
    setne   al
    mov     [rsp + 264], rax
    mov     rax, [rbx + CTX_BB_XB]
    mov     [rsp + 272], rax
    lea     rdi, [rel bb_j_norm]
    mov     rsi, [rsp + 136]
    BB_RUN_Q [rbx + CTX_DIM]

%if GH_ON
    cmp     qword [rel g_gh_on], 0      ; Granite 4.0-H: a Mamba-2 layer's mixer for
    je      .tb_attn                    ; the chunk (granite.inc) in place of attention
    mov     rax, [rsp + 16]
    imul    rax, rax, GHL_SZ
    add     rax, [rel g_gh_lt]
    cmp     byte [rax + GHL_TYPE], LAYER_TYPE_MAMBA2
    jne     .tb_attn
    mov     rdi, rax
    call    gh_chunk
    jmp     .tb_post
.tb_attn:
%endif
    ; 2b. Fused Q|K|V for all tokens: BQKV[b] = Wqkv @ BXB[b]
    SET_WQ4 Q4C_QKV
    mov     rdi, [rsp + 56]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_BB_QKV]
    mov     r9,  [rsp + 160]
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    call    bb_matmul

    ; 2c. Per token and KV head: QK-norm, RoPE, KV store; then causal
    ; attention, every row in one job (several sequences) or row by row
    lea     rdi, [rel bb_j_prep]
    mov     rsi, [rsp + 136]
    imul    rsi, [rbx + CTX_N_KV_HEADS]
    call    tp_run
    cmp     qword [rsp + 248], 0
    je      .att_each
    mov     eax, [rsp + 116]            ; pairs with an even GQA ratio, as
    not     eax                         ; transformer_forward (bb_rows_init
    and     eax, 1                      ; counted the items so)
    mov     [rel ga_pair], rax
%if SSE2 == 0
%ifndef BARE_METAL
    ; a prompt chunk: blocked over its tokens, with pairs of heads (ga_block)
    ; or, with an odd GQA ratio, one head per item (ga_block1)
    lea     rdi, [rel ga_block]
    lea     rcx, [rel ga_block1]
    test    eax, eax
    cmovz   rdi, rcx
%if AVX1 == 0
    ; AVX-512 where the CPU has it and head_dim is 64 or 128 (gbz_on)
    cmp     dword [rel g_gbz_dec], 0
    je      .gbz_no
    lea     rdi, [rel ga_block_z]
    lea     rcx, [rel ga_block1_z]
    test    eax, eax
    cmovz   rdi, rcx
.gbz_no:
%endif
    lea     rcx, [rel bb_ppos]
    cmp     [rsp + 208], rcx
    jne     .att_rows
    mov     [rsp + 280], rdi
    mov     rcx, rax
    mov     rax, [rbx + CTX_N_HEADS]
    shr     rax, cl
    mov     [rel gb_units], rax         ; pairs of heads, or heads
    mov     rax, [rsp + 136]
    add     rax, GB_ROWS - 1
    shr     rax, GB_ROWS_SHIFT
    mov     [rel gb_groups], rax        ; groups of GB_ROWS tokens
    mov     rsi, [rsp + 0]
    add     rsi, [rsp + 136]
    dec     rsi                         ; the last token's position
    shr     rsi, ATT_CHUNK_SHIFT
    inc     rsi                         ; chunks of the last token
    imul    rsi, [rel gb_units]
    imul    rsi, rax
    mov     rdi, [rsp + 280]
    call    tp_run
    mov     qword [rel ga_pair], 0
    jmp     .att_tok_done
.att_rows:
%endif
%endif
    lea     rdi, [rel ga_rows]
    mov     rsi, [rsp + 248]
    call    tp_run
    mov     qword [rel ga_pair], 0
    jmp     .att_tok_done
.att_each:
    mov     qword [rsp + 144], 0
.att_tok_lp:
    mov     rax, [rsp + 144]
    cmp     rax, [rsp + 136]
    jae     .att_tok_done
    BB_POS  rcx, rax, rsp
    mov     [rsp + 232], rcx            ; this row's position
    mov     rcx, [rsp + 216]            ; several sequences: this row's KV cache
    test    rcx, rcx
    jz      .att_tok_kv
    mov     rcx, [rcx + rax * 8]
    mov     [rbx + CTX_KV_TABLE], rcx
.att_tok_kv:
    imul    rax, [rsp + 160]
    add     rax, [rbx + CTX_BB_QKV]
    mov     rbp, rax                    ; rbp = q_b

    ; Attention reads q from CTX_BUF_Q and writes CTX_BUF_ATT_OUT: point
    ; both at this token's slots (restored after the token loop).
    mov     [rbx + CTX_BUF_Q], rbp
    mov     rax, [rsp + 144]
    imul    rax, [rsp + 168]
    add     rax, [rbx + CTX_BB_ATT]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rdi, [rsp + 120]
    mov     rsi, [rsp + 232]            ; pos0 + b, or row b's position
    mov     edx, [rsp + 116]
    shl     rdx, 32
    mov     eax, [rsp + 112]
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
%if SSE2 == 0
    ; an even GQA ratio: each item is two query heads of one KV head, as
    ; transformer_forward (the same bytes as one head at a time)
    mov     eax, [rsp + 116]
    not     eax
    and     eax, 1                      ; 1: pairs
    mov     [rel ga_pair], rax
    jz      .att_one
    shr     rcx, 1
.att_one:
    call    ga_attend
    mov     qword [rel ga_pair], 0
%else
    call    tp_gqa_attn
%endif

    inc     qword [rsp + 144]
    jmp     .att_tok_lp
.att_tok_done:
    mov     rax, [rsp + 192]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rsp + 200]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rax, [rsp + 240]
    mov     [rbx + CTX_KV_TABLE], rax

    ; 2d. Output projection BXB[b] = Wo @ BATT[b]
    lea     rdi, [rel bb_j_attq]
    mov     rsi, [rsp + 136]
    BB_RUN_Q [rbx + CTX_Q_DIM]
    SET_WQ4 Q4C_O
    mov     rdi, [rsp + 80]
    mov     rcx, [rbx + CTX_Q_DIM]
    mov     r8,  [rbx + CTX_BB_XB]
    mov     r9,  [rsp + 152]
    mov     rax, [rbx + CTX_DIM]
    call    bb_matmul

    ; 2e. BX[b] += BXB[b]; BXB[b] = rmsnorm(BX[b], post_norm), quantized
%if GH_ON
.tb_post:
%endif
%if GH_ON
    cmp     qword [rel g_gh_on], 0      ; Nemotron-H: a mixer with no FFN block (its
    je      .tb_ffn                     ; output goes in at the next layer's 2a)
    mov     rax, [rsp + 16]
    imul    rax, rax, GHL_SZ
    add     rax, [rel g_gh_lt]
    cmp     byte [rax + GHL_NOFFN], 0
    jne     .tb_next_layer
.tb_ffn:
%endif
    mov     rax, [rsp + 48]
    mov     [rsp + 256], rax
    mov     qword [rsp + 264], 1
    lea     rdi, [rel bb_j_norm]
    mov     rsi, [rsp + 136]
    BB_RUN_Q [rbx + CTX_DIM]

    ; 2f. Fused gate|up: BGU[b] = Wgu @ BXB[b]; SwiGLU in place per token
    SET_WQ4 Q4C_GU
    mov     rdi, [rsp + 88]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_BB_GU]
    mov     r9,  [rsp + 176]
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    add     rax, rax
%if GH_ON
    test    qword [rel g_arch_flags], AF_RELU2 ; Nemotron-H: up only (gate's place),
    jz      .tb_gu                      ; relu(x)^2 per token
    shr     rax, 1
    call    bb_matmul
    lea     rdi, [rel bb_j_relu2]
    mov     rsi, [rsp + 136]
    BB_RUN_Q [rbx + CTX_HIDDEN_DIM]
    jmp     .tb_down
.tb_gu:
%endif
    call    bb_matmul
    lea     rdi, [rel bb_j_silu]
    mov     rsi, [rsp + 136]
    BB_RUN_Q [rbx + CTX_HIDDEN_DIM]
%if GH_ON
.tb_down:
%endif

    ; 2g. Down projection BXB[b] = Wdown @ gate_b (BX[b] += BXB[b] in the
    ; next layer's 2a, or below)
    SET_WQ4 Q4C_DOWN
    mov     rdi, [rsp + 104]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    mov     r8,  [rbx + CTX_BB_XB]
    mov     r9,  [rsp + 152]
    mov     rax, [rbx + CTX_DIM]
    call    bb_matmul

%if GH_ON
.tb_next_layer:
%endif
    inc     qword [rsp + 16]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 8], 0
    je      .done
    cmp     qword [rsp + 224], 0
    jne     .logits_all

    ; 3. Last token only: BX[B-1] += BXB[B-1] -> CTX_BUF_X, final RMSNorm +
    ; tied LM head
    mov     rdi, [rsp + 136]
    dec     rdi
    imul    rdi, [rsp + 152]
    mov     rsi, rdi
    add     rdi, [rbx + CTX_BB_X]
    add     rsi, [rbx + CTX_BB_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    mov     rsi, [rsp + 136]
    dec     rsi
    imul    rsi, [rsp + 152]
    add     rsi, [rbx + CTX_BB_X]
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rcx, [rbx + CTX_DIM]
    rep     movsd

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

%if Q4_ON
    mov     edi, [rbx + CTX_Q4_EMBED]   ; the LM head: the embedding's type, as transformer_forward
%if Q6_ON
    mov     eax, [rel g_gg_embq6]
    or      eax, [rel g_gg_lmq6]
    mov     ecx, 3
    test    eax, eax
    cmovnz  edi, ecx
    mov     rax, [rbx + CTX_LMHEAD_PTR]
    mov     [rel g_q6w], rax
    mov     dword [rel g_q6nq8], 1
%endif
    call    matmul_set_wq4
%endif
    mov     rdi, [rbx + CTX_LMHEAD_PTR] ; lm_head (== embed when tied)
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0
%if ARCH_GG
    mov     rdi, [rbx + CTX_BUF_LOGITS] ; Granite: over its logit scale (arch.asm)
    call    arch_logits
%endif
    jmp     .done

    ; 3'. Several sequences: every row's BX[b] += BXB[b] and final RMSNorm
    ; (in place, as transformer_forward does in buf_x), quantized, then the
    ; LM head as one batched matmul into logits + b * vocab * 4
.logits_all:
    mov     rax, [rbx + CTX_FINAL_NORM_PTR]
    mov     [rsp + 256], rax
    mov     qword [rsp + 264], 1
    mov     rax, [rbx + CTX_BB_X]
    mov     [rsp + 272], rax
    lea     rdi, [rel bb_j_norm]
    mov     rsi, [rsp + 136]
    BB_RUN_Q [rbx + CTX_DIM]
%if Q4_ON
    xor     edi, edi                    ; the LM head: Q8_0 here (several sequences: Q8_0 models only)
%if Q6_ON
    mov     eax, [rel g_gg_embq6]       ; ... or Q6_K rows in fast mode
    or      eax, [rel g_gg_lmq6]
    mov     ecx, 3
    test    eax, eax
    cmovnz  edi, ecx
    mov     rax, [rbx + CTX_LMHEAD_PTR]
    mov     [rel g_q6w], rax
    mov     dword [rel g_q6nq8], 1
%endif
    call    matmul_set_wq4
%endif
    mov     rdi, [rbx + CTX_LMHEAD_PTR]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rsp + 224]
    mov     r9,  [rbx + CTX_VOCAB_SIZE]
    shl     r9,  2
    mov     rax, [rbx + CTX_VOCAB_SIZE]
    call    bb_matmul
%if ARCH_GG
    cmp     dword [rel g_arch_logit], 0 ; Granite: every row's logits over its logit
    je      .done                       ; scale (arch.asm)
    xor     r12d, r12d
.lg_scale:
    mov     rdi, [rbx + CTX_VOCAB_SIZE]
    imul    rdi, r12
    shl     rdi, 2
    add     rdi, [rsp + 224]
    call    arch_logits
    inc     r12
    cmp     r12, [rsp + 136]
    jb      .lg_scale
%endif

.done:
%if Q8V_QUANT
    xor     edi, edi
    xor     esi, esi
    call    matmul_q4kf_set
%endif
    add     rsp, 296
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void transformer_decode_batch(const uint32 *tokens, const uint64 *pos,
;                               uint64 B, uint64 *const *kv_tables,
;                               float *logits)
; One forward pass for B (2 <= B <= PREFILL_BATCH_MAX) different sequences
; (worker slots): row b is token tokens[b] at position pos[b] of the
; sequence whose KV block table is kv_tables[b]. Each weight matrix is read
; once for all rows (bb_matmul); row b's logits go to logits + b * vocab * 4.
; Every row's bytes are those of transformer_forward(tokens[b], pos[b], 1)
; with that block table in g_ctx. The caller maps every position written.
; ----------------------------------------------------------------------------
transformer_decode_batch:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                     ; 3 pushes + 16 + ret = 48
    mov     [rel bb_pos], rsi
    mov     [rel bb_kv], rcx
    mov     [rel bb_logits], r8
    mov     r12, rdi
    mov     r13, rdx
    mov     rdi, rdx
    call    bb_rows_init
    mov     rdi, r12
    xor     esi, esi
    mov     rdx, r13
    mov     ecx, 1
    call    transformer_forward_batch
    xor     eax, eax
    mov     [rel bb_pos], rax
    mov     [rel bb_kv], rax
    mov     [rel bb_logits], rax
    mov     [rel bb_att_items], rax
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: bb_rows_init(B rdi), for transformer_decode_batch (bb_pos, bb_kv
; set). Row r gets a context (bb_rctx[r]): a copy of g_ctx with the row's KV
; block table, its q (BQKV[r]) and attention output (BATT[r]), its own
; attention scratch and chunks-left lines, and the chunk count of its
; position, so that one attention job (ga_rows) can run every row's items.
; bb_att_items = the items of all rows; it stays 0 when the scratch cannot
; be mapped (attention then runs row by row).
; Scratch per row: BUF_ATT_SCR's bytes (scores, then chunk results), then
; n_heads 64-byte lines; one mapping for PREFILL_BATCH_MAX rows, made at the
; first call and again when the model's shape changes.
; ----------------------------------------------------------------------------
bb_rows_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi                    ; B
    lea     rbx, [rel g_ctx]
    mov     qword [rel bb_att_items], 0

    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2                      ; scores
    mov     rcx, [rbx + CTX_MAX_SEQ]
    shr     rcx, ATT_CHUNK_SHIFT
    inc     rcx
    imul    rcx, [rbx + CTX_N_HEADS]
    mov     rdx, [rbx + CTX_HEAD_DIM]
    lea     rdx, [rdx * 4 + 64]
    imul    rcx, rdx                    ; chunk results
    add     rax, rcx
    add     rax, 63
    and     rax, -64
    mov     r14, rax                    ; offset of the chunks-left lines
    mov     rcx, [rbx + CTX_N_HEADS]
    shl     rcx, 6
    add     rax, rcx
    add     rax, 4095
    and     rax, -4096
    mov     r13, rax                    ; stride
    mov     rdi, [rel bb_scr]
    test    rdi, rdi
    jz      .map
    cmp     r13, [rel bb_scr_stride]
    jne     .remap
    cmp     r14, [rel bb_scr_left]
    je      .mapped
.remap:
    mov     rsi, [rel bb_scr_stride]
    imul    rsi, rsi, PREFILL_BATCH_MAX
    call    sys_munmap
    mov     qword [rel bb_scr], 0
.map:
    mov     rdi, r13
    imul    rdi, rdi, PREFILL_BATCH_MAX
    call    sys_mmap_anon
    test    rax, rax
    js      .out
    mov     [rel bb_scr], rax
    mov     [rel bb_scr_stride], r13
    mov     [rel bb_scr_left], r14
.mapped:
    ; items per row: units (heads, or pairs of heads with an even GQA
    ; ratio, as transformer_forward) times the row's chunks
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     rcx, [rbx + CTX_N_HEADS]
    test    eax, 1
    jnz     .units
    shr     rcx, 1
.units:
    mov     [rsp], rcx
    xor     r15d, r15d                  ; row
    xor     ebp, ebp                    ; items before it
.row:
    cmp     r15, r12
    jae     .rows_done
    lea     rax, [rel bb_att_first]
    mov     [rax + r15 * 8], rbp
    mov     r14, r15
    imul    r14, r14, CTX_GA_SIZE
    lea     rax, [rel bb_rctx]
    add     r14, rax
    mov     rdi, r14
    mov     rsi, rbx
    mov     ecx, CTX_SIZE / 8
    cld
    rep     movsq
    mov     rax, [rel bb_kv]
    mov     rax, [rax + r15 * 8]
    mov     [r14 + CTX_KV_TABLE], rax
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    imul    rax, r15
    add     rax, [rbx + CTX_BB_QKV]
    mov     [r14 + CTX_BUF_Q], rax
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    imul    rax, r15
    add     rax, [rbx + CTX_BB_ATT]
    mov     [r14 + CTX_BUF_ATT_OUT], rax
    mov     rax, [rel bb_scr_stride]
    imul    rax, r15
    add     rax, [rel bb_scr]
    mov     [r14 + CTX_BUF_ATT_SCR], rax
    add     rax, [rel bb_scr_left]
    mov     [r14 + CTX_GA_LEFT], rax
    mov     rax, [rel bb_pos]
    mov     rax, [rax + r15 * 8]
    shr     rax, ATT_CHUNK_SHIFT
    inc     rax
    mov     [r14 + CTX_GA_NCHUNK], rax
    imul    rax, [rsp]
    add     rbp, rax
    inc     r15
    jmp     .row
.rows_done:
    lea     rax, [rel bb_att_first]
    mov     [rax + r15 * 8], rbp
    mov     [rel bb_att_items], rbp
.out:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

%ifdef QWEN35
; ----------------------------------------------------------------------------
; void l2norm128(float *x /*rdi*/):  x *= 1/sqrt(sum(x^2) + 1e-6)   (n = 128)
; ----------------------------------------------------------------------------
l2norm128:
    push    rbx
    mov     rbx, rdi
    mov     rsi, rdi
    mov     edx, 128
    call    dot_f32_avx2                ; xmm0 = sum(x^2)
    vaddss  xmm0, xmm0, [rel t_l2eps]
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm0, xmm1, xmm0
    mov     rdi, rbx
    mov     esi, 128
    call    scale_f32_avx2
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void deltanet_layer(const u64 *slots /*rdi: 12 absolute descriptor-slot pointers*/, u64 lin_ord /*rsi*/)
; Gated DeltaNet mixer, BSP only. In: BUF_XB = normed input. Out: BUF_XB = out_proj result
; (residual not added). Slots: 2 W_proj[qkv|z] 3 W_out 6 conv_w 7 negExpA 8 dt_bias 9 gnorm_w 10 W_b 11 W_a.
; ----------------------------------------------------------------------------
; ----------------------------------------------------------------------------
; q35_mm(W rdi, x rsi, out rdx, M rcx, K r8, slot r9 = 2..5): tp_matmul_q8_0 of
; a matrix of layer q35_l by its weight types (q35_lt): W_proj's first run,
; then its pieces, each for its rows of out
; ----------------------------------------------------------------------------
q35_mm:
%if Q35B
    cmp     dword [rel q35b_on], 0
    jne     q35b_park                   ; a prompt chunk: batched (q35b_chunk)
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes + 24 + ret = 80
    mov     rax, [rel q35_l]
    imul    rax, rax, LT_SZ
    lea     rbx, [rel q35_lt]
    add     rbx, rax                    ; the layer's entry
    mov     r14, rdi
    mov     rbp, rsi
    mov     r12, rdx
    mov     r15, rcx
    mov     r13, r8
    mov     [rsp], r9
    cmp     r9d, 2
    jne     .one
    mov     eax, [rbx + LT_PROJM]
    test    eax, eax
    cmovnz  r15, rax                    ; W_proj's own rows
.one:
%if FAST_Q8
    movzx   edi, byte [rbx + LT_WT + r9 - 2]
    call    matmul_set_wq4
%endif
    mov     rdi, r14
    mov     rsi, rbp
    mov     rdx, r12
    mov     rcx, r15
    mov     r8, r13
    call    tp_matmul_q8_0
    cmp     qword [rsp], 2
    jne     .done
    xor     r14d, r14d                  ; piece
.pc:
    cmp     r14d, [rbx + LT_NPC]
    jae     .done
    mov     r15, r14
    shl     r15, 4
    lea     r15, [rbx + r15 + LT_PC]
%if FAST_Q8
    movzx   edi, byte [rbx + LT_PCWT + r14]
    call    matmul_set_wq4
%endif
    lea     rax, [rel g_ctx]
    mov     rdi, [r15 + PC_OFF]
    add     rdi, [rax + CTX_MMAP_BASE]
    mov     rsi, rbp
    mov     edx, [r15 + PC_ROW]
    lea     rdx, [r12 + rdx*4]
    mov     ecx, [r15 + PC_M]
    mov     r8, r13
    call    tp_matmul_q8_0
    inc     r14d
    jmp     .pc
.done:
%if FAST_Q8
    xor     edi, edi
    call    matmul_set_wq4
%endif
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if Q35B
; ----------------------------------------------------------------------------
; Qwen3.5 prompt chunks (Linux build). transformer_prefill hands q35b_chunk
; the tokens the ARM engine reads in one prompt chunk (up to Q35_PF_CHUNK).
; Each token runs transformer_forward on its own stack (a coroutine) and its
; own buffers (the per-token CTX_BUF_* pointers below); at every q35_mm it
; parks (q35b_park). When all of them have parked at the same matmul, it runs
; once over the chunk's tokens (q35b_mm_run: the batched kernels, each row of
; each token the 1-token kernel's, so the same bytes), and the tokens resume
; in order. Everything between two matmuls - norms, RoPE, the KV store,
; attention, the DeltaNet conv and state update - runs token by token in
; order on the calling thread, as one token at a time does, so the shared
; state (KV cache, DeltaNet state and conv history) sees the same sequence.
; The batched matmuls run on the VNNI / AMX kernels where the CPU has them
; (q8f_batch_range for Q8_0 rows, q4kv_batch_range for exact Q4_K rows: the
; exact arithmetic, so the same bytes). Fast mode: Q4_K rows take q4kf for
; every token of the chunk, as the ARM engine's chunk arithmetic
; (q35_kf_prep for one token).
; ----------------------------------------------------------------------------
%define Q35B_NF     10                  ; per-token buffer pointers in g_ctx
%define Q35B_STK    (256 * 1024)        ; stack per token

; q35b_swap(rdi &save_sp, rsi new_sp): switch stacks (callee-saved registers
; on each stack). New stacks are prepared as a saved frame (q35b_chunk).
q35b_swap:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     [rdi], rsp
    mov     rsp, rsi
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; A token's coroutine: transformer_forward(token, pos + i, no logits)
q35b_entry:
    sub     rsp, 8
    mov     rax, [rel q35b_cur]
    mov     rcx, [rel q35b_tok]
    mov     edi, [rcx + rax*4]
    mov     rsi, [rel q35b_pos]
    add     rsi, rax
    xor     edx, edx
    call    transformer_forward
    mov     rax, [rel q35b_cur]
    lea     rcx, [rel q35b_done]
    mov     byte [rcx + rax], 1
    inc     qword [rel q35b_ndone]
    lea     rdi, [rel q35b_sp]
    lea     rdi, [rdi + rax*8]
    mov     rsi, [rel q35b_msp]
    call    q35b_swap
    ud2                                 ; never resumed

; q35_mm while a chunk runs: record this token's input and output, back to
; the scheduler; returns to q35_mm's caller once the chunk's matmul is done
q35b_park:
    mov     rax, [rel q35b_cur]
    lea     r10, [rel q35b_x]
    mov     [r10 + rax*8], rsi
    lea     r10, [rel q35b_out]
    mov     [r10 + rax*8], rdx
    test    rax, rax
    jnz     .chk
    mov     [rel q35b_W], rdi
    mov     [rel q35b_M], rcx
    mov     [rel q35b_K], r8
    mov     [rel q35b_kind], r9
    jmp     .go
.chk:
    cmp     rdi, [rel q35b_W]           ; every token at the same matmul
    jne     .bad
    cmp     r9, [rel q35b_kind]
    jne     .bad
.go:
    inc     qword [rel q35b_npark]
    lea     rdi, [rel q35b_sp]
    lea     rdi, [rdi + rax*8]
    mov     rsi, [rel q35b_msp]
    sub     rsp, 8
    call    q35b_swap
    add     rsp, 8
    ret
.bad:
    ud2

; q35b_jpark(edi kind): a token's work between two matmuls that runs once
; over the chunk's tokens (kind Q35B_JDN: dn_chunk_range; Q35B_JATT: the
; attention of every token in one job): back to the scheduler, which runs it
; when every token has parked here; returns to the caller after it ran.
; Clobbers the caller-saved registers, as a call.
q35b_jpark:
    mov     rax, [rel q35b_cur]
    test    rax, rax
    jnz     .chk
    mov     qword [rel q35b_W], 0
    mov     [rel q35b_kind], rdi
    jmp     .go
.chk:
    cmp     qword [rel q35b_W], 0
    jne     .bad
    cmp     rdi, [rel q35b_kind]
    jne     .bad
.go:
    inc     qword [rel q35b_npark]
    lea     rdi, [rel q35b_sp]
    lea     rdi, [rdi + rax*8]
    mov     rsi, [rel q35b_msp]
    sub     rsp, 8
    call    q35b_swap
    add     rsp, 8
    ret
.bad:
    ud2

; Internal: q35b_size -> rax = 1 when the buffers fit the model (allocating
; them on first use or when the model grew), 0 if not
q35b_size:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     rbx, [rel g_ctx]
    ; Q region: [q | k | v | gate] of an attention layer, [qkv | z] of a DeltaNet layer
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_GATE_DIM]
    mov     rcx, [rbx + CTX_CONV_DIM]
    add     rcx, [rbx + CTX_VAL_DIM]
    cmp     rcx, rax
    cmova   rax, rcx
    mov     r12, rax                    ; max M of a proj matmul
    shl     rax, 2
    mov     rcx, [rbx + CTX_BUF_V]
    sub     rcx, [rbx + CTX_BUF_Q]
    mov     rdx, [rbx + CTX_KV_DIM]
    add     rdx, [rbx + CTX_GATE_DIM]
    lea     rcx, [rcx + rdx*4]
    cmp     rcx, rax
    cmova   rax, rcx
    add     rax, 63
    and     rax, -64
    mov     r13, rax                    ; Q region bytes
    ; gate | up
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    lea     rax, [rax*8]
    mov     rcx, [rbx + CTX_BUF_UP]
    sub     rcx, [rbx + CTX_BUF_GATE]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    lea     rcx, [rcx + rdx*4]
    cmp     rcx, rax
    cmova   rax, rcx
    add     rax, 63
    and     rax, -64
    mov     r14, rax                    ; gate | up bytes
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    add     rax, rax
    cmp     rax, r12
    cmova   r12, rax
    mov     rax, [rbx + CTX_DIM]
    cmp     rax, r12
    cmova   r12, rax                    ; max M
    mov     eax, [rel q35_moe_f]        ; (a mixture's expert rows)
    cmp     rax, r12
    cmova   r12, rax
    ; offsets: X, XB, Q, ATT_OUT, GATE, COS, SIN
    mov     rdx, [rbx + CTX_DIM]
    shl     rdx, 2
    add     rdx, 63
    and     rdx, -64                    ; dim bytes
    xor     eax, eax
    mov     [rel q35b_off + 0*8], rax   ; X
    add     rax, rdx
    mov     [rel q35b_off + 1*8], rax   ; XB
    add     rax, rdx
    mov     [rel q35b_off + 2*8], rax   ; Q
    mov     rcx, [rbx + CTX_BUF_K]
    sub     rcx, [rbx + CTX_BUF_Q]
    add     rcx, rax
    mov     [rel q35b_off + 3*8], rcx   ; K
    mov     rcx, [rbx + CTX_BUF_V]
    sub     rcx, [rbx + CTX_BUF_Q]
    add     rcx, rax
    mov     [rel q35b_off + 4*8], rcx   ; V
    add     rax, r13
    mov     [rel q35b_off + 5*8], rax   ; ATT_OUT
    mov     rcx, [rbx + CTX_Q_DIM]
    mov     r8, [rbx + CTX_VAL_DIM]
    cmp     r8, rcx
    cmova   rcx, r8
    shl     rcx, 2
    add     rcx, 63
    and     rcx, -64
    add     rax, rcx
    mov     [rel q35b_off + 6*8], rax   ; GATE
    mov     rcx, [rbx + CTX_BUF_UP]
    sub     rcx, [rbx + CTX_BUF_GATE]
    add     rcx, rax
    mov     [rel q35b_off + 7*8], rcx   ; UP
    add     rax, r14
    mov     rcx, [rbx + CTX_ROT_DIM]
    shl     rcx, 1                      ; (rot / 2) floats
    add     rcx, 64
    and     rcx, -64
    mov     [rel q35b_off + 8*8], rax   ; COS
    add     rax, rcx
    mov     [rel q35b_off + 9*8], rax   ; SIN
    add     rax, rcx
    add     rax, 4096 + 64
    and     rax, -4096
    mov     r15, rax                    ; per-token bytes
    ; need: PREFILL_BATCH_MAX * (tsz + maxM * 4 + stack)
    mov     rcx, r12
    shl     rcx, 2
    add     rcx, 4095
    and     rcx, -4096
    lea     rax, [r15 + rcx + Q35B_STK]
    imul    rax, rax, PREFILL_BATCH_MAX
    cmp     rax, [rel q35b_bytes]
    jbe     .fits
    push    rax
    push    rcx
    mov     rdi, [rel q35b_mem]
    test    rdi, rdi
    jz      .new
    mov     rsi, [rel q35b_bytes]
    call    sys_munmap
    mov     qword [rel q35b_mem], 0
    mov     qword [rel q35b_bytes], 0
.new:
    mov     rdi, [rsp + 8]
    call    sys_mmap_anon
    pop     rcx
    pop     rdx
    cmp     rax, -4096
    ja      .fail
    test    rax, rax
    jz      .fail
    mov     [rel q35b_mem], rax
    mov     [rel q35b_bytes], rdx
.fits:
    mov     rax, [rel q35b_mem]
    mov     [rel q35b_buf], rax
    mov     [rel q35b_tsz], r15
    mov     rdx, r15
    imul    rdx, rdx, PREFILL_BATCH_MAX
    add     rax, rdx
    mov     [rel q35b_tmp], rax
    mov     [rel q35b_maxm], r12
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rel q35b_stk], rax
    mov     eax, 1
    jmp     .ret
.fail:
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint32 q35b_chunk(const uint32 *tokens, uint64 c (2..PREFILL_BATCH_MAX),
;                   uint64 pos): the chunk's tokens at pos .. pos + c - 1,
; no logits. 0 (nothing done) when the buffers cannot be had.
; ----------------------------------------------------------------------------
q35b_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     [rel q35b_tok], rdi
    mov     [rel q35b_n], rsi
    mov     [rel q35b_pos], rdx
    call    q35b_size
    test    eax, eax
    jz      .ret
    lea     rbx, [rel g_ctx]
    xor     ecx, ecx
.save:
    lea     rax, [rel q35b_fld]
    mov     rdx, [rax + rcx*8]
    mov     rax, [rbx + rdx]
    lea     rdx, [rel q35b_base]
    mov     [rdx + rcx*8], rax
    inc     ecx
    cmp     ecx, Q35B_NF
    jb      .save
    xor     r12d, r12d
.init:
    cmp     r12, [rel q35b_n]
    jae     .init_done
    mov     rax, r12
    imul    rax, rax, Q35B_STK
    add     rax, [rel q35b_stk]
    add     rax, Q35B_STK - 72
    lea     rcx, [rel q35b_entry]
    mov     [rax + 56], rcx
    lea     rcx, [rel q35b_sp]
    mov     [rcx + r12*8], rax
    lea     rcx, [rel q35b_done]
    mov     byte [rcx + r12], 0
    inc     r12
    jmp     .init
.init_done:
    mov     qword [rel q35b_ndone], 0
    mov     dword [rel q35b_on], 1
.round:
    mov     qword [rel q35b_npark], 0
    xor     r12d, r12d
.res:
    cmp     r12, [rel q35b_n]
    jae     .res_done
    lea     rcx, [rel q35b_done]
    cmp     byte [rcx + r12], 0
    jne     .res_next
    mov     [rel q35b_cur], r12
    mov     r13, r12
    imul    r13, [rel q35b_tsz]
    add     r13, [rel q35b_buf]         ; the token's buffers
    xor     ecx, ecx
.ptr:
    lea     rax, [rel q35b_off]
    mov     rdx, [rax + rcx*8]
    add     rdx, r13
    lea     rax, [rel q35b_fld]
    mov     rax, [rax + rcx*8]
    mov     [rbx + rax], rdx
    inc     ecx
    cmp     ecx, Q35B_NF
    jb      .ptr
    lea     rdi, [rel q35b_msp]
    lea     rcx, [rel q35b_sp]
    mov     rsi, [rcx + r12*8]
    call    q35b_swap
.res_next:
    inc     r12
    jmp     .res
.res_done:
    mov     rax, [rel q35b_ndone]
    cmp     rax, [rel q35b_n]
    je      .fin
    test    rax, rax
    jnz     .bad
    mov     rax, [rel q35b_npark]
    cmp     rax, [rel q35b_n]
    jne     .bad
    mov     rax, [rel q35b_kind]
    cmp     rax, Q35B_JDN
    je      .jdn
    cmp     rax, Q35B_JATT
    je      .jatt
    cmp     rax, Q35B_JMOE
    je      .jmoe
    call    q35b_mm_run
    jmp     .round
.jdn:
    lea     rdi, [rel dn_chunk_range]   ; every key head over the tokens in order
    mov     rsi, [rbx + CTX_KEY_DIM]
    shr     rsi, 7
    call    tp_run
    jmp     .round
.jatt:
    call    q35b_att_run
    jmp     .round
.jmoe:
    call    moe_chunk                   ; the chunk's FFN, by expert
    jmp     .round
.bad:
    ud2
.fin:
    mov     dword [rel q35b_on], 0
    xor     ecx, ecx
.rest:
    lea     rax, [rel q35b_base]
    mov     rdx, [rax + rcx*8]
    lea     rax, [rel q35b_fld]
    mov     rax, [rax + rcx*8]
    mov     [rbx + rax], rdx
    inc     ecx
    cmp     ecx, Q35B_NF
    jb      .rest
    mov     eax, 1
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: q35b_mm_run - the parked q35_mm (q35b_W/M/K/kind, the layer in
; q35_l) over every token of the chunk, pieces too, as q35_mm does
q35b_mm_run:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rax, [rel q35_l]
    imul    rax, rax, LT_SZ
    lea     rbx, [rel q35_lt]
    add     rbx, rax
    mov     r14, [rel q35b_W]
    mov     r15, [rel q35b_M]
    mov     r13, [rel q35b_K]
    mov     rbp, [rel q35b_kind]
    cmp     ebp, 2
    jne     .one
    mov     eax, [rbx + LT_PROJM]
    test    eax, eax
    cmovnz  r15, rax
.one:
    movzx   edi, byte [rbx + LT_WT + rbp - 2]
    call    matmul_set_wq4
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, r13
    xor     ecx, ecx
    call    q35b_bmm
    cmp     ebp, 2
    jne     .done
    xor     r12d, r12d
.pc:
    cmp     r12d, [rbx + LT_NPC]
    jae     .done
    mov     rax, r12
    shl     rax, 4
    lea     r14, [rbx + rax + LT_PC]
    movzx   edi, byte [rbx + LT_PCWT + r12]
    call    matmul_set_wq4
    lea     rax, [rel g_ctx]
    mov     rdi, [r14 + PC_OFF]
    add     rdi, [rax + CTX_MMAP_BASE]
    mov     esi, [r14 + PC_M]
    mov     rdx, r13
    mov     ecx, [r14 + PC_ROW]
    shl     rcx, 2
    call    q35b_bmm
    inc     r12d
    jmp     .pc
.done:
    xor     edi, edi
    call    matmul_set_wq4
    cmp     ebp, 4
    jne     .ret
    lea     rdi, [rel q35b_swiglu]      ; gate | up: the tokens' SwiGLU across the pool
    mov     rsi, [rel q35b_n]
    call    tp_run
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: q35b_swiglu(i0, i1) (tp_run): gate = silu(gate) * up of tokens
; [i0, i1), as transformer_forward after the gate | up matmul
q35b_swiglu:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    cmp     rbx, r12
    jae     .done
    mov     r13, rbx
    imul    r13, [rel q35b_tsz]
    add     r13, [rel q35b_buf]
    mov     rdi, [rel q35b_off + 6*8]
    add     rdi, r13
    mov     rsi, [rel q35b_off + 7*8]
    add     rsi, r13
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_HIDDEN_DIM]
    call    silu_mul_avx2
    inc     rbx
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: q35b_bmm(W rdi, M rsi, K rdx, row offset bytes rcx): out_t +
; offset = W @ x_t for every token t of the chunk, through the batched kernels
q35b_bmm:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r13, rdx
    mov     r14, rcx
    cmp     rbp, [rel q35b_maxm]
    ja      .bad
    xor     r15d, r15d                  ; 1: q4kf (fast mode, Q4_K)
    cmp     dword [rel g_q35f_on], 0
    je      .q
    cmp     dword [rel g_q35vnni], 0
    je      .q
    cmp     dword [rel g_q4kf_off], 0
    jne     .q
    cmp     dword [rel g_wq4], 2
    jne     .q
    test    r13d, 255
    jnz     .q
    cmp     r13, PREFILL_MAX_K
    ja      .q
    mov     r15d, 1
.q:
    cmp     dword [rel q35b_noq], 0     ; inputs quantized by the call before (moe_chunk)
    jne     .qdone
    ; the tokens' inputs, quantized across the pool (each token on its own
    ; slot: the same bytes); whole groups of 16 tokens per claim where the
    ; tables hold 16 tokens per cache line (q4kf, AMX)
    mov     [rel q35b_qk], r13
    mov     [rel q35b_qkf], r15d
    cmp     qword [rel q35b_n], Q35B_QMAIN
    ja      .qpool
    cmp     dword [rel q35b_qmain], 0   ; moe_chunk: an expert's few tokens on this
    je      .qpool                      ; thread (the same bytes, no dispatch)
    xor     edi, edi
    mov     rsi, [rel q35b_n]
    call    q35b_qjob
    jmp     .qdone
.qpool:
    mov     eax, r15d
    or      eax, [rel g_q8amx]
    jz      .qrun
    mov     qword [rel tp_chunk_align], 16
.qrun:
    lea     rdi, [rel q35b_qjob]
    mov     rsi, [rel q35b_n]
    call    tp_run
    mov     qword [rel tp_chunk_align], 0
.qdone:
    test    r15d, r15d
    jz      .mm
    mov     rax, [rel q35b_n]
    mov     [rel q4kf_nf], rax
    mov     dword [rel q35_kf_on], 1
.mm:
    ; the tokens' outputs evenly spaced, at least M floats apart (the same
    ; field of each token's buffers; moe_chunk's arrays): the kernels write
    ; them in place, else into q35b_tmp, copied
    mov     rax, [rel q35b_out]
    mov     rdx, [rel q35b_tsz]
    cmp     qword [rel q35b_n], 2
    jb      .inplace
    mov     rdx, [rel q35b_out + 8]
    sub     rdx, rax
    lea     rcx, [rbp*4]
    cmp     rdx, rcx
    jl      .staged
    lea     rsi, [rel q35b_out]
    mov     ecx, 1
.ochk:
    cmp     rcx, [rel q35b_n]
    jae     .inplace
    add     rax, rdx
    cmp     rax, [rsi + rcx*8]
    jne     .staged
    inc     rcx
    jmp     .ochk
.inplace:
    mov     [rel q8b_out_stride], rdx
    mov     rax, [rel q35b_n]
    mov     [rel q8b_n], rax
    mov     rdi, rbx
    xor     esi, esi
    mov     rdx, [rel q35b_out]
    add     rdx, r14
    mov     rcx, rbp
    mov     r8, r13
    call    tp_matmul_q8_0
    mov     qword [rel q8b_n], 0
    mov     dword [rel q35_kf_on], 0
    jmp     .sdone
.staged:
    mov     rax, rbp
    shl     rax, 2
    mov     [rel q8b_out_stride], rax
    mov     rax, [rel q35b_n]
    mov     [rel q8b_n], rax
    mov     rdi, rbx
    xor     esi, esi
    mov     rdx, [rel q35b_tmp]
    mov     rcx, rbp
    mov     r8, r13
    call    tp_matmul_q8_0
    mov     qword [rel q8b_n], 0
    mov     dword [rel q35_kf_on], 0
    xor     r12d, r12d
.slp:
    cmp     r12, [rel q35b_n]
    jae     .sdone
    lea     rax, [rel q35b_out]
    mov     rdi, [rax + r12*8]
    add     rdi, r14
    mov     rsi, r12
    imul    rsi, rbp
    shl     rsi, 2
    add     rsi, [rel q35b_tmp]
    mov     rcx, rbp
    cld
    rep movsd
    inc     r12
    jmp     .slp
.sdone:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.bad:
    ud2

; Internal: q35b_att_run - the attention of the chunk's tokens (parked at
; Q35B_JATT, their K and V stored): each token gets a context (g_ctx with its
; q, att_out and scratch, as transformer_decode_batch's rows) and its items
; (gqa_attn_range's, ga_attend's chunks); one tp_run over all of them.
q35b_att_run:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    ; per token: scores, chunk results, chunks-left lines (bb_rows_init's layout)
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2
    mov     rcx, [rbx + CTX_MAX_SEQ]
    shr     rcx, ATT_CHUNK_SHIFT
    inc     rcx
    imul    rcx, [rbx + CTX_N_HEADS]
    mov     rdx, [rbx + CTX_HEAD_DIM]
    lea     rdx, [rdx * 4 + 64]
    imul    rcx, rdx
    add     rax, rcx
    add     rax, 63
    and     rax, -64
    mov     r14, rax                    ; offset of the chunks-left lines
    mov     rcx, [rbx + CTX_N_HEADS]
    shl     rcx, 6
    add     rax, rcx
    add     rax, 4095
    and     rax, -4096
    mov     r13, rax                    ; stride
    mov     rdi, [rel q35b_ascr]
    test    rdi, rdi
    jz      .map
    cmp     r13, [rel q35b_astride]
    jne     .remap
    cmp     r14, [rel q35b_aleft]
    je      .mapped
.remap:
    mov     rsi, [rel q35b_astride]
    imul    rsi, rsi, PREFILL_BATCH_MAX
    call    sys_munmap
    mov     qword [rel q35b_ascr], 0
.map:
    mov     rdi, r13
    imul    rdi, rdi, PREFILL_BATCH_MAX
    call    sys_mmap_anon
    test    rax, rax
    js      .one                        ; no scratch: token by token
    mov     [rel q35b_ascr], rax
    mov     [rel q35b_astride], r13
    mov     [rel q35b_aleft], r14
.mapped:
    xor     r15d, r15d                  ; token
    xor     ebp, ebp                    ; items before it
.row:
    cmp     r15, [rel q35b_n]
    jae     .rows_done
    lea     rax, [rel q35b_afirst]
    mov     [rax + r15*8], rbp
    mov     r14, r15
    imul    r14, r14, CTX_GA_SIZE
    lea     rax, [rel q35b_rctx]
    add     r14, rax
    mov     rdi, r14
    mov     rsi, rbx
    mov     ecx, CTX_SIZE / 8
    cld
    rep     movsq
    mov     r12, r15
    imul    r12, [rel q35b_tsz]
    add     r12, [rel q35b_buf]         ; the token's buffers
    mov     rax, [rel q35b_off + 2*8]
    add     rax, r12
    mov     [r14 + CTX_BUF_Q], rax
    mov     rax, [rel q35b_off + 5*8]
    add     rax, r12
    mov     [r14 + CTX_BUF_ATT_OUT], rax
    mov     rax, [rel q35b_astride]
    imul    rax, r15
    add     rax, [rel q35b_ascr]
    mov     [r14 + CTX_BUF_ATT_SCR], rax
    add     rax, [rel q35b_aleft]
    mov     [r14 + CTX_GA_LEFT], rax
    mov     rdx, rax
    lea     rax, [rel q35b_apos]
    mov     rax, [rax + r15*8]
    shr     rax, ATT_CHUNK_SHIFT
    inc     rax
    mov     [r14 + CTX_GA_NCHUNK], rax
    cmp     rax, 1
    je      .items
    ; chunks still to finish, per head (ga_attend)
    mov     rcx, [rbx + CTX_N_HEADS]
.gl:
    mov     [rdx], eax
    add     rdx, 64
    dec     rcx
    jnz     .gl
.items:
    imul    rax, [rel q35b_aun]
    add     rbp, rax
    inc     r15
    jmp     .row
.rows_done:
    lea     rax, [rel q35b_afirst]
    mov     [rax + r15*8], rbp
    lea     rdi, [rel q35b_ga_rows]
    mov     rsi, rbp
    call    tp_run
    jmp     .ret
.one:
    ; token by token on g_ctx's scratch, as transformer_forward
    xor     r15d, r15d
.one_lp:
    cmp     r15, [rel q35b_n]
    jae     .ret
    mov     r12, r15
    imul    r12, [rel q35b_tsz]
    add     r12, [rel q35b_buf]
    mov     rax, [rel q35b_off + 2*8]
    add     rax, r12
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rel q35b_off + 5*8]
    add     rax, r12
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rdi, [rel q35b_alo]
    lea     rax, [rel q35b_apos]
    mov     rsi, [rax + r15*8]
    mov     rdx, [rel q35b_apk]
    mov     rcx, [rel q35b_aun]
    call    ga_attend
    inc     r15
    jmp     .one_lp
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: q35b_ga_rows(i0, i1) (tp_run): items [i0, i1) of the chunk's
; attention; token t owns items q35b_afirst[t] .. q35b_afirst[t + 1] - 1,
; gqa_attn_range's items of that token, run in its context
q35b_ga_rows:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    lea     r14, [rel q35b_afirst]
    xor     r15d, r15d                  ; token
.find:
    cmp     r12, [r14 + r15*8 + 8]
    jb      .run
    inc     r15
    jmp     .find
.run:
    cmp     r12, r13
    jae     .done
    mov     rbx, [r14 + r15*8 + 8]      ; end of the token's items
    cmp     rbx, r13
    jbe     .end_ok
    mov     rbx, r13
.end_ok:
    mov     rdi, [rel q35b_alo]
    lea     rax, [rel q35b_apos]
    mov     rsi, [rax + r15*8]
    mov     rdx, [rel q35b_apk]
    mov     rcx, r12
    sub     rcx, [r14 + r15*8]
    mov     r8, rbx
    sub     r8, [r14 + r15*8]
    mov     r9, r15
    imul    r9, r9, CTX_GA_SIZE
    lea     rax, [rel q35b_rctx]
    add     r9, rax
    call    gqa_attn_ctx
    mov     r12, rbx
    inc     r15
    jmp     .run
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: q35b_qjob(i0, i1) (tp_run): tokens [i0, i1) of the chunk's
; matmul input into their batch slots, q4kf's inputs when q35b_qkf
q35b_qjob:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    cmp     rbx, r12
    jae     .done
    lea     rax, [rel q35b_x]
    mov     rdi, [rax + rbx*8]
    mov     rsi, [rel q35b_qk]
    mov     rdx, rbx
    cmp     dword [rel q35b_qkf], 0
    je      .q8
    call    q4kf_quant
    jmp     .next
.q8:
    call    q8v_quant                   ; slot b, and the VNNI / AMX kernels' tables
.next:
    inc     rbx
    jmp     .lp
.done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
%endif

deltanet_layer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; 6 pushes + 56 + ret = 112 -> 16B aligned
    ; [rsp + 24] dec f32, [rsp + 28] beta f32, [rsp + 32] sp f64, [rsp + 40] qscale f32, [rsp + 48] row bytes
    lea     rbx, [rel g_ctx]
    mov     rbp, rdi
    mov     r13, rsi                    ; lin_ord

    ; q scale = (float)(1.0 / sqrt(Dk))   (f64 math, as in the numpy reference)
    vcvtsi2sd xmm0, xmm0, qword [rbx + CTX_LIN_DIM]
    vsqrtsd xmm0, xmm0, xmm0
    vmovsd  xmm1, [rel d_one]
    vdivsd  xmm1, xmm1, xmm0
    vcvtsd2ss xmm1, xmm1, xmm1
    vmovss  [rsp + 40], xmm1

    ; [qkv | z] = W_proj @ xb  (one fused matmul)
    mov     rdi, [rbp + 8*2]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_Q]
    mov     rcx, [rbx + CTX_CONV_DIM]
    add     rcx, [rbx + CTX_VAL_DIM]
    mov     r8,  [rbx + CTX_DIM]
    mov     r9d, 2
    call    q35_mm
%if Q35B
    cmp     dword [rel q35_tiled], 0    ; a GGUF file's tiled value heads: per value
    jne     .dn_tok                     ; head below, a chunk's tokens too, each in
    cmp     dword [rel q35b_on], 0      ; turn (dn_dec_kh and dn_chunk_range group
    jne     .dn_chunk                   ; them by key head)
    ; one token on the pool, as a prompt chunk's: per key head (dn_dec_kh)
    ; the conv of its channels, SiLU, the l2norms, then its value heads (a,
    ; b, the state update, the gated norm, silu(z) * o)
    lea     rax, [rel g_dn_job]
    mov     [rax + 0], r13              ; lin_ord
    mov     rcx, [rbp + 8*7]
    mov     [rax + 8], rcx              ; negExpA
    mov     rcx, [rbp + 8*8]
    mov     [rax + 16], rcx             ; dt_bias
    mov     rcx, [rbp + 8*9]
    mov     [rax + 24], rcx             ; gnorm_w
    mov     ecx, [rsp + 40]
    mov     [rax + 32], ecx             ; q scale
    mov     rcx, [rbp + 8*11]
    mov     [rax + 40], rcx             ; W_a
    mov     rcx, [rbp + 8*10]
    mov     [rax + 48], rcx             ; W_b
    mov     rcx, [rbp + 8*6]
    mov     [rax + 56], rcx             ; conv taps
    lea     rdi, [rel dn_dec_kh]
    mov     rsi, [rbx + CTX_KEY_DIM]
    shr     rsi, 7                      ; key heads
    call    tp_run
    mov     r14, [rbx + CTX_CONV_DIM]
    shl     r14, 2
    add     r14, [rbx + CTX_BUF_Q]      ; z region (silu(z) * o done)
    jmp     .z_done
.dn_tok:
%endif

    ; a[h] = W_a[h] . xb, b[h] = W_b[h] . xb  (fp32 weights, fp32 dots) -> MISC[0..], MISC[256..]
    mov     r14, [rbp + 8*11]           ; W_a row ptr
    mov     r15, [rbp + 8*10]           ; W_b row ptr
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     [rsp + 48], rax             ; row bytes
    xor     r12d, r12d
.ab_lp:
    cmp     r12, [rbx + CTX_LIN_HEADS]
    jae     .ab_done
    mov     rdi, r14
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    mov     rax, [rbx + CTX_BUF_MISC]
    vmovss  [rax + r12*4], xmm0
    mov     rdi, r15
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    mov     rax, [rbx + CTX_BUF_MISC]
    vmovss  [rax + 256 + r12*4], xmm0
    add     r14, [rsp + 48]
    add     r15, [rsp + 48]
    inc     r12
    jmp     .ab_lp
.ab_done:

    ; causal depthwise conv (k=4) over the 6144 qkv channels, then SiLU
    mov     rsi, [rbx + CTX_CONV_DIM]
    imul    rsi, r13
    imul    rsi, 12                     ; lin_ord * conv_dim * 3 rows * 4 B
    add     rsi, [rbx + CTX_BUF_DN_CONV]
    mov     rdi, [rbx + CTX_BUF_Q]
    mov     rdx, [rbp + 8*6]
    mov     rcx, [rbx + CTX_CONV_DIM]
    call    conv4_step_avx2
    mov     rdi, [rbx + CTX_BUF_Q]
    mov     rsi, [rbx + CTX_BUF_ONES]
    mov     rdx, [rbx + CTX_CONV_DIM]
    call    silu_mul_avx2

    ; key heads: l2norm q (then the q scale) and k, once per key head; value head h reads key head
    ; h / group (Hugging Face: repeat_interleave of q and k over the value heads)
    mov     r14, [rbx + CTX_BUF_Q]      ; q_kh
    mov     r15, [rbx + CTX_KEY_DIM]
    shl     r15, 2
    add     r15, r14                    ; k_kh
    mov     r12, [rbx + CTX_KEY_DIM]
    shr     r12, 7                      ; Hk
.kh_lp:
    mov     rdi, r14
    call    l2norm128
    mov     rdi, r14
    mov     esi, 128
    vmovss  xmm0, [rsp + 40]
    call    scale_f32_avx2
    mov     rdi, r15
    call    l2norm128
    add     r14, 512
    add     r15, 512
    dec     r12
    jnz     .kh_lp

    ; value heads are independent: g/beta, recurrence, gated rmsnorm -> BUF_ATT_OUT (SMP job kind K=1)
    lea     rax, [rel g_dn_job]
    mov     [rax + 0], r13              ; lin_ord
    mov     rcx, [rbp + 8*7]
    mov     [rax + 8], rcx              ; negExpA
    mov     rcx, [rbp + 8*8]
    mov     [rax + 16], rcx             ; dt_bias
    mov     rcx, [rbp + 8*9]
    mov     [rax + 24], rcx             ; gnorm_w
    mov     ecx, [rsp + 40]
    mov     [rax + 32], ecx             ; q scale
    mov     rdi, [rbx + CTX_LIN_HEADS]
%ifdef BARE_METAL
    call    tp_deltanet
%else
    mov     rsi, rdi
%if Q35B
    cmp     dword [rel q35_tiled], 0    ; (tiled value heads: on the pool, one head an item)
    je      .dn_heads_one
    lea     rdi, [rel deltanet_heads_range]
    call    tp_run
    jmp     .dn_heads_done
.dn_heads_one:
%endif
    xor     edi, edi
    call    deltanet_heads_range
.dn_heads_done:
%endif
    mov     r14, [rbx + CTX_CONV_DIM]
    shl     r14, 2
    add     r14, [rbx + CTX_BUF_Q]      ; z region
    mov     rdi, r14
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_VAL_DIM]
    call    silu_mul_avx2               ; z = silu(z) * on
.z_done:

    mov     rdi, [rbp + 8*3]            ; out_proj
    mov     rsi, r14
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_VAL_DIM]
    mov     r9d, 3
    call    q35_mm

    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if Q35B
    ; a prompt chunk: the tokens park here after the [qkv | z] matmul; then
    ; one job runs each key head over the tokens in order (dn_chunk_range):
    ; the conv of its channels, SiLU, the l2norms, and its value heads (a, b,
    ; the state update, the gated norm, silu(z) * o), as ARM's chunk
.dn_chunk:
    lea     rax, [rel g_dn_job]
    mov     [rax + 0], r13              ; lin_ord
    mov     rcx, [rbp + 8*7]
    mov     [rax + 8], rcx              ; negExpA
    mov     rcx, [rbp + 8*8]
    mov     [rax + 16], rcx             ; dt_bias
    mov     rcx, [rbp + 8*9]
    mov     [rax + 24], rcx             ; gnorm_w
    mov     ecx, [rsp + 40]
    mov     [rax + 32], ecx             ; q scale
    mov     rcx, [rbp + 8*11]
    mov     [rax + 40], rcx             ; W_a
    mov     rcx, [rbp + 8*10]
    mov     [rax + 48], rcx             ; W_b
    mov     rcx, [rbp + 8*6]
    mov     [rax + 56], rcx             ; conv taps
    mov     edi, Q35B_JDN
    call    q35b_jpark
    mov     r14, [rbx + CTX_CONV_DIM]
    shl     r14, 2
    add     r14, [rbx + CTX_BUF_Q]      ; z region (silu(z) * o done)
    jmp     .z_done
%endif


%if Q35B
; ----------------------------------------------------------------------------
; Internal: dn_dec_kh(k0, k1) (tp_run): key heads [k0, k1) of one token, as
; dn_chunk_range does for a chunk's tokens, on g_ctx's buffers: the causal
; conv of the head's channels (its q and k, and the v of its value heads),
; SiLU, the l2norm of q (then the q scale) and of k, then per value head of
; the key head a = W_a[h] . xb, b = W_b[h] . xb, dn_head and z = silu(z) * o.
; Every channel and head gets the operations of deltanet_layer's one-thread
; path (all elementwise or per head), so the bytes are the same.
; ----------------------------------------------------------------------------
dn_dec_kh:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; dn_chunk_range's frame (its .conv_silu calls read [rsp + 32])
    lea     rbx, [rel g_ctx]
    lea     rbp, [rel g_dn_job]
    mov     r12, rdi                    ; key head
    mov     [rsp + 0], rsi
    mov     rax, [rbx + CTX_CONV_DIM]
    imul    rax, [rbp + 0]
    imul    rax, rax, 12                ; lin_ord * conv_dim * 3 rows * 4 B
    add     rax, [rbx + CTX_BUF_DN_CONV]
    mov     [rsp + 32], rax
    mov     rax, [rbx + CTX_LIN_GROUP]
    shl     rax, 7
    mov     [rsp + 40], rax
    mov     r15, [rbx + CTX_BUF_Q]      ; the token's q region [q | k | v | z]
.kh:
    cmp     r12, [rsp + 0]
    jae     .done
    mov     rax, r12
    shl     rax, 9                      ; q_kh: kh * 128 * 4
    call    dn_chunk_range.conv_silu_128
    mov     rax, r12
    shl     rax, 9
    mov     rdx, [rbx + CTX_KEY_DIM]
    lea     rax, [rax + rdx*4]          ; k_kh
    call    dn_chunk_range.conv_silu_128
    mov     rax, r12
    imul    rax, [rsp + 40]
    mov     rdx, [rbx + CTX_KEY_DIM]
    lea     rax, [rdx*2 + rax]
    shl     rax, 2                      ; v of its value heads
    mov     rcx, [rsp + 40]
    call    dn_chunk_range.conv_silu_n
    mov     rdi, r12
    shl     rdi, 9
    add     rdi, r15
    call    l2norm128
    mov     rdi, r12
    shl     rdi, 9
    add     rdi, r15
    mov     esi, 128
    vmovss  xmm0, [rbp + 32]
    call    scale_f32_avx2
    mov     rdi, r12
    shl     rdi, 9
    mov     rax, [rbx + CTX_KEY_DIM]
    lea     rdi, [rdi + rax*4]
    add     rdi, r15
    call    l2norm128
    mov     rax, r12
    imul    rax, [rbx + CTX_LIN_GROUP]
    mov     [rsp + 16], rax
    add     rax, [rbx + CTX_LIN_GROUP]
    mov     [rsp + 24], rax
.vh:
    mov     rax, [rsp + 16]
    cmp     rax, [rsp + 24]
    jae     .khn
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    imul    rax, [rsp + 16]             ; the head's weight row offset
    mov     rdi, [rbp + 40]
    add     rdi, rax
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    vmovss  [rsp + 8], xmm0             ; a
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    imul    rax, [rsp + 16]
    mov     rdi, [rbp + 48]
    add     rdi, rax
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    vmovaps xmm1, xmm0                  ; b
    vmovss  xmm0, [rsp + 8]
    mov     rdi, [rsp + 16]
    mov     rsi, r15
    mov     rdx, [rbx + CTX_BUF_ATT_OUT]
    call    dn_head
    mov     rax, [rsp + 16]
    shl     rax, 9
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    add     rsi, rax                    ; o_h
    mov     rdi, [rbx + CTX_CONV_DIM]
    shl     rdi, 2
    add     rdi, r15
    add     rdi, rax                    ; z_h
    mov     edx, 128
    call    silu_mul_avx2
    inc     qword [rsp + 16]
    jmp     .vh
.khn:
    inc     r12
    jmp     .kh
.done:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; void deltanet_heads_range(uint64 h0 /*rdi*/, uint64 h1 /*rsi*/)   (thread-safe, heads are independent)
; Per value head h in [h0,h1): g, beta ; state recurrence ; gated-norm rmsnorm -> BUF_ATT_OUT[h*128].
; q and k (key head h / group) were normalised by deltanet_layer.
; Job parameters from g_dn_job (written by deltanet_layer), the rest from g_ctx.
; ----------------------------------------------------------------------------
deltanet_heads_range:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret = 32
    mov     r12, rdi
    mov     r13, rsi
.lp:
    cmp     r12, r13
    jae     .done
    lea     rax, [rel g_ctx]
    mov     rcx, [rax + CTX_BUF_MISC]
    vmovss  xmm0, [rcx + r12*4]         ; a
    vmovss  xmm1, [rcx + 256 + r12*4]   ; b
    mov     rdi, r12
    mov     rsi, [rax + CTX_BUF_Q]
    mov     rdx, [rax + CTX_BUF_ATT_OUT]
    call    dn_head
    inc     r12
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: dn_head(h rdi, q region rsi, att_out rdx, a xmm0, b xmm1)
; Value head h of one token: g, beta; the state recurrence; the gated-norm
; rmsnorm -> att_out[h*128]. The token's q, k (key head h / group,
; normalised by deltanet_layer) and v in its q region [q | k | v | z].
; Job parameters from g_dn_job, the rest from g_ctx. Thread-safe per head.
; ----------------------------------------------------------------------------
dn_head:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 584                    ; 6 pushes + 584 + ret = 640 -> 16B aligned
    ; [rsp + 0] dec f32, [rsp + 4] beta f32, [rsp + 8] b f32, [rsp + 16] q region,
    ; [rsp + 24] att_out, [rsp + 64..575] delta scratch
    lea     rbx, [rel g_ctx]
    lea     rbp, [rel g_dn_job]
    mov     r12, rdi                    ; h
    mov     [rsp + 16], rsi
    mov     [rsp + 24], rdx
    vmovss  [rsp + 8], xmm1
    mov     r13, [rbp + 0]              ; lin_ord
    vmovaps xmm2, xmm0
    mov     rax, r12
    xor     edx, edx
    div     qword [rbx + CTX_LIN_GROUP] ; key head of value head h
%ifndef BARE_METAL
    cmp     dword [rel q35_tiled], 0    ; GGUF (llama.cpp's order): h % Hk
    je      .kh_ok
    mov     rcx, [rbx + CTX_KEY_DIM]
    shr     rcx, 7
    mov     rax, r12
    xor     edx, edx
    div     rcx
    mov     rax, rdx
.kh_ok:
%endif
    mov     r14, rax
    shl     r14, 9                      ; kh * 128 * 4
    add     r14, [rsp + 16]             ; q_kh (normalised and scaled by deltanet_layer)
    mov     r15, [rbx + CTX_KEY_DIM]
    shl     r15, 2
    add     r15, r14                    ; k_kh

    ; sp = a + dt_bias ; softplus = sp > 20 ? sp : log(1 + exp(sp))  (f64)
    vcvtss2sd xmm0, xmm2, xmm2
    mov     rax, [rbp + 16]
    vmovss  xmm1, [rax + r12*4]
    vcvtss2sd xmm1, xmm1, xmm1
    vaddsd  xmm0, xmm0, xmm1
    vucomisd xmm0, [rel d_twenty]
    ja      .sp_done                    ; softplus(sp) = sp
    call    exp_f64
    vaddsd  xmm0, xmm0, [rel d_one]
    call    log_f64
.sp_done:
    mov     rax, [rbp + 8]
    vmovss  xmm1, [rax + r12*4]
    vcvtss2sd xmm1, xmm1, xmm1          ; negExpA[h] = -exp(A_log)
    vmulsd  xmm0, xmm0, xmm1            ; g
    call    exp_f64
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovss  [rsp + 0], xmm0             ; dec = exp(g)
    vmovss  xmm0, [rsp + 8]
    vcvtss2sd xmm0, xmm0, xmm0
    vxorpd  xmm0, xmm0, [rel d_signmask]
    call    exp_f64                     ; exp(-b)
    vaddsd  xmm0, xmm0, [rel d_one]
    vmovsd  xmm1, [rel d_one]
    vdivsd  xmm1, xmm1, xmm0
    vcvtsd2ss xmm1, xmm1, xmm1
    vmovss  [rsp + 4], xmm1             ; beta = sigmoid(b)

    mov     rdi, r13
    imul    rdi, [rbx + CTX_LIN_HEADS]
    add     rdi, r12
    shl     rdi, 16                     ; (lin_ord*H + h) * 64 KiB
    add     rdi, [rbx + CTX_BUF_DN_STATE]
    mov     rsi, r14                    ; q
    mov     rdx, r15                    ; k
    mov     rcx, [rbx + CTX_KEY_DIM]
    shl     rcx, 3                      ; past q and k
    add     rcx, [rsp + 16]
    mov     rax, r12
    shl     rax, 9
    add     rcx, rax                    ; v_h
    mov     r8, r12
    shl     r8, 9
    add     r8, [rsp + 24]
    mov     r14, r8                     ; o_h
    lea     r9, [rsp + 64]
    vmovss  xmm0, [rsp + 0]
    vmovss  xmm1, [rsp + 4]
    call    deltanet_head_avx2

    ; gated norm part 1: o_h = rmsnorm(o_h) * w  (the silu(z) factor is applied after the join)
    mov     rdi, r14
    mov     rsi, r14
    mov     rdx, [rbp + 24]
    mov     ecx, 128
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     rsp, 584
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if Q35B
; ----------------------------------------------------------------------------
; Internal: dn_chunk_range(k0, k1) (tp_run, parked at Q35B_JDN): key heads
; [k0, k1) of the chunk's tokens, each over the tokens in order, on each
; token's own buffers: the causal conv of the head's channels (its q and k,
; and the v of its value heads) on the layer's history, SiLU, the l2norm of
; q (then the q scale) and of k, then per value head of the key head a =
; W_a[h] . xb and b = W_b[h] . xb, dn_head, and z = silu(z) * o. Every
; channel and head gets the operations of deltanet_layer in their order and
; sees the tokens one after another, so the bytes are those of one token at
; a time.
; ----------------------------------------------------------------------------
dn_chunk_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; 6 pushes + 56 + ret = 112
    ; [rsp + 0] k1, [rsp + 8] a f32, [rsp + 16] value head, [rsp + 24] its end,
    ; [rsp + 32] the layer's conv history, [rsp + 40] channels of v per key head
    lea     rbx, [rel g_ctx]
    lea     rbp, [rel g_dn_job]
    mov     r12, rdi                    ; key head
    mov     [rsp + 0], rsi
    mov     rax, [rbx + CTX_CONV_DIM]
    imul    rax, [rbp + 0]
    imul    rax, rax, 12                ; lin_ord * conv_dim * 3 rows * 4 B
    add     rax, [rbx + CTX_BUF_DN_CONV]
    mov     [rsp + 32], rax
    mov     rax, [rbx + CTX_LIN_GROUP]
    shl     rax, 7
    mov     [rsp + 40], rax
.kh:
    cmp     r12, [rsp + 0]
    jae     .done
    xor     r13d, r13d                  ; token
.t:
    cmp     r13, [rel q35b_n]
    jae     .khn
    mov     r14, r13
    imul    r14, [rel q35b_tsz]
    add     r14, [rel q35b_buf]         ; the token's buffers
    mov     r15, [rel q35b_off + 2*8]
    add     r15, r14                    ; its q region [q | k | v | z]
    ; conv + SiLU: q_kh (channel kh*128), k_kh (key_dim + kh*128), v of the
    ; key head's value heads (2*key_dim + kh*group*128)
    mov     rax, r12
    shl     rax, 9                      ; kh * 128 * 4
    xor     ecx, ecx
    call    .conv_silu_128              ; rax = byte offset of the run, ecx unused
    mov     rax, r12
    shl     rax, 9
    mov     rdx, [rbx + CTX_KEY_DIM]
    lea     rax, [rax + rdx*4]
    call    .conv_silu_128
    mov     rax, r12
    imul    rax, [rsp + 40]
    mov     rdx, [rbx + CTX_KEY_DIM]
    lea     rax, [rdx*2 + rax]
    shl     rax, 2
    mov     rcx, [rsp + 40]
    call    .conv_silu_n
    ; l2norm q_kh, then the q scale; l2norm k_kh
    mov     rdi, r12
    shl     rdi, 9
    add     rdi, r15
    call    l2norm128
    mov     rdi, r12
    shl     rdi, 9
    add     rdi, r15
    mov     esi, 128
    vmovss  xmm0, [rbp + 32]
    call    scale_f32_avx2
    mov     rdi, r12
    shl     rdi, 9
    mov     rax, [rbx + CTX_KEY_DIM]
    lea     rdi, [rdi + rax*4]
    add     rdi, r15
    call    l2norm128
    ; the key head's value heads
    mov     rax, r12
    imul    rax, [rbx + CTX_LIN_GROUP]
    mov     [rsp + 16], rax
    add     rax, [rbx + CTX_LIN_GROUP]
    mov     [rsp + 24], rax
.vh:
    mov     rax, [rsp + 16]
    cmp     rax, [rsp + 24]
    jae     .tn
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    imul    rax, [rsp + 16]             ; the head's weight row offset
    mov     rdi, [rbp + 40]
    add     rdi, rax
    mov     rsi, [rel q35b_off + 1*8]
    add     rsi, r14                    ; xb
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    vmovss  [rsp + 8], xmm0             ; a
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    imul    rax, [rsp + 16]
    mov     rdi, [rbp + 48]
    add     rdi, rax
    mov     rsi, [rel q35b_off + 1*8]
    add     rsi, r14
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    vmovaps xmm1, xmm0                  ; b
    vmovss  xmm0, [rsp + 8]
    mov     rdi, [rsp + 16]
    mov     rsi, r15
    mov     rdx, [rel q35b_off + 5*8]
    add     rdx, r14                    ; its att_out
    call    dn_head
    ; z = silu(z) * o for the head's 128 values (elementwise, as deltanet_layer)
    mov     rax, [rsp + 16]
    shl     rax, 9
    mov     rsi, [rel q35b_off + 5*8]
    add     rsi, r14
    add     rsi, rax                    ; o_h
    mov     rdi, [rbx + CTX_CONV_DIM]
    shl     rdi, 2
    add     rdi, r15
    add     rdi, rax                    ; z_h
    mov     edx, 128
    call    silu_mul_avx2
    inc     qword [rsp + 16]
    jmp     .vh
.tn:
    inc     r13
    jmp     .t
.khn:
    inc     r12
    jmp     .kh
.done:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; .conv_silu_128 / .conv_silu_n (rax = byte offset of a run of channels in
; the conv's [q | k | v], rcx = its channels for _n): conv4_step_ld then
; SiLU on the token's run (r15 = its q region). Local calls of
; dn_chunk_range (rsp + 8 = its frame).
.conv_silu_128:
    mov     ecx, 128
.conv_silu_n:
    push    rax
    push    rcx
    sub     rsp, 8                      ; ret + 3 * 8: 16B aligned for the calls
    lea     rdi, [r15 + rax]
    mov     rsi, [rsp + 24 + 8 + 32]    ; conv history (dn_chunk_range's [rsp + 32])
    add     rsi, rax
    mov     rdx, [rbp + 56]
    add     rdx, rax                    ; taps
    mov     r8, [rbx + CTX_CONV_DIM]
    call    conv4_step_ld
    mov     rax, [rsp + 16]
    mov     rcx, [rsp + 8]
    lea     rdi, [r15 + rax]
    mov     rsi, [rbx + CTX_BUF_ONES]
    mov     rdx, rcx
    call    silu_mul_avx2
    add     rsp, 8
    pop     rcx
    pop     rax
    ret
%endif

%endif
%if FAST_Q8
%if SSE2 == 0
; GA_OUT head, reg: reg = where gqa_attn_range writes head's output for the
; item's chunk ([rsp + 64] = t0): buf_att_out + head * head_bytes with one
; chunk, else the head's (head_dim floats, max, sum) slot after the scores.
; rbx = the context (gqa_attn_ctx), rbp = head_bytes. Clobbers rax, rdx.
%macro GA_OUT 2
    cmp     qword [rbx + CTX_GA_NCHUNK], 1
    jne     %%part
    mov     %2, %1
    imul    %2, rbp
    add     %2, [rbx + CTX_BUF_ATT_OUT]
    jmp     %%done
%%part:
    mov     rdx, [rbx + CTX_MAX_SEQ]
    shr     rdx, ATT_CHUNK_SHIFT
    inc     rdx
    imul    rdx, %1
    mov     rax, [rsp + 64]
    shr     rax, ATT_CHUNK_SHIFT
    add     rdx, rax                    ; head * n_chunk_max + chunk
    lea     rax, [rbp + 64]
    imul    rdx, rax
    mov     %2, [rbx + CTX_N_HEADS]
    imul    %2, [rbx + CTX_MAX_SEQ]
    lea     %2, [rdx + %2 * 4]
    add     %2, [rbx + CTX_BUF_ATT_SCR]
%%done:
%endmacro

; ----------------------------------------------------------------------------
; GA_DONE head: called by a gqa_attn_range item after it has written head's
; result for its chunk; the item that brings the head's count to 0 merges it.
; ----------------------------------------------------------------------------
%macro GA_DONE 1
    cmp     qword [rbx + CTX_GA_NCHUNK], 1
    je      %%skip
    mov     rdx, %1
    shl     rdx, 6
    add     rdx, [rbx + CTX_GA_LEFT]
    mov     eax, -1
    lock xadd [rdx], eax
    cmp     eax, 1
    jne     %%skip
    mov     rdi, %1
    mov     rsi, rbx
    call    ga_merge
%%skip:
%endmacro
%endif

; ----------------------------------------------------------------------------
; KV_PF_ADDR skip[, extra]: rsi = the cached row t + KV_PF_ROWS (t = rcx) of
; the strip at block offset r13 (+ extra), looked up in the block table; jumps
; to skip when that row lies past the item's last position [rsp + 8]. The
; hardware prefetchers cannot follow the table from one block to the next, so
; attention asks for each row a few rows before it reads it (see KV_PF_ROWS).
; Clobbers rax, rdx.
; ----------------------------------------------------------------------------
%macro KV_PF_ADDR 1-2
    lea     rdx, [rcx + KV_PF_ROWS]
    cmp     rdx, [rsp + 8]
    ja      %1
    mov     eax, edx
    and     eax, KV_BLOCK_MASK
%if SSE2
    imul    rax, rbp
%else
    imul    rax, [rsp + 96]             ; bytes of a cached row
%endif
    shr     rdx, KV_BLOCK_SHIFT
    mov     rsi, [rbx + CTX_KV_TABLE]
    mov     rsi, [rsi + rdx*8]
    add     rsi, r13
    add     rsi, rax
%if %0 == 2
    add     rsi, %2
%endif
%endmacro

; KV_PF_ROW: prefetch the whole row at rsi (rbp bytes, or [rsp + 96]: a
; cached row's). Clobbers rsi, rdi.
%macro KV_PF_ROW 0
%if SSE2
    lea     rdi, [rsi + rbp]
%else
    mov     rdi, [rsp + 96]
    add     rdi, rsi
%endif
%%lp:
    prefetcht0 [rsi]
    prefetcht0 [rsi + 64]
    add     rsi, 128
    cmp     rsi, rdi
    jb      %%lp
%endmacro

; ----------------------------------------------------------------------------
; void gqa_attn_range(uint64 layer_off, uint64 pos, uint64 scale_gqa_packed,
;                     uint64 h0, uint64 h1)
; rdi = layer_off (byte offset of layer l inside a KV block), rsi = pos, rdx = (gqa_ratio << 32) | att_scale_bits,
; rcx = h0, r8 = h1
; Thread-safe parallel GQA attention over the paged cache (see KV_BLOCK_* in
; constants.inc). Reads the block table from g_ctx.
; ----------------------------------------------------------------------------
gqa_attn_range:
    lea     r9, [rel g_ctx]
; gqa_attn_ctx: the same with r9 = the context struct read (g_ctx, or a row
; context of transformer_decode_batch), CTX_GA_SIZE bytes
gqa_attn_ctx:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
%if SSE2
    sub     rsp, 40                     ; 6 pushes(48) + 40 + ret(8) = 96 (16B aligned)
%else
    sub     rsp, 120                    ; 6 pushes(48) + 120 + ret(8) = 176 (16B aligned)
%endif
    ; [rsp + 0]  = layer_off
    ; [rsp + 8]  = pos
    ; [rsp + 16] = att_scale (f32)
    ; [rsp + 20] = gqa_ratio (u32)
    ; [rsp + 24] = h1
    ; [rsp + 32] = kv_head_stride inside a KV block (CTX_KV_HEAD_BYTES)
    ; [rsp + 40] = head (pair items), [rsp + 48] / [rsp + 56] = scores of h + 1 / h
    ; Not SSE2: items are (head unit, chunk of ATT_CHUNK positions); [rsp + 8]
    ; is the item's last position t1, [rsp + 64] its first t0, [rsp + 72] pos,
    ; [rsp + 80] the output of h + 1 (pair items), [rsp + 88] the item index,
    ; [rsp + 96] the bytes of a cached row (g_kv_rb), [rsp + 104] --kv q8:
    ; from a column's int8 to its scale (pair items).

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx             ; att_scale bits
    shr     rdx, 32
    mov     [rsp + 20], edx             ; gqa_ratio
    mov     [rsp + 24], r8              ; h1
%if SSE2 == 0
    mov     [rsp + 72], rsi
%endif

    mov     rbx, r9
    mov     rbp, [rbx + CTX_HEAD_DIM]
    shl     rbp, 2                      ; rbp = head_bytes (step per t = 512B contiguous!)
    mov     rax, [rbx + CTX_KV_HEAD_BYTES]
    mov     [rsp + 32], rax             ; kv_head_stride inside a block

    mov     r12, rcx                    ; h = h0
%if SSE2 == 0
    mov     rax, [rel g_kv_rb]
    mov     [rsp + 96], rax             ; bytes of a cached row
%endif
.h_lp:
    cmp     r12, [rsp + 24]
    jae     .h_done
%if SSE2 == 0
    mov     [rsp + 88], r12
    ; item -> (head unit, chunk): the g units of one KV head come next to
    ; each other for each chunk, so a thread's slice reads a chunk of the
    ; cached K and V once for all of them (g = gqa_ratio, or gqa_ratio / 2
    ; for pair items): unit = (item / (g * nchunk)) * g + item % g,
    ; chunk = (item / g) % nchunk. Which thread computes an item does not
    ; change its result.
    mov     ecx, [rsp + 20]
    cmp     qword [rel ga_pair], 0
    je      .g_set
    shr     ecx, 1
.g_set:
    mov     rax, r12
    xor     edx, edx
    div     rcx
    mov     r8, rdx                     ; unit within the KV head
    xor     edx, edx
    div     qword [rbx + CTX_GA_NCHUNK] ; rax = KV head, rdx = chunk
    imul    rax, rcx
    add     rax, r8
    mov     r12, rax                    ; head unit
    add     rdx, [rel g_att_c0]         ; (0 but for a sliding window)
    shl     rdx, ATT_CHUNK_SHIFT
    mov     rax, rdx
    cmp     rax, [rel g_att_lo]         ; t0: the chunk's start, or the first
    jae     .t0_ok                      ; position attended
    mov     rax, [rel g_att_lo]
.t0_ok:
    mov     [rsp + 64], rax             ; t0
    add     rdx, ATT_CHUNK - 1
    cmp     rdx, [rsp + 72]
    jbe     .t1_ok
    mov     rdx, [rsp + 72]
.t1_ok:
    mov     [rsp + 8], rdx              ; t1
    cmp     qword [rel g_att_gen], 0    ; Gemma 4: single heads, this path
    jne     .gen_item
%if AVX1 == 0 && PREFILL_BATCHED
%ifndef BARE_METAL
    cmp     dword [rel g_kv_f16], 2
    je      .z_skip                     ; --kv q8: the AVX2 items (q8_scores_avx2)
    cmp     dword [rel g_gbz_dec], 0
    jne     .z_item
.z_skip:
%endif
%endif
    cmp     qword [rel ga_pair], 0
    jne     .p_item
.gen_item:
%endif

    ; kv_h = h / gqa_ratio; r13 = layer_off + kv_h * kv_head_stride (offset inside a block)
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 20]
    imul    rax, [rsp + 32]
    add     rax, [rsp + 0]
    mov     r13, rax

    ; q_head = buf_q + h * head_bytes
    mov     rax, r12
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax

    ; Private score buffer scr_h = buf_att_scr + h * max_seq * 4
    mov     r11, r12
    imul    r11, [rbx + CTX_MAX_SEQ]
    shl     r11, 2
    add     r11, [rbx + CTX_BUF_ATT_SCR]

    ; Scores[t0..t1]: dot(q_head, k_cache[l, kv_h, t]) * att_scale
%if SSE2
    xor     ecx, ecx
%else
    mov     rcx, [rsp + 64]
    test    ecx, KV_BLOCK_MASK          ; t0 inside a block (a sliding window):
    jz      .sc_q8                      ; its row's address
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx*8]
    add     r15, r13
    mov     eax, ecx
    and     eax, KV_BLOCK_MASK
    imul    rax, [rsp + 96]
    add     r15, rax
.sc_q8:
%endif
%if SSE2 == 0 && AVX1 == 0
    cmp     dword [rel g_kv_f16], 2
    jne     .sc_lp
    push    r11                         ; --kv q8: q8_scores_avx2 over t0..t1
    mov     rdi, r14
    mov     rsi, [rbx + CTX_KV_TABLE]
    mov     rdx, r13
    mov     r8, [rsp + 16]
    sub     r8, rcx
    inc     r8
    lea     r9, [r11 + rcx*4]
    vmovss  xmm0, [rsp + 24]
    call    q8_scores_avx2
    pop     r11
    jmp     .sc_done
%endif
.sc_lp:
    cmp     rcx, [rsp + 8]
    ja      .sc_done
    test    ecx, KV_BLOCK_MASK
    jnz     .sc_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx*8]
    add     r15, r13                    ; K ptr for first token of this block
.sc_same_blk:
    KV_PF_ADDR .sc_pf
    KV_PF_ROW
.sc_pf:
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
%if SSE2
    call    dot_f32_avx2
%else
    cmp     dword [rel g_kv_f16], 0
    jne     .sc_h
    call    dot_f32_avx2
    jmp     .sc_r
.sc_h:
    call    dot_f32h_avx2               ; the same on the widened row
.sc_r:
%endif
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 16]
    vmovss  [r11 + rcx*4], xmm0
%if SSE2
    add     r15, rbp                    ; contiguous +512B!
%else
    add     r15, [rsp + 96]             ; the next cached row
%endif
    inc     rcx
    jmp     .sc_lp

.sc_done:
%if SSE2
    push    r11
    sub     rsp, 8                      ; 16B align
    mov     rdi, r11
    mov     rsi, [rsp + 24]             ; pos (rsp+8 + 16 = rsp+24)
    inc     rsi
    call    softmax_avx2
    add     rsp, 8
    pop     r11

    ; Zero att_head = buf_att_out + h * head_bytes
    mov     rax, r12
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax
%else
    GA_OUT  r12, r14                    ; r14 = this item's output
    push    r11
    sub     rsp, 8
    mov     rax, [rsp + 80]             ; t0 (rsp + 64 + 16)
    lea     rdi, [r11 + rax*4]
    mov     rsi, [rsp + 24]             ; t1
    sub     rsi, rax
    inc     rsi
    xor     edx, edx
    cmp     qword [rbx + CTX_GA_NCHUNK], 1
    je      .sm1
    lea     rdx, [r14 + rbp]            ; max, sum after the outputs
    jmp     .sm2
.sm1:
%if ARCH_GG
    cmp     qword [rel g_att_sink], 0   ; attention sinks (gpt-oss), one chunk: the
    je      .sm2                        ; max and the sum at [rsp + 112]
    lea     rdx, [rsp + 112 + 16]
%endif
.sm2:
    call    softmax_ml_avx2
    add     rsp, 8
    pop     r11
%endif
%if SSE2
    xorps   xmm0, xmm0
%else
    vxorps  ymm0, ymm0, ymm0
%endif
    xor     eax, eax
.z_lp:
    cmp     rax, rbp
    jae     .v_acc
%if SSE2
    movups  [r14 + rax], xmm0
    movups  [r14 + rax + 16], xmm0
%else
    vmovups [r14 + rax], ymm0
%endif
    add     rax, 32
    jmp     .z_lp

.v_acc:
%if SSE2
    xor     ecx, ecx
%else
    mov     rcx, [rsp + 64]
    test    ecx, KV_BLOCK_MASK          ; t0 inside a block: its row's address
    jz      .v_lp
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx*8]
    add     r15, r13
    add     r15, [rbx + CTX_KV_V_OFF]
    mov     eax, ecx
    and     eax, KV_BLOCK_MASK
    imul    rax, [rsp + 96]
    add     r15, rax
%endif
.v_lp:
    cmp     rcx, [rsp + 8]
    ja      .s_done
    test    ecx, KV_BLOCK_MASK
    jnz     .v_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx*8]
    add     r15, r13
    add     r15, [rbx + CTX_KV_V_OFF]   ; V ptr for first token of this block
.v_same_blk:
    KV_PF_ADDR .v_pf, [rbx + CTX_KV_V_OFF]
    KV_PF_ROW
.v_pf:
    vmovss  xmm0, [r11 + rcx*4]
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
%if SSE2
    call    saxpy_f32_avx2
%else
    cmp     dword [rel g_kv_f16], 0
    jne     .v_h
    call    saxpy_f32_avx2
    jmp     .v_r
.v_h:
%if AVX1 == 0
    cmp     dword [rel g_kv_f16], 2
    je      .v_q
%endif
    call    saxpy_f32h_avx2             ; the same on the widened row
%if AVX1 == 0
    jmp     .v_r
.v_q:
    call    saxpy_f32q_avx2             ; --kv q8: the same on the widened row
%endif
.v_r:
%endif
    pop     r11
    pop     rcx
%if SSE2
    add     r15, rbp                    ; contiguous +512B!
%else
    add     r15, [rsp + 96]             ; the next cached row
%endif
    inc     rcx
    jmp     .v_lp

.s_done:
%if SSE2 == 0
%if ARCH_GG
    ; attention sinks (gpt-oss), one chunk: the head's output times S / (S +
    ; expf(sink_h - M)), M and S the softmax's max and sum (with chunks
    ; ga_merge adds the sink's term to its sum); aarch64/transformer.s's
    cmp     qword [rbx + CTX_GA_NCHUNK], 1
    jne     .nosink
    mov     rax, [rel g_att_sink]
    test    rax, rax
    jz      .nosink
    vmovss  xmm0, [rax + r12*4]
    vsubss  xmm0, xmm0, [rsp + 112]
    call    fast_expf_scalar            ; clobbers ymm0..ymm5
    vmovss  xmm1, [rsp + 116]
    vaddss  xmm2, xmm1, xmm0
    vdivss  xmm1, xmm1, xmm2
    vbroadcastss ymm1, xmm1
    xor     eax, eax
.sk_lp:
    vmulps  ymm2, ymm1, [r14 + rax]
    vmovups [r14 + rax], ymm2
    add     rax, 32
    cmp     rax, rbp
    jb      .sk_lp
    vzeroupper
.nosink:
%endif
    GA_DONE r12
%endif
.h_next:
%if SSE2 == 0
    mov     r12, [rsp + 88]
%endif
    inc     r12
    jmp     .h_lp


%if SSE2 == 0
    ; Item r12 = query heads h = 2 * r12 and h + 1 of one KV head: one pass
    ; over the cached K for both heads' scores and one over V for both
    ; outputs; per head the operations and their order are dot_f32_avx2's,
    ; softmax_avx2's and saxpy_f32_avx2's.
.p_item:
    lea     rax, [r12 + r12]
    mov     [rsp + 40], rax
    xor     edx, edx
    div     dword [rsp + 20]            ; kv_h = h / gqa_ratio
    imul    rax, [rsp + 32]
    add     rax, [rsp + 0]
    mov     r13, rax
    mov     rax, [rsp + 40]
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax                    ; q of h
    mov     r11, [rsp + 40]
    imul    r11, [rbx + CTX_MAX_SEQ]
    shl     r11, 2
    add     r11, [rbx + CTX_BUF_ATT_SCR] ; scores of h
    mov     [rsp + 56], r11
    mov     rax, [rbx + CTX_MAX_SEQ]
    lea     rax, [r11 + rax*4]
    mov     [rsp + 48], rax             ; scores of h + 1
    lea     r10, [r14 + rbp]            ; q of h + 1
    mov     rcx, [rsp + 64]
%if AVX1 == 0
    cmp     dword [rel g_kv_f16], 2
    jne     .p_sc
    mov     rdi, r14                    ; --kv q8: q8_scores_avx2 for h, then h + 1
    mov     r9, [rsp + 56]
    call    .p_q8
    lea     rdi, [r14 + rbp]
    mov     r9, [rsp + 48]
    call    .p_q8
    jmp     .p_soft
.p_q8:                                  ; rdi = q, r9 = scores (of position 0)
    mov     rcx, [rsp + 64 + 8]
    lea     r9, [r9 + rcx*4]
    mov     r8, [rsp + 8 + 8]
    sub     r8, rcx
    inc     r8
    mov     rsi, [rbx + CTX_KV_TABLE]
    mov     rdx, r13
    vmovss  xmm0, [rsp + 16 + 8]
    jmp     q8_scores_avx2
%endif
.p_sc:
    cmp     rcx, [rsp + 8]
    ja      .p_soft
    test    ecx, KV_BLOCK_MASK
    jnz     .p_sc_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx*8]
    add     r15, r13                    ; K ptr for first token of this block
.p_sc_same_blk:
    mov     rsi, r15                    ; no row ahead: touch the current one
    KV_PF_ADDR .p_sc_pf
.p_sc_pf:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    xor     eax, eax
    cmp     dword [rel g_kv_f16], 0
    je      .p_c
    ; --kv f16: the row widened to float32 as it is read (r9: its offset)
    xor     r9d, r9d
.p_ch:
    prefetcht0 [rsi + r9]
    vcvtph2ps ymm12, [r15 + r9]
    vcvtph2ps ymm13, [r15 + r9 + 16]
    vcvtph2ps ymm14, [r15 + r9 + 32]
    vcvtph2ps ymm15, [r15 + r9 + 48]
    VFMADD231PS ymm0, ymm12, [r14 + rax], ymm8
    VFMADD231PS ymm1, ymm13, [r14 + rax + 32], ymm8
    VFMADD231PS ymm2, ymm14, [r14 + rax + 64], ymm8
    VFMADD231PS ymm3, ymm15, [r14 + rax + 96], ymm8
    VFMADD231PS ymm4, ymm12, [r10 + rax], ymm8
    VFMADD231PS ymm5, ymm13, [r10 + rax + 32], ymm8
    VFMADD231PS ymm6, ymm14, [r10 + rax + 64], ymm8
    VFMADD231PS ymm7, ymm15, [r10 + rax + 96], ymm8
    add     rax, 128
    add     r9, 64
    cmp     rax, rbp
    jb      .p_ch
    jmp     .p_red
.p_c:
    prefetcht0 [rsi + rax]
    prefetcht0 [rsi + rax + 64]
    vmovups ymm12, [r15 + rax]
    vmovups ymm13, [r15 + rax + 32]
    vmovups ymm14, [r15 + rax + 64]
    vmovups ymm15, [r15 + rax + 96]
    VFMADD231PS ymm0, ymm12, [r14 + rax], ymm8
    VFMADD231PS ymm1, ymm13, [r14 + rax + 32], ymm8
    VFMADD231PS ymm2, ymm14, [r14 + rax + 64], ymm8
    VFMADD231PS ymm3, ymm15, [r14 + rax + 96], ymm8
    VFMADD231PS ymm4, ymm12, [r10 + rax], ymm8
    VFMADD231PS ymm5, ymm13, [r10 + rax + 32], ymm8
    VFMADD231PS ymm6, ymm14, [r10 + rax + 64], ymm8
    VFMADD231PS ymm7, ymm15, [r10 + rax + 96], ymm8
    add     rax, 128
    cmp     rax, rbp
    jb      .p_c
.p_red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmulss  xmm0, xmm0, [rsp + 16]
    vmovss  [r11 + rcx*4], xmm0
    vaddps  ymm4, ymm4, ymm5
    vaddps  ymm6, ymm6, ymm7
    vaddps  ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vaddps  xmm4, xmm4, xmm5
    vhaddps xmm4, xmm4, xmm4
    vhaddps xmm4, xmm4, xmm4
    vmulss  xmm4, xmm4, [rsp + 16]
    mov     rdx, [rsp + 48]
    vmovss  [rdx + rcx*4], xmm4
    add     r15, [rsp + 96]             ; the next cached row
    inc     rcx
    jmp     .p_sc
.p_soft:
    mov     rax, [rsp + 40]
    GA_OUT  rax, r14                    ; out of h
    mov     rax, [rsp + 40]
    inc     rax
    GA_OUT  rax, r15
    mov     [rsp + 80], r15             ; out of h + 1
    mov     rax, [rsp + 64]
    mov     rdi, [rsp + 56]
    lea     rdi, [rdi + rax*4]
    mov     rsi, [rsp + 8]
    sub     rsi, rax
    inc     rsi
    xor     edx, edx
    cmp     qword [rbx + CTX_GA_NCHUNK], 1
    je      .psm1
    lea     rdx, [r14 + rbp]
.psm1:
    call    softmax_ml_avx2
    mov     rax, [rsp + 64]
    mov     rdi, [rsp + 48]
    lea     rdi, [rdi + rax*4]
    mov     rsi, [rsp + 8]
    sub     rsi, rax
    inc     rsi
    xor     edx, edx
    cmp     qword [rbx + CTX_GA_NCHUNK], 1
    je      .psm2
    mov     rdx, [rsp + 80]
    add     rdx, rbp
.psm2:
    call    softmax_ml_avx2
    mov     r11, [rsp + 56]
    mov     r10, [rsp + 48]
    add     r13, [rbx + CTX_KV_V_OFF]   ; offset of this V strip inside a block
    xor     r8d, r8d                    ; column byte offset
.p_vc:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    mov     rcx, [rsp + 64]
    cmp     dword [rel g_kv_f16], 0
    jne     .p_vth
.p_vt:
    test    ecx, KV_BLOCK_MASK
    jnz     .p_vt_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r9, [rax + rdx*8]
    add     r9, r13
    add     r9, r8                      ; V ptr (this column) for first token of this block
.p_vt_same_blk:
    KV_PF_ADDR .p_vt_pf
    prefetcht0 [rsi + r8]
    prefetcht0 [rsi + r8 + 64]
.p_vt_pf:
    vbroadcastss ymm8, [r11 + rcx*4]
    vbroadcastss ymm9, [r10 + rcx*4]
    VFMADD231PS ymm0, ymm8, [r9], ymm10
    VFMADD231PS ymm1, ymm8, [r9 + 32], ymm10
    VFMADD231PS ymm2, ymm8, [r9 + 64], ymm10
    VFMADD231PS ymm3, ymm8, [r9 + 96], ymm10
    VFMADD231PS ymm4, ymm9, [r9], ymm10
    VFMADD231PS ymm5, ymm9, [r9 + 32], ymm10
    VFMADD231PS ymm6, ymm9, [r9 + 64], ymm10
    VFMADD231PS ymm7, ymm9, [r9 + 96], ymm10
    add     r9, rbp
    inc     rcx
    cmp     rcx, [rsp + 8]
    jbe     .p_vt
    jmp     .p_vst
    ; --kv f16: the V rows widened to float32 as they are read; rdi = this
    ; column's offset in a cached row
.p_vth:
%if AVX1 == 0
    cmp     dword [rel g_kv_f16], 2
    je      .p_vtq
%endif
    mov     rdi, r8
    shr     rdi, 1
.p_vth_t:
    test    ecx, KV_BLOCK_MASK
    jnz     .p_vth_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r9, [rax + rdx*8]
    add     r9, r13
    add     r9, rdi
.p_vth_same_blk:
    KV_PF_ADDR .p_vth_pf
    prefetcht0 [rsi + rdi]
.p_vth_pf:
    vbroadcastss ymm8, [r11 + rcx*4]
    vbroadcastss ymm9, [r10 + rcx*4]
    vcvtph2ps ymm11, [r9]
    vcvtph2ps ymm12, [r9 + 16]
    vcvtph2ps ymm13, [r9 + 32]
    vcvtph2ps ymm14, [r9 + 48]
    VFMADD231PS ymm0, ymm8, ymm11, ymm10
    VFMADD231PS ymm1, ymm8, ymm12, ymm10
    VFMADD231PS ymm2, ymm8, ymm13, ymm10
    VFMADD231PS ymm3, ymm8, ymm14, ymm10
    VFMADD231PS ymm4, ymm9, ymm11, ymm10
    VFMADD231PS ymm5, ymm9, ymm12, ymm10
    VFMADD231PS ymm6, ymm9, ymm13, ymm10
    VFMADD231PS ymm7, ymm9, ymm14, ymm10
    add     r9, [rsp + 96]
    inc     rcx
    cmp     rcx, [rsp + 8]
    jbe     .p_vth_t
%if AVX1 == 0
    jmp     .p_vst
    ; --kv q8: the V rows widened to float32 as they are read; rdi = this
    ; column's int8 offset in a cached row, [rsp + 104] from it to its scale
.p_vtq:
    mov     rdi, r8
    shr     rdi, 2
    mov     rax, rbp
    shr     rax, 2
    mov     rdx, r8
    shr     rdx, 6
    add     rax, rdx
    sub     rax, rdi
    mov     [rsp + 104], rax
.p_vtq_t:
    test    ecx, KV_BLOCK_MASK
    jnz     .p_vtq_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r9, [rax + rdx*8]
    add     r9, r13
    add     r9, rdi
.p_vtq_same_blk:
    KV_PF_ADDR .p_vtq_pf
    prefetcht0 [rsi + rdi]
.p_vtq_pf:
    vbroadcastss ymm8, [r11 + rcx*4]
    vbroadcastss ymm9, [r10 + rcx*4]
    mov     rax, [rsp + 104]
    vpbroadcastw xmm15, [r9 + rax]
    vcvtph2ps ymm15, xmm15
    vpmovsxbd ymm11, [r9]
    vpmovsxbd ymm12, [r9 + 8]
    vpmovsxbd ymm13, [r9 + 16]
    vpmovsxbd ymm14, [r9 + 24]
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm12, ymm12
    vcvtdq2ps ymm13, ymm13
    vcvtdq2ps ymm14, ymm14
    vmulps  ymm11, ymm11, ymm15
    vmulps  ymm12, ymm12, ymm15
    vmulps  ymm13, ymm13, ymm15
    vmulps  ymm14, ymm14, ymm15
    VFMADD231PS ymm0, ymm8, ymm11, ymm10
    VFMADD231PS ymm1, ymm8, ymm12, ymm10
    VFMADD231PS ymm2, ymm8, ymm13, ymm10
    VFMADD231PS ymm3, ymm8, ymm14, ymm10
    VFMADD231PS ymm4, ymm9, ymm11, ymm10
    VFMADD231PS ymm5, ymm9, ymm12, ymm10
    VFMADD231PS ymm6, ymm9, ymm13, ymm10
    VFMADD231PS ymm7, ymm9, ymm14, ymm10
    add     r9, [rsp + 96]
    inc     rcx
    cmp     rcx, [rsp + 8]
    jbe     .p_vtq_t
%endif
.p_vst:
    vmovups [r14 + r8], ymm0
    vmovups [r14 + r8 + 32], ymm1
    vmovups [r14 + r8 + 64], ymm2
    vmovups [r14 + r8 + 96], ymm3
    mov     rdx, [rsp + 80]
    vmovups [rdx + r8], ymm4
    vmovups [rdx + r8 + 32], ymm5
    vmovups [rdx + r8 + 64], ymm6
    vmovups [rdx + r8 + 96], ymm7
    add     r8, 128
    cmp     r8, rbp
    jb      .p_vc
    mov     r8, [rsp + 40]
    GA_DONE r8
    mov     r8, [rsp + 40]
    inc     r8
    GA_DONE r8
    jmp     .h_next
%endif

%if SSE2 == 0 && AVX1 == 0 && PREFILL_BATCHED
%define GZD_FRAME (128 + 64 + KV_BLOCK_TOKENS * 128 * 4)
%ifndef BARE_METAL
    ; Item r12 (one head, or a pair of heads with ga_pair) on AVX-512: the
    ; same operations as below in the same order (gbz_*), per KV block of
    ; the chunk: the K rows staged once for the item's heads, eight scores'
    ; horizontal sums together, the V rows shared by the two heads
.z_item:
    mov     rax, r12
    cmp     qword [rel ga_pair], 0
    je      .z_h
    add     rax, rax
.z_h:
    mov     [rsp + 40], rax             ; first head h
    xor     edx, edx
    div     dword [rsp + 20]            ; kv_h = h / gqa_ratio
    imul    rax, [rsp + 32]
    add     rax, [rsp + 0]
    mov     r13, rax                    ; K strip offset inside a block
    mov     rax, [rsp + 40]
    GA_OUT  rax, r14
    mov     [rsp + 80], r14             ; out of h
    mov     qword [rsp + 48], 0
    cmp     qword [rel ga_pair], 0
    je      .z_fr
    mov     rax, [rsp + 40]
    inc     rax
    GA_OUT  rax, r15
    mov     [rsp + 48], r15             ; out of h + 1
.z_fr:
    sub     rsp, GZD_FRAME
    ; frame: 0 stage, 8 tb, 16 te, 24 q of h, 32 scores of h, 40 scores of
    ; h + 1, 48 scores helper, 56 V helper; the item's at rsp + GZD_FRAME
    lea     rax, [rsp + 128 + 63]
    and     rax, -64
    mov     [rsp + 0], rax
    lea     rcx, [rel gbz_sc2]
    lea     rdx, [rel gbz_v2]
    cmp     rbp, 256
    je      .z_fn
    lea     rcx, [rel gbz_sc4]
    lea     rdx, [rel gbz_v4]
.z_fn:
    mov     [rsp + 48], rcx
    mov     [rsp + 56], rdx
    mov     rax, [rsp + GZD_FRAME + 40]
    mov     rcx, rax
    imul    rax, rbp
    add     rax, [rbx + CTX_BUF_Q]
    mov     [rsp + 24], rax             ; q of h
    imul    rcx, [rbx + CTX_MAX_SEQ]
    shl     rcx, 2
    add     rcx, [rbx + CTX_BUF_ATT_SCR]
    mov     [rsp + 32], rcx             ; scores of h
    mov     rax, [rbx + CTX_MAX_SEQ]
    lea     rcx, [rcx + rax * 4]
    mov     [rsp + 40], rcx             ; scores of h + 1
    ; scores, block by block
    mov     rax, [rsp + GZD_FRAME + 64]
    mov     [rsp + 8], rax
.zk_b:
    mov     rcx, [rsp + 8]
    cmp     rcx, [rsp + GZD_FRAME + 8]
    ja      .zk_done
    lea     rax, [rcx + KV_BLOCK_TOKENS - 1]
    cmp     rax, [rsp + GZD_FRAME + 8]
    cmova   rax, [rsp + GZD_FRAME + 8]
    mov     [rsp + 16], rax             ; te
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     rsi, [rax + rdx * 8]
    add     rsi, r13                    ; K row of tb
    mov     rdi, [rsp + 0]
    mov     rdx, [rsp + 16]
    sub     rdx, rcx
    inc     rdx
    mov     rcx, rbp
    mov     r8, [rsp + GZD_FRAME + 96]
    call    gbz_kstage
    mov     rax, [rsp + 8]
    mov     rcx, [rsp + 16]
    sub     rcx, rax
    inc     rcx
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp + 32]
    lea     rsi, [rsi + rax * 4]
    mov     rdx, [rsp + 0]
    lea     r10, [rsp + GZD_FRAME + 16]
    call    [rsp + 48]
    cmp     qword [rel ga_pair], 0
    je      .zk_next
    mov     rax, [rsp + 8]
    mov     rcx, [rsp + 16]
    sub     rcx, rax
    inc     rcx
    mov     rdi, [rsp + 24]
    add     rdi, rbp                    ; q of h + 1
    mov     rsi, [rsp + 40]
    lea     rsi, [rsi + rax * 4]
    mov     rdx, [rsp + 0]
    lea     r10, [rsp + GZD_FRAME + 16]
    call    [rsp + 48]
.zk_next:
    mov     rax, [rsp + 16]
    inc     rax
    mov     [rsp + 8], rax
    jmp     .zk_b
.zk_done:
    ; softmax per head over t0 .. t1
    mov     rax, [rsp + GZD_FRAME + 64]
    mov     rdi, [rsp + 32]
    lea     rdi, [rdi + rax * 4]
    mov     rsi, [rsp + GZD_FRAME + 8]
    sub     rsi, rax
    inc     rsi
    xor     edx, edx
    cmp     qword [rbx + CTX_GA_NCHUNK], 1
    je      .zsm1
    mov     rdx, [rsp + GZD_FRAME + 80]
    add     rdx, rbp                    ; max, sum after the outputs
.zsm1:
    call    softmax_ml_avx2
    cmp     qword [rel ga_pair], 0
    je      .zsm_done
    mov     rax, [rsp + GZD_FRAME + 64]
    mov     rdi, [rsp + 40]
    lea     rdi, [rdi + rax * 4]
    mov     rsi, [rsp + GZD_FRAME + 8]
    sub     rsi, rax
    inc     rsi
    xor     edx, edx
    cmp     qword [rbx + CTX_GA_NCHUNK], 1
    je      .zsm2
    mov     rdx, [rsp + GZD_FRAME + 48]
    add     rdx, rbp
.zsm2:
    call    softmax_ml_avx2
.zsm_done:
    ; V, block by block
    mov     rax, [rsp + GZD_FRAME + 64]
    mov     [rsp + 8], rax
.zv_b:
    mov     rcx, [rsp + 8]
    cmp     rcx, [rsp + GZD_FRAME + 8]
    ja      .zv_done
    lea     rax, [rcx + KV_BLOCK_TOKENS - 1]
    cmp     rax, [rsp + GZD_FRAME + 8]
    cmova   rax, [rsp + GZD_FRAME + 8]
    mov     [rsp + 16], rax             ; te
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     rsi, [rax + rdx * 8]
    add     rsi, r13
    add     rsi, [rbx + CTX_KV_V_OFF]   ; V row of tb
    cmp     dword [rel g_kv_f16], 0
    je      .zv_st
    mov     rdi, [rsp + 0]
    mov     rdx, [rsp + 16]
    sub     rdx, rcx
    inc     rdx
    mov     rcx, rbp
    call    gbz_vstage
    mov     rsi, [rsp + 0]
.zv_st:
    mov     rdx, rsi                    ; V rows of the block, float32
    mov     rax, [rsp + 8]
    mov     rcx, [rsp + 16]
    sub     rcx, rax
    inc     rcx
    mov     r8, [rsp + 32]
    lea     r8, [r8 + rax * 4]
    mov     r9, [rsp + 40]
    lea     r9, [r9 + rax * 4]
    xor     r11d, r11d
    cmp     rax, [rsp + GZD_FRAME + 64]
    sete    r11b                        ; first block: outputs from 0
    xor     r10d, r10d
    mov     rdi, [rsp + GZD_FRAME + 80]
    mov     rsi, [rsp + GZD_FRAME + 48] ; 0 for a one-head item
    call    [rsp + 56]
    mov     rax, [rsp + 16]
    inc     rax
    mov     [rsp + 8], rax
    jmp     .zv_b
.zv_done:
    add     rsp, GZD_FRAME
    mov     r8, [rsp + 40]
    GA_DONE r8
    cmp     qword [rel ga_pair], 0
    je      .h_next
    mov     r8, [rsp + 40]
    inc     r8
    GA_DONE r8
    jmp     .h_next
%endif
%endif
.h_done:
%if SSE2
    add     rsp, 40
%else
    add     rsp, 120
%endif
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%if SSE2 == 0
%if PREFILL_BATCHED
%ifndef BARE_METAL
; ----------------------------------------------------------------------------
; Internal tp_run job: ga_block(i0, i1), the attention of a prompt chunk
; (bb_rows_init row contexts, consecutive positions, one KV block table) with
; pairs of query heads, blocked over its tokens. Item i is (chunk c of
; ATT_CHUNK positions, pair u of query heads 2u and 2u+1, group g of GB_ROWS
; tokens): i = (c * gb_units + u) * gb_groups + g. For each of the group's
; tokens whose position reaches c, the item does what that token's (u, c)
; item of ga_rows does, in the same order per token, but walks the positions
; once for the whole group: each K row is read once for every token's two
; scores, and V is read in blocks of KV_BLOCK_TOKENS positions, each token's
; output accumulators stored between blocks (a float32 store and load are
; exact). Per score, softmax and output element the operations and their
; order are gqa_attn_ctx's pair item's: the same bytes. GA_DONE per token and
; head then merges chunks as before.
; Frame (rsp): 0 item, 8 end, 16 head bytes, 24 t0, 32 first row, 40 end
; row, 48 last position, 56 KV strip offset, 64 head h, 72 chunk, 80 t,
; 88 row, 96 block end, 104 max_seq * 4, 112 scale, 120 V strip offset;
; per row of the group (8 each): 136 q of h, 200 scores of h, 264 last
; position, 328 out of h, 392 out of h + 1.
; ----------------------------------------------------------------------------
%define GB_Q     136
%define GB_SC    200
%define GB_T1    264
%define GB_OA    328
%define GB_OB    392
; GA_BLOCK pairs, z: ga_block's body, for items of two query heads (pairs 1)
; or one (pairs 0); the one-head items do the head h part of the pairs'.
; z 1: the scores and V phases on AVX-512 (gbz_*, the same bytes); frame
; past 456: 456 K stage, 464 V stage, 472 scores helper, 480 V helper,
; 488 count, 496 V rows of the block, the stages from GBZ_BUF.
%define GBZ_KS      456
%define GBZ_VS      464
%define GBZ_SCF     472
%define GBZ_VF      480
%define GBZ_N       488
%define GBZ_T       496
%define GBZ_BUF     512
%define GBZ_STAGE   (KV_BLOCK_TOKENS * 128 * 4)
%define GBZ_FRAME   (GBZ_BUF + 64 + 2 * GBZ_STAGE + 8)
%macro GA_BLOCK 2
%if %2 || AVX1 == 0
    BB_JOB_ENTER GBZ_FRAME
%else
    BB_JOB_ENTER 456
%endif
    mov     [rsp + 0], r12
    mov     [rsp + 8], r13
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     [rsp + 16], rax
    mov     rax, [rel g_kv_rb]
    mov     [rsp + 128], rax            ; bytes of a cached row
    mov     rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2
    mov     [rsp + 104], rax
    mov     eax, [rbp + 112]
    mov     [rsp + 112], eax            ; att_scale
%if %2 || AVX1 == 0
    ; the K and V stages (64-byte aligned, past the frame): AVX-512 phases,
    ; and --kv q8 rows widened once per item
    lea     rax, [rsp + GBZ_BUF + 63]
    and     rax, -64
    mov     [rsp + GBZ_KS], rax
    add     rax, GBZ_STAGE
    mov     [rsp + GBZ_VS], rax
%endif
%if %2
    ; the helpers for this head size (head_dim / 32 = 2 or 4)
    mov     rax, [rsp + 16]
    shr     rax, 7                      ; head_dim / 32
    lea     rcx, [rel gbz_sc2]
    lea     rdx, [rel gbz_v2]
    cmp     eax, 4
    jb      .z_fn
    lea     rcx, [rel gbz_sc4]
    lea     rdx, [rel gbz_v4]
.z_fn:
    mov     [rsp + GBZ_SCF], rcx
    mov     [rsp + GBZ_VF], rdx
%endif

.item:
    mov     rax, [rsp + 0]
    cmp     rax, [rsp + 8]
    jae     .done
    xor     edx, edx
    div     qword [rel gb_groups]
    mov     r12, rdx                    ; g
    xor     edx, edx
    div     qword [rel gb_units]
    mov     r13, rdx                    ; u
    mov     [rsp + 72], rax             ; c
    shl     rax, ATT_CHUNK_SHIFT
    mov     [rsp + 24], rax             ; t0
%if %1
    lea     rax, [r13 + r13]
%else
    mov     rax, r13
%endif
    mov     [rsp + 64], rax             ; h = 2u (pairs) or u
    ; KV strip: layer_off + (h / gqa_ratio) * kv_head_stride
    xor     edx, edx
    div     dword [rbp + 116]
    imul    rax, [rbx + CTX_KV_HEAD_BYTES]
    add     rax, [rbp + 120]
    mov     [rsp + 56], rax
    add     rax, [rbx + CTX_KV_V_OFF]
    mov     [rsp + 120], rax
    ; rows of the group whose position reaches t0 (positions ascend)
    mov     rax, r12
    shl     rax, GB_ROWS_SHIFT
    lea     rcx, [rax + GB_ROWS]
    cmp     rcx, [rbp + 136]
    jbe     .rend
    mov     rcx, [rbp + 136]
.rend:
    mov     [rsp + 40], rcx
    mov     rsi, [rbp + 208]            ; positions
.rfirst:
    cmp     rax, rcx
    jae     .next_item                  ; no token of the group reaches t0
    mov     rdx, [rsi + rax * 8]
    cmp     rdx, [rsp + 24]
    jae     .rfound
    inc     rax
    jmp     .rfirst
.rfound:
    mov     [rsp + 32], rax
    ; per row: q of h, scores of h, last position, outputs of h and h + 1
    mov     r8, rax
.rset:
    cmp     r8, [rsp + 40]
    jae     .rset_done
    mov     r9, r8
    and     r9, GB_ROWS - 1             ; slot in the group
    mov     r10, r8
    imul    r10, r10, CTX_GA_SIZE
    lea     rax, [rel bb_rctx]
    add     r10, rax                    ; row context
    mov     rax, [rsp + 64]
    imul    rax, [rsp + 16]
    add     rax, [r10 + CTX_BUF_Q]
    mov     [rsp + GB_Q + r9 * 8], rax
    mov     rax, [rsp + 64]
    imul    rax, [rsp + 104]
    add     rax, [r10 + CTX_BUF_ATT_SCR]
    mov     [rsp + GB_SC + r9 * 8], rax
    mov     rax, [rsi + r8 * 8]
    mov     rdx, [rsp + 24]
    add     rdx, ATT_CHUNK - 1
    cmp     rax, rdx
    cmova   rax, rdx
    mov     [rsp + GB_T1 + r9 * 8], rax
    ; outputs (GA_OUT): one chunk: buf_att_out + h * hb, else the chunk slot
    mov     rdi, [rsp + 64]
    cmp     qword [r10 + CTX_GA_NCHUNK], 1
    jne     .rslot
    mov     rax, rdi
    imul    rax, [rsp + 16]
    add     rax, [r10 + CTX_BUF_ATT_OUT]
    mov     [rsp + GB_OA + r9 * 8], rax
    add     rax, [rsp + 16]
    mov     [rsp + GB_OB + r9 * 8], rax
    jmp     .rnext
.rslot:
    mov     rcx, [r10 + CTX_MAX_SEQ]
    shr     rcx, ATT_CHUNK_SHIFT
    inc     rcx                         ; chunk slots per head
    mov     rax, [rsp + 16]
    add     rax, 64                     ; slot stride
    mov     rdx, rdi
    imul    rdx, rcx
    add     rdx, [rsp + 72]             ; h * n_chunk_max + c
    imul    rdx, rax
    mov     r11, [r10 + CTX_N_HEADS]
    imul    r11, [r10 + CTX_MAX_SEQ]
    lea     rdx, [rdx + r11 * 4]
    add     rdx, [r10 + CTX_BUF_ATT_SCR]
    mov     [rsp + GB_OA + r9 * 8], rdx
    imul    rcx, rax                    ; one head further
    add     rdx, rcx
    mov     [rsp + GB_OB + r9 * 8], rdx
.rnext:
    inc     r8
    jmp     .rset
.rset_done:
    mov     rax, [rsp + 40]
    dec     rax
    and     rax, GB_ROWS - 1
    mov     rax, [rsp + GB_T1 + rax * 8]
    mov     [rsp + 48], rax             ; last position of the group

%if AVX1 == 0
    cmp     dword [rel g_kv_f16], 2
    jne     .s_nq8
    ; --kv q8: per row (and head) its scores over [t0, min(its last position,
    ; the group's)]: all of them at once by q8_scores_zq (AVX-512 VNNI), else
    ; each by q8_scores_avx2
%ifndef BARE_METAL
    cmp     dword [rel g_q8z], 0
    je      .q8_each
%assign ZF Q8Z_SIZE + 16
    sub     rsp, ZF
    mov     rax, [rsp + ZF + 24]
    mov     [rsp + Q8Z_T0], rax
    mov     rax, [rsp + ZF + 48]
    mov     [rsp + Q8Z_TL], rax
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     [rsp + Q8Z_TAB], rax
    mov     rax, [rsp + ZF + 56]
    mov     [rsp + Q8Z_OFF], rax
    mov     eax, [rsp + ZF + 112]
    mov     [rsp + Q8Z_SCALE], eax
    xor     ecx, ecx
    mov     r8, [rsp + ZF + 32]
.q8z_r:
    cmp     r8, [rsp + ZF + 40]
    jae     .q8z_go
    mov     rdx, r8
    and     rdx, GB_ROWS - 1
    mov     rax, [rsp + ZF + GB_Q + rdx * 8]
    mov     [rsp + Q8Z_Q + rcx * 8], rax
    mov     rax, [rsp + ZF + GB_SC + rdx * 8]
    mov     [rsp + Q8Z_SC + rcx * 8], rax
    mov     rax, [rsp + ZF + GB_T1 + rdx * 8]
    mov     [rsp + Q8Z_T1 + rcx * 8], rax
    inc     rcx
%if %1
    mov     rax, [rsp + ZF + GB_Q + rdx * 8]
    add     rax, [rsp + ZF + 16]
    mov     [rsp + Q8Z_Q + rcx * 8], rax
    mov     rax, [rsp + ZF + GB_SC + rdx * 8]
    add     rax, [rsp + ZF + 104]
    mov     [rsp + Q8Z_SC + rcx * 8], rax
    mov     rax, [rsp + ZF + GB_T1 + rdx * 8]
    mov     [rsp + Q8Z_T1 + rcx * 8], rax
    inc     rcx
%endif
    inc     r8
    jmp     .q8z_r
.q8z_go:
    mov     [rsp + Q8Z_NQ], rcx
    mov     rdi, rsp
    call    q8_scores_zq
    add     rsp, ZF
    jmp     .s_done
.q8_each:
%endif
    mov     r8, [rsp + 32]
.q8_r:
    cmp     r8, [rsp + 40]
    jae     .s_done
    mov     [rsp + 88], r8
    and     r8, GB_ROWS - 1
    mov     rax, [rsp + GB_T1 + r8 * 8]
    cmp     rax, [rsp + 48]
    cmova   rax, [rsp + 48]
    mov     rcx, [rsp + 24]
    sub     rax, rcx
    jb      .q8_rn
    inc     rax
    mov     [rsp + 80], rax             ; positions
    mov     rdi, [rsp + GB_Q + r8 * 8]
    mov     r9, [rsp + GB_SC + r8 * 8]
    lea     r9, [r9 + rcx * 4]
    mov     rsi, [rbx + CTX_KV_TABLE]
    mov     rdx, [rsp + 56]
    mov     r8, rax
    vmovss  xmm0, [rsp + 112]
    call    q8_scores_avx2
%if %1
    mov     r8, [rsp + 88]
    and     r8, GB_ROWS - 1
    mov     rdi, [rsp + GB_Q + r8 * 8]
    add     rdi, [rsp + 16]             ; q of h + 1
    mov     r9, [rsp + GB_SC + r8 * 8]
    add     r9, [rsp + 104]
    mov     rcx, [rsp + 24]
    lea     r9, [r9 + rcx * 4]
    mov     rsi, [rbx + CTX_KV_TABLE]
    mov     rdx, [rsp + 56]
    mov     r8, [rsp + 80]
    vmovss  xmm0, [rsp + 112]
    call    q8_scores_avx2
%endif
.q8_rn:
    mov     r8, [rsp + 88]
    inc     r8
    jmp     .q8_r
.s_nq8:
%endif

%if %2
    ; Scores, AVX-512: per KV block, its K rows widened (16-bit cache) and
    ; staged in the order of the dot products' four accumulators (gbz_sc),
    ; then per row and head the scores of the block's positions it reaches
    mov     rax, [rsp + 24]
    mov     [rsp + 80], rax             ; tb
.zs_b:
    mov     rcx, [rsp + 80]
    cmp     rcx, [rsp + 48]
    ja      .s_done
    lea     rax, [rcx + KV_BLOCK_TOKENS - 1]
    cmp     rax, [rsp + 48]
    cmova   rax, [rsp + 48]
    mov     [rsp + 96], rax             ; te
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     rsi, [rax + rdx * 8]
    add     rsi, [rsp + 56]             ; K row of tb (block aligned)
    mov     rdi, [rsp + GBZ_KS]
    mov     rdx, [rsp + 96]
    sub     rdx, rcx
    inc     rdx                         ; rows
    mov     rcx, [rsp + 16]
    mov     r8, [rsp + 128]
    call    gbz_kstage
    mov     r8, [rsp + 32]
.zs_r:
    cmp     r8, [rsp + 40]
    jae     .zs_bnext
    mov     [rsp + 88], r8
    mov     rdx, r8
    and     rdx, GB_ROWS - 1
    mov     rcx, [rsp + GB_T1 + rdx * 8]
    cmp     rcx, [rsp + 96]
    cmova   rcx, [rsp + 96]             ; last t of this row in the block
    mov     rax, [rsp + 80]
    sub     rcx, rax
    jb      .zs_rnext
    inc     rcx                         ; scores of this row in the block
    mov     [rsp + GBZ_N], rcx
    mov     rdi, [rsp + GB_Q + rdx * 8] ; q of h
    mov     rsi, [rsp + GB_SC + rdx * 8]
    lea     rsi, [rsi + rax * 4]        ; scores of h from tb
    mov     rdx, [rsp + GBZ_KS]
    lea     r10, [rsp + 112]
    call    [rsp + GBZ_SCF]
%if %1
    mov     r8, [rsp + 88]
    mov     rdx, r8
    and     rdx, GB_ROWS - 1
    mov     rdi, [rsp + GB_Q + rdx * 8]
    add     rdi, [rsp + 16]             ; q of h + 1
    mov     rsi, [rsp + GB_SC + rdx * 8]
    add     rsi, [rsp + 104]
    mov     rax, [rsp + 80]
    lea     rsi, [rsi + rax * 4]        ; scores of h + 1 from tb
    mov     rcx, [rsp + GBZ_N]
    mov     rdx, [rsp + GBZ_KS]
    lea     r10, [rsp + 112]
    call    [rsp + GBZ_SCF]
%endif
.zs_rnext:
    mov     r8, [rsp + 88]
    inc     r8
    jmp     .zs_r
.zs_bnext:
    mov     rax, [rsp + 96]
    inc     rax
    mov     [rsp + 80], rax
    jmp     .zs_b
%else
    ; Scores: per position, every row that reaches it
    mov     rax, [rsp + 24]
    mov     [rsp + 80], rax
.s_t:
    mov     rcx, [rsp + 80]
    cmp     rcx, [rsp + 48]
    ja      .s_done
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx * 8]
    add     r15, [rsp + 56]
    mov     eax, ecx
    and     eax, KV_BLOCK_MASK
    imul    rax, [rsp + 128]
    add     r15, rax                    ; K row of t
    mov     r9, [rsp + 16]
    mov     r8, [rsp + 32]
.s_r:
    cmp     r8, [rsp + 40]
    jae     .s_next
    mov     rdx, r8
    and     rdx, GB_ROWS - 1
    cmp     rcx, [rsp + GB_T1 + rdx * 8]
    ja      .s_rnext
    mov     r14, [rsp + GB_Q + rdx * 8] ; q of h
    lea     r10, [r14 + r9]             ; q of h + 1
    mov     rsi, [rsp + GB_SC + rdx * 8]
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    xor     eax, eax
    cmp     dword [rel g_kv_f16], 1
    jne     .s_c                        ; float32 rows
    ; --kv f16: the K row widened to float32 as it is read (r11: its offset)
    xor     r11d, r11d
.s_ch:
    vcvtph2ps ymm12, [r15 + r11]
    vcvtph2ps ymm13, [r15 + r11 + 16]
    vcvtph2ps ymm14, [r15 + r11 + 32]
    vcvtph2ps ymm15, [r15 + r11 + 48]
    VFMADD231PS ymm0, ymm12, [r14 + rax], ymm8
    VFMADD231PS ymm1, ymm13, [r14 + rax + 32], ymm8
    VFMADD231PS ymm2, ymm14, [r14 + rax + 64], ymm8
    VFMADD231PS ymm3, ymm15, [r14 + rax + 96], ymm8
%if %1
    VFMADD231PS ymm4, ymm12, [r10 + rax], ymm8
    VFMADD231PS ymm5, ymm13, [r10 + rax + 32], ymm8
    VFMADD231PS ymm6, ymm14, [r10 + rax + 64], ymm8
    VFMADD231PS ymm7, ymm15, [r10 + rax + 96], ymm8
%endif
    add     rax, 128
    add     r11, 64
    cmp     rax, r9
    jb      .s_ch
    jmp     .s_red
.s_c:
    vmovups ymm12, [r15 + rax]
    vmovups ymm13, [r15 + rax + 32]
    vmovups ymm14, [r15 + rax + 64]
    vmovups ymm15, [r15 + rax + 96]
    VFMADD231PS ymm0, ymm12, [r14 + rax], ymm8
    VFMADD231PS ymm1, ymm13, [r14 + rax + 32], ymm8
    VFMADD231PS ymm2, ymm14, [r14 + rax + 64], ymm8
    VFMADD231PS ymm3, ymm15, [r14 + rax + 96], ymm8
%if %1
    VFMADD231PS ymm4, ymm12, [r10 + rax], ymm8
    VFMADD231PS ymm5, ymm13, [r10 + rax + 32], ymm8
    VFMADD231PS ymm6, ymm14, [r10 + rax + 64], ymm8
    VFMADD231PS ymm7, ymm15, [r10 + rax + 96], ymm8
%endif
    add     rax, 128
    cmp     rax, r9
    jb      .s_c
.s_red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmulss  xmm0, xmm0, [rsp + 112]
    vmovss  [rsi + rcx * 4], xmm0
%if %1
    vaddps  ymm4, ymm4, ymm5
    vaddps  ymm6, ymm6, ymm7
    vaddps  ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vaddps  xmm4, xmm4, xmm5
    vhaddps xmm4, xmm4, xmm4
    vhaddps xmm4, xmm4, xmm4
    vmulss  xmm4, xmm4, [rsp + 112]
    add     rsi, [rsp + 104]            ; scores of h + 1
    vmovss  [rsi + rcx * 4], xmm4
%endif
.s_rnext:
    inc     r8
    jmp     .s_r
.s_next:
    inc     qword [rsp + 80]
    jmp     .s_t
%endif
.s_done:

    ; Softmax per row and head, over t0 .. its last position
    mov     rax, [rsp + 32]
    mov     [rsp + 88], rax
.m_r:
    mov     r8, [rsp + 88]
    cmp     r8, [rsp + 40]
    jae     .m_done
    mov     r9, r8
    and     r9, GB_ROWS - 1
    mov     r10, r8
    imul    r10, r10, CTX_GA_SIZE
    lea     rax, [rel bb_rctx]
    add     r10, rax
    mov     rsi, [rsp + GB_T1 + r9 * 8]
    sub     rsi, [rsp + 24]
    inc     rsi
    mov     rax, [rsp + 24]
    mov     rdi, [rsp + GB_SC + r9 * 8]
    lea     rdi, [rdi + rax * 4]
    xor     edx, edx
    cmp     qword [r10 + CTX_GA_NCHUNK], 1
    je      .m1
    mov     rdx, [rsp + GB_OA + r9 * 8]
    add     rdx, [rsp + 16]             ; max, sum after the outputs
.m1:
    call    softmax_ml_avx2
%if %1
    mov     r8, [rsp + 88]
    mov     r9, r8
    and     r9, GB_ROWS - 1
    mov     r10, r8
    imul    r10, r10, CTX_GA_SIZE
    lea     rax, [rel bb_rctx]
    add     r10, rax
    mov     rsi, [rsp + GB_T1 + r9 * 8]
    sub     rsi, [rsp + 24]
    inc     rsi
    mov     rax, [rsp + 24]
    mov     rdi, [rsp + GB_SC + r9 * 8]
    add     rdi, [rsp + 104]
    lea     rdi, [rdi + rax * 4]
    xor     edx, edx
    cmp     qword [r10 + CTX_GA_NCHUNK], 1
    je      .m2
    mov     rdx, [rsp + GB_OB + r9 * 8]
    add     rdx, [rsp + 16]
.m2:
    call    softmax_ml_avx2
%endif
    inc     qword [rsp + 88]
    jmp     .m_r
.m_done:

%if %2
    ; V, AVX-512: per KV block, its V rows (widened into the stage with a
    ; 16-bit cache, else read in place), then per two rows or heads the
    ; outputs' fused multiply-adds over the block's positions (gbz_v)
    mov     rax, [rsp + 24]
    mov     [rsp + 80], rax             ; tb
.zv_b:
    mov     rcx, [rsp + 80]
    cmp     rcx, [rsp + 48]
    ja      .v_done
    lea     rax, [rcx + KV_BLOCK_TOKENS - 1]
    cmp     rax, [rsp + 48]
    cmova   rax, [rsp + 48]
    mov     [rsp + 96], rax             ; te
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     rsi, [rax + rdx * 8]
    add     rsi, [rsp + 120]            ; V row of tb (block aligned)
    cmp     dword [rel g_kv_f16], 0
    je      .zv_st
    mov     rdi, [rsp + GBZ_VS]
    mov     rdx, [rsp + 96]
    sub     rdx, rcx
    inc     rdx
    mov     rcx, [rsp + 16]
    call    gbz_vstage
    mov     rsi, [rsp + GBZ_VS]
.zv_st:
    mov     [rsp + GBZ_T], rsi          ; V rows of the block, float32
    mov     r8, [rsp + 32]
.zv_r:
    cmp     r8, [rsp + 40]
    jae     .zv_bnext
    mov     [rsp + 88], r8
    mov     rdx, r8
    and     rdx, GB_ROWS - 1
    mov     rcx, [rsp + GB_T1 + rdx * 8]
    cmp     rcx, [rsp + 96]
    cmova   rcx, [rsp + 96]             ; last t of this row in the block
    mov     rax, [rsp + 80]
    sub     rcx, rax
    jb      .zv_skip
    inc     rcx                         ; positions of this row in the block
    xor     r11d, r11d
    cmp     rax, [rsp + 24]
    sete    r11b                        ; first block: outputs from 0
    mov     rdi, [rsp + GB_OA + rdx * 8]
    mov     r8, [rsp + GB_SC + rdx * 8]
    lea     r8, [r8 + rax * 4]          ; p of h from tb
    xor     r10d, r10d
%if %1
    ; the row's two heads
    mov     rsi, [rsp + GB_OB + rdx * 8]
    mov     r9, r8
    add     r9, [rsp + 104]             ; p of h + 1
    mov     rdx, [rsp + GBZ_T]
    call    [rsp + GBZ_VF]
%else
    ; this row and the next (its positions reach the same or one further)
    mov     qword [rsp + GBZ_N], 1
    xor     esi, esi
    mov     r9, [rsp + 88]
    inc     r9
    cmp     r9, [rsp + 40]
    jae     .zv_one
    mov     qword [rsp + GBZ_N], 2
    and     r9, GB_ROWS - 1
    mov     r10, [rsp + GB_T1 + r9 * 8]
    cmp     r10, [rsp + 96]
    cmova   r10, [rsp + 96]
    sub     r10, rax
    inc     r10
    sub     r10, rcx                    ; positions of the next row past this one's
    mov     rsi, [rsp + GB_OA + r9 * 8]
    mov     r9, [rsp + GB_SC + r9 * 8]
    lea     r9, [r9 + rax * 4]
.zv_one:
    mov     rdx, [rsp + GBZ_T]
    call    [rsp + GBZ_VF]
    mov     r8, [rsp + 88]
    add     r8, [rsp + GBZ_N]
    jmp     .zv_r
%endif
.zv_skip:
    mov     r8, [rsp + 88]
    inc     r8
    jmp     .zv_r
.zv_bnext:
    mov     rax, [rsp + 96]
    inc     rax
    mov     [rsp + 80], rax
    jmp     .zv_b
%else
    ; V: blocks of KV_BLOCK_TOKENS positions (t0 is block aligned); per row
    ; and 128-byte column strip, 8 accumulators from 0 (first block) or from
    ; the row's outputs, fused multiply-adds over t ascending, stored back
    mov     rax, [rsp + 24]
    mov     [rsp + 80], rax             ; tb
.v_b:
    mov     rcx, [rsp + 80]
    cmp     rcx, [rsp + 48]
    ja      .v_done
    lea     rax, [rcx + KV_BLOCK_TOKENS - 1]
    cmp     rax, [rsp + 48]
    cmova   rax, [rsp + 48]
    mov     [rsp + 96], rax             ; te
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx * 8]
    add     r15, [rsp + 120]            ; V row of tb (block aligned)
%if AVX1 == 0
    cmp     dword [rel g_kv_f16], 2
    jne     .v_w
    mov     r10, r15                    ; --kv q8: the block's rows widened
    mov     r15, [rsp + GBZ_VS]         ; once into the V stage
    mov     r11, r15
    mov     rax, [rsp + 96]
    sub     rax, rcx
    inc     rax
    call    kvq_widen
.v_w:
%endif
    mov     rax, [rsp + 32]
    mov     [rsp + 88], rax
.v_r:
    mov     r8, [rsp + 88]
    cmp     r8, [rsp + 40]
    jae     .v_bnext
    mov     rdx, r8
    and     rdx, GB_ROWS - 1
    mov     rcx, [rsp + 80]
    mov     r12, [rsp + GB_T1 + rdx * 8]
    cmp     r12, [rsp + 96]
    cmova   r12, [rsp + 96]             ; last t of this row in the block
    cmp     r12, rcx
    jb      .v_rnext
    mov     r11, [rsp + GB_SC + rdx * 8]    ; p of h
    mov     r10, r11
    add     r10, [rsp + 104]                ; p of h + 1
    mov     r14, [rsp + GB_OA + rdx * 8]
    mov     r13, [rsp + GB_OB + rdx * 8]
    xor     r8d, r8d                    ; column byte offset
.v_c:
    mov     rax, [rsp + 80]
    cmp     rax, [rsp + 24]
    jne     .v_load
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
%if %1
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
%endif
    jmp     .v_go
.v_load:
    vmovups ymm0, [r14 + r8]
    vmovups ymm1, [r14 + r8 + 32]
    vmovups ymm2, [r14 + r8 + 64]
    vmovups ymm3, [r14 + r8 + 96]
%if %1
    vmovups ymm4, [r13 + r8]
    vmovups ymm5, [r13 + r8 + 32]
    vmovups ymm6, [r13 + r8 + 64]
    vmovups ymm7, [r13 + r8 + 96]
%endif
.v_go:
    mov     rcx, [rsp + 80]
    cmp     dword [rel g_kv_f16], 1
    je      .v_th                       ; (--kv q8: float32 rows in the stage)
    lea     r9, [r15 + r8]
.v_t:
    vbroadcastss ymm8, [r11 + rcx * 4]
%if %1
    vbroadcastss ymm9, [r10 + rcx * 4]
%endif
    VFMADD231PS ymm0, ymm8, [r9], ymm10
    VFMADD231PS ymm1, ymm8, [r9 + 32], ymm10
    VFMADD231PS ymm2, ymm8, [r9 + 64], ymm10
    VFMADD231PS ymm3, ymm8, [r9 + 96], ymm10
%if %1
    VFMADD231PS ymm4, ymm9, [r9], ymm10
    VFMADD231PS ymm5, ymm9, [r9 + 32], ymm10
    VFMADD231PS ymm6, ymm9, [r9 + 64], ymm10
    VFMADD231PS ymm7, ymm9, [r9 + 96], ymm10
%endif
    add     r9, [rsp + 16]
    inc     rcx
    cmp     rcx, r12
    jbe     .v_t
    jmp     .v_st
    ; --kv f16: the V rows widened to float32 as they are read
.v_th:
    mov     r9, r8
    shr     r9, 1
    add     r9, r15
.v_tht:
    vbroadcastss ymm8, [r11 + rcx * 4]
%if %1
    vbroadcastss ymm9, [r10 + rcx * 4]
%endif
    vcvtph2ps ymm11, [r9]
    vcvtph2ps ymm12, [r9 + 16]
    vcvtph2ps ymm13, [r9 + 32]
    vcvtph2ps ymm14, [r9 + 48]
    VFMADD231PS ymm0, ymm8, ymm11, ymm10
    VFMADD231PS ymm1, ymm8, ymm12, ymm10
    VFMADD231PS ymm2, ymm8, ymm13, ymm10
    VFMADD231PS ymm3, ymm8, ymm14, ymm10
%if %1
    VFMADD231PS ymm4, ymm9, ymm11, ymm10
    VFMADD231PS ymm5, ymm9, ymm12, ymm10
    VFMADD231PS ymm6, ymm9, ymm13, ymm10
    VFMADD231PS ymm7, ymm9, ymm14, ymm10
%endif
    add     r9, [rsp + 128]
    inc     rcx
    cmp     rcx, r12
    jbe     .v_tht
.v_st:
    vmovups [r14 + r8], ymm0
    vmovups [r14 + r8 + 32], ymm1
    vmovups [r14 + r8 + 64], ymm2
    vmovups [r14 + r8 + 96], ymm3
%if %1
    vmovups [r13 + r8], ymm4
    vmovups [r13 + r8 + 32], ymm5
    vmovups [r13 + r8 + 64], ymm6
    vmovups [r13 + r8 + 96], ymm7
%endif
    add     r8, 128
    cmp     r8, [rsp + 16]
    jb      .v_c
.v_rnext:
    inc     qword [rsp + 88]
    jmp     .v_r
.v_bnext:
    mov     rax, [rsp + 96]
    inc     rax
    mov     [rsp + 80], rax
    jmp     .v_b
%endif
.v_done:

    ; Each row's two heads are done for chunk c (GA_DONE with the row's context)
    mov     rax, [rsp + 32]
    mov     [rsp + 88], rax
.d_r:
    mov     r8, [rsp + 88]
    cmp     r8, [rsp + 40]
    jae     .d_done
    imul    rbx, r8, CTX_GA_SIZE
    lea     rax, [rel bb_rctx]
    add     rbx, rax
    mov     r8, [rsp + 64]
    GA_DONE r8
%if %1
    mov     r8, [rsp + 64]
    inc     r8
    GA_DONE r8
%endif
    inc     qword [rsp + 88]
    jmp     .d_r
.d_done:
    lea     rbx, [rel g_ctx]
.next_item:
    inc     qword [rsp + 0]
    jmp     .item
.done:
%if %2 || AVX1 == 0
    BB_JOB_LEAVE GBZ_FRAME
%else
    BB_JOB_LEAVE 456
%endif
%endmacro
ga_block:
    GA_BLOCK 1, 0
; ga_block1: the same with one query head per item (an odd GQA ratio):
; item i = (c * gb_units + h) * gb_groups + g, the operations of
; gqa_attn_ctx's one-head item per token, in its order.
ga_block1:
    GA_BLOCK 0, 0
%if AVX1 == 0
; ga_block_z, ga_block1_z: the same on AVX-512 (head_dim 64 or 128)
ga_block_z:
    GA_BLOCK 1, 1
ga_block1_z:
    GA_BLOCK 0, 1
; ----------------------------------------------------------------------------
; AVX-512 helpers of ga_block_z / ga_block1_z (gbz_*). Per score, softmax and
; output element they do the operations of the AVX2 phases in the same order,
; so the bytes are the same; they are faster in how the work is laid out:
; a KV block's K rows are widened once for all of an item's rows and heads,
; eight scores' horizontal sums are done together, and two rows or heads
; share each V row's loads.
;
; The dot products: dot_f32_avx2 keeps four accumulators acc0..acc3 of 8
; lanes, acc_j lane l summing dims 32i + 8j + l over i by fused multiply-
; adds from zero, then ((acc0 + acc1) + (acc2 + acc3)), the two halves, and
; two horizontal adds. Here a zmm pair holds them as [acc0 | acc2] and
; [acc1 | acc3]: K rows are staged and q loaded with dims 8..15 and 16..23 of
; each 32 swapped, so one add gives [acc0 + acc1 | acc2 + acc3].
; ----------------------------------------------------------------------------

; void gbz_kstage(float *stage, const void *k, uint64 rows, uint64 hb,
;                 uint64 row_bytes): rdi, rsi, rdx, rcx, r8. Each K row
; widened to float32 (16-bit cache) with its 32-dim groups as [0..7 16..23]
; [8..15 24..31]; rows up to the next multiple of 8 are zero.
gbz_kstage:
    mov     r10, rdx
    cmp     dword [rel g_kv_f16], 0
    je      .f32
.h_row:
    xor     eax, eax
    xor     r9d, r9d
.h_k:
    vcvtph2ps zmm16, [rsi + r9]
    vcvtph2ps zmm17, [rsi + r9 + 32]
    vshuff64x2 zmm18, zmm16, zmm17, 0x44
    vshuff64x2 zmm19, zmm16, zmm17, 0xEE
    vmovaps [rdi + rax], zmm18
    vmovaps [rdi + rax + 64], zmm19
    add     r9, 64
    add     rax, 128
    cmp     rax, rcx
    jb      .h_k
    add     rsi, r8
    add     rdi, rcx
    dec     rdx
    jnz     .h_row
    jmp     .tail
.f32:
    xor     eax, eax
.f_k:
    vmovups zmm16, [rsi + rax]
    vmovups zmm17, [rsi + rax + 64]
    vshuff64x2 zmm18, zmm16, zmm17, 0x44
    vshuff64x2 zmm19, zmm16, zmm17, 0xEE
    vmovaps [rdi + rax], zmm18
    vmovaps [rdi + rax + 64], zmm19
    add     rax, 128
    cmp     rax, rcx
    jb      .f_k
    add     rsi, r8
    add     rdi, rcx
    dec     rdx
    jnz     .f32
.tail:
    ; zero the rows up to the next multiple of 8 (gbz_sc reads 8 at a time)
    vpxord  zmm16, zmm16, zmm16
.z_row:
    test    r10, 7
    jz      .z_done
    xor     eax, eax
.z_k:
    vmovaps [rdi + rax], zmm16
    add     rax, 64
    cmp     rax, rcx
    jb      .z_k
    add     rdi, rcx
    inc     r10
    jmp     .z_row
.z_done:
    vzeroupper
    ret

; void gbz_vstage(float *stage, const uint16 *v, uint64 rows, uint64 hb):
; rdi, rsi, rdx, rcx. V rows of the 16-bit cache widened to float32.
gbz_vstage:
    mov     r8, [rel g_kv_rb]           ; bytes of a cached row
    cmp     dword [rel g_kv_f16], 2
    je      .q_row
.row:
    xor     eax, eax
    xor     r9d, r9d
.k:
    vcvtph2ps zmm16, [rsi + r9]
    vmovaps [rdi + rax], zmm16
    add     r9, 32
    add     rax, 64
    cmp     rax, rcx
    jb      .k
    add     rsi, r8
    add     rdi, rcx
    dec     rdx
    jnz     .row
    ret
    ; --kv q8: int8 * scale (exact)
.q_row:
    xor     eax, eax
    xor     r9d, r9d
    mov     r10, rcx
    shr     r10, 2
    add     r10, rsi                    ; the row's scales
.q_k:
    vpbroadcastw ymm20, [r10]
    vcvtph2ps zmm20, ymm20
    vpmovsxbd zmm16, [rsi + r9]
    vpmovsxbd zmm17, [rsi + r9 + 16]
    vcvtdq2ps zmm16, zmm16
    vcvtdq2ps zmm17, zmm17
    vmulps  zmm16, zmm16, zmm20
    vmulps  zmm17, zmm17, zmm20
    vmovaps [rdi + rax], zmm16
    vmovaps [rdi + rax + 64], zmm17
    add     r9, 32
    add     r10, 2
    add     rax, 128
    cmp     rax, rcx
    jb      .q_k
    add     rsi, r8
    add     rdi, rcx
    dec     rdx
    jnz     .q_row
    ret

; void gbz_sc2 / gbz_sc4(const float *q, float *sc, const float *stage,
;                        uint64 n, const float *scale): rdi, rsi, rdx, rcx,
; r10, head_dim 64 / 128. sc[t] = dot(q, K row t) * scale for t < n, the K
; rows staged by gbz_kstage.
gbz_sc2:
    vmovups zmm16, [rdi + 0]
    vmovups zmm17, [rdi + 64]
    vshuff64x2 zmm24, zmm16, zmm17, 0x44
    vshuff64x2 zmm25, zmm16, zmm17, 0xEE
    vmovups zmm16, [rdi + 128]
    vmovups zmm17, [rdi + 192]
    vshuff64x2 zmm26, zmm16, zmm17, 0x44
    vshuff64x2 zmm27, zmm16, zmm17, 0xEE
    xor     eax, eax
.g8:
    vpxord  zmm0, zmm0, zmm0
    vpxord  zmm1, zmm1, zmm1
    vpxord  zmm2, zmm2, zmm2
    vpxord  zmm3, zmm3, zmm3
    vpxord  zmm4, zmm4, zmm4
    vpxord  zmm5, zmm5, zmm5
    vpxord  zmm6, zmm6, zmm6
    vpxord  zmm7, zmm7, zmm7
    vpxord  zmm8, zmm8, zmm8
    vpxord  zmm9, zmm9, zmm9
    vpxord  zmm10, zmm10, zmm10
    vpxord  zmm11, zmm11, zmm11
    vpxord  zmm12, zmm12, zmm12
    vpxord  zmm13, zmm13, zmm13
    vpxord  zmm14, zmm14, zmm14
    vpxord  zmm15, zmm15, zmm15
    vfmadd231ps zmm0, zmm24, [rdx + 0]
    vfmadd231ps zmm1, zmm25, [rdx + 64]
    vfmadd231ps zmm0, zmm26, [rdx + 128]
    vfmadd231ps zmm1, zmm27, [rdx + 192]
    vfmadd231ps zmm2, zmm24, [rdx + 256]
    vfmadd231ps zmm3, zmm25, [rdx + 320]
    vfmadd231ps zmm2, zmm26, [rdx + 384]
    vfmadd231ps zmm3, zmm27, [rdx + 448]
    vfmadd231ps zmm4, zmm24, [rdx + 512]
    vfmadd231ps zmm5, zmm25, [rdx + 576]
    vfmadd231ps zmm4, zmm26, [rdx + 640]
    vfmadd231ps zmm5, zmm27, [rdx + 704]
    vfmadd231ps zmm6, zmm24, [rdx + 768]
    vfmadd231ps zmm7, zmm25, [rdx + 832]
    vfmadd231ps zmm6, zmm26, [rdx + 896]
    vfmadd231ps zmm7, zmm27, [rdx + 960]
    vfmadd231ps zmm8, zmm24, [rdx + 1024]
    vfmadd231ps zmm9, zmm25, [rdx + 1088]
    vfmadd231ps zmm8, zmm26, [rdx + 1152]
    vfmadd231ps zmm9, zmm27, [rdx + 1216]
    vfmadd231ps zmm10, zmm24, [rdx + 1280]
    vfmadd231ps zmm11, zmm25, [rdx + 1344]
    vfmadd231ps zmm10, zmm26, [rdx + 1408]
    vfmadd231ps zmm11, zmm27, [rdx + 1472]
    vfmadd231ps zmm12, zmm24, [rdx + 1536]
    vfmadd231ps zmm13, zmm25, [rdx + 1600]
    vfmadd231ps zmm12, zmm26, [rdx + 1664]
    vfmadd231ps zmm13, zmm27, [rdx + 1728]
    vfmadd231ps zmm14, zmm24, [rdx + 1792]
    vfmadd231ps zmm15, zmm25, [rdx + 1856]
    vfmadd231ps zmm14, zmm26, [rdx + 1920]
    vfmadd231ps zmm15, zmm27, [rdx + 1984]
    ; [acc0 + acc1 | acc2 + acc3] per position
    vaddps  zmm0, zmm0, zmm1
    vaddps  zmm2, zmm2, zmm3
    vaddps  zmm4, zmm4, zmm5
    vaddps  zmm6, zmm6, zmm7
    vaddps  zmm8, zmm8, zmm9
    vaddps  zmm10, zmm10, zmm11
    vaddps  zmm12, zmm12, zmm13
    vaddps  zmm14, zmm14, zmm15
    ; s = (acc0 + acc1) + (acc2 + acc3), two positions per register
    vshuff64x2 zmm16, zmm0, zmm2, 0x44
    vshuff64x2 zmm17, zmm0, zmm2, 0xEE
    vaddps  zmm18, zmm16, zmm17
    vshuff64x2 zmm16, zmm4, zmm6, 0x44
    vshuff64x2 zmm17, zmm4, zmm6, 0xEE
    vaddps  zmm19, zmm16, zmm17
    vshuff64x2 zmm16, zmm8, zmm10, 0x44
    vshuff64x2 zmm17, zmm8, zmm10, 0xEE
    vaddps  zmm20, zmm16, zmm17
    vshuff64x2 zmm16, zmm12, zmm14, 0x44
    vshuff64x2 zmm17, zmm12, zmm14, 0xEE
    vaddps  zmm21, zmm16, zmm17
    ; u = low half + high half of s, four positions per register
    vshuff64x2 zmm16, zmm18, zmm19, 0x88
    vshuff64x2 zmm17, zmm18, zmm19, 0xDD
    vaddps  zmm22, zmm16, zmm17
    vshuff64x2 zmm16, zmm20, zmm21, 0x88
    vshuff64x2 zmm17, zmm20, zmm21, 0xDD
    vaddps  zmm23, zmm16, zmm17
    ; the two horizontal adds: (u0 + u1), (u2 + u3), then their sum
    vshufps zmm16, zmm22, zmm23, 0x88
    vshufps zmm17, zmm22, zmm23, 0xDD
    vaddps  zmm16, zmm16, zmm17
    vshufps zmm17, zmm16, zmm16, 0x88
    vshufps zmm18, zmm16, zmm16, 0xDD
    vaddps  zmm17, zmm17, zmm18
    vmovdqu32 zmm18, [rel gbz_perm]
    vpermps zmm17, zmm18, zmm17         ; positions 0..7 in order
    vmulps  ymm17, ymm17, [r10]{1to8}
    mov     r8, rcx
    sub     r8, rax
    cmp     r8, 8
    jb      .part
    vmovups [rsi + rax * 4], ymm17
    add     rax, 8
    add     rdx, 2048
    cmp     rax, rcx
    jb      .g8
    vzeroupper
    ret
.part:
    mov     r9, rcx
    mov     ecx, r8d
    mov     r8d, 1
    shl     r8d, cl
    dec     r8d
    kmovw   k1, r8d
    vmovups [rsi + rax * 4]{k1}, ymm17
    mov     rcx, r9
    vzeroupper
    ret

gbz_sc4:
    vmovups zmm16, [rdi + 0]
    vmovups zmm17, [rdi + 64]
    vshuff64x2 zmm24, zmm16, zmm17, 0x44
    vshuff64x2 zmm25, zmm16, zmm17, 0xEE
    vmovups zmm16, [rdi + 128]
    vmovups zmm17, [rdi + 192]
    vshuff64x2 zmm26, zmm16, zmm17, 0x44
    vshuff64x2 zmm27, zmm16, zmm17, 0xEE
    vmovups zmm16, [rdi + 256]
    vmovups zmm17, [rdi + 320]
    vshuff64x2 zmm28, zmm16, zmm17, 0x44
    vshuff64x2 zmm29, zmm16, zmm17, 0xEE
    vmovups zmm16, [rdi + 384]
    vmovups zmm17, [rdi + 448]
    vshuff64x2 zmm30, zmm16, zmm17, 0x44
    vshuff64x2 zmm31, zmm16, zmm17, 0xEE
    xor     eax, eax
.g8:
    vpxord  zmm0, zmm0, zmm0
    vpxord  zmm1, zmm1, zmm1
    vpxord  zmm2, zmm2, zmm2
    vpxord  zmm3, zmm3, zmm3
    vpxord  zmm4, zmm4, zmm4
    vpxord  zmm5, zmm5, zmm5
    vpxord  zmm6, zmm6, zmm6
    vpxord  zmm7, zmm7, zmm7
    vpxord  zmm8, zmm8, zmm8
    vpxord  zmm9, zmm9, zmm9
    vpxord  zmm10, zmm10, zmm10
    vpxord  zmm11, zmm11, zmm11
    vpxord  zmm12, zmm12, zmm12
    vpxord  zmm13, zmm13, zmm13
    vpxord  zmm14, zmm14, zmm14
    vpxord  zmm15, zmm15, zmm15
    vfmadd231ps zmm0, zmm24, [rdx + 0]
    vfmadd231ps zmm1, zmm25, [rdx + 64]
    vfmadd231ps zmm0, zmm26, [rdx + 128]
    vfmadd231ps zmm1, zmm27, [rdx + 192]
    vfmadd231ps zmm0, zmm28, [rdx + 256]
    vfmadd231ps zmm1, zmm29, [rdx + 320]
    vfmadd231ps zmm0, zmm30, [rdx + 384]
    vfmadd231ps zmm1, zmm31, [rdx + 448]
    vfmadd231ps zmm2, zmm24, [rdx + 512]
    vfmadd231ps zmm3, zmm25, [rdx + 576]
    vfmadd231ps zmm2, zmm26, [rdx + 640]
    vfmadd231ps zmm3, zmm27, [rdx + 704]
    vfmadd231ps zmm2, zmm28, [rdx + 768]
    vfmadd231ps zmm3, zmm29, [rdx + 832]
    vfmadd231ps zmm2, zmm30, [rdx + 896]
    vfmadd231ps zmm3, zmm31, [rdx + 960]
    vfmadd231ps zmm4, zmm24, [rdx + 1024]
    vfmadd231ps zmm5, zmm25, [rdx + 1088]
    vfmadd231ps zmm4, zmm26, [rdx + 1152]
    vfmadd231ps zmm5, zmm27, [rdx + 1216]
    vfmadd231ps zmm4, zmm28, [rdx + 1280]
    vfmadd231ps zmm5, zmm29, [rdx + 1344]
    vfmadd231ps zmm4, zmm30, [rdx + 1408]
    vfmadd231ps zmm5, zmm31, [rdx + 1472]
    vfmadd231ps zmm6, zmm24, [rdx + 1536]
    vfmadd231ps zmm7, zmm25, [rdx + 1600]
    vfmadd231ps zmm6, zmm26, [rdx + 1664]
    vfmadd231ps zmm7, zmm27, [rdx + 1728]
    vfmadd231ps zmm6, zmm28, [rdx + 1792]
    vfmadd231ps zmm7, zmm29, [rdx + 1856]
    vfmadd231ps zmm6, zmm30, [rdx + 1920]
    vfmadd231ps zmm7, zmm31, [rdx + 1984]
    vfmadd231ps zmm8, zmm24, [rdx + 2048]
    vfmadd231ps zmm9, zmm25, [rdx + 2112]
    vfmadd231ps zmm8, zmm26, [rdx + 2176]
    vfmadd231ps zmm9, zmm27, [rdx + 2240]
    vfmadd231ps zmm8, zmm28, [rdx + 2304]
    vfmadd231ps zmm9, zmm29, [rdx + 2368]
    vfmadd231ps zmm8, zmm30, [rdx + 2432]
    vfmadd231ps zmm9, zmm31, [rdx + 2496]
    vfmadd231ps zmm10, zmm24, [rdx + 2560]
    vfmadd231ps zmm11, zmm25, [rdx + 2624]
    vfmadd231ps zmm10, zmm26, [rdx + 2688]
    vfmadd231ps zmm11, zmm27, [rdx + 2752]
    vfmadd231ps zmm10, zmm28, [rdx + 2816]
    vfmadd231ps zmm11, zmm29, [rdx + 2880]
    vfmadd231ps zmm10, zmm30, [rdx + 2944]
    vfmadd231ps zmm11, zmm31, [rdx + 3008]
    vfmadd231ps zmm12, zmm24, [rdx + 3072]
    vfmadd231ps zmm13, zmm25, [rdx + 3136]
    vfmadd231ps zmm12, zmm26, [rdx + 3200]
    vfmadd231ps zmm13, zmm27, [rdx + 3264]
    vfmadd231ps zmm12, zmm28, [rdx + 3328]
    vfmadd231ps zmm13, zmm29, [rdx + 3392]
    vfmadd231ps zmm12, zmm30, [rdx + 3456]
    vfmadd231ps zmm13, zmm31, [rdx + 3520]
    vfmadd231ps zmm14, zmm24, [rdx + 3584]
    vfmadd231ps zmm15, zmm25, [rdx + 3648]
    vfmadd231ps zmm14, zmm26, [rdx + 3712]
    vfmadd231ps zmm15, zmm27, [rdx + 3776]
    vfmadd231ps zmm14, zmm28, [rdx + 3840]
    vfmadd231ps zmm15, zmm29, [rdx + 3904]
    vfmadd231ps zmm14, zmm30, [rdx + 3968]
    vfmadd231ps zmm15, zmm31, [rdx + 4032]
    ; [acc0 + acc1 | acc2 + acc3] per position
    vaddps  zmm0, zmm0, zmm1
    vaddps  zmm2, zmm2, zmm3
    vaddps  zmm4, zmm4, zmm5
    vaddps  zmm6, zmm6, zmm7
    vaddps  zmm8, zmm8, zmm9
    vaddps  zmm10, zmm10, zmm11
    vaddps  zmm12, zmm12, zmm13
    vaddps  zmm14, zmm14, zmm15
    ; s = (acc0 + acc1) + (acc2 + acc3), two positions per register
    vshuff64x2 zmm16, zmm0, zmm2, 0x44
    vshuff64x2 zmm17, zmm0, zmm2, 0xEE
    vaddps  zmm18, zmm16, zmm17
    vshuff64x2 zmm16, zmm4, zmm6, 0x44
    vshuff64x2 zmm17, zmm4, zmm6, 0xEE
    vaddps  zmm19, zmm16, zmm17
    vshuff64x2 zmm16, zmm8, zmm10, 0x44
    vshuff64x2 zmm17, zmm8, zmm10, 0xEE
    vaddps  zmm20, zmm16, zmm17
    vshuff64x2 zmm16, zmm12, zmm14, 0x44
    vshuff64x2 zmm17, zmm12, zmm14, 0xEE
    vaddps  zmm21, zmm16, zmm17
    ; u = low half + high half of s, four positions per register
    vshuff64x2 zmm16, zmm18, zmm19, 0x88
    vshuff64x2 zmm17, zmm18, zmm19, 0xDD
    vaddps  zmm22, zmm16, zmm17
    vshuff64x2 zmm16, zmm20, zmm21, 0x88
    vshuff64x2 zmm17, zmm20, zmm21, 0xDD
    vaddps  zmm23, zmm16, zmm17
    ; the two horizontal adds: (u0 + u1), (u2 + u3), then their sum
    vshufps zmm16, zmm22, zmm23, 0x88
    vshufps zmm17, zmm22, zmm23, 0xDD
    vaddps  zmm16, zmm16, zmm17
    vshufps zmm17, zmm16, zmm16, 0x88
    vshufps zmm18, zmm16, zmm16, 0xDD
    vaddps  zmm17, zmm17, zmm18
    vmovdqu32 zmm18, [rel gbz_perm]
    vpermps zmm17, zmm18, zmm17         ; positions 0..7 in order
    vmulps  ymm17, ymm17, [r10]{1to8}
    mov     r8, rcx
    sub     r8, rax
    cmp     r8, 8
    jb      .part
    vmovups [rsi + rax * 4], ymm17
    add     rax, 8
    add     rdx, 4096
    cmp     rax, rcx
    jb      .g8
    vzeroupper
    ret
.part:
    mov     r9, rcx
    mov     ecx, r8d
    mov     r8d, 1
    shl     r8d, cl
    dec     r8d
    kmovw   k1, r8d
    vmovups [rsi + rax * 4]{k1}, ymm17
    mov     rcx, r9
    vzeroupper
    ret

; void gbz_v2 / gbz_v4(float *out_a, float *out_b, const float *p_a,
;                      const float *p_b, const float *v, uint64 n,
;                      uint64 extra, uint64 first): rdi, rsi, r8, r9, rdx,
; rcx, r10, r11, head_dim 64 / 128. out_a += p_a[t] * V row t for t < n,
; out_b (rsi != 0) the same for t < n + extra, fused multiply-adds over t
; ascending from the outputs (first = 0) or from 0 (first = 1); V rows
; float32, head_dim apart.
gbz_v2:
    test    r11, r11
    jz      .load
    vpxord  zmm0, zmm0, zmm0
    vpxord  zmm8, zmm8, zmm8
    vpxord  zmm1, zmm1, zmm1
    vpxord  zmm9, zmm9, zmm9
    vpxord  zmm2, zmm2, zmm2
    vpxord  zmm10, zmm10, zmm10
    vpxord  zmm3, zmm3, zmm3
    vpxord  zmm11, zmm11, zmm11
    jmp     .go
.load:
    vmovups zmm0, [rdi + 0]
    vmovups zmm1, [rdi + 64]
    vmovups zmm2, [rdi + 128]
    vmovups zmm3, [rdi + 192]
    test    rsi, rsi
    jz      .go
    vmovups zmm8, [rsi + 0]
    vmovups zmm9, [rsi + 64]
    vmovups zmm10, [rsi + 128]
    vmovups zmm11, [rsi + 192]
.go:
    xor     eax, eax
    test    rsi, rsi
    jz      .one
.two:
    cmp     rax, rcx
    jae     .two_done
    vbroadcastss zmm16, [r8 + rax * 4]
    vbroadcastss zmm17, [r9 + rax * 4]
    vmovups zmm18, [rdx + 0]
    vfmadd231ps zmm0, zmm16, zmm18
    vfmadd231ps zmm8, zmm17, zmm18
    vmovups zmm18, [rdx + 64]
    vfmadd231ps zmm1, zmm16, zmm18
    vfmadd231ps zmm9, zmm17, zmm18
    vmovups zmm18, [rdx + 128]
    vfmadd231ps zmm2, zmm16, zmm18
    vfmadd231ps zmm10, zmm17, zmm18
    vmovups zmm18, [rdx + 192]
    vfmadd231ps zmm3, zmm16, zmm18
    vfmadd231ps zmm11, zmm17, zmm18
    add     rdx, 256
    inc     rax
    jmp     .two
.two_done:
    add     rcx, r10
.btail:
    cmp     rax, rcx
    jae     .store2
    vbroadcastss zmm17, [r9 + rax * 4]
    vfmadd231ps zmm8, zmm17, [rdx + 0]
    vfmadd231ps zmm9, zmm17, [rdx + 64]
    vfmadd231ps zmm10, zmm17, [rdx + 128]
    vfmadd231ps zmm11, zmm17, [rdx + 192]
    add     rdx, 256
    inc     rax
    jmp     .btail
.store2:
    vmovups [rsi + 0], zmm8
    vmovups [rsi + 64], zmm9
    vmovups [rsi + 128], zmm10
    vmovups [rsi + 192], zmm11
    jmp     .store1
.one:
    cmp     rax, rcx
    jae     .store1
    vbroadcastss zmm16, [r8 + rax * 4]
    vfmadd231ps zmm0, zmm16, [rdx + 0]
    vfmadd231ps zmm1, zmm16, [rdx + 64]
    vfmadd231ps zmm2, zmm16, [rdx + 128]
    vfmadd231ps zmm3, zmm16, [rdx + 192]
    add     rdx, 256
    inc     rax
    jmp     .one
.store1:
    vmovups [rdi + 0], zmm0
    vmovups [rdi + 64], zmm1
    vmovups [rdi + 128], zmm2
    vmovups [rdi + 192], zmm3
    vzeroupper
    ret

gbz_v4:
    test    r11, r11
    jz      .load
    vpxord  zmm0, zmm0, zmm0
    vpxord  zmm8, zmm8, zmm8
    vpxord  zmm1, zmm1, zmm1
    vpxord  zmm9, zmm9, zmm9
    vpxord  zmm2, zmm2, zmm2
    vpxord  zmm10, zmm10, zmm10
    vpxord  zmm3, zmm3, zmm3
    vpxord  zmm11, zmm11, zmm11
    vpxord  zmm4, zmm4, zmm4
    vpxord  zmm12, zmm12, zmm12
    vpxord  zmm5, zmm5, zmm5
    vpxord  zmm13, zmm13, zmm13
    vpxord  zmm6, zmm6, zmm6
    vpxord  zmm14, zmm14, zmm14
    vpxord  zmm7, zmm7, zmm7
    vpxord  zmm15, zmm15, zmm15
    jmp     .go
.load:
    vmovups zmm0, [rdi + 0]
    vmovups zmm1, [rdi + 64]
    vmovups zmm2, [rdi + 128]
    vmovups zmm3, [rdi + 192]
    vmovups zmm4, [rdi + 256]
    vmovups zmm5, [rdi + 320]
    vmovups zmm6, [rdi + 384]
    vmovups zmm7, [rdi + 448]
    test    rsi, rsi
    jz      .go
    vmovups zmm8, [rsi + 0]
    vmovups zmm9, [rsi + 64]
    vmovups zmm10, [rsi + 128]
    vmovups zmm11, [rsi + 192]
    vmovups zmm12, [rsi + 256]
    vmovups zmm13, [rsi + 320]
    vmovups zmm14, [rsi + 384]
    vmovups zmm15, [rsi + 448]
.go:
    xor     eax, eax
    test    rsi, rsi
    jz      .one
.two:
    cmp     rax, rcx
    jae     .two_done
    vbroadcastss zmm16, [r8 + rax * 4]
    vbroadcastss zmm17, [r9 + rax * 4]
    vmovups zmm18, [rdx + 0]
    vfmadd231ps zmm0, zmm16, zmm18
    vfmadd231ps zmm8, zmm17, zmm18
    vmovups zmm18, [rdx + 64]
    vfmadd231ps zmm1, zmm16, zmm18
    vfmadd231ps zmm9, zmm17, zmm18
    vmovups zmm18, [rdx + 128]
    vfmadd231ps zmm2, zmm16, zmm18
    vfmadd231ps zmm10, zmm17, zmm18
    vmovups zmm18, [rdx + 192]
    vfmadd231ps zmm3, zmm16, zmm18
    vfmadd231ps zmm11, zmm17, zmm18
    vmovups zmm18, [rdx + 256]
    vfmadd231ps zmm4, zmm16, zmm18
    vfmadd231ps zmm12, zmm17, zmm18
    vmovups zmm18, [rdx + 320]
    vfmadd231ps zmm5, zmm16, zmm18
    vfmadd231ps zmm13, zmm17, zmm18
    vmovups zmm18, [rdx + 384]
    vfmadd231ps zmm6, zmm16, zmm18
    vfmadd231ps zmm14, zmm17, zmm18
    vmovups zmm18, [rdx + 448]
    vfmadd231ps zmm7, zmm16, zmm18
    vfmadd231ps zmm15, zmm17, zmm18
    add     rdx, 512
    inc     rax
    jmp     .two
.two_done:
    add     rcx, r10
.btail:
    cmp     rax, rcx
    jae     .store2
    vbroadcastss zmm17, [r9 + rax * 4]
    vfmadd231ps zmm8, zmm17, [rdx + 0]
    vfmadd231ps zmm9, zmm17, [rdx + 64]
    vfmadd231ps zmm10, zmm17, [rdx + 128]
    vfmadd231ps zmm11, zmm17, [rdx + 192]
    vfmadd231ps zmm12, zmm17, [rdx + 256]
    vfmadd231ps zmm13, zmm17, [rdx + 320]
    vfmadd231ps zmm14, zmm17, [rdx + 384]
    vfmadd231ps zmm15, zmm17, [rdx + 448]
    add     rdx, 512
    inc     rax
    jmp     .btail
.store2:
    vmovups [rsi + 0], zmm8
    vmovups [rsi + 64], zmm9
    vmovups [rsi + 128], zmm10
    vmovups [rsi + 192], zmm11
    vmovups [rsi + 256], zmm12
    vmovups [rsi + 320], zmm13
    vmovups [rsi + 384], zmm14
    vmovups [rsi + 448], zmm15
    jmp     .store1
.one:
    cmp     rax, rcx
    jae     .store1
    vbroadcastss zmm16, [r8 + rax * 4]
    vfmadd231ps zmm0, zmm16, [rdx + 0]
    vfmadd231ps zmm1, zmm16, [rdx + 64]
    vfmadd231ps zmm2, zmm16, [rdx + 128]
    vfmadd231ps zmm3, zmm16, [rdx + 192]
    vfmadd231ps zmm4, zmm16, [rdx + 256]
    vfmadd231ps zmm5, zmm16, [rdx + 320]
    vfmadd231ps zmm6, zmm16, [rdx + 384]
    vfmadd231ps zmm7, zmm16, [rdx + 448]
    add     rdx, 512
    inc     rax
    jmp     .one
.store1:
    vmovups [rdi + 0], zmm0
    vmovups [rdi + 64], zmm1
    vmovups [rdi + 128], zmm2
    vmovups [rdi + 192], zmm3
    vmovups [rdi + 256], zmm4
    vmovups [rdi + 320], zmm5
    vmovups [rdi + 384], zmm6
    vmovups [rdi + 448], zmm7
    vzeroupper
    ret


; uint32 gbz_detect(): 1 where the CPU and the OS give AVX-512 F and VL
gbz_detect:
    push    rbx
    xor     r8d, r8d
    xor     eax, eax
    cpuid
    cmp     eax, 7
    jb      .no
    mov     eax, 1
    cpuid
    test    ecx, 1 << 27                ; OSXSAVE
    jz      .no
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    mov     eax, ebx
    and     eax, 0x80010000             ; AVX512F(16) VL(31)
    cmp     eax, 0x80010000
    jne     .no
    xor     ecx, ecx
    xgetbv
    and     eax, 0xE6                   ; SSE, AVX, opmask, ZMM_Hi256, Hi16_ZMM
    cmp     eax, 0xE6
    jne     .no
    mov     r8d, 1
.no:
    mov     eax, r8d
    pop     rbx
    ret

; uint32 gbz_on(rbx = context): 1 where attention takes the AVX-512 paths:
; head_dim 64 or 128 and a CPU with AVX-512 F and VL (looked up once)
gbz_on:
    mov     eax, [rel g_gbz]
    test    eax, eax
    jnz     .known
    call    gbz_detect
    inc     eax
    mov     [rel g_gbz], eax            ; 1 no, 2 yes
.known:
    cmp     eax, 2
    jne     .no
    mov     rax, [rbx + CTX_HEAD_DIM]
    cmp     rax, 64
    je      .yes
    cmp     rax, 128
    je      .yes
.no:
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret
%endif
%endif
%endif


%ifndef BARE_METAL
; ----------------------------------------------------------------------------
; ctx_mem_cap(rbx = context): ARM's ctx_mem_cap (transformer.s): with
; g_mem_div set (main: the slots times --mem-share), CTX_MAX_SEQ at most the
; positions whose KV cache (K and V of every layer with one, g_mem_div
; copies) fits in 7/8 of mem_avail (0: unknown, no cap), not below min(256,
; the context asked for); g_mem_low = the context asked for when it was
; lowered, and g_prompt_cap follows the new context. Called by model_init once
; g_kv_f16 is settled, before the KV geometry. Clobbers rax, rcx, rdx.
; ----------------------------------------------------------------------------
ctx_mem_cap:
    mov     qword [rel g_mem_low], 0
    cmp     qword [rel g_mem_div], 0
    je      .ret
%ifndef QWEN35
    cmp     qword [rel g_gm_on], 1      ; Gemma 4 (1): its own KV store, not sized
    je      .ret                        ; here (gpt-oss, 2, is)
%endif
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    call    mem_avail
    test    rax, rax
    jz      .out
    mov     rcx, rax
    shr     rcx, 3
    sub     rax, rcx                    ; 7/8 of it
    mov     r12, rax
    mov     rax, [rbx + CTX_HEAD_DIM]   ; bytes of a cached row
    cmp     dword [rel g_kv_f16], 2
    je      .q8
    shl     rax, 2
    mov     ecx, [rel g_kv_f16]
    shr     rax, cl
    jmp     .rb
.q8:
    mov     rcx, rax
    shr     rcx, 4
    add     rax, rcx
.rb:
%ifdef QWEN35
    imul    rax, [rbx + CTX_N_FULL]
%else
    imul    rax, [rbx + CTX_N_LAYERS]
%endif
    imul    rax, [rbx + CTX_N_KV_HEADS]
    shl     rax, 1                      ; K and V of one position
    imul    rax, [rel g_mem_div]
    test    rax, rax
    jz      .out
    mov     rcx, rax
    mov     rax, r12
    xor     edx, edx
    div     rcx                         ; positions that fit
    mov     rcx, [rbx + CTX_MAX_SEQ]
    cmp     rax, rcx
    jae     .out
    mov     edx, 256
    cmp     rcx, rdx
    cmovb   rdx, rcx
    cmp     rax, rdx
    cmovb   rax, rdx
    mov     [rbx + CTX_MAX_SEQ], rax
    mov     [rel g_mem_low], rcx
    mov     ecx, MAX_PROMPT_TOKENS
    cmp     rax, rcx
    cmovb   rax, rcx
    mov     [rel g_prompt_cap], rax
.out:
    pop     r12
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
.ret:
    ret
%endif

;
%if SSE2 == 0 && AVX1 == 0
; ----------------------------------------------------------------------------
; kvq_row: one row of head_dim float32 values at r10 into the 8-bit cache row
; at r11 (--kv q8), llama.cpp's q8_0 per block of 32: amax = the largest |x|,
; d = amax / 127 (float32 division), the scale is d rounded to a 16-bit float
; (to nearest even), stored after the row's head_dim int8; q = x * (1 / d)
; rounded to the nearest integer, ties to even (0 when the scale is 0). The
; same operations as ARM (fdiv, fcvt, fcvtns). Clobbers rax, rcx, ymm0-ymm7.
; ----------------------------------------------------------------------------
kvq_row:
    push    r10
    push    r11
    mov     rcx, [rel g_ctx + CTX_HEAD_DIM]
    lea     rax, [r11 + rcx]            ; the scales
    shr     rcx, 5
.b:
    vmovups ymm0, [r10]
    vmovups ymm1, [r10 + 32]
    vmovups ymm2, [r10 + 64]
    vmovups ymm3, [r10 + 96]
    vbroadcastss ymm7, [rel kvq_abs]
    vandps  ymm4, ymm0, ymm7
    vandps  ymm5, ymm1, ymm7
    vandps  ymm6, ymm2, ymm7
    vandps  ymm7, ymm3, ymm7
    vmaxps  ymm4, ymm4, ymm5
    vmaxps  ymm6, ymm6, ymm7
    vmaxps  ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vmaxps  xmm4, xmm4, xmm5
    vmovhlps xmm5, xmm4, xmm4
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 1
    vmaxss  xmm4, xmm4, xmm5            ; amax
    vdivss  xmm4, xmm4, [rel kvq_127]   ; d
    vcvtps2ph xmm5, xmm4, 0
    vpextrw [rax], xmm5, 0
    vcvtph2ps xmm5, xmm5
    vmovss  xmm6, [rel kvq_one]
    vdivss  xmm6, xmm6, xmm4            ; 1 / d
    vxorps  xmm7, xmm7, xmm7
    vcmpneqss xmm7, xmm5, xmm7
    vandps  xmm6, xmm6, xmm7            ; 0 when the scale is 0
    vbroadcastss ymm6, xmm6
    vmulps  ymm0, ymm0, ymm6
    vmulps  ymm1, ymm1, ymm6
    vmulps  ymm2, ymm2, ymm6
    vmulps  ymm3, ymm3, ymm6
    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vmovdqu ymm1, [rel kvq_perm]
    vpermd  ymm0, ymm1, ymm0
    vmovdqu [r11], ymm0
    add     r10, 128
    add     r11, 32
    add     rax, 2
    dec     rcx
    jnz     .b
    pop     r11
    pop     r10
    ret

;
; q8_scores_avx2: the attention scores of one query head against --kv q8
; rows, llama.cpp's way (q8_0 x q8_0) and ARM's (q8_scores): q quantized as
; a cached row (kvq_row), then per row and block b the int32 total i_b of the
; int8 products (exact), t_b = i_b * (dq_b * dk_b) (the scale product is exact
; in float32; one rounding), s = (t0 + t1) + (t2 + t3) (blocks past
; head_dim / 32 are 0), then s * att_scale. rdi = q (head_dim float32),
; rsi = the KV block table, rdx = the layer and KV head's offset in a block,
; rcx = first position, r8 = positions (may be 0), r9 = scores (of the first
; position), xmm0 = att_scale. head_dim <= 128. Clobbers rax, rcx, rdx, rsi,
; rdi, r8-r11, ymm0-ymm15.
;
%macro Q8X_LDH 3                        ; %1 xmm (zeroed past the blocks), %2 address, %3 blocks
%if %3 == 1
    vpxor   %1, %1, %1
    vpinsrw %1, %1, [%2], 0
%elif %3 == 2
    vmovd   %1, [%2]
%elif %3 == 3
    vmovd   %1, [%2]
    vpinsrw %1, %1, [%2 + 4], 2
%else
    vmovq   %1, [%2]
%endif
%endmacro
; Q8X_E blocks, row: ymm0 = the row's block totals as vphaddd leaves them
; (lane b: block b's low-half sum, lane 4 + b: its high-half sum; 0 past the
; blocks). Clobbers ymm1-ymm3.
%macro Q8X_E 2
    vmovdqu ymm0, [%2]
    vpsignb ymm0, ymm0, ymm12
    vpmaddubsw ymm0, ymm8, ymm0
    vpmaddwd ymm0, ymm0, ymm7
%if %1 >= 2
    vmovdqu ymm1, [%2 + 32]
    vpsignb ymm1, ymm1, ymm13
    vpmaddubsw ymm1, ymm9, ymm1
    vpmaddwd ymm1, ymm1, ymm7
%else
    vpxor   ymm1, ymm1, ymm1
%endif
%if %1 >= 3
    vmovdqu ymm2, [%2 + 64]
    vpsignb ymm2, ymm2, ymm14
    vpmaddubsw ymm2, ymm10, ymm2
    vpmaddwd ymm2, ymm2, ymm7
%else
    vpxor   ymm2, ymm2, ymm2
%endif
%if %1 >= 4
    vmovdqu ymm3, [%2 + 96]
    vpsignb ymm3, ymm3, ymm15
    vpmaddubsw ymm3, ymm11, ymm3
    vpmaddwd ymm3, ymm3, ymm7
%else
    vpxor   ymm3, ymm3, ymm3
%endif
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vphaddd ymm0, ymm0, ymm2
%endmacro
; Q8X_T2 blocks, ea, eb, rowa, rowb, out: out = t_b of rows a and b (lanes
; 0-3 / 4-7) from their Q8X_E results ea, eb (ymm, kept). Clobbers ymm4,
; ymm5, rax.
%macro Q8X_T2 6
    vperm2i128 ymm4, %2, %3, 0x20
    vperm2i128 ymm5, %2, %3, 0x31
    vpaddd  %6, ymm4, ymm5              ; i_b of row a | row b
    vcvtdq2ps %6, %6
    lea     rax, [%4 + rdi]
    Q8X_LDH xmm4, rax, %1
    lea     rax, [%5 + rdi]
    Q8X_LDH xmm5, rax, %1
    vpunpcklqdq xmm4, xmm4, xmm5
    vcvtph2ps ymm4, xmm4
    vmulps  ymm4, ymm4, ymm6            ; dq_b * dk_b, exact
    vmulps  %6, %6, ymm4                ; t_b
%endmacro
; Q8X_ROWS blocks: the row loop for head_dim = 32 * blocks. rsi = the row
; of position r13, r10 = bytes of a row; four rows of one KV block at a
; time, else one.
%macro Q8X_ROWS 1
.r%1:
    cmp     r14, 4
    jb      .r1_%1
    mov     eax, r13d
    and     eax, KV_BLOCK_MASK
    cmp     eax, KV_BLOCK_MASK - 3
    ja      .r1_%1
    ; four rows: rsi, + r10, + 2 r10, + 3 r10
    Q8X_E   %1, rsi
    vmovdqa [rsp + 192], ymm0
    lea     r11, [rsi + r10]
    Q8X_E   %1, r11
    vmovdqa [rsp + 224], ymm0
    lea     r11, [r11 + r10]
    Q8X_E   %1, r11
    vmovdqa [rsp + 256], ymm0
    lea     r11, [r11 + r10]
    Q8X_E   %1, r11
    vmovdqa ymm2, [rsp + 256]
    lea     r9, [rsi + r10*2]
    Q8X_T2  %1, ymm2, ymm0, r9, r11, ymm3   ; rows 2, 3
    vmovdqa ymm0, [rsp + 192]
    vmovdqa ymm1, [rsp + 224]
    lea     r9, [rsi + r10]
    Q8X_T2  %1, ymm0, ymm1, rsi, r9, ymm2   ; rows 0, 1
    vhaddps ymm2, ymm2, ymm3            ; per row t0 + t1, t2 + t3 (0, 2 | 1, 3)
    vhaddps ymm2, ymm2, ymm2            ; (t0 + t1) + (t2 + t3)
    vextractf128 xmm3, ymm2, 1
    vunpcklps xmm2, xmm2, xmm3          ; rows 0, 1, 2, 3
    vmulps  xmm2, xmm2, [rsp + 160]
    vmovups [r15], xmm2
    add     r15, 16
    add     r13, 4
    lea     rsi, [r11 + r10]
    sub     r14, 4
    jmp     .next%1
.r1_%1:
    Q8X_E   %1, rsi
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1            ; i_0 .. i_3
    vcvtdq2ps xmm0, xmm0
    lea     rax, [rsi + rdi]
    Q8X_LDH xmm1, rax, %1
    vcvtph2ps xmm1, xmm1
    vmulps  xmm1, xmm1, xmm6            ; dq_b * dk_b, exact
    vmulps  xmm0, xmm0, xmm1            ; t_b
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0            ; (t0 + t1) + (t2 + t3)
    vmulss  xmm0, xmm0, [rsp + 160]
    vmovss  [r15], xmm0
    add     r15, 4
    inc     r13
    add     rsi, r10
    dec     r14
.next%1:
    test    r14, r14
    jz      .done
    test    r13d, KV_BLOCK_MASK
    jnz     .r%1
    mov     rax, r13                    ; a new KV block
    shr     rax, KV_BLOCK_SHIFT
    mov     rsi, [rbx + rax*8]
    add     rsi, r12
    jmp     .r%1
%endmacro

q8_scores_avx2:
    test    r8, r8
    jz      .z
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 320
    and     rsp, -32
    vbroadcastss xmm0, xmm0
    vmovups [rsp + 160], xmm0           ; att_scale x 4
    mov     rbx, rsi
    mov     r12, rdx
    mov     r13, rcx
    mov     r14, r8
    mov     r15, r9
    mov     r10, rdi
    mov     r11, rsp
    call    kvq_row                     ; q as a cached row at [rsp]
    vmovdqu ymm12, [rsp]
    vmovdqu ymm13, [rsp + 32]
    vmovdqu ymm14, [rsp + 64]
    vmovdqu ymm15, [rsp + 96]
    vpabsb  ymm8, ymm12
    vpabsb  ymm9, ymm13
    vpabsb  ymm10, ymm14
    vpabsb  ymm11, ymm15
    vpcmpeqw ymm7, ymm7, ymm7
    vpsrlw  ymm7, ymm7, 15              ; 16-bit ones
    mov     rdi, [rel g_ctx + CTX_HEAD_DIM]
    mov     r10, [rel g_kv_rb]
    mov     rax, r13                    ; the row of the first position
    shr     rax, KV_BLOCK_SHIFT
    mov     rsi, [rbx + rax*8]
    add     rsi, r12
    mov     eax, r13d
    and     eax, KV_BLOCK_MASK
    imul    rax, r10
    add     rsi, rax
    lea     rax, [rsp + rdi]            ; q's scales
    mov     rcx, rdi
    shr     rcx, 5                      ; blocks
    cmp     ecx, 2
    jb      .q1
    je      .q2
    cmp     ecx, 3
    je      .q3
    Q8X_LDH xmm6, rax, 4
    vcvtph2ps xmm6, xmm6
    vinsertf128 ymm6, ymm6, xmm6, 1     ; dq_b, both halves
    jmp     .r4
.q1:
    Q8X_LDH xmm6, rax, 1
    vcvtph2ps xmm6, xmm6
    vinsertf128 ymm6, ymm6, xmm6, 1
    jmp     .r1
.q2:
    Q8X_LDH xmm6, rax, 2
    vcvtph2ps xmm6, xmm6
    vinsertf128 ymm6, ymm6, xmm6, 1
    jmp     .r2
.q3:
    Q8X_LDH xmm6, rax, 3
    vcvtph2ps xmm6, xmm6
    vinsertf128 ymm6, ymm6, xmm6, 1
    jmp     .r3
    Q8X_ROWS 1
    Q8X_ROWS 2
    Q8X_ROWS 3
    Q8X_ROWS 4
.done:
    lea     rsp, [rbp - 40]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
.z:
    ret

;
; q8_scores_zq: q8_scores_avx2 for up to 16 query heads of one KV head at
; once, with AVX-512 VNNI (g_q8z): the query heads are the lanes. rdi = a
; Q8Z_* record: nq, t0, tl, the KV block table, the layer and KV head's
; offset in a block, att_scale, then per query head its q, its scores (of
; position 0) and its last position; scores of [t0, min(tl, its last)].
; Each query is quantized as a cached row (kvq_row) and stored transposed,
; +128 (unsigned): Qt[m] lane j = dword m of query j. Per KV block of
; positions, per block b of the row: vpdpbusd of Qt[8b..8b+7] with the
; row's dwords broadcast gives lane j sum((q + 128) k) = i_b + 128 sum(k),
; and sum(k) = vpsadbw(k + 128) - 4096; i_b is exact. Then t_b = i_b *
; (dq_b * dk_b), (t0 + t1) + (t2 + t3) (0 past the blocks), times
; att_scale: q8_scores_avx2's operations per score. Clobbers rax, rcx, rdx,
; rsi, rdi, r8-r11, zmm0-zmm15.
;
%define ZQ_QT       0                   ; 32 x 64: Qt
%define ZQ_DQ       2048                ; 4 x 64: dq_b per lane
%define ZQ_S        2304                ; 32 x 4 x 64: per row and block, the lanes
%define ZQ_SK       10496               ; 32 x 4 x 4: per row and block, 128 sum(k)
%define ZQ_QROW     11008               ; 16 x 144: the quantized queries
%define ZQ_OUT      13312               ; 64: one row's 16 scores
%define ZQ_FRAME    13376
q8_scores_zq:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, ZQ_FRAME + 64
    and     rsp, -64
    mov     rbx, rdi
    xor     r12d, r12d
.qz:
    cmp     r12, [rbx + Q8Z_NQ]
    jae     .qz_done
    mov     r10, [rbx + Q8Z_Q + r12*8]
    imul    r11, r12, 144
    lea     r11, [rsp + ZQ_QROW + r11]
    call    kvq_row
    inc     r12
    jmp     .qz
.qz_done:
    vpxord  zmm0, zmm0, zmm0
    xor     eax, eax
.qt0:
    vmovdqa64 [rsp + ZQ_QT + rax], zmm0
    add     eax, 64
    cmp     eax, ZQ_S
    jb      .qt0
    mov     r13, [rel g_ctx + CTX_HEAD_DIM]
    xor     r12d, r12d                  ; j
.qt_j:
    cmp     r12, [rbx + Q8Z_NQ]
    jae     .qt_done
    imul    rsi, r12, 144
    lea     rsi, [rsp + ZQ_QROW + rsi]
    xor     ecx, ecx                    ; m
.qt_m:
    mov     eax, [rsi + rcx*4]
    xor     eax, 0x80808080
    mov     rdx, rcx
    shl     rdx, 6
    lea     rdx, [rdx + r12*4]
    mov     [rsp + ZQ_QT + rdx], eax
    inc     rcx
    lea     rax, [rcx*4]
    cmp     rax, r13
    jb      .qt_m
    xor     ecx, ecx                    ; b
.qt_b:
    lea     rax, [rcx*8]
    shl     rax, 2
    cmp     rax, r13
    jae     .qt_jn
    lea     rax, [rsi + r13]
    movzx   eax, word [rax + rcx*2]
    vmovd   xmm1, eax
    vcvtph2ps xmm1, xmm1
    mov     rdx, rcx
    shl     rdx, 6
    lea     rdx, [rdx + r12*4]
    vmovss  [rsp + ZQ_DQ + rdx], xmm1
    inc     rcx
    jmp     .qt_b
.qt_jn:
    inc     r12
    jmp     .qt_j
.qt_done:
    mov     r12, [rbx + Q8Z_T0]         ; t
.tile:
    cmp     r12, [rbx + Q8Z_TL]
    ja      .done
    mov     r14, r12
    or      r14, KV_BLOCK_MASK
    cmp     r14, [rbx + Q8Z_TL]
    cmova   r14, [rbx + Q8Z_TL]
    sub     r14, r12
    inc     r14                         ; rows of this KV block
    mov     rax, r12
    shr     rax, KV_BLOCK_SHIFT
    mov     rdx, [rbx + Q8Z_TAB]
    mov     r15, [rdx + rax*8]
    add     r15, [rbx + Q8Z_OFF]
    mov     eax, r12d
    and     eax, KV_BLOCK_MASK
    imul    rax, [rel g_kv_rb]
    add     r15, rax                    ; the row of t
    mov     r10, [rel g_kv_rb]
    vpxor   xmm10, xmm10, xmm10
    vpcmpeqb ymm11, ymm11, ymm11
    vpabsb  ymm11, ymm11                ; 0x01 bytes
    vpsllw  ymm11, ymm11, 7             ; 0x80 bytes
    xor     r8d, r8d                    ; b
.blk:
    lea     rax, [r8*8]
    shl     rax, 2
    cmp     rax, r13
    jae     .pass2
    mov     rax, r8
    shl     rax, 9                      ; 8 x 64
    vmovdqa64 zmm0, [rsp + ZQ_QT + rax]
    vmovdqa64 zmm1, [rsp + ZQ_QT + rax + 64]
    vmovdqa64 zmm2, [rsp + ZQ_QT + rax + 128]
    vmovdqa64 zmm3, [rsp + ZQ_QT + rax + 192]
    vmovdqa64 zmm4, [rsp + ZQ_QT + rax + 256]
    vmovdqa64 zmm5, [rsp + ZQ_QT + rax + 320]
    vmovdqa64 zmm6, [rsp + ZQ_QT + rax + 384]
    vmovdqa64 zmm7, [rsp + ZQ_QT + rax + 448]
    mov     rsi, r15
    lea     rsi, [rsi + r8*8]
    lea     rsi, [rsi + r8*8]
    lea     rsi, [rsi + r8*8]
    lea     rsi, [rsi + r8*8]           ; the block's bytes in the row
    xor     r9d, r9d                    ; i
.row:
    vpxord  zmm8, zmm8, zmm8
    vpdpbusd zmm8, zmm0, [rsi]{1to16}
    vpdpbusd zmm8, zmm1, [rsi + 4]{1to16}
    vpdpbusd zmm8, zmm2, [rsi + 8]{1to16}
    vpdpbusd zmm8, zmm3, [rsi + 12]{1to16}
    vpdpbusd zmm8, zmm4, [rsi + 16]{1to16}
    vpdpbusd zmm8, zmm5, [rsi + 20]{1to16}
    vpdpbusd zmm8, zmm6, [rsi + 24]{1to16}
    vpdpbusd zmm8, zmm7, [rsi + 28]{1to16}
    lea     rax, [r9*4 + r8]
    shl     rax, 6
    vmovdqa32 [rsp + ZQ_S + rax], zmm8
    vpxor   ymm9, ymm11, [rsi]          ; k + 128
    vpsadbw ymm9, ymm9, ymm10
    vextracti128 xmm12, ymm9, 1
    vpaddq  xmm9, xmm9, xmm12
    vpshufd xmm12, xmm9, 0x4E
    vpaddq  xmm9, xmm9, xmm12
    vmovd   eax, xmm9
    sub     eax, 4096                   ; sum(k)
    shl     eax, 7
    lea     rdx, [r9*4 + r8]
    mov     [rsp + ZQ_SK + rdx*4], eax
    add     rsi, r10
    inc     r9
    cmp     r9, r14
    jb      .row
    inc     r8
    jmp     .blk
.pass2:
    vbroadcastss zmm15, [rbx + Q8Z_SCALE]
    xor     r9d, r9d                    ; i
    mov     rsi, r15
.p2:
    vpxord  zmm3, zmm3, zmm3
    vpxord  zmm4, zmm4, zmm4
    vpxord  zmm5, zmm5, zmm5
    vpxord  zmm6, zmm6, zmm6
    xor     r8d, r8d
.p2b:
    lea     rax, [r8*8]
    shl     rax, 2
    cmp     rax, r13
    jae     .p2s
    lea     rax, [r9*4 + r8]
    mov     rdx, rax
    shl     rax, 6
    vmovdqa32 zmm1, [rsp + ZQ_S + rax]
    vpbroadcastd zmm2, [rsp + ZQ_SK + rdx*4]
    vpsubd  zmm1, zmm1, zmm2            ; i_b
    vcvtdq2ps zmm1, zmm1
    lea     rax, [rsi + r13]
    movzx   eax, word [rax + r8*2]
    vmovd   xmm2, eax
    vcvtph2ps xmm2, xmm2
    vbroadcastss zmm2, xmm2             ; dk_b
    mov     rax, r8
    shl     rax, 6
    vmulps  zmm2, zmm2, [rsp + ZQ_DQ + rax] ; dq_b * dk_b, exact
    vmulps  zmm1, zmm1, zmm2            ; t_b
    cmp     r8, 1
    jb      .t0
    je      .t1
    cmp     r8, 2
    je      .t2
    vmovaps zmm6, zmm1
    jmp     .tn
.t0:
    vmovaps zmm3, zmm1
    jmp     .tn
.t1:
    vmovaps zmm4, zmm1
    jmp     .tn
.t2:
    vmovaps zmm5, zmm1
.tn:
    inc     r8
    jmp     .p2b
.p2s:
    vaddps  zmm3, zmm3, zmm4
    vaddps  zmm5, zmm5, zmm6
    vaddps  zmm3, zmm3, zmm5            ; (t0 + t1) + (t2 + t3)
    vmulps  zmm3, zmm3, zmm15
    vmovups [rsp + ZQ_OUT], zmm3
    lea     rdx, [r12 + r9]             ; t
    xor     ecx, ecx
.st:
    cmp     rcx, [rbx + Q8Z_NQ]
    jae     .st_done
    cmp     rdx, [rbx + Q8Z_T1 + rcx*8]
    ja      .st_n
    mov     eax, [rsp + ZQ_OUT + rcx*4]
    mov     rdi, [rbx + Q8Z_SC + rcx*8]
    mov     [rdi + rdx*4], eax
.st_n:
    inc     rcx
    jmp     .st
.st_done:
    add     rsi, r10
    inc     r9
    cmp     r9, r14
    jb      .p2
    add     r12, r14
    jmp     .tile
.done:
    lea     rsp, [rbp - 40]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; uint32 q8z_detect(void): 1 with AVX-512 F, BW, VL and VNNI (and the OS
; saving ZMM state): q8_scores_zq can run
q8z_detect:
    push    rbx
    xor     r8d, r8d
    xor     eax, eax
    cpuid
    cmp     eax, 7
    jb      .no
    mov     eax, 1
    cpuid
    test    ecx, 1 << 27                ; OSXSAVE
    jz      .no
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    mov     eax, ebx
    and     eax, 0xC0010000             ; AVX512F(16) BW(30) VL(31)
    cmp     eax, 0xC0010000
    jne     .no
    test    ecx, 1 << 11                ; AVX512_VNNI
    jz      .no
    xor     ecx, ecx
    xgetbv
    and     eax, 0xE6
    cmp     eax, 0xE6
    jne     .no
    mov     r8d, 1
.no:
    mov     eax, r8d
    pop     rbx
    ret

; kvq_widen: rax (> 0) 8-bit cached rows at r10 (g_kv_rb bytes apart)
; widened exactly to float32 rows of head_dim at r11: int8 * scale, as the
; readers of gqa_attn_ctx. Clobbers rax, ymm0-ymm4.
kvq_widen:
    push    rcx
    push    rdx
    push    r10
    push    r11
.r:
    mov     rcx, [rel g_ctx + CTX_HEAD_DIM]
    lea     rdx, [r10 + rcx]            ; the row's scales
    shr     rcx, 5
.b:
    vpbroadcastw xmm4, [rdx]
    vcvtph2ps ymm4, xmm4
    vpmovsxbd ymm0, [r10]
    vpmovsxbd ymm1, [r10 + 8]
    vpmovsxbd ymm2, [r10 + 16]
    vpmovsxbd ymm3, [r10 + 24]
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vmulps  ymm0, ymm0, ymm4
    vmulps  ymm1, ymm1, ymm4
    vmulps  ymm2, ymm2, ymm4
    vmulps  ymm3, ymm3, ymm4
    vmovups [r11], ymm0
    vmovups [r11 + 32], ymm1
    vmovups [r11 + 64], ymm2
    vmovups [r11 + 96], ymm3
    add     r10, 32
    add     r11, 128
    add     rdx, 2
    dec     rcx
    jnz     .b
    mov     r10, rdx                    ; the next row
    dec     rax
    jnz     .r
    pop     r11
    pop     r10
    pop     rdx
    pop     rcx
    ret

section .rodata
align 32
kvq_perm:   dd 0, 4, 1, 5, 2, 6, 3, 7     ; vpacksswb's lanes back in order
kvq_abs:    dd 0x7FFFFFFF
kvq_127:    dd 127.0
kvq_one:    dd 1.0
section .text
%endif

; ----------------------------------------------------------------------------
; void ga_attend(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
;                uint64 units)
; Attention of every head over positions 0..pos on the thread pool: units
; (heads, or pairs of heads when ga_pair) times the ATT_CHUNK chunks of
; 0..pos are the items; with more than one chunk, ga_merge merges each head.
; ----------------------------------------------------------------------------
ga_attend:
    push    rbx
    lea     rbx, [rel g_ctx]
    mov     rax, rsi
    shr     rax, ATT_CHUNK_SHIFT
    inc     rax
    mov     r8, [rel g_att_lo]          ; chunks from the one holding the first
    shr     r8, ATT_CHUNK_SHIFT         ; position attended (0 but for a sliding
    mov     [rel g_att_c0], r8          ; window: gemma.inc)
    sub     rax, r8
    mov     [rbx + CTX_GA_NCHUNK], rax
    lea     r9, [rel ga_left]
    mov     [rbx + CTX_GA_LEFT], r9
    imul    rcx, rax
    cmp     rax, 1
    je      .run
    ; chunks still to finish, per head: the item that finishes a head's last
    ; chunk merges that head (ga_merge)
    mov     r8, [rbx + CTX_N_HEADS]
    shl     r8, 6
.init:
    sub     r8, 64
    mov     [r9 + r8], eax
    jnz     .init
.run:
    call    tp_gqa_attn
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void ga_merge(uint64 h, ctx): buf_att_out[h] of the context struct ctx
; (gqa_attn_ctx) from the CTX_GA_NCHUNK chunk results of
; head h, in this order: M = max_c m_c (c ascending); w_c = expf(m_c - M) *
; l_c; L = sum_c w_c (c ascending, from 0); a_c = w_c / L; out = sum_c a_c *
; o_c by fused multiply-adds, c ascending, from 0. m_c, l_c: chunk c's max
; score and sum of exp(score - m_c); o_c: its softmax-weighted sum of V.
; The result does not depend on which thread runs it.
; ----------------------------------------------------------------------------
ga_merge:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     rbx, rsi
    mov     rbp, [rbx + CTX_HEAD_DIM]
    shl     rbp, 2                      ; head_bytes
    lea     r14, [rbp + 64]             ; slot stride
    mov     r15, [rbx + CTX_MAX_SEQ]
    shr     r15, ATT_CHUNK_SHIFT
    inc     r15
    imul    r15, r14                    ; head stride
    mov     r13, [rbx + CTX_N_HEADS]
    imul    r13, [rbx + CTX_MAX_SEQ]
    shl     r13, 2
    add     r13, [rbx + CTX_BUF_ATT_SCR] ; slots of head 0
    mov     rax, r15
    imul    rax, r12
    add     r13, rax                    ; slots of head h
    mov     rax, [rel g_att_c0]         ; from the first chunk attended
    imul    rax, r14
    add     r13, rax
    ; M
    vmovss  xmm9, [r13 + rbp]
    mov     rcx, 1
    lea     rdx, [r13 + r14]
.m_lp:
    cmp     rcx, [rbx + CTX_GA_NCHUNK]
    jae     .m_done
    vmaxss  xmm9, xmm9, [rdx + rbp]
    add     rdx, r14
    inc     rcx
    jmp     .m_lp
.m_done:
    ; w_c (into the max slot), L
    vxorps  xmm8, xmm8, xmm8
    xor     ecx, ecx
    mov     rdx, r13
.w_lp:
    cmp     rcx, [rbx + CTX_GA_NCHUNK]
    jae     .w_done
    vmovss  xmm0, [rdx + rbp]
    vsubss  xmm0, xmm0, xmm9
    push    rcx
    push    rdx
    call    fast_expf_scalar            ; clobbers ymm0..ymm5
    pop     rdx
    pop     rcx
    vmulss  xmm0, xmm0, [rdx + rbp + 4]
    vmovss  [rdx + rbp], xmm0
    vaddss  xmm8, xmm8, xmm0
    add     rdx, r14
    inc     rcx
    jmp     .w_lp
.w_done:
%if ARCH_GG
    mov     rax, [rel g_att_sink]       ; attention sinks (gpt-oss): L += expf(sink_h - M)
    test    rax, rax
    jz      .no_sink
    vmovss  xmm0, [rax + r12*4]
    vsubss  xmm0, xmm0, xmm9
    call    fast_expf_scalar            ; clobbers ymm0..ymm5
    vaddss  xmm8, xmm8, xmm0
.no_sink:
%endif
    ; a_c = w_c / L (into the max slot)
    xor     ecx, ecx
    mov     rdx, r13
.a_lp:
    cmp     rcx, [rbx + CTX_GA_NCHUNK]
    jae     .a_done
    vmovss  xmm0, [rdx + rbp]
    vdivss  xmm0, xmm0, xmm8
    vmovss  [rdx + rbp], xmm0
    add     rdx, r14
    inc     rcx
    jmp     .a_lp
.a_done:
    ; out = sum_c a_c * o_c
    mov     rdi, r12
    imul    rdi, rbp
    add     rdi, [rbx + CTX_BUF_ATT_OUT]
    xor     eax, eax                    ; column byte offset
.o_col:
    vxorps  ymm6, ymm6, ymm6
    xor     ecx, ecx
    mov     rdx, r13
.o_c:
    vbroadcastss ymm7, [rdx + rbp]
    VFMADD231PS ymm6, ymm7, [rdx + rax], ymm8
    add     rdx, r14
    inc     rcx
    cmp     rcx, [rbx + CTX_GA_NCHUNK]
    jb      .o_c
    vmovups [rdi + rax], ymm6
    add     rax, 32
    cmp     rax, rbp
    jb      .o_col
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif
%endif

%ifdef QWEN35
%ifndef BARE_METAL
%include "moe.inc"
%endif
%endif
%if ARCH_GG
%include "gemma.inc"
%include "gptoss.inc"
%endif
%if GH_ON
%include "granite.inc"
%endif

section .rodata
%if SSE2 == 0
%if PREFILL_BATCHED
%ifndef BARE_METAL
align 64
gbz_perm: dd 0, 4, 8, 12, 1, 5, 9, 13, 0, 0, 0, 0, 0, 0, 0, 0
%endif
%endif
%endif
%if Q35B
align 8
q35b_fld: dq CTX_BUF_X, CTX_BUF_XB, CTX_BUF_Q, CTX_BUF_K, CTX_BUF_V, CTX_BUF_ATT_OUT, CTX_BUF_GATE, CTX_BUF_UP, CTX_BUF_COS, CTX_BUF_SIN
%endif
g_kv_f16_ok:
%ifdef QWEN35
    dd 0                                ; Qwen3.5 keeps 32 bits, as on ARM
%elif FAST_Q8 && SSE2 == 0 && AVX1 == 0
    dd 1                                ; the 16-bit KV readers are built in
%else
    dd 0
%endif
%ifndef BARE_METAL
msg_err_kv16: db "error: --kv f16: this model keeps its KV cache in 32-bit floats", 10, 0
msg_err_kvq8: db "error: --kv q8: not for this model (Qwen3.5 or Gemma 4 layers, or head_dim over 128)", 10, 0
%endif
%ifdef QWEN35
align 16
t_one:      dd 1.0
t_l2eps:    dd 1.0e-6
align 16
d_one:      dq 1.0
d_twenty:   dq 20.0
d_signmask: dq 0x8000000000000000, 0
%else
align 4
t_one: dd 1.0
%endif

%ifndef QWEN35
; model_check messages
me_trunc:  db "error: model file is shorter than its header says (truncated or incomplete copy)", 10, 0
me_short:  db "error: model file is shorter than the 128-byte .asmbin header", 10, 0
me_tiedhead: db "error: model header sets both tied embeddings and an lm_head offset", 10, 0
me_lmhead: db "error: lm_head offset (header off_lm_head) is not 64-byte aligned or points into the header", 10, 0
me_nohead: db "error: model header has neither tied embeddings nor an lm_head", 10, 0
me_q4embed: db "error: Q4 embedding / LM head flag is only valid when embeddings are tied", 10, 0
me_qknorm: db "error: model header lacks the QK-norm flag: not a Qwen3 .asmbin", 10, 0
me_ht:     db "error: tokenizer merge table is not 2^19 slots", 10, 0
me_zero:   db "error: model header has a zero dimension", 10, 0
me_layers: db "error: model has more than 255 layers", 10, 0
me_mul32:  db "error: dim and hidden_dim must be multiples of 32", 10, 0
me_hd:     db "error: head_dim must be a multiple of 32", 10, 0
me_gqa:    db "error: n_heads must be a multiple of n_kv_heads", 10, 0
me_maxk:   db "error: dim, hidden_dim and n_heads*head_dim must be at most 32768", 10, 0
me_vocab:  db "error: vocab_size is too small for the Qwen3 special tokens", 10, 0
me_v3_q35: db "error: this is a Qwen3.5 model file (.asmbin v3 with a layer table); use the qwen35 build (make inference-qwen35)", 10, 0
me_v3_q4tab: db "error: .asmbin v3 with a uniform layer stride and a 256-byte header: neither a Q4 nor a Qwen3.5 file", 10, 0
me_q4k:    db "error: Q4 weights need row lengths that are multiples of 64 (Q4_0) or 256 (Q4_K)", 10, 0
me_stride: db "error: layer_stride is smaller than one layer's tensors", 10, 0
me_range:  db "error: a tensor in the model header lies outside the file", 10, 0
me_tokhdr: db "error: tokenizer section header lies outside the file", 10, 0
me_tok:    db "error: a tokenizer table lies outside the file", 10, 0
me_tokoffs: db "error: tokenizer token offsets descend or run past the token bytes", 10, 0
me_tokids: db "error: a token id in the tokenizer tables is outside the vocabulary, or the merge table is full", 10, 0
%endif
%ifdef QWEN35
me_short:  db "error: model file is shorter than the 128-byte .asmbin header", 10, 0
%ifndef BARE_METAL
; model_check messages
me_v3_q4:  db "error: this is a Q4 model file (.asmbin v3 with a uniform layer stride); use the default build (make inference)", 10, 0
me_v3_q35q4: db "error: Qwen3.5 model file with Q4 flags, which is not supported", 10, 0
me_trunc:  db "error: model file is shorter than its header says (truncated or incomplete copy)", 10, 0
me_tiedhead: db "error: model header sets both tied embeddings and an lm_head offset", 10, 0
me_lmhead: db "error: lm_head offset (header off_lm_head) is not 64-byte aligned or points into the header", 10, 0
me_nohead: db "error: model header has neither tied embeddings nor an lm_head", 10, 0
me_qknorm: db "error: model header lacks the QK-norm flag: not a Qwen3 .asmbin", 10, 0
me_ht:     db "error: tokenizer merge table is not 2^19 slots", 10, 0
me_zero:   db "error: model header has a zero dimension", 10, 0
me_layers: db "error: model has more than 255 layers", 10, 0
me_mul32:  db "error: dim and hidden_dim must be multiples of 32", 10, 0
me_hd:     db "error: head_dim must be a multiple of 32", 10, 0
me_gqa:    db "error: n_heads must be a multiple of n_kv_heads", 10, 0
me_maxk:   db "error: dim, hidden_dim and n_heads*head_dim must be at most 32768", 10, 0
me_rot:    db "error: rotary dims per head must be a multiple of 16 and at most head_dim", 10, 0
me_tokid:  db "error: a token id or the sampling limit in the model header is outside the vocabulary", 10, 0
me_ltype:  db "error: unknown layer type in the layer table", 10, 0
me_lin:    db "error: unsupported Gated DeltaNet shape (needs 1 to 64 value heads, a whole number of them per key head, head dim 128, conv kernel 4)", 10, 0
me_slot:   db "error: a layer tensor is missing from the layer table", 10, 0
me_qtype:  db "error: descriptor weight types need flags2 EXT_QUANT, Q8_0 or Q4_0 on slots 2..5, and K a multiple of 64", 10, 0
me_range:  db "error: a tensor in the model header lies outside the file", 10, 0
me_tokhdr: db "error: tokenizer section header lies outside the file", 10, 0
me_tok:    db "error: a tokenizer table lies outside the file", 10, 0
me_tokoffs: db "error: tokenizer token offsets descend or run past the token bytes", 10, 0
me_tokids: db "error: a token id in the tokenizer tables is outside the vocabulary, or the merge table is full", 10, 0
align 4
mc_tok_default: dd TOK_ENDOFTEXT, TOK_IM_START, TOK_IM_END, TOK_THINK_START, TOK_THINK_END
                dd TOK_USER, TOK_ASSISTANT, TOK_NL, TOK_NL2
%endif
%endif

section .bss
alignb 8
g_att_lo:  resq 1                       ; ga_attend: the first position attended (0: from the
g_att_c0:  resq 1                       ; start), its chunk; 1: single heads on the generic
g_att_gen: resq 1                       ; path (gemma.inc sets all three per layer)
g_att_sink: resq 1                      ; ga_attend: f32 per head, the attention sinks
                                        ; (gpt-oss: gptoss.inc), 0: none
alignb 64
g_ctx: resb CTX_GA_SIZE                ; the struct, then its attention state
alignb 8
g_model_err: resq 1                    ; message of the last model_init -5
%if SSE2 == 0
ga_pair: resq 1                        ; gqa_attn_range items are pairs of heads
%endif
g_kv_free_head:   resq 1               ; free-list head (0 = empty)
g_kv_pool_blocks: resq 1               ; blocks ever carved from the arena
g_kv_free_blocks: resq 1               ; blocks currently on the free list
pf_q8prev: resd 1                       ; transformer_prefill: q8_prompt's previous state
%ifdef QWEN35
alignb 8
q35_l:  resq 1                          ; the layer transformer_forward runs (q35_mm)
%if Q35B
q35b_on:    resd 1                      ; 1 while q35b_chunk runs (q35_mm parks)
g_q35b_off: resd 1                      ; 1: Qwen3.5 prompts one token at a time
alignb 8
q35b_tok:   resq 1                      ; the chunk's tokens, count, first position
q35b_n:     resq 1
q35b_pos:   resq 1
q35b_cur:   resq 1                      ; the token running now
q35b_ndone: resq 1
q35b_npark: resq 1
q35b_alo:   resq 1                      ; Q35B_JATT: layer_off, packed scale / ratio, units
q35b_apk:   resq 1
q35b_aun:   resq 1
q35b_apos:  resq PREFILL_BATCH_MAX      ; ... each token's position
q35b_afirst: resq PREFILL_BATCH_MAX + 1 ; ... each token's first item
q35b_ascr:  resq 1                      ; ... attention scratch per token (q35b_att_run)
q35b_astride: resq 1
q35b_aleft: resq 1
q35b_rctx:  resb PREFILL_BATCH_MAX * CTX_GA_SIZE ; ... token contexts (gqa_attn_ctx)
alignb 8
q35b_qk:    resq 1                      ; q35b_qjob: K, and 1 for q4kf's inputs
q35b_noq:   resq 1                      ; 1: q35b_bmm's inputs are already quantized
q35b_qmain: resq 1                      ; 1: up to Q35B_QMAIN inputs quantized on the calling thread
q35b_qkf:   resq 1
q35b_msp:   resq 1                      ; the scheduler's stack
q35b_W:     resq 1                      ; the parked matmul (token 0's arguments)
q35b_M:     resq 1
q35b_K:     resq 1
q35b_kind:  resq 1
q35b_mem:   resq 1                      ; buffers + output staging + stacks (sys_mmap_anon)
q35b_bytes: resq 1
q35b_buf:   resq 1
q35b_tsz:   resq 1                      ; bytes per token's buffers
q35b_tmp:   resq 1                      ; batched matmul output, M floats per token
q35b_maxm:  resq 1
q35b_stk:   resq 1
q35b_off:   resq Q35B_NF                ; per-token buffer offsets (q35b_size)
q35b_base:  resq Q35B_NF                ; g_ctx's own pointers, restored after the chunk
q35b_sp:    resq PREFILL_BATCH_MAX
q35b_x:     resq PREFILL_BATCH_MAX      ; each token's matmul input and output
q35b_out:   resq PREFILL_BATCH_MAX
q35b_done:  resb PREFILL_BATCH_MAX
%endif
q35_lt: resb MODEL_MAX_LAYERS * LT_SZ   ; weight types per layer (constants.inc)
%endif
bb_n:  resq 1                           ; tokens in the current batched forward
bb_pos: resq 1                          ; transformer_decode_batch: positions per row
bb_kv: resq 1                           ; ... KV block tables per row
%if SSE2 == 0
%ifndef BARE_METAL
bb_ppos: resq PREFILL_BATCH_MAX         ; a prompt chunk's positions (bb_rows_init)
bb_pkv: resq PREFILL_BATCH_MAX          ; ... its KV block table, per row
%endif
%endif
bb_logits: resq 1                       ; ... logits rows
bb_att_items: resq 1                    ; ... attention items of all rows (bb_rows_init), or 0
bb_frame: resq 1                        ; transformer_forward_batch's frame (its jobs read it)
bb_scr: resq 1                          ; per-row attention scratch (bb_rows_init)
bb_scr_stride: resq 1
bb_scr_left: resq 1
bb_att_first: resq PREFILL_BATCH_MAX + 1 ; first attention item of each row
alignb 64
bb_rctx: resb PREFILL_BATCH_MAX * CTX_GA_SIZE ; row contexts
%if SSE2 == 0
%ifndef BARE_METAL
g_gbz: resd 1                           ; gbz_on: 0 not looked, 1 no AVX-512, 2 yes
g_gbz_dec: resd 1                       ; 1: attention on AVX-512 (gbz_on)
g_q8z:     resd 1                       ; 1: q8_scores_zq (AVX-512 VNNI) for --kv q8 prompt scores
alignb 8
gb_units: resq 1                        ; ga_block: pairs of query heads
gb_groups: resq 1                       ; ... groups of GB_ROWS tokens
%endif
%endif
g_prefill_batch: resd 1                 ; prefill chunk size: 0 = PREFILL_BATCH_MAX, 1 = per token
alignb 8
g_kv_f16: resq 1                        ; 1: the KV cache in 16-bit floats (--kv f16)
g_prompt_cap: resq 1                    ; prompt buffer tokens: max(MAX_PROMPT_TOKENS, max_seq)
g_kv_rb: resq 1                         ; bytes of a cached K or V row of one head
g_mem_div: resq 1                       ; ctx_mem_cap: KV cache copies (slots x --mem-share), 0: no check
g_mem_low: resq 1                       ; ctx_mem_cap: the context asked for, when memory lowered it
%if SSE2 == 0
; per head: chunks not yet finished (ga_merge), one 64-byte line each, so that
; the pool's atomic decrements bounce no line other threads read (heads <=
; MODEL_MAX_K / 32: model_check bounds q_dim, head_dim is a multiple of 32)
alignb 64
ga_left: resb (MODEL_MAX_K / 32) * 64
%endif
%ifdef QWEN35
alignb 64
g_dn_job: resq 8                  ; deltanet_layer -> deltanet_heads_range job parameters
%endif
%if Q6_ON
section .bss
alignb 8
q6_ptrs: resq 4                        ; the layer's Q6_K copies (LAYER_PTRS): QKV, O, GU, DOWN
q6m_ptr: resq 1                        ; ... its q|k Q4_K + v Q6_K copy
%endif
