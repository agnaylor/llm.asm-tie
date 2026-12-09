; ============================================================================
; matmul.asm — High-throughput AVX2 + FMA + F16C Q8_0 matmul kernels (zero libc)
;
; Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
;   v2 (FP16 scales, HDR_FLAG_FP16_SCALES):
;     row_stride = K + (K / 32) * 2 = K + (K >> 4) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 IEEE-754 fp16 block scales
;   v1 (FP32 scales, legacy):
;     row_stride = K + (K / 32) * 4 = K + (K >> 3) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 fp32 block scales
;
; Compile-time modes:
;   FAST_Q8=1 (default): Q8_0 x Q8_0 INT8xINT8 AVX2 (vpabsb + vpsignb +
;                        vpmaddubsw + vpmaddwd + vcvtdq2ps + vfmadd231ps),
;                        1-row sequential 4-block (128B) unrolled with
;                        next-row software prefetch for max DRAM streaming BW.
;                        Auto-detects v1 (fp32) and v2 (fp16) scales.
;   FAST_Q8=0 (legacy) : Q8_0 x FP32 AVX2+FMA exact FP32-activation matmul,
;                        auto-detects v1 (fp32) and v2 (fp16) scales.
;   AVX1=1             : FAST_Q8=1 kernel on AVX + VEX-128 SSSE3/SSE4.1 only
;                        (Sandy/Ivy Bridge): two 16-byte halves per Q8_0
;                        block, separate mul+add, software fp16 scales.
;
; Q4_0 weights (.asmbin v4, FAST_Q8=1 only), block size = 32, fp16 scales:
;     row_stride = K/2 + (K / 32) * 2 = (K >> 1) + (K >> 4) bytes
;     [row + 0 .. row + K/2 - 1]       : packed 4-bit codes, 64-weight groups
;     [row + K/2 .. row + row_stride-1]: K/32 fp16 block scales
;   Group g (32 bytes) holds weights 64g .. 64g+63: byte j has weight 64g+j in
;   its low nibble and weight 64g+32+j in its high nibble, so ONE 32-byte load
;   + vpand / vpsrlw+vpand yields two whole Q8-ordered blocks (no shuffles).
;   Code c in [0, 15] decodes to w = (c - 8) * d (symmetric, like llama.cpp
;   Q4_0). K must be a multiple of 64.
;   Q4_K (asm layout, wtype 2): same packed codes, unsigned q in [0, 15] with
;   256-weight super-blocks (fp16 d/dmin + 6-bit per-32 scales/mins), see
;   matmul_q4k_range. Same row stride. K must be a multiple of 256. matmul_q8_0_range dispatches to
;   matmul_q4_0_range while matmul_set_wq4(1) is in effect; the BSP sets it
;   before waking workers, so every core sees the same weight type.
;
; Functions:
;   matmul_set_fp16   : (uint64 is_fp16)
;   matmul_set_wq4    : (uint64 is_q4)            [FAST_Q8=1]
;   dequant_row_q4_0  : (const void *row_ptr, float *out, uint64 K) [FAST_Q8=1]
;   matmul_q4_0_range : same args as matmul_q8_0_range [FAST_Q8=1]
;   quantize_x_q8_0   : (const float *x, uint64 K)  [FAST_Q8=1]
;   dequant_row_q8_0  : (const void *row_ptr, float *out, uint64 K)
;   matmul_q8_0_range : (const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
;   dot_f32_avx2      : (const float *a, const float *b, uint64 n) -> xmm0
;   saxpy_f32_avx2    : (float *dst, const float *src, uint64 n, float alpha)
; ============================================================================

bits 64
default rel

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%include "isa.inc"

; Q8V: the AVX-512 VNNI / AMX batched kernels (q8f_batch_range,
; q4kv_batch_range), taken at run time when matmul_isa_init finds the CPU
; support. Linux builds, not AVX1, not bare metal; the Qwen3.5 build takes
; them for its prompt chunks only (transformer.asm q35b).
%define Q8V 0
%if FAST_Q8 && AVX1 == 0
%ifndef BARE_METAL
%undef Q8V
%define Q8V 1
%endif
%endif

; Q4KF35: the Qwen3.5 build reads a prompt one token at a time; with fast mode
; on, the tokens that the ARM engine reads in a prompt chunk get its Q4_K
; chunk arithmetic here too (q4kf for one token, q35_kf_prep), for the same
; bytes. Linux, AVX2 builds; taken at run time on AVX-512 VNNI.
%define Q4KF35 0
%ifdef QWEN35
%if FAST_Q8 && AVX1 == 0
%ifndef BARE_METAL
%undef Q4KF35
%define Q4KF35 1
%endif
%endif
%endif

%ifndef Q8_PREFETCH
%define Q8_PREFETCH prefetcht0
%endif

; New kernels out of line: a section of their own, which the linker places
; after .text, so the code that was there keeps its addresses (bare metal:
; .text, after the rest)
%ifdef BARE_METAL
%define Q8X_TEXT .text
%else
%define Q8X_TEXT q8xtext progbits alloc exec nowrite align=64
%endif

%define Q8_MAX_K 32768

; Batched prefill activations: PREFILL_BATCH_MAX tokens x K <= PREFILL_MAX_K,
; slot strides Q8B_XQ_STRIDE / Q8B_XS_STRIDE (constants.inc).
%include "constants.inc"
%define Q8B_MAX_N     PREFILL_BATCH_MAX
%if (Q8B_MAX_N % 16) != 0
%error "the VNNI/AMX batched kernels take 16 token slots at a time: Q8B_MAX_N must be a multiple of 16"
%endif
; q8b_xq / q8b_xs / q8b_xsum / q8f_xcs slots: the Qwen3.5 build on AVX-512
; VNNI also holds a mixture of experts' pairs there (MOE_SX, MOE_SH; moe.inc)
%if Q4KF35 && Q8V
%define Q8B_SLOTS     (MOE_SH + MOE_PMAX + 16)
%else
%define Q8B_SLOTS     Q8B_MAX_N
%endif

section .text

global matmul_set_fp16
%if Q8V && !Q4KF35
global g_q6w
global g_q6nq8
global g_q4mw
global g_q6split
global q6_dequant_row
%endif
global g_q4kf_off
%if Q4KF35
global q35_kf_prep
global g_q35_kftok
global q35_kf_on                        ; q35b (transformer.asm): a chunk's Q4_K rows on q4kf
global q4kf_nf
global q4kf_quant
global g_q35f_on
global g_q35vnni
%if Q8V
global q8f_vnni_tr                      ; moe.inc: tokens [t0, t1) of the batch slots
global q4ke_tr
global q8v_prep
global q8f_xcs_prep
global q8f_xcs
%endif
%endif
%if FAST_Q8
global quantize_x_q8_0
global g_wq4
global matmul_set_wq4
%if Q8V
global matmul_q4kf_set
global g_q4kf_on
global g_q8amx
global g_cpu_intel
%endif
%if !AVX1
global dequant_row_q4_0
global matmul_q4_0_range
global q8_xq_ptr
global q8_xs_ptr
global q8_xsum_ptr
global matmul_q4k_range
%endif
global quantize_x_q8_0_to
%if 1 ; QWEN35 too: Qwen3.5 prompt chunks (transformer.asm q35b)
global matmul_q8_0_batch_range
global q8b_xq
global q8b_xs
global q8b_xsum
%endif
%endif
global dequant_row_q8_0
global matmul_q8_0_range
global matmul_q8_0_range_any
global matmul_q8_0_range_any_lone          ; a pool thread alone on its core (tp_alone)
global q8b_n
global q8b_out_stride
global dot_f32_avx2
global saxpy_f32_avx2
global dot_f32h_avx2
global saxpy_f32h_avx2
%if AVX1 == 0
global saxpy_f32q_avx2
%endif
global matmul_isa_init
global matmul_kernel_name
global q8_prompt
%if Q8V
global q8v_quant
global g_q8vnni
global g_q8vnni1
global g_q8fast
global g_q8f_on
global g_q4f_on
global q8f_row1
global q8v_xc
%endif

; ----------------------------------------------------------------------------
; void matmul_set_fp16(uint64 is_fp16)
; rdi = 0 for v1 FP32 scales, non-zero for v2 FP16 scales
; ----------------------------------------------------------------------------
matmul_set_fp16:
    xor     eax, eax
    test    rdi, rdi
    setnz   al
    mov     [rel g_fp16_scales], eax
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void matmul_set_wq4(uint64 wtype)
; rdi = 0 for Q8_0, 1 for Q4_0, 2 for Q4_K weights (applies to all following
; matmul_q8_0_range calls on every core)
; ----------------------------------------------------------------------------
matmul_set_wq4:
    mov     [rel g_wq4], edi
    ret
%endif

; ----------------------------------------------------------------------------
; void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 32)
; Auto-detects v1 FP32 vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
dequant_row_q8_0:
    lea     r8, [rdi + rdx]             ; scales_ptr = row_ptr + K
    mov     rcx, rdx
    shr     rcx, 5                      ; nb = K / 32
    mov     r11d, [rel g_fp16_scales]
    xor     eax, eax                    ; b = 0
.lp:
    cmp     rax, rcx
    jae     .done
    test    r11d, r11d
    jnz     .sc_f16
    vbroadcastss ymm4, [r8 + rax*4]     ; v1 fp32 scale[b]
    jmp     .sc_ok
.sc_f16:
    movzx   r10d, word [r8 + rax*2]     ; v2 fp16 scale[b]
    vmovd   xmm4, r10d
    CVTPH2PS4 xmm4, xmm5
    VBROADCASTSS_R ymm4, xmm4
.sc_ok:
    mov     r9, rax
    shl     r9, 5                       ; b * 32 (q offset)
    mov     r10, rax
    shl     r10, 7                      ; b * 128 (out offset)

%if AVX1
%assign i 0
%rep 4
    vpmovsxbd xmm %+ i, dword [rdi + r9 + i*8]
    vpmovsxbd xmm5, dword [rdi + r9 + i*8 + 4]
    vinsertf128 ymm %+ i, ymm %+ i, xmm5, 1
%assign i i+1
%endrep
%else
    vpmovsxbd ymm0, qword [rdi + r9]
    vpmovsxbd ymm1, qword [rdi + r9 + 8]
    vpmovsxbd ymm2, qword [rdi + r9 + 16]
    vpmovsxbd ymm3, qword [rdi + r9 + 24]
%endif
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vmulps  ymm0, ymm0, ymm4
    vmulps  ymm1, ymm1, ymm4
    vmulps  ymm2, ymm2, ymm4
    vmulps  ymm3, ymm3, ymm4
    vmovups [rsi + r10], ymm0
    vmovups [rsi + r10 + 32], ymm1
    vmovups [rsi + r10 + 64], ymm2
    vmovups [rsi + r10 + 96], ymm3

    inc     rax
    jmp     .lp
.done:
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void quantize_x_q8_0(const float *x, uint64 K)
; rdi = x (f32), rsi = K (multiple of 32, <= Q8_MAX_K)
; Quantizes x into Q8_0 blocks of 32 ONCE before matmul dispatch:
;   q8_xq[0..K-1]  : int8 in [-127, 127] (32-byte aligned, fits in L1D!)
;   q8_xs[0..K/32] : float32 scale = max_abs / 127.0f
; ----------------------------------------------------------------------------
quantize_x_q8_0:
%if Q8V
%ifdef QWEN35
    ; the Qwen3.5 build reads 1-token rows with q8v_range only on a pool of
    ; threads alone on their cores (no matmul_q8_0_range_any_lone there)
    cmp     dword [rel g_q8v1_paired], 0
    jne     .noprep
%endif
    cmp     dword [rel g_q8prep1], 0
    jne     q8v_quant1
.noprep:
%endif
    lea     rdx, [rel q8_xq]
    lea     rcx, [rel q8_xs]
    lea     r8, [rel q8_xsum]
    ; fall through
; void quantize_x_q8_0_to(const float *x, uint64 K, int8 *dst_q, float *dst_s,
;                         float *dst_xsum)
; Same as quantize_x_q8_0 but into caller-provided buffers (dst_q 32B aligned);
; dst_xsum gets the Q4_K kernels' block sums (not in the AVX1 build).
quantize_x_q8_0_to:
    mov     r9, rdx
    mov     r10, rcx
    mov     rcx, rsi
    shr     rcx, 5                      ; nb = K / 32

%if AVX1
    vbroadcastss ymm12, [rel q8_abs_mask]
%else
    vpbroadcastd ymm12, [rel q8_abs_mask]
%endif
    vmovss  xmm13, [rel q8_inv_127]
    vmovss  xmm14, [rel q8_f127]
    vxorps  xmm15, xmm15, xmm15
%if AVX1
    vmovdqa xmm10, [rel q8_min_i8x16]
%else
    vmovdqa ymm11, [rel q8_pack_perm]
    vpbroadcastb ymm10, [rel q8_min_i8]
    vpbroadcastb ymm9, [rel q8_one8]
    vpbroadcastw ymm8, [rel q8_one16]
    mov     r11, r8                     ; block sums: only the Q4_K kernels read them
%endif

    xor     eax, eax                    ; b = 0
    xor     r8d, r8d                    ; x byte offset (b * 128)
    xor     edx, edx                    ; xq byte offset (b * 32)
.qlp:
    cmp     rax, rcx
    jae     .qdone

    vmovups ymm0, [rdi + r8]
    vmovups ymm1, [rdi + r8 + 32]
    vmovups ymm2, [rdi + r8 + 64]
    vmovups ymm3, [rdi + r8 + 96]

    vandps  ymm4, ymm0, ymm12
    vandps  ymm5, ymm1, ymm12
    vandps  ymm6, ymm2, ymm12
    vandps  ymm7, ymm3, ymm12
    vmaxps  ymm4, ymm4, ymm5
    vmaxps  ymm6, ymm6, ymm7
    vmaxps  ymm4, ymm4, ymm6

    vextractf128 xmm5, ymm4, 1
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x0E
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x01
    vmaxss  xmm4, xmm4, xmm5            ; xmm4 = max_abs

    vmulss  xmm5, xmm4, xmm13           ; scale_x = max_abs / 127.0f
    vmovss  [r10 + rax*4], xmm5

    vxorps  xmm6, xmm6, xmm6            ; inv_scale = 0.0f if max_abs == 0
    vucomiss xmm4, xmm15
    jbe     .qinv_ok
    vdivss  xmm6, xmm14, xmm4           ; inv_scale = 127.0f / max_abs
.qinv_ok:
    VBROADCASTSS_R ymm6, xmm6

    vmulps  ymm0, ymm0, ymm6
    vmulps  ymm1, ymm1, ymm6
    vmulps  ymm2, ymm2, ymm6
    vmulps  ymm3, ymm3, ymm6

    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3

%if AVX1
    ; 128-bit packs keep linear order, no cross-lane permute needed
    vextractf128 xmm4, ymm0, 1
    vextractf128 xmm5, ymm1, 1
    vextractf128 xmm6, ymm2, 1
    vextractf128 xmm7, ymm3, 1
    vpackssdw xmm0, xmm0, xmm4          ; [0..7]
    vpackssdw xmm1, xmm1, xmm5          ; [8..15]
    vpackssdw xmm2, xmm2, xmm6          ; [16..23]
    vpackssdw xmm3, xmm3, xmm7          ; [24..31]
    vpacksswb xmm0, xmm0, xmm1          ; [0..15]
    vpacksswb xmm2, xmm2, xmm3          ; [16..31]
    vpmaxsb xmm0, xmm0, xmm10           ; clamp >= -127
    vpmaxsb xmm2, xmm2, xmm10
    vmovdqa [r9 + rdx], xmm0
    vmovdqa [r9 + rdx + 16], xmm2
%else
    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm11, ymm0           ; restore exact linear [0..31] byte order
    vpmaxsb ymm0, ymm0, ymm10           ; clamp >= -127 (prevents -128 overflow)

    vmovdqa [r9 + rdx], ymm0            ; q8_xq[b*32 .. b*32+31]
    ; q8_xsum[b] = scale_x * sum(q8_xq[b*32 .. b*32+31])  (Q4_K min term)
    vpmaddubsw ymm1, ymm9, ymm0         ; u8 ones x s8 codes -> 16 x s16
    vpmaddwd   ymm1, ymm1, ymm8         ; -> 8 x s32
    vextracti128 xmm2, ymm1, 1
    vpaddd     xmm1, xmm1, xmm2
    vphaddd    xmm1, xmm1, xmm1
    vphaddd    xmm1, xmm1, xmm1
    vcvtdq2ps  xmm1, xmm1
    vmulss     xmm1, xmm1, xmm5
    vmovss     [r11 + rax*4], xmm1
%endif

    add     r8, 128
    add     rdx, 32
    inc     rax
    jmp     .qlp
.qdone:
    ret

;   AVX1 variant: one Q8_0 block (32 B) as two 16-byte halves.
;   %1 = byte offset of the block, %2 = vpermilps imm selecting its scale
;   from xmm12, %3 = xmm accumulator, %4..%7 = xmm scratch.
;   Both halves are summed in int32 (exact) before the single fp32 scale.
%macro INT8_BLK_AVX1 7
    vmovdqa    %4, [r11 + rbx + %1]          ; x int8 [0..15]
    vmovdqa    %5, [r11 + rbx + %1 + 16]     ; x int8 [16..31]
    vmovdqu    %6, [rax + rbx + %1]          ; w int8 [0..15]
    vmovdqu    %7, [rax + rbx + %1 + 16]     ; w int8 [16..31]
    vpsignb    %6, %6, %4                    ; w * sign(x)
    vpsignb    %7, %7, %5
    vpabsb     %4, %4                        ; |x|
    vpabsb     %5, %5
    vpmaddubsw %6, %4, %6
    vpmaddubsw %7, %5, %7
    vpmaddwd   %6, %6, xmm15
    vpmaddwd   %7, %7, xmm15
    vpaddd     %6, %6, %7
    vcvtdq2ps  %6, %6
    vpermilps  %4, xmm12, %2
    vmulps     %6, %6, %4
    vaddps     %3, %3, %6
%endmacro

%macro INT8_1ROW_4BLK_AVX1 0
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]
    INT8_BLK_AVX1 0,  0x00, xmm0, xmm4, xmm5, xmm6, xmm7
    INT8_BLK_AVX1 32, 0x55, xmm1, xmm8, xmm9, xmm10, xmm11
    INT8_BLK_AVX1 64, 0xAA, xmm2, xmm4, xmm5, xmm6, xmm7
    INT8_BLK_AVX1 96, 0xFF, xmm3, xmm8, xmm9, xmm10, xmm11
%endmacro

; Macro: 1-row x 4-block (128 bytes = 2 cache lines) INT8xINT8 AVX2 body.
; Preconditions:
;   rax = w (current row), r8 = s_cur = w + K (scales of current row)
;   r11 = q8_xq, rbx = byte offset into weights (multiple of 128)
;   ymm0..ymm3 = 4 independent f32 accumulators (hides FMA latency!)
;   ymm12 = [s0*xs0, s1*xs1, s2*xs2, s3*xs3] duplicated in both 128b lanes
;   ymm15 = 16x int16(1)
; Prefetching [r8 + rbx] (= [w + K + rbx]) streams monotonically across both
; the current row's scales and the entire next row without jumping pages or
; resetting the CPU's L1/L2 hardware stream prefetcher.
%macro INT8_1ROW_4BLK 0
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]

    ; Blocks 0 & 1 (+0, +32)
    vmovdqa    ymm4,  [r11 + rbx]
    vmovdqa    ymm10, [r11 + rbx + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx]
    vmovdqu    ymm7,  [rax + rbx + 32]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0x00
    vpermilps  ymm9,  ymm12, 0x55
    vfmadd231ps ymm0, ymm6, ymm8
    vfmadd231ps ymm1, ymm7, ymm9

    ; Blocks 2 & 3 (+64, +96)
    vmovdqa    ymm4,  [r11 + rbx + 64]
    vmovdqa    ymm10, [r11 + rbx + 96]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx + 64]
    vmovdqu    ymm7,  [rax + rbx + 96]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0xAA
    vpermilps  ymm9,  ymm12, 0xFF
    vfmadd231ps ymm2, ymm6, ymm8
    vfmadd231ps ymm3, ymm7, ymm9
%endmacro

; Macros: full dot product of one weight row with one quantized activation
; vector -> xmm0 (scalar). Shared by matmul_q8_0_range (1 token) and
; matmul_q8_0_batch_range (B tokens), so both execute the exact same FP
; operation sequence per (row, token) -> bit-identical results.
; In: rax = row weights, r8 = row scales, r11 = xq, rbp = xs, r13 = K & ~127,
;     r15 = K, ymm15 = 16x int16(1) (AVX1: xmm15 = 8x int16(1)).
;     Clobbers rbx, r9, ecx, ymm0..ymm13.
%macro ROWDOT_F32 0
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 16, ... (fp32 scale & xs offset)
    test    r13, r13
    jz      %%tail

align 16
%%blk4:
    vmovups    xmm12, [r8 + r9]         ; 4x fp32 scale_w
    vmulps     xmm12, xmm12, [rbp + r9] ; * 4x fp32 scale_x
%if AVX1
    INT8_1ROW_4BLK_AVX1
%else
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK
%endif

    add     rbx, 128
    add     r9, 16
    cmp     rbx, r13
    jb      %%blk4

%%tail:
    cmp     rbx, r15
    jae     %%red
%if AVX1
    vmovss     xmm12, [r8 + r9]
    vmulss     xmm12, xmm12, [rbp + r9]
    INT8_BLK_AVX1 0, 0x00, xmm0, xmm4, xmm5, xmm6, xmm7
%else
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmovss     xmm8, [r8 + r9]
    vmulss     xmm8, xmm8, [rbp + r9]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
%endif
    add     rbx, 32
    add     r9, 4
    jmp     %%tail

%%red:
%if AVX1
    vaddps  xmm0, xmm0, xmm1
    vaddps  xmm2, xmm2, xmm3
    vaddps  xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%else
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
%endif
%endmacro

%macro ROWDOT_F16 0
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 8, ... (fp16 scale offset; xs = r9*2)
    test    r13, r13
    jz      %%tail

align 16
%%blk4:
    vmovq      xmm12, qword [r8 + r9]   ; 4x fp16 scale_w
    CVTPH2PS4  xmm12, xmm13             ; -> 4x fp32
    vmulps     xmm12, xmm12, [rbp + r9*2] ; * 4x fp32 scale_x
%if AVX1
    INT8_1ROW_4BLK_AVX1
%else
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK
%endif

    add     rbx, 128
    add     r9, 8
    cmp     rbx, r13
    jb      %%blk4

%%tail:
    cmp     rbx, r15
    jae     %%red
%if AVX1
    movzx      ecx, word [r8 + r9]
    vmovd      xmm12, ecx
    CVTPH2PS4  xmm12, xmm13
    vmulss     xmm12, xmm12, [rbp + r9*2]
    INT8_BLK_AVX1 0, 0x00, xmm0, xmm4, xmm5, xmm6, xmm7
%else
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    movzx      ecx, word [r8 + r9]
    vmovd      xmm8, ecx
    vcvtph2ps  xmm8, xmm8
    vmulss     xmm8, xmm8, [rbp + r9*2]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
%endif
    add     rbx, 32
    add     r9, 2
    jmp     %%tail

%%red:
%if AVX1
    vaddps  xmm0, xmm0, xmm1
    vaddps  xmm2, xmm2, xmm3
    vaddps  xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%else
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
%endif
%endmacro

%if !AVX1
; ----------------------------------------------------------------------------
; Exact arithmetic (A5; docs/VERIFICATION.md "What exact means"): per row and
; token, the same sequence as the fast kernels' Q8F_ROW (matmul_fast.inc) and
; the ARM engine's A5 kernels, so every Q8_0 kernel gives the same bytes:
;   T_b   = sum of the block's 32 products w * x, exact (integer)
;   s_b   = fl(ws_b * xs_b)
;   F[q] += float(T_b) * s_b   (fused), b = 4g + q, for whole 128-byte groups
;   t    += float(T_b) * s_b   (fused), the tail blocks in order
;   out   = ((F0 + F1) + (F2 + F3)) + t
; T_b with AVX2: |w| (u8; 128 for a weight byte -128) times x * sign(w)
; (x is never -128), vpmaddubsw (pairs <= 2 * 128 * 127, no saturation),
; vpmaddwd, then the lanes added in integer. ROWDOT_F32 / ROWDOT_F16 below
; (the 1-token and batched AVX2 kernels, bare metal, Qwen3.5) are this.
; In/out as ROWDOT_*: rax = row weights, r8 = row scales, r11 = xq, rbp = xs,
; r13 = K & ~127, r15 = K, ymm15 = 16x int16(1); xmm0 = result.
; Clobbers rbx, r9, ecx, ymm0..ymm3, ymm8..ymm11.
; ----------------------------------------------------------------------------
%macro A5_BLK 2                         ; %1 = ymm acc number, %2 = byte offset
    vmovdqu    ymm9, [rax + %2]         ; w
    vpabsb     ymm8, ymm9               ; |w|
    vmovdqa    ymm%1, [r11 + %2]        ; x
    vpsignb    ymm%1, ymm%1, ymm9       ; x * sign(w)
    vpmaddubsw ymm%1, ymm8, ymm%1
    vpmaddwd   ymm%1, ymm%1, ymm15      ; 8 x int32
%endmacro

%macro ROWDOT_A5 2                      ; %1 = 1: fp16 scales, 0: fp32; %2 = 1: Q8Z_PREFETCH
    vxorps  xmm10, xmm10, xmm10         ; F0..F3
    vxorps  xmm11, xmm11, xmm11         ; t
    xor     ebx, ebx                    ; byte offset
    xor     r9d, r9d                    ; block index
%%grp:
    cmp     rbx, r13
    jae     %%tail
%if %2
    Q8Z_PREFETCH
%else
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]
%endif
    A5_BLK  0, rbx
    A5_BLK  1, rbx + 32
    A5_BLK  2, rbx + 64
    A5_BLK  3, rbx + 96
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vphaddd ymm0, ymm0, ymm2
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1            ; [T0 T1 T2 T3]
    vcvtdq2ps xmm0, xmm0
%if %1
    vcvtph2ps xmm2, qword [r8 + r9*2]
%else
    vmovups xmm2, [r8 + r9*4]
%endif
    vmulps  xmm2, xmm2, [rbp + r9*4]    ; ws * xs
    vfmadd231ps xmm10, xmm0, xmm2
    add     rbx, 128
    add     r9, 4
    jmp     %%grp
%%tail:
    cmp     rbx, r15
    jae     %%red
    A5_BLK  0, rbx
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xB1
    vpaddd  xmm0, xmm0, xmm1
    vcvtdq2ps xmm0, xmm0
%if %1
    movzx   ecx, word [r8 + r9*2]
    vmovd   xmm2, ecx
    vcvtph2ps xmm2, xmm2
%else
    vmovss  xmm2, [r8 + r9*4]
%endif
    vmulss  xmm2, xmm2, [rbp + r9*4]
    vfmadd231ss xmm11, xmm0, xmm2
    add     rbx, 32
    inc     r9
    jmp     %%tail
%%red:
    vhaddps xmm0, xmm10, xmm10          ; F0+F1, F2+F3
    vhaddps xmm0, xmm0, xmm0            ; (F0+F1)+(F2+F3)
    vaddss  xmm0, xmm0, xmm11           ; + t
%endmacro

%unmacro ROWDOT_F32 0
%unmacro ROWDOT_F16 0
%macro ROWDOT_F32 0
    ROWDOT_A5 0, 0
%endmacro
%macro ROWDOT_F16 0
    ROWDOT_A5 1, 0
%endmacro

; ----------------------------------------------------------------------------
; The batched AVX2 rows (matmul_q8_0_batch_range without the VNNI/AMX
; kernels): ROWDOT_A5 per row and token, two tokens a pass sharing each
; weight load and |w|, and the tokens in blocks of Q8B_TBLK so that a block's
; codes stay in L1 while the rows stream past (a whole 128-token chunk is
; 128 x K bytes, read from L2 for every row). Each token's operations and
; their order are ROWDOT_A5's, so the bytes are the same. The code is out of
; line (q8b_avx2, section Q8X_TEXT), so the kernels after it keep their
; addresses.
; ----------------------------------------------------------------------------
%ifndef Q8B_TBLK
%define Q8B_TBLK 16
%endif
; A5_BLK2 a, b, off: A5_BLK of token slots r11 (acc a) and r11 + one slot
; (acc b) against the same weights
%macro A5_BLK2 3
    vmovdqu    ymm9, [rax + %3]
    vpabsb     ymm8, ymm9
    vmovdqa    ymm%1, [r11 + %3]
    vmovdqa    ymm%2, [r11 + Q8B_XQ_STRIDE + %3]
    vpsignb    ymm%1, ymm%1, ymm9
    vpsignb    ymm%2, ymm%2, ymm9
    vpmaddubsw ymm%1, ymm8, ymm%1
    vpmaddubsw ymm%2, ymm8, ymm%2
    vpmaddwd   ymm%1, ymm%1, ymm15
    vpmaddwd   ymm%2, ymm%2, ymm15
%endmacro
; ROWDOT2_A5 h: ROWDOT_A5 h of the row against token slots r11 / rbp and
; the next slot: the first token's result in xmm0, the second's in xmm4.
; Clobbers rbx, r9, ecx, ymm0..ymm13.
%macro ROWDOT2_A5 1
    vxorps  xmm10, xmm10, xmm10         ; F, first token
    vxorps  xmm11, xmm11, xmm11         ; t
    vxorps  xmm12, xmm12, xmm12         ; F, second token
    vxorps  xmm13, xmm13, xmm13         ; t
    xor     ebx, ebx
    xor     r9d, r9d
%%grp:
    cmp     rbx, r13
    jae     %%tail
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]
    A5_BLK2 0, 4, rbx
    A5_BLK2 1, 5, rbx + 32
    A5_BLK2 2, 6, rbx + 64
    A5_BLK2 3, 7, rbx + 96
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vphaddd ymm0, ymm0, ymm2
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vcvtdq2ps xmm0, xmm0
    vphaddd ymm4, ymm4, ymm5
    vphaddd ymm6, ymm6, ymm7
    vphaddd ymm4, ymm4, ymm6
    vextracti128 xmm5, ymm4, 1
    vpaddd  xmm4, xmm4, xmm5
    vcvtdq2ps xmm4, xmm4
%if %1
    vcvtph2ps xmm2, qword [r8 + r9*2]
%else
    vmovups xmm2, [r8 + r9*4]
%endif
    vmulps  xmm3, xmm2, [rbp + r9*4]    ; ws * xs
    vfmadd231ps xmm10, xmm0, xmm3
    vmulps  xmm3, xmm2, [rbp + Q8B_XS_STRIDE + r9*4]
    vfmadd231ps xmm12, xmm4, xmm3
    add     rbx, 128
    add     r9, 4
    jmp     %%grp
%%tail:
    cmp     rbx, r15
    jae     %%red
    A5_BLK2 0, 4, rbx
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xB1
    vpaddd  xmm0, xmm0, xmm1
    vcvtdq2ps xmm0, xmm0
    vextracti128 xmm5, ymm4, 1
    vpaddd  xmm4, xmm4, xmm5
    vpshufd xmm5, xmm4, 0x4E
    vpaddd  xmm4, xmm4, xmm5
    vpshufd xmm5, xmm4, 0xB1
    vpaddd  xmm4, xmm4, xmm5
    vcvtdq2ps xmm4, xmm4
%if %1
    movzx   ecx, word [r8 + r9*2]
    vmovd   xmm2, ecx
    vcvtph2ps xmm2, xmm2
%else
    vmovss  xmm2, [r8 + r9*4]
%endif
    vmulss  xmm3, xmm2, [rbp + r9*4]
    vfmadd231ss xmm11, xmm0, xmm3
    vmulss  xmm3, xmm2, [rbp + Q8B_XS_STRIDE + r9*4]
    vfmadd231ss xmm13, xmm4, xmm3
    add     rbx, 32
    inc     r9
    jmp     %%tail
%%red:
    vhaddps xmm0, xmm10, xmm10          ; F0+F1, F2+F3
    vhaddps xmm0, xmm0, xmm0            ; (F0+F1)+(F2+F3)
    vaddss  xmm0, xmm0, xmm11           ; + t
    vhaddps xmm4, xmm12, xmm12
    vhaddps xmm4, xmm4, xmm4
    vaddss  xmm4, xmm4, xmm13
%endmacro
; Q8B_ROWS h: rows [r0, r1) against the q8b_n tokens, a block of Q8B_TBLK
; tokens at a time. In: rax = row r0, rsi = rows, rdx = &out[token 0][r0],
; r14 = row stride, r13 = K & ~127, r15 = K, ymm15 = 16x int16(1).
%macro Q8B_ROWS 1
    sub     rsp, 40
    mov     [rsp + 0], rax              ; row r0
    mov     [rsp + 8], rsi              ; rows
    mov     [rsp + 16], rdx             ; its out
    mov     qword [rsp + 24], 0         ; block's first token
%%blk:
    mov     r10, [rsp + 24]
    add     r10, Q8B_TBLK
    cmp     r10, [rel q8b_n]
    jbe     %%bend
    mov     r10, [rel q8b_n]
%%bend:
    mov     [rsp + 32], r10             ; block's end
    mov     rax, [rsp + 0]
    mov     rdx, [rsp + 16]
    mov     rsi, [rsp + 8]
%%row:
    lea     r12, [rax + r14]            ; next row
    lea     r8, [rax + r15]             ; row scales
    mov     r10, [rsp + 24]             ; token
    imul    r11, r10, Q8B_XQ_STRIDE
    lea     rbp, [rel q8b_xq]
    add     r11, rbp
    imul    rbp, r10, Q8B_XS_STRIDE
    lea     rdi, [rel q8b_xs]
    add     rbp, rdi
    mov     rdi, [rel q8b_out_stride]
    imul    rdi, r10
    add     rdi, rdx                    ; &out[token][r]
%%tok:
    mov     rbx, [rsp + 32]
    sub     rbx, r10
    cmp     rbx, 2
    jb      %%one
    ROWDOT2_A5 %1
    mov     rbx, [rel q8b_out_stride]
    vmovss  [rdi], xmm0
    vmovss  [rdi + rbx], xmm4
    lea     rdi, [rdi + rbx*2]
    add     r11, 2 * Q8B_XQ_STRIDE
    add     rbp, 2 * Q8B_XS_STRIDE
    add     r10, 2
    cmp     r10, [rsp + 32]
    jb      %%tok
    jmp     %%next
%%one:
    ROWDOT_A5 %1, 0
    vmovss  [rdi], xmm0
%%next:
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     %%row
    mov     r10, [rsp + 32]
    mov     [rsp + 24], r10
    cmp     r10, [rel q8b_n]
    jb      %%blk
    add     rsp, 40
%endmacro
%endif

; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=1: 1-row sequential 4-block (128B) unrolled AVX2 + FMA + F16C
; INT8xINT8 kernel with monotonic next-row software prefetch.
;   - Linear row-by-row memory traversal maximizes DRAM/L2 streaming BW
;   - 4 independent FP32 accumulators saturate Zen2/Haswell FMA & int pipes
;   - Zero stack accesses inside row/block loops
;   - 100% bit-for-bit identical per row for ANY partitioning (1T..64T)
; ----------------------------------------------------------------------------
matmul_q8_0_range:
%if !AVX1
    cmp     dword [rel g_wq4], 0
    jne     matmul_q4_dispatch          ; Q4_0 / Q4_K weights (.asmbin v4)
%endif
q8_range_rows:
%if Q8V
    ; 1 token: on Intel with AVX-512 VNNI (g_q8vnni1) q8v_range, two rows per
    ; pass sharing each activation load, unless the pool runs threads on both
    ; halves of a core (g_q8v1_paired: there the AVX2 rows below are faster,
    ; c7i 16 threads; a pool thread alone on its core still takes q8v_range
    ; through matmul_q8_0_range_any_lone); elsewhere the AVX2 rows (as fast as
    ; VNNI on c7a). On Granite Rapids the rows below K = Q8V_R4K run on AVX2
    ; too (q8v_k). The same bytes either way.
    cmp     dword [rel g_q8vnni1], 0
    je      .a5rows
    cmp     dword [rel g_q8v1_paired], 0
    jne     .a5rows
    test    ecx, 127
    jz      q8v_k
.a5rows:
    cmp     dword [rel g_q8vnni], 0
    je      .a5own
    cmp     dword [rel g_cpu_intel], 0
    je      q8z_rows                    ; AMD with AVX-512 VNNI: these rows, farther prefetch
.a5own:
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rsi = rows_left = r1 - r0
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; rdx = out_ptr = out + r0 * 4
%if AVX1
    vmovdqa xmm15, [rel q8_one16x8]     ; 8x int16(1)
%else
    vpbroadcastw ymm15, [rel q8_one16]  ; 16x int16(1)
%endif
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx                    ; r15 = K
    mov     r13, rcx
    and     r13, -128                   ; r13 = K_128 = K & ~127

    cmp     dword [rel g_fp16_scales], 0
    jne     .fast_fp16

    ; ========================================================================
    ; FAST_Q8=1, v1 FP32 scales: row_stride = K + (K >> 3)
    ; ========================================================================
    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f32:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp32)

    ROWDOT_F32
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f32
    jmp     .exit

    ; ========================================================================
    ; FAST_Q8=1, v2 FP16 scales: row_stride = K + (K >> 4)
    ; ========================================================================
.fast_fp16:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f16:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp16)

    ROWDOT_F16
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f16

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if Q8V
; ----------------------------------------------------------------------------
; q8z_rows: q8_range_rows' AVX2 rows on CPUs other than Intel with AVX-512
; VNNI (g_q8vnni: not with --kernel avx2, never on AVX2-only CPUs), the same
; instructions but the prefetch: Q8Z_PFD bytes farther ahead and
; non-temporal, the rows being read once. Zen 4 (m7a) at 1 thread: 8%
; faster decode on Qwen3-1.7B Q4_K_M; prefetcht0 at the same distance gained
; 4%. Intel keeps the rows it was measured with. Out of line (Q8X_TEXT).
; ----------------------------------------------------------------------------
%ifndef Q8Z_PFD
%define Q8Z_PFD 4096
%endif
%macro Q8Z_PREFETCH 0
    prefetchnta [r8 + rbx + Q8Z_PFD]
    prefetchnta [r8 + rbx + Q8Z_PFD + 64]
%endmacro
section Q8X_TEXT
q8z_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rsi, r9
    sub     rsi, r8                     ; rows
    jle     .exit
    lea     rdx, [rdx + r8 * 4]         ; out of row r0
    vpbroadcastw ymm15, [rel q8_one16]
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx                    ; K
    mov     r13, rcx
    and     r13, -128                   ; K & ~127
    mov     r14, rcx
    cmp     dword [rel g_fp16_scales], 0
    jne     .f16
    shr     r14, 3
    add     r14, rcx                    ; row stride, fp32 scales
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
align 16
.row_f32:
    lea     r12, [rax + r14]
    lea     r8,  [rax + r15]            ; the row's scales
    ROWDOT_A5 0, 1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f32
    jmp     .exit
.f16:
    shr     r14, 4
    add     r14, rcx                    ; row stride, fp16 scales
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
align 16
.row_f16:
    lea     r12, [rax + r14]
    lea     r8,  [rax + r15]
    ROWDOT_A5 1, 1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f16
.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
section .text
%endif

%if !AVX1

; ----------------------------------------------------------------------------
; void dequant_row_q4_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 64). Q4_0 layout: see header.
; Used for the embedding lookup when the tied embedding is Q4_0.
; ----------------------------------------------------------------------------
%macro Q4_DQ_BLOCK 4                    ; %1 = xmmN, %2 = ymmN (32 int8 codes),
                                        ; %3 = scale ymm, %4 = out byte offset reg
    vextracti128 xmm3, %2, 1
    vpmovsxbd ymm6, %1
    vpsrldq   xmm7, %1, 8
    vpmovsxbd ymm7, xmm7
    vpmovsxbd ymm8, xmm3
    vpsrldq   xmm9, xmm3, 8
    vpmovsxbd ymm9, xmm9
    vcvtdq2ps ymm6, ymm6
    vcvtdq2ps ymm7, ymm7
    vcvtdq2ps ymm8, ymm8
    vcvtdq2ps ymm9, ymm9
    vmulps    ymm6, ymm6, %3
    vmulps    ymm7, ymm7, %3
    vmulps    ymm8, ymm8, %3
    vmulps    ymm9, ymm9, %3
    vmovups   [rsi + %4], ymm6
    vmovups   [rsi + %4 + 32], ymm7
    vmovups   [rsi + %4 + 64], ymm8
    vmovups   [rsi + %4 + 96], ymm9
%endmacro

dequant_row_q4_0:
    mov     r8, rdx
    shr     r8, 1
    add     r8, rdi                     ; scales_ptr = row_ptr + K/2
    mov     rcx, rdx
    shr     rcx, 6                      ; groups = K / 64
    vpbroadcastb ymm15, [rel q4_mask0f]
    vpbroadcastb ymm14, [rel q4_eight]
    xor     eax, eax                    ; g = 0
.lp:
    cmp     rax, rcx
    jae     .done
    mov     r9, rax
    shl     r9, 5                       ; g * 32 (packed offset)
    vmovdqu ymm0, [rdi + r9]
    vpsrlw  ymm1, ymm0, 4
    vpand   ymm0, ymm0, ymm15
    vpand   ymm1, ymm1, ymm15
    vpsubb  ymm0, ymm0, ymm14           ; block 2g   codes - 8
    vpsubb  ymm1, ymm1, ymm14           ; block 2g+1 codes - 8
    movzx   r10d, word [r8 + rax*4]
    vmovd   xmm4, r10d
    vcvtph2ps xmm4, xmm4
    vbroadcastss ymm4, xmm4
    movzx   r10d, word [r8 + rax*4 + 2]
    vmovd   xmm5, r10d
    vcvtph2ps xmm5, xmm5
    vbroadcastss ymm5, xmm5
    mov     r10, rax
    shl     r10, 8                      ; g * 256 (out byte offset, 64 floats)
    Q4_DQ_BLOCK xmm0, ymm0, ymm4, r10
    add     r10, 128
    Q4_DQ_BLOCK xmm1, ymm1, ymm5, r10
    inc     rax
    jmp     .lp
.done:
    ret

; Macro: one Q4_0 64-weight group (32 packed bytes = 2 blocks) x Q8_0 activations.
;   %1 = packed byte offset expr (from rax), %2 = activation byte offset expr
;   (from r11), %3/%4 = vpermilps selectors for the two block scales in ymm12,
;   %5/%6 = accumulators.
; Needs ymm13 = 8 (bytes), ymm14 = 0x0F (bytes), ymm15 = 1 (words).

; Q4-A5 (docs/VERIFICATION.md "What exact means"): one 64-weight Q4_0 group
; (32 packed bytes at rax + %1, activations at r11 + %2) -> 8 int32 lanes per
; block in ymm%3 (weights +0..+31) and ymm%4 (+32..+63): x * (c - 8), exact.
%macro Q4A5_GROUP 4
    vmovdqu    ymm6, [rax + %1]
    vpsrlw     ymm7, ymm6, 4
    vpand      ymm6, ymm6, ymm14        ; low nibbles : weights +0 .. +31
    vpand      ymm7, ymm7, ymm14        ; high nibbles: weights +32 .. +63
    vpsubb     ymm6, ymm6, ymm13        ; -> signed [-8, 7]
    vpsubb     ymm7, ymm7, ymm13
    vmovdqa    ymm4, [r11 + %2]
    vmovdqa    ymm5, [r11 + %2 + 32]
    vpabsb     ymm8, ymm4
    vpabsb     ymm9, ymm5
    vpsignb    ymm6, ymm6, ymm4
    vpsignb    ymm7, ymm7, ymm5
    vpmaddubsw ymm%3, ymm8, ymm6
    vpmaddubsw ymm%4, ymm9, ymm7
    vpmaddwd   ymm%3, ymm%3, ymm15
    vpmaddwd   ymm%4, ymm%4, ymm15
%endmacro

; Q4-A5 tail block: ymm%1's 8 lanes -> T, t += float(T) * fl(ws * xs) of
; block r9 + %2 (fused). Clobbers xmm8, xmm9.
%macro Q4A5_T 2
    vextracti128 xmm8, ymm%1, 1
    vpaddd  xmm8, xmm8, xmm%1
    vpshufd xmm9, xmm8, 0x4E
    vpaddd  xmm8, xmm8, xmm9
    vpshufd xmm9, xmm8, 0xB1
    vpaddd  xmm8, xmm8, xmm9
    vcvtdq2ps xmm8, xmm8
    vpbroadcastw xmm9, word [r8 + r9*2 + 2*%2]
    vcvtph2ps xmm9, xmm9
    vmulss  xmm9, xmm9, [rbp + r9*4 + 4*%2]
    vfmadd231ss xmm11, xmm8, xmm9
%endmacro

; Q4-A5: one 64-weight Q4_K group (32 packed bytes at rax + r10 + %1,
; activations at r11 + rbx + %2), unsigned codes -> int32 lanes per block in
; ymm%3 and ymm%4: x * q, exact.
%macro Q4KA5_GROUP 4
    vmovdqu    ymm6, [rax + r10 + %1]
    vpsrlw     ymm7, ymm6, 4
    vpand      ymm6, ymm6, ymm14
    vpand      ymm7, ymm7, ymm14
    vpmaddubsw ymm%3, ymm6, [r11 + rbx + %2]
    vpmaddubsw ymm%4, ymm7, [r11 + rbx + %2 + 32]
    vpmaddwd   ymm%3, ymm%3, ymm15
    vpmaddwd   ymm%4, ymm%4, ymm15
%endmacro

; the four blocks' lanes in ymm0..ymm3 -> xmm0 = float([T0 T1 T2 T3])
%macro A5_T4 0
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vphaddd ymm0, ymm0, ymm2
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vcvtdq2ps xmm0, xmm0
%endmacro

%macro Q4_GROUP 6
    vmovdqu    ymm6,  [rax + %1]
    vpsrlw     ymm7,  ymm6, 4
    vpand      ymm6,  ymm6, ymm14       ; low nibbles : weights +0 .. +31
    vpand      ymm7,  ymm7, ymm14       ; high nibbles: weights +32 .. +63
    vpsubb     ymm6,  ymm6, ymm13       ; -> signed [-8, 7]
    vpsubb     ymm7,  ymm7, ymm13
    vmovdqa    ymm4,  [r11 + %2]
    vmovdqa    ymm10, [r11 + %2 + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, %3
    vpermilps  ymm9,  ymm12, %4
    vfmadd231ps %5, ymm6, ymm8
    vfmadd231ps %6, ymm7, ymm9
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q4_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; Q4_0 weights x Q8_0 activations (q8_xq / q8_xs from quantize_x_q8_0).
; Same structure as the FAST_Q8 kernel: 1 row at a time, 128 weights (64 B of
; packed codes = 1 cache line) per step, 4 accumulators, next-row prefetch.
; Per-row results do not depend on the row partitioning.
; ----------------------------------------------------------------------------
matmul_q4_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    jmp     q4_0_range_body
%if 1
; matmul_q4_0_range_b: the same on batch slot rsi's activations (q4_batch_range)
matmul_q4_0_range_b:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    imul    rbp, rsi, Q8B_XS_STRIDE
    imul    r11, rsi, Q8B_XQ_STRIDE
    lea     rax, [rel q8b_xq]
    add     r11, rax
    lea     rax, [rel q8b_xs]
    add     rbp, rax
%endif
q4_0_range_body:
    mov     rsi, r9
    sub     rsi, r8                     ; rows_left = r1 - r0
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; out_ptr = out + r0 * 4
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
    vpbroadcastb ymm13, [rel q4_eight]
    mov     r15, rcx                    ; K
    mov     r13, rcx
    and     r13, -128                   ; K_128
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    add     r14, rax                    ; row_stride = K/2 + K/16
    mov     rcx, rax                    ; rcx = K/2 (scales start inside a row)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; w_cur = W + r0 * row_stride

align 16
.row:                                   ; Q4-A5: docs/VERIFICATION.md
    lea     r12, [rax + r14]            ; w_next
    lea     r8,  [rax + rcx]            ; s_cur (fp16)
    vxorps  xmm10, xmm10, xmm10         ; F0..F3
    vxorps  xmm11, xmm11, xmm11         ; t
    xor     ebx, ebx                    ; activation offset: 0, 128, ...
    xor     r9d, r9d                    ; block index
    xor     r10d, r10d                  ; packed offset: 0, 64, ...
    test    r13, r13
    jz      .tail

align 16
.blk4:
    Q8_PREFETCH [r8 + r10]              ; ~one row ahead (stream continues)
    Q4A5_GROUP r10, rbx, 0, 1
    Q4A5_GROUP r10 + 32, rbx + 64, 2, 3
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vphaddd ymm0, ymm0, ymm2
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1            ; [T0 T1 T2 T3]
    vcvtdq2ps xmm0, xmm0
    vcvtph2ps xmm2, qword [r8 + r9*2]
    vmulps  xmm2, xmm2, [rbp + r9*4]    ; ws * xs
    vfmadd231ps xmm10, xmm0, xmm2
    add     rbx, 128
    add     r9, 4
    add     r10, 64
    cmp     rbx, r13
    jb      .blk4

.tail:                                  ; K % 128 == 64: its two blocks into t
    cmp     rbx, r15
    jae     .red
    Q4A5_GROUP r10, rbx, 0, 1
    Q4A5_T  0, 0
    Q4A5_T  1, 1
    add     rbx, 64
    add     r9, 2
    add     r10, 32
    jmp     .tail

.red:
    vhaddps xmm0, xmm10, xmm10          ; F0+F1, F2+F3
    vhaddps xmm0, xmm0, xmm0            ; (F0+F1)+(F2+F3)
    vaddss  xmm0, xmm0, xmm11           ; + t
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret


; Macro: one Q4_K 64-weight group (2 sub-blocks) x Q8_0 activations.
;   %1 = packed offset (from rax + r10), %2 = activation offset (from r11 + rbx),
;   %3 = ymm with 4 sub-block scales in both lanes, %4/%5 = vpermilps selectors,
;   %6/%7 = accumulators. Codes are unsigned [0, 15]: vpmaddubsw(codes, x) directly.
%macro Q4K_GROUP 7
    vmovdqu    ymm6, [rax + r10 + %1]
    vpsrlw     ymm7, ymm6, 4
    vpand      ymm6, ymm6, ymm14
    vpand      ymm7, ymm7, ymm14
    vpmaddubsw ymm6, ymm6, [r11 + rbx + %2]
    vpmaddubsw ymm7, ymm7, [r11 + rbx + %2 + 32]
    vpmaddwd   ymm6, ymm6, ymm15
    vpmaddwd   ymm7, ymm7, ymm15
    vcvtdq2ps  ymm6, ymm6
    vcvtdq2ps  ymm7, ymm7
    vpermilps  ymm8, %3, %4
    vpermilps  ymm9, %3, %5
    vfmadd231ps %6, ymm6, ymm8
    vfmadd231ps %7, ymm7, ymm9
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q4k_range(const void *W, const float *x, float *out,
;                       uint64 K, uint64 r0, uint64 r1)
; Q4_K (asm layout, see export_weights.py) x Q8_0 activations. K % 256 == 0.
; Row: [K/2 packed codes (Q4_0 group order)][K/256 x 16 B super-block header:
;      fp16 d, fp16 dmin, 8 x (sc_lo | m_lo << 4), u32 high bits].
;   w = d*sc_j*q - dmin*m_j  =>  dot = sum_j d*sc_j*xs_j*isum_j(q*xq)
;                                     - sum_j dmin*m_j*(xs_j*sum(xq_j))
; The second term uses q8_xsum (xs * sum of the block's int8 codes), filled by
; quantize_x_q8_0, and is accumulated in its own register.
; ----------------------------------------------------------------------------
matmul_q4k_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    lea     r13, [rel q8_xsum]
    jmp     q4k_range_body
%if 1
; matmul_q4k_range_b: the same on batch slot rsi's activations (q4_batch_range)
matmul_q4k_range_b:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    imul    r13, rsi, Q8B_XS_STRIDE
    imul    r11, rsi, Q8B_XQ_STRIDE
    lea     rax, [rel q8b_xq]
    add     r11, rax
    lea     rbp, [rel q8b_xs]
    add     rbp, r13
    lea     rax, [rel q8b_xsum]
    add     r13, rax
%endif
q4k_range_body:
%if Q8V
    ; AVX-512 VNNI, the same bytes; on AMD not with more than 2 pool threads
    ; per L3 domain, where decode is bound by memory and the AVX2 rows were
    ; as fast (m7a, 8 threads) or 1 to 3% faster (16 threads)
    cmp     dword [rel g_q4kv1], 0
    je      q4k_range_a5
    cmp     dword [rel g_q4kv1_dense], 0
    je      q4k1v_body
    cmp     dword [rel g_cpu_intel], 0
    jne     q4k1v_body
%endif
q4k_range_a5:
    mov     rsi, r9
    sub     rsi, r8                     ; rows_left
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; out_ptr
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
    mov     r15, rcx                    ; K
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    add     r14, rax                    ; row_stride = K/2 + K/16
    mov     rcx, rax                    ; K/2 = header area offset
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; w_cur

align 16
.row:                                   ; Q4-A5: docs/VERIFICATION.md
    lea     r12, [rax + r14]            ; w_next
    lea     r8,  [rax + rcx]            ; super-block headers
    vxorps  xmm4, xmm4, xmm4            ; F0..F3
    vxorps  xmm12, xmm12, xmm12         ; G0..G3 (min term)
    xor     ebx, ebx                    ; activation offset: 0, 256, ...
    xor     r10d, r10d                  ; packed offset: 0, 128, ...
    xor     r9d, r9d                    ; header offset: 0, 16, ...
    xor     edi, edi                    ; xs / xsum offset: 0, 32, ...

align 16
.sb:
    Q8_PREFETCH [r8 + r10]
    Q8_PREFETCH [r8 + r10 + 64]
    vmovd      xmm8, dword [r8 + r9]            ; d, dmin (fp16)
    vcvtph2ps  xmm8, xmm8
    vpmovzxbd  ymm9, qword [r8 + r9 + 4]        ; 8 x (sc_lo | m_lo << 4)
    vpbroadcastd ymm10, dword [r8 + r9 + 12]    ; high bits
    vpsrlvd    ymm11, ymm10, [rel q4k_sh_sc]
    vpsrlvd    ymm10, ymm10, [rel q4k_sh_m]
    vpand      ymm11, ymm11, [rel q4k_dw3]
    vpand      ymm10, ymm10, [rel q4k_dw3]
    vpslld     ymm11, ymm11, 4
    vpslld     ymm10, ymm10, 4
    vpand      ymm6, ymm9, ymm14                ; sc_lo
    vpsrld     ymm7, ymm9, 4                    ; m_lo
    vpor       ymm6, ymm6, ymm11                ; sc_j (0..63)
    vpor       ymm7, ymm7, ymm10                ; m_j  (0..63)
    vcvtdq2ps  ymm6, ymm6
    vcvtdq2ps  ymm7, ymm7
    vbroadcastss ymm9, xmm8                     ; d
    vmovshdup  xmm10, xmm8
    vbroadcastss ymm10, xmm10                   ; dmin
    vmulps     ymm6, ymm6, ymm9
    vmulps     ymm13, ymm6, [rbp + rdi]         ; S_j = fl(fl(sc_j*d)*xs_j)
    vmulps     ymm7, ymm7, ymm10                ; M_j = fl(m_j*dmin)
    vfmadd231ps xmm12, xmm7, [r13 + rdi]        ; G += M_j * xsum_j, j = 0..3
    vextractf128 xmm7, ymm7, 1
    vfmadd231ps xmm12, xmm7, [r13 + rdi + 16]   ; j = 4..7

    Q4KA5_GROUP 0,  0,   0, 1
    Q4KA5_GROUP 32, 64,  2, 3
    A5_T4                                       ; T0..T3
    vfmadd231ps xmm4, xmm0, xmm13
    Q4KA5_GROUP 64, 128, 0, 1
    Q4KA5_GROUP 96, 192, 2, 3
    A5_T4                                       ; T4..T7
    vextractf128 xmm1, ymm13, 1
    vfmadd231ps xmm4, xmm0, xmm1

    add     rbx, 256
    add     r10, 128
    add     r9, 16
    add     rdi, 32
    cmp     rbx, r15
    jb      .sb

    vhaddps xmm0, xmm4, xmm4
    vhaddps xmm0, xmm0, xmm0            ; (F0+F1)+(F2+F3)
    vhaddps xmm1, xmm12, xmm12
    vhaddps xmm1, xmm1, xmm1            ; (G0+G1)+(G2+G3)
    vsubss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if 1
; ----------------------------------------------------------------------------
; q4_batch_range(W rdi, (unused), out rdx, K rcx, r0 r8, r1 r9): batched
; prefill against a Q4_0 / Q4_K matrix (g_wq4), out + b * q8b_out_stride for
; token b < q8b_n. Without the VNNI kernels: q4b_avx2.
; ----------------------------------------------------------------------------
q4_batch_range:
    cmp     dword [rel g_wq4], 5
    je      mxf4_batch_range            ; MXFP4 rows (matmul_mx.inc)
%if Q8V && !Q4KF35
    cmp     dword [rel g_wq4], 3
    je      q6_batch_range              ; Q6_K rows (fast mode)
    ja      q6m_batch_range             ; 4: q|k Q4_K + v Q6_K (--fast-native)
%endif
%if Q8V
    cmp     dword [rel g_wq4], 2
    jne     .avx2
    cmp     dword [rel g_q8vnni], 0
    je      .avx2
    test    ecx, 255
    jnz     .avx2
    cmp     dword [rel g_q4kf_on], 0
    jne     q4kf_split                  ; --fast-prompt chunks: q4kf
    jmp     q4kv_batch_range            ; AVX-512 VNNI, the same bytes
.avx2:
%endif
.b0:
%ifdef QWEN35
    jmp     q4b_avx2
%elif Q8V
    jmp     q4b_any                     ; (q4kf on AVX2 where fast mode is on)
%else
    jmp     q4b_avx2                    ; no fast mode in this build
%endif
    times 139 - ($ - .b0) int3          ; the size of the tile loop it replaces
%endif

; Dispatch for matmul_q8_0_range when g_wq4 != 0: 1 = Q4_0, 2 = Q4_K
matmul_q4_dispatch:
    cmp     dword [rel g_wq4], 5
    je      mxf4_range                  ; 5 = MXFP4 (matmul_mx.inc)
    cmp     dword [rel g_wq4], 2
    je      matmul_q4k_range
%if Q8V && !Q4KF35
    jna     matmul_q4_0_range
    cmp     dword [rel g_q4f_on], 0     ; 3, 4 (--fast-native) while a prompt is
    je      .q6                         ; read (q8_prompt): the Q8_0 rows, as
    cmp     dword [rel g_q6nq8], 0      ; --fast-prompt reads them
    je      q8_range_rows
.q6:
    cmp     dword [rel g_wq4], 3
    je      q6v_any                     ; 3 = Q6_K (AVX-512 or AVX2)
    jmp     q6m_range                   ; 4 = q|k Q4_K + v Q6_K
%endif
    jmp     matmul_q4_0_range

%include "matmul_mx.inc"

%if 1 ; Qwen3.5 build: moe.inc; default build: gemma.inc (26B-A4B's experts)
; ----------------------------------------------------------------------------
; void q35_rows_xp(const void *W, const uint64 *xp, float *out, uint64 K,
;                  uint64 r0, uint64 r1)
; Rows [r0, r1) of W on the activations xp names: xp[0] int8 codes, xp[1]
; their block scales, xp[2] the block sums (Q4_K), xp[3] the weight type
; (0 Q8_0 rows with fp16 scales, 2 Q4_K): the 1-token rows of
; matmul_q8_0_range (AVX2, Q8_0) and matmul_q4k_range, whose bytes every
; other kernel of this file gives too. For moe.inc's jobs, where items of one
; job read different activations (each expert's h) or weight types (the
; shared expert): g_wq4 and q8_xq stay as they are. Thread-safe.
; Type 3: Q4_K rows on q4kf against its token 0 (q4kf_quant, q4kf_nf = 1:
; a prompt token the ARM engine reads in a chunk, fast mode); type 4:
; nothing (the rows are already in out).
; ----------------------------------------------------------------------------
global q35_rows_xp
q35_rows_xp:
%if Q4KF35
    cmp     dword [rsi + 24], 3
    je      q4kf_batch_range
    cmp     dword [rsi + 24], 4
    je      .none
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r11, [rsi]
    mov     rbp, [rsi + 8]
    mov     r13, [rsi + 16]
    cmp     dword [rsi + 24], 2
    je      q4k_range_body
    mov     rsi, r9
    sub     rsi, r8                     ; rows_left
    jle     .exit
    lea     rdx, [rdx + r8 * 4]
    vpbroadcastw ymm15, [rel q8_one16]
    mov     r15, rcx                    ; K
    mov     r13, rcx
    and     r13, -128                   ; K_128
    jmp     q8_range_rows.fast_fp16
.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.none:
    ret
%endif

%endif

%if 1
; Batched prefill (Qwen3 chunks; Qwen3.5 chunks through transformer.asm q35b)
; ----------------------------------------------------------------------------
; void matmul_q8_0_batch_range(const void *W, (unused), float *out,
;                              uint64 K, uint64 r0, uint64 r1)
; Batched prefill: for each weight row r in [r0, r1), for each token b in
; [0, q8b_n): out[b * q8b_out_stride + r * 4] = dot(W[r], xq_b).
; Row-outer / token-inner: each weight row is streamed from DRAM once and
; reused from L1 for the other tokens (DRAM traffic / q8b_n). Activations:
; q8b_xq + b * Q8B_XQ_STRIDE, q8b_xs + b * Q8B_XS_STRIDE.
; ----------------------------------------------------------------------------
matmul_q8_0_batch_range:
%if !AVX1
    cmp     dword [rel g_wq4], 0
    jne     q4_batch_range
%endif
q8_batch_rows:                          ; Q8_0 rows whatever g_wq4 (q6_batch_range)
%if Q8V
    cmp     dword [rel g_q8f_on], 0
    jne     q8f_batch_range
    cmp     dword [rel g_q8vnni], 0
    je      .avx2
    test    ecx, 127                    ; whole 128-byte groups only
    jnz     .avx2
    test    rcx, rcx
    jnz     q8v_batch_range
.avx2:
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rows_left
    jle     .bexit

    lea     rdx, [rdx + r8 * 4]         ; rdx = &out[token 0][r0]
%if AVX1
    vmovdqa xmm15, [rel q8_one16x8]     ; 8x int16(1)
%else
    vpbroadcastw ymm15, [rel q8_one16]
%endif
    mov     r15, rcx                    ; K
    mov     r13, rcx
    and     r13, -128                   ; K_128

%if AVX1
    cmp     dword [rel g_fp16_scales], 0
    jne     .bfast_fp16
%else
.bk0:
    jmp     q8b_avx2
    times 13 - ($ - .bk0) int3          ; the size of the test it replaces
%endif

    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; row_stride (fp32 scales)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
align 16
.brow_f32:
    lea     r12, [rax + r14]            ; next row
    lea     r8,  [rax + r15]            ; row scales
    lea     r11, [rel q8b_xq]
    lea     rbp, [rel q8b_xs]
    mov     rdi, rdx                    ; &out[0][r]
    xor     r10d, r10d                  ; b = 0
.btok_f32:
    ROWDOT_F32
    vmovss  [rdi], xmm0
    add     rdi, [rel q8b_out_stride]
    add     r11, Q8B_XQ_STRIDE
    add     rbp, Q8B_XS_STRIDE
    inc     r10
    cmp     r10, [rel q8b_n]
    jb      .btok_f32
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .brow_f32
    jmp     .bexit

.bfast_fp16:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; row_stride (fp16 scales)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
align 16
.brow_f16:
    lea     r12, [rax + r14]
    lea     r8,  [rax + r15]
    lea     r11, [rel q8b_xq]
    lea     rbp, [rel q8b_xs]
    mov     rdi, rdx
    xor     r10d, r10d
.btok_f16:
    ROWDOT_F16
    vmovss  [rdi], xmm0
    add     rdi, [rel q8b_out_stride]
    add     r11, Q8B_XQ_STRIDE
    add     rbp, Q8B_XS_STRIDE
    inc     r10
    cmp     r10, [rel q8b_n]
    jb      .btok_f16
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .brow_f16

.bexit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if Q8V
; ----------------------------------------------------------------------------
; AVX-512 VNNI batched kernel (q8v_batch_range), taken by
; matmul_q8_0_batch_range while g_q8vnni != 0 and K is a multiple of 128.
;
; Per (row, token) it runs ROWDOT's floating-point operations in ROWDOT's
; order, so every output has the bytes of the AVX2 kernel:
;   - the 8 int32 lane dots of a block (4 products each) are the same
;     integers: vpdpbusd of (w + 128) as u8 with x as s8, started from
;     xc = -128 * (sum of the 4 x bytes), is sum(w * x) per lane, exact.
;   - one zmm holds two blocks' 8 lanes, so zmm accumulator A of a group of
;     4 blocks is [acc0 | acc1] of ROWDOT and B is [acc2 | acc3]: the same
;     vcvtdq2ps, the same s = fl(sw * sx) (vmulps), the same vfmadd231ps per
;     lane, then ROWDOT's reduction ((acc0+acc1)+(acc2+acc3), two vhaddps,
;     the high half added last).
;   - vpsignb maps w = -128 with x < 0 to |x| * -128, not x * w. A tile that
;     holds a -128 weight byte is computed again with ROWDOT (q8v_fix).
; Each weight vector is loaded once for up to 4 tokens and each activation
; vector once per row (tiles of 2 rows x up to 4 tokens). Rows run in blocks
; of Q8V_RB, token groups inside a block, so a group's activations stay in
; L1 and a block's rows in L2.
; Activations: q8b_xq as for the AVX2 kernel; per token q8v_quant also writes
; q8v_xc (int32 per 4 bytes of x) and q8v_se (sx of the byte's block, f32
; per 4 bytes), both K bytes long at the same offset as the x byte.
; In: rdi = W, rdx = out, rcx = K, r8 = r0, r9 = r1 (matmul_q8_0_batch_range).
; ----------------------------------------------------------------------------
%define Q8V_STRIDE      (PREFILL_MAX_K + 64)
%define Q8F_BG_STRIDE   (PREFILL_MAX_K * 16)          ; per 16 tokens: K/32 blocks x 512 B
%define Q8F_SG_STRIDE   ((PREFILL_MAX_K / 32) * 64)  ; per 16 tokens: K/32 blocks x 64 B
%define Q8V_RB          32
%define Q8V_SCB         ((PREFILL_MAX_K / 32) * 4) ; one row's f32 block scales
%define Q8V_FRAME       (128 + 2 * Q8V_SCB + 8) ; locals, 2 rows of f32 scales; 16B aligned
%define Q8V_SW0         128
%define Q8V_SW1         (128 + Q8V_SCB)

; Q8V_SCALES wrow, dst, buf: dst = the row's fp32 block scales (in place for
; v1 files, else converted from fp16 into the frame buffer at rsp + buf).
; Clobbers rcx, rdx, r10, xmm0.
%macro Q8V_SCALES 3
    lea     %2, [%1 + r15]
    cmp     qword [rsp + 80], 0
    je      %%done
    lea     r10, [rsp + %3]
    mov     rdx, r15
    shr     rdx, 5                      ; K / 32 scales (a multiple of 4)
    xor     ecx, ecx
%%cv:
    vcvtph2ps xmm0, qword [%2 + rcx*2]
    vmovups [r10 + rcx*4], xmm0
    add     rcx, 4
    cmp     rcx, rdx
    jb      %%cv
    mov     %2, r10
%%done:
%endmacro

; Q8V_TILE R, T: R rows (1, 2) x T tokens (1 to 4) over the whole row.
; In: rax / rbx = weight rows, r8 / r9 = their fp32 scales, r11 = xq of the
; first token, r12 / r13 = its xc / se, r14 = out of (first token, first row),
; rbp = out stride, r15 = K, zmm31 = 0x80 bytes, k1 = 0xFF00.
; Accumulators zmm0..15 (token t, row r: i = r*T + t, A = zmm 2i, B = 2i+1),
; weights zmm16/17, row scales zmm18/19, products zmm20..27, scales zmm28/29,
; zmm30 = byte minimum of w + 128 (0: a -128 weight).
%macro Q8V_TILE 2
%assign %%n %1 * %2
%assign %%i 0
%rep 2 * %%n
    vpxord  zmm%[%%i], zmm%[%%i], zmm%[%%i]
%assign %%i %%i + 1
%endrep
    vpternlogd zmm30, zmm30, zmm30, 0xFF
    xor     ecx, ecx                    ; byte offset of the group of 4 blocks
    xor     edx, edx                    ; its scale offset (ecx / 8)
    mov     r10, [rsp + 88]
align 32
%%grp:
    prefetcht1 [rax + r10]              ; the next block's rows (Q8V_RB ahead)
    prefetcht1 [rax + r10 + 64]
%if %1 == 2
    prefetcht1 [rbx + r10]
    prefetcht1 [rbx + r10 + 64]
%endif
%assign %%p 0
%rep 2
    vpxord  zmm16, zmm31, [rax + rcx + %%p*64]
    vpminub zmm30, zmm30, zmm16
    vbroadcastss zmm18, [r8 + rdx + %%p*8]
    vbroadcastss zmm18{k1}, [r8 + rdx + %%p*8 + 4]
%if %1 == 2
    vpxord  zmm17, zmm31, [rbx + rcx + %%p*64]
    vpminub zmm30, zmm30, zmm17
    vbroadcastss zmm19, [r9 + rdx + %%p*8]
    vbroadcastss zmm19{k1}, [r9 + rdx + %%p*8 + 4]
%endif
%assign %%t 0
%rep %2
%assign %%zx 26 + (%%t & 1) * 2
%assign %%ze 27 + (%%t & 1) * 2
    vmovdqu8 zmm%[%%zx], [r11 + rcx + %%t*Q8B_XQ_STRIDE + %%p*64]
    vmovaps zmm%[%%ze], [r13 + rcx + %%t*Q8V_STRIDE + %%p*64]
%assign %%r 0
%rep %1
%assign %%i %%r * %2 + %%t
%assign %%zt 20 + (%%i & 3)
%assign %%zs 24 + (%%i & 1)
%assign %%zw 16 + %%r
%assign %%zc 18 + %%r
%assign %%za 2 * %%i + %%p
    vmovdqa32 zmm%[%%zt], [r12 + rcx + %%t*Q8V_STRIDE + %%p*64]
    vpdpbusd zmm%[%%zt], zmm%[%%zw], zmm%[%%zx]
    vcvtdq2ps zmm%[%%zt], zmm%[%%zt]
    vmulps  zmm%[%%zs], zmm%[%%zc], zmm%[%%ze]
    vfmadd231ps zmm%[%%za], zmm%[%%zt], zmm%[%%zs]
%assign %%r %%r + 1
%endrep
%assign %%t %%t + 1
%endrep
%assign %%p %%p + 1
%endrep
    add     rcx, 128
    add     rdx, 16
    add     r10, 128
    cmp     rcx, r15
    jb      %%grp

    ; ROWDOT's reduction per (row, token), then the stores
    mov     r10, r14
%assign %%t 0
%rep %2
%assign %%r 0
%rep %1
%assign %%i %%r * %2 + %%t
%assign %%a 2 * %%i
%assign %%b 2 * %%i + 1
    vextractf64x4 ymm28, zmm%[%%a], 1
    vextractf64x4 ymm29, zmm%[%%b], 1
    vaddps  ymm%[%%a], ymm%[%%a], ymm28 ; acc0 + acc1
    vaddps  ymm%[%%b], ymm%[%%b], ymm29 ; acc2 + acc3
    vaddps  ymm%[%%a], ymm%[%%a], ymm%[%%b]
    vhaddps ymm%[%%a], ymm%[%%a], ymm%[%%a]
    vhaddps ymm%[%%a], ymm%[%%a], ymm%[%%a]
    vextractf128 xmm%[%%b], ymm%[%%a], 1
    vaddss  xmm%[%%a], xmm%[%%a], xmm%[%%b]
    vmovss  [r10 + %%r*4], xmm%[%%a]
%assign %%r %%r + 1
%endrep
    add     r10, rbp
%assign %%t %%t + 1
%endrep

    vptestnmb k2, zmm30, zmm30
    kortestq k2, k2
    jz      %%ok
    push    rax
    mov     rdi, rax
    mov     rsi, [rsp + 8 + 48]         ; t0
    mov     rdx, r14
    mov     ecx, %2
    mov     r8, r15
    call    q8v_fix
%if %1 == 2
    mov     rdi, rbx
    mov     rsi, [rsp + 8 + 48]
    lea     rdx, [r14 + 4]
    mov     ecx, %2
    mov     r8, r15
    call    q8v_fix
%endif
    pop     rax
%%ok:
%endmacro

q8v_batch_range:
    cmp     dword [rel g_cpu_intel], 0
    jne     q8e_batch_range
    jmp     q8vr_batch_range

; q8vr_batch_range: q8v_batch_range off Intel (q8e_batch_range keeps its
; accumulators in the frame; Zen 4 stores 512 bits at half rate).
q8vr_batch_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, Q8V_FRAME
    ; [rsp + 0] W, [rsp + 8] out, [rsp + 16] row stride, [rsp + 24] r1,
    ; [rsp + 32] first row of the block, [rsp + 40] its end, [rsp + 48] t0,
    ; [rsp + 56] T, [rsp + 64] row, [rsp + 72] tokens, [rsp + 80] fp16 scales,
    ; [rsp + 88] Q8V_RB rows of bytes
    cmp     r9, r8
    jle     .exit
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rdx
    mov     [rsp + 24], r9
    mov     [rsp + 32], r8
    mov     r15, rcx                    ; K
    mov     eax, [rel g_fp16_scales]
    mov     [rsp + 80], rax
    mov     rax, rcx
    shr     rax, 3                      ; v1: K/32 fp32 scales
    cmp     qword [rsp + 80], 0
    je      .stride
    shr     rax, 1                      ; v2: K/32 fp16 scales
.stride:
    add     rax, rcx
    mov     [rsp + 16], rax
    imul    rax, rax, Q8V_RB
    mov     [rsp + 88], rax             ; prefetch distance: one row block
    mov     rax, [rel q8b_n]
    mov     [rsp + 72], rax
    mov     rbp, [rel q8b_out_stride]
    vpbroadcastb zmm31, [rel q8v_x80]
    mov     eax, 0xFF00
    kmovw   k1, eax

.rb_lp:
    mov     rax, [rsp + 32]
    cmp     rax, [rsp + 24]
    jae     .exit
    add     rax, Q8V_RB
    cmp     rax, [rsp + 24]
    cmova   rax, [rsp + 24]
    mov     [rsp + 40], rax
    mov     qword [rsp + 48], 0
.tg_lp:
    mov     rax, [rsp + 72]
    sub     rax, [rsp + 48]
    jbe     .tg_done
    cmp     rax, 4
    jbe     .tg_set
    mov     eax, 4
.tg_set:
    mov     [rsp + 56], rax
    mov     rax, [rsp + 32]
    mov     [rsp + 64], rax
.r_lp:
    mov     rax, [rsp + 64]
    cmp     rax, [rsp + 40]
    jae     .r_done
    mov     rcx, [rsp + 16]
    imul    rax, rcx
    add     rax, [rsp + 0]              ; first row
    lea     rbx, [rax + rcx]            ; second row
    mov     r14, [rsp + 48]
    imul    r14, rbp
    add     r14, [rsp + 8]
    mov     rcx, [rsp + 64]
    lea     r14, [r14 + rcx*4]          ; out of (t0, row)
    mov     rcx, [rsp + 48]
    imul    r11, rcx, Q8B_XQ_STRIDE
    lea     rdx, [rel q8b_xq]
    add     r11, rdx
    imul    r12, rcx, Q8V_STRIDE
    lea     rdx, [rel q8v_xc]
    add     r12, rdx
    imul    r13, rcx, Q8V_STRIDE
    lea     rdx, [rel q8v_se]
    add     r13, rdx
    mov     rdx, [rsp + 40]
    sub     rdx, [rsp + 64]
    cmp     rdx, 2
    jb      .one_row

    Q8V_SCALES rax, r8, Q8V_SW0
    Q8V_SCALES rbx, r9, Q8V_SW1
    mov     rcx, [rsp + 56]
    cmp     ecx, 4
    je      .r2t4
    cmp     ecx, 3
    je      .r2t3
    cmp     ecx, 2
    je      .r2t2
    Q8V_TILE 2, 1
    jmp     .two_done
.r2t2:
    Q8V_TILE 2, 2
    jmp     .two_done
.r2t3:
    Q8V_TILE 2, 3
    jmp     .two_done
.r2t4:
    Q8V_TILE 2, 4
.two_done:
    add     qword [rsp + 64], 2
    jmp     .r_lp

.one_row:
    Q8V_SCALES rax, r8, Q8V_SW0
    mov     rcx, [rsp + 56]
    cmp     ecx, 4
    je      .r1t4
    cmp     ecx, 3
    je      .r1t3
    cmp     ecx, 2
    je      .r1t2
    Q8V_TILE 1, 1
    jmp     .one_done
.r1t2:
    Q8V_TILE 1, 2
    jmp     .one_done
.r1t3:
    Q8V_TILE 1, 3
    jmp     .one_done
.r1t4:
    Q8V_TILE 1, 4
.one_done:
    inc     qword [rsp + 64]
    jmp     .r_lp

.r_done:
    mov     rax, [rsp + 56]
    add     [rsp + 48], rax
    jmp     .tg_lp
.tg_done:
    mov     rax, [rsp + 40]
    mov     [rsp + 32], rax
    jmp     .rb_lp

.exit:
    vzeroupper
    add     rsp, Q8V_FRAME
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q8v_fix(rdi = weight row, rsi = first token, rdx = its out, ecx = tokens,
; r8 = K): ROWDOT for those tokens (a tile with a -128 weight byte).
q8v_fix:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdx
    mov     r14, rcx
    mov     rax, rdi
    mov     r15, r8
    mov     r13, r8
    and     r13, -128
    lea     r8, [rax + r15]             ; row scales
    imul    r11, rsi, Q8B_XQ_STRIDE
    lea     rcx, [rel q8b_xq]
    add     r11, rcx
    imul    rbp, rsi, Q8B_XS_STRIDE
    lea     rcx, [rel q8b_xs]
    add     rbp, rcx
    vpbroadcastw ymm15, [rel q8_one16]
    cmp     dword [rel g_fp16_scales], 0
    jne     .f16
.f32:
    ROWDOT_F32
    vmovss  [r12], xmm0
    add     r12, [rel q8b_out_stride]
    add     r11, Q8B_XQ_STRIDE
    add     rbp, Q8B_XS_STRIDE
    dec     r14
    jnz     .f32
    jmp     .done
.f16:
    ROWDOT_F16
    vmovss  [r12], xmm0
    add     r12, [rel q8b_out_stride]
    add     r11, Q8B_XQ_STRIDE
    add     rbp, Q8B_XS_STRIDE
    dec     r14
    jnz     .f16
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q8v_prep(rdi = codes, rsi = block scales, rdx = xc, rcx = se, r8 = K):
; xc[j] = -128 * (sum of codes 4j .. 4j+3) (int32), se[j] = scale of the
; block of code 4j (f32), for the VNNI kernels.
q8v_prep:
    vpbroadcastb ymm2, [rel q8_one8]
    vpbroadcastw ymm3, [rel q8v_m128w]
    xor     eax, eax                    ; byte offset (32 per block)
    xor     r9d, r9d                    ; block
.blk:
    vpmaddubsw ymm0, ymm2, [rdi + rax]  ; pairs of codes
    vpmaddwd ymm0, ymm0, ymm3           ; -128 * (sum of 4 codes)
    vmovdqa [rdx + rax], ymm0
    vbroadcastss ymm1, [rsi + r9*4]
    vmovaps [rcx + rax], ymm1
    add     rax, 32
    inc     r9
    cmp     rax, r8
    jb      .blk
    vzeroupper
    ret

%ifndef Q8V_PFR
%define Q8V_PFR 4                       ; rows ahead that q8v_range prefetches
%endif
%ifndef Q8V_R4K
%define Q8V_R4K 2048                    ; K from which q8v_range takes 4-row passes
%endif
%ifndef Q8V_PFI
%define Q8V_PFI prefetcht0              ; its prefetch instruction
%endif

; q8v_quant1(x, K): quantize_x_q8_0 with g_q8vnni: the 1-token vector into
; q8_xq / q8_xs and its xc / se rows (q8v_xc1, q8v_se1) for q8v_range, and
; from K = Q8V_R4K its block sums of xc (q8v_cb1) for the 4-row passes.
q8v_quant1:
    push    rbx
    mov     rbx, rsi                    ; K
    lea     rdx, [rel q8_xq]
    lea     rcx, [rel q8_xs]
    lea     r8, [rel q8_xsum]
    call    quantize_x_q8_0_to
    lea     rdi, [rel q8_xq]
    lea     rsi, [rel q8_xs]
    lea     rdx, [rel q8v_xc1]
    lea     rcx, [rel q8v_se1]
    mov     r8, rbx
    call    q8v_prep
    cmp     rbx, Q8V_R4K
    jb      .done
    ; q8v_cb1[b] = the sum of block b's 8 xc dwords (exact int32)
    lea     rdi, [rel q8v_xc1]
    lea     rsi, [rel q8v_cb1]
    xor     eax, eax
    xor     ecx, ecx
.cb:
    vmovdqa ymm0, [rdi + rax]
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xB1
    vpaddd  xmm0, xmm0, xmm1
    vmovd   [rsi + rcx*4], xmm0
    add     rax, 32
    inc     ecx
    cmp     rax, rbx
    jb      .cb
    vzeroupper
.done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q8v_range: matmul_q8_0_range (one token) on AVX-512 VNNI, K a multiple of
; 128. Per row the operations of q8v_batch_range for one token, so ROWDOT's
; bytes; from K = Q8V_R4K four rows per pass share each activation load and
; one reduction of their block totals (Q8V_ROWS4), the rest two rows a pass
; (the last row of an odd range alone); the rows Q8V_PFR rows ahead are
; prefetched as the pass goes (c7i, 8 threads: 4 = 8 > 16 rows; prefetcht2
; and no prefetch slower; four-row passes below K = 2048 slower).
; In: rdi = W, rdx = out, rcx = K, r8 = r0, r9 = r1.
; ----------------------------------------------------------------------------
; Q8V_ROWS R: R (1, 2) rows at rax / rbx, fp32 scales r8 / r9, out r14.
; Uses r12 = q8_xq, r13 = q8v_xc1, r10 = q8v_se1, r11 = Q8V_PFR rows of bytes
; (prefetch distance), r15 = K; zmm31 = 0x80 bytes, k1 = 0xFF00.
%macro Q8V_ROWS 1
    ; A5 (docs/VERIFICATION.md "What exact means"), ROWDOT_A5's sequence per
    ; row: T_b exact in integer (vpdpbusd on w + 128 from the xc row, so a
    ; -128 weight is exact too), F[q] += float(T_b) * fl(ws_b * xs_b) for the
    ; group's 4 blocks, out = ((F0 + F1) + (F2 + F3)) + 0
%assign %%r 0
%rep %1
    vxorps  xmm%[%%r], xmm%[%%r], xmm%[%%r]
%assign %%r %%r + 1
%endrep
    xor     ecx, ecx
    xor     edx, edx
align 32
%%grp:
    lea     rsi, [rax + r11]
    prefetcht0 [rsi + rcx]
    prefetcht0 [rsi + rcx + 64]
%if %1 == 2
    lea     rsi, [rbx + r11]
    prefetcht0 [rsi + rcx]
    prefetcht0 [rsi + rcx + 64]
%endif
    vmovdqu8 zmm26, [r12 + rcx]
    vmovdqu8 zmm27, [r12 + rcx + 64]
    vmovdqa32 zmm24, [r13 + rcx]
    vmovdqa32 zmm25, [r13 + rcx + 64]
    vmovups xmm23, [r10 + rdx]          ; xs of the group's 4 blocks
%assign %%r 0
%rep %1
%if %%r == 0
    vpxord  zmm16, zmm31, [rax + rcx]
%else
    vpxord  zmm16, zmm31, [rbx + rcx]
%endif
    vmovdqa32 zmm18, zmm24
    vpdpbusd zmm18, zmm16, zmm26        ; blocks 0, 1: 8 lanes each
%if %%r == 0
    vpxord  zmm16, zmm31, [rax + rcx + 64]
%else
    vpxord  zmm16, zmm31, [rbx + rcx + 64]
%endif
    vmovdqa32 zmm19, zmm25
    vpdpbusd zmm19, zmm16, zmm27        ; blocks 2, 3
    vshufi32x4 zmm16, zmm18, zmm19, 0x88
    vshufi32x4 zmm18, zmm18, zmm19, 0xDD
    vpaddd  zmm16, zmm16, zmm18         ; 128-bit lane k: block k, 4 partial sums
    vpshufd zmm18, zmm16, 0x4E
    vpaddd  zmm16, zmm16, zmm18
    vpshufd zmm18, zmm16, 0xB1
    vpaddd  zmm16, zmm16, zmm18         ; every dword of lane k: T_k
    vpermd  zmm16, zmm30, zmm16         ; [T0 T1 T2 T3]
    vcvtdq2ps xmm16, xmm16
%if %%r == 0
    vmulps  xmm18, xmm23, [r8 + rdx]    ; fl(ws * xs)
%else
    vmulps  xmm18, xmm23, [r9 + rdx]
%endif
    vfmadd231ps xmm%[%%r], xmm16, xmm18
%assign %%r %%r + 1
%endrep
    add     rcx, 128
    add     rdx, 16
    cmp     rcx, r15
    jb      %%grp
    vxorps  xmm3, xmm3, xmm3
%assign %%r 0
%rep %1
    vhaddps xmm2, xmm%[%%r], xmm%[%%r]  ; F0+F1, F2+F3
    vhaddps xmm2, xmm2, xmm2            ; (F0+F1)+(F2+F3)
    vaddss  xmm2, xmm2, xmm3            ; + t (0: K a multiple of 128)
    vmovss  [r14 + %%r*4], xmm2
%assign %%r %%r + 1
%endrep
%endmacro

; Q8V_ROWS4 H: the 4 rows at rbp + i * [rsp + 0] (i = 0 .. 3), out r14; H = 0:
; fp32 block scales, H = 1: fp16, widened as each group reads them (the same
; fp32 values). Per row Q8V_ROWS's arithmetic (the same T_b, fl(ws_b * xs_b),
; F[q] fma order and final sums), but the integer block totals of the 4 rows
; are reduced together (one tree for 4 x 4 totals instead of one per row),
; and the float steps run once for the 16 (row, block) lanes of a zmm:
; F = zmm0, lane 4 r + q. Row pointers rax / rbx / rsi / rdi point at the
; rows' ends (= their scales), rcx runs from -K to 0. zmm28 = q8f_tr.
; The accumulators start at zero (zeroing idioms, no uop) and each block's
; xc sum (q8v_cb1) is added once to the 4 rows' reduced totals: the same
; integers as starting every row from a copy of the xc row, 8 zmm copies a
; group fewer. Granite Rapids (Xeon 6975P-C) executes those copies on the
; vector ports this loop is bound by: with them 4-row passes were 1-2%
; slower than 2-row passes there, without them 2-4% faster.
; Clobbers rax, rbx, rcx, rdx, rsi, rdi, r8, r9, r12 (restored to q8_xq).
%macro Q8V_ROWS4 1
    mov     r8, [rsp + 0]
    lea     rax, [rbp + r15]
    lea     rbx, [rax + r8]
    lea     rsi, [rbx + r8]
    lea     rdi, [rsi + r8]
    add     r12, r15
    lea     r9, [rel q8v_cb1]
    mov     rcx, r15
    neg     rcx
    xor     edx, edx
    vxorps  xmm0, xmm0, xmm0
align 32
%%grp:
    lea     r8, [rax + r11]
    Q8V_PFI [r8 + rcx]
    Q8V_PFI [r8 + rcx + 64]
    lea     r8, [rbx + r11]
    Q8V_PFI [r8 + rcx]
    Q8V_PFI [r8 + rcx + 64]
    lea     r8, [rsi + r11]
    Q8V_PFI [r8 + rcx]
    Q8V_PFI [r8 + rcx + 64]
    lea     r8, [rdi + r11]
    Q8V_PFI [r8 + rcx]
    Q8V_PFI [r8 + rcx + 64]
    vmovdqu8 zmm26, [r12 + rcx]
    vmovdqu8 zmm27, [r12 + rcx + 64]
%if %1
    vbroadcasti32x4 zmm24, [r9 + rdx*2]         ; xc sums of the group's 4 blocks, x4
%else
    vbroadcasti32x4 zmm24, [r9 + rdx]
%endif
%assign %%i 0
%rep 4
%assign %%a 8 + 2 * %%i
%assign %%b 9 + 2 * %%i
%if %%i == 0
%define %%R rax
%elif %%i == 1
%define %%R rbx
%elif %%i == 2
%define %%R rsi
%else
%define %%R rdi
%endif
    vpxord  zmm16, zmm31, [%%R + rcx]
    vpxord  zmm%[%%a], zmm%[%%a], zmm%[%%a]
    vpdpbusd zmm%[%%a], zmm16, zmm26    ; blocks 0, 1
    vpxord  zmm17, zmm31, [%%R + rcx + 64]
    vpxord  zmm%[%%b], zmm%[%%b], zmm%[%%b]
    vpdpbusd zmm%[%%b], zmm17, zmm27    ; blocks 2, 3
%undef %%R
%assign %%i %%i + 1
%endrep
%if %1
    vbroadcastf32x4 zmm23, [r10 + rdx*2]        ; xs of the group's 4 blocks, x4
    vmovq   xmm22, [rax + rdx]
    vpinsrq xmm22, xmm22, [rbx + rdx], 1
    vmovq   xmm21, [rsi + rdx]
    vpinsrq xmm21, xmm21, [rdi + rdx], 1
    vinserti32x4 ymm22, ymm22, xmm21, 1
    vcvtph2ps zmm22, ymm22                      ; ws, lane 4 r + q (exact widening)
%else
    vbroadcastf32x4 zmm23, [r10 + rdx]
    vmovups xmm22, [rax + rdx]
    vinsertf32x4 zmm22, zmm22, [rbx + rdx], 1
    vinsertf32x4 zmm22, zmm22, [rsi + rdx], 2
    vinsertf32x4 zmm22, zmm22, [rdi + rdx], 3
%endif
    vmulps  zmm22, zmm23, zmm22                 ; fl(ws * xs)
    ; row i: zmm(8+2i) = blocks 0, 1 (two 128-bit lanes each), zmm(9+2i) = 2, 3
%assign %%i 0
%rep 4
%assign %%a 8 + 2 * %%i
%assign %%b 9 + 2 * %%i
    vshufi32x4 zmm16, zmm%[%%a], zmm%[%%b], 0x88
    vshufi32x4 zmm%[%%a], zmm%[%%a], zmm%[%%b], 0xDD
    vpaddd  zmm%[%%a], zmm%[%%a], zmm16  ; lane k: block k, 4 partial sums
%assign %%i %%i + 1
%endrep
    vpunpckldq zmm16, zmm8, zmm10
    vpunpckhdq zmm8, zmm8, zmm10
    vpaddd  zmm8, zmm8, zmm16                   ; lane k: a02 b02 a13 b13
    vpunpckldq zmm16, zmm12, zmm14
    vpunpckhdq zmm12, zmm12, zmm14
    vpaddd  zmm12, zmm12, zmm16                 ; lane k: c02 d02 c13 d13
    vpunpcklqdq zmm16, zmm8, zmm12
    vpunpckhqdq zmm8, zmm8, zmm12
    vpaddd  zmm8, zmm8, zmm16                   ; lane k: T_k - cb_k of rows 0 .. 3
    vpermd  zmm8, zmm28, zmm8                   ; lane 4 r + q: T_q - cb_q of row r
    vpaddd  zmm8, zmm8, zmm24                   ; T_q
    vcvtdq2ps zmm8, zmm8
    vfmadd231ps zmm0, zmm8, zmm22
    add     rcx, 128
%if %1
    add     rdx, 8
%else
    add     rdx, 16
%endif
    test    rcx, rcx
    jnz     %%grp
    vxorps  xmm3, xmm3, xmm3
%assign %%r 0
%rep 4
%if %%r == 0
    vmovaps xmm1, xmm0
%else
    vextractf32x4 xmm1, zmm0, %%r
%endif
    vhaddps xmm2, xmm1, xmm1            ; F0+F1, F2+F3
    vhaddps xmm2, xmm2, xmm2            ; (F0+F1)+(F2+F3)
    vaddss  xmm2, xmm2, xmm3            ; + t (0: K a multiple of 128)
    vmovss  [r14 + %%r*4], xmm2
%assign %%r %%r + 1
%endrep
    sub     r12, r15
%endmacro

q8v_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, Q8V_FRAME
    ; [rsp + 0] row stride, [rsp + 8] rows left, [rsp + 80] fp16 scales
    ; (Q8V_SCALES), row scale buffers at Q8V_SW0 / Q8V_SW1
    mov     rax, r9
    sub     rax, r8
    jle     .exit
    mov     [rsp + 8], rax
    mov     r15, rcx                    ; K
    mov     eax, [rel g_fp16_scales]
    mov     [rsp + 80], rax
    mov     rax, rcx
    shr     rax, 3
    cmp     qword [rsp + 80], 0
    je      .stride
    shr     rax, 1
.stride:
    add     rax, rcx
    mov     [rsp + 0], rax
    imul    r11, rax, Q8V_PFR           ; prefetch distance (bytes)
    lea     r14, [rdx + r8 * 4]         ; out of the first row
    imul    r8, rax
    lea     rbp, [rdi + r8]             ; first row
    lea     r12, [rel q8_xq]
    lea     r13, [rel q8v_xc1]
    lea     r10, [rel q8_xs]
    vpbroadcastb zmm31, [rel q8v_x80]
    vmovdqu32 zmm30, [rel q8a5_perm]
    vmovdqu32 zmm28, [rel q8f_tr]
    cmp     r15, Q8V_R4K
    jb      .pass
    cmp     qword [rsp + 80], 0
    je      .pass4
    ; fp16 scales (v2 files, GGUF): Q8V_ROWS4 reads them in place
.pass4_h:
    cmp     qword [rsp + 8], 4
    jb      .pass
    Q8V_ROWS4 1
    add     r14, 16
    mov     rax, [rsp + 0]
    lea     rbp, [rbp + rax * 4]
    sub     qword [rsp + 8], 4
    jmp     .pass4_h
.pass4:
    cmp     qword [rsp + 8], 4
    jb      .pass
    Q8V_ROWS4 0
    add     r14, 16
    mov     rax, [rsp + 0]
    lea     rbp, [rbp + rax * 4]
    sub     qword [rsp + 8], 4
    jmp     .pass4
.pass:
    cmp     qword [rsp + 8], 2
    jb      .one
    mov     rax, rbp
    mov     rbx, rbp
    add     rbx, [rsp + 0]
    Q8V_SCALES rax, r8, Q8V_SW0
    Q8V_SCALES rbx, r9, Q8V_SW1
    lea     r10, [rel q8_xs]
    Q8V_ROWS 2
    add     r14, 8
    mov     rax, [rsp + 0]
    lea     rbp, [rbp + rax * 2]
    sub     qword [rsp + 8], 2
    jmp     .pass
.one:
    cmp     qword [rsp + 8], 0
    je      .exit
    mov     rax, rbp
    Q8V_SCALES rax, r8, Q8V_SW0
    lea     r10, [rel q8_xs]
    Q8V_ROWS 1
.exit:
    vzeroupper
    add     rsp, Q8V_FRAME
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q8v_fix1(rdi = weight row, rsi = out, rdx = K): ROWDOT of the 1-token
; vector (q8_xq / q8_xs) for a row in a pass with a -128 weight byte.
q8v_fix1:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rsi
    mov     rax, rdi
    mov     r15, rdx
    mov     r13, rdx
    and     r13, -128
    lea     r8, [rax + r15]
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    vpbroadcastw ymm15, [rel q8_one16]
    cmp     dword [rel g_fp16_scales], 0
    jne     .f16
    ROWDOT_F32
    jmp     .st
.f16:
    ROWDOT_F16
.st:
    vmovss  [r12], xmm0
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void q8v_quant(const float *x, uint64 K, uint64 b)
; quantize_x_q8_0_to into batch slot b (bb_quant); with g_q8vnni also the
; slot's q8v_xc / q8v_se rows for q8v_batch_range.
; ----------------------------------------------------------------------------
q8v_quant:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    rdi                         ; x (q4kf_quant)
    mov     r12, rsi                    ; K
    mov     r13, rdx                    ; b
    imul    rcx, rdx, Q8B_XS_STRIDE
    imul    rdx, rdx, Q8B_XQ_STRIDE
    lea     rax, [rel q8b_xq]
    add     rdx, rax
    lea     rax, [rel q8b_xs]
    add     rcx, rax
    mov     rbx, rdx                    ; codes
    mov     r14, rcx                    ; scales
    imul    r8, r13, Q8B_XS_STRIDE
    lea     rax, [rel q8b_xsum]
    add     r8, rax                     ; block sums (Q4_K)
    call    quantize_x_q8_0_to
    cmp     dword [rel g_q8vnni], 0
    je      .done
    imul    rcx, r13, Q8V_STRIDE
    lea     rdx, [rel q8v_xc]
    add     rdx, rcx                    ; xc row
    lea     rax, [rel q8v_se]
    add     rcx, rax                    ; se row
    mov     rdi, rbx
    mov     rsi, r14
    mov     r8, r12
    call    q8v_prep
    cmp     dword [rel g_q8f_on], 0
    je      .done
    cmp     dword [rel g_q8amx], 0
    je      .xcs
    cmp     r12, Q8F_AMX_MIN_K
    ja      .amx                        ; AMX reads this input (q8f_batch_range)
.xcs:
    imul    rdi, r13, Q8V_STRIDE
    lea     rax, [rel q8v_xc]
    add     rdi, rax                    ; xc row
    imul    rsi, r13, Q8B_XS_STRIDE
    lea     rax, [rel q8f_xcs]
    add     rsi, rax
    mov     rdx, r12
    call    q8f_xcs_prep                ; fast kernel without AMX: block xc totals
    jmp     .done
.amx:
    mov     rdi, r13
    mov     rsi, rbx
    mov     rdx, r14
    mov     rcx, r12
    call    q8f_amx_prep
.done:
    cmp     dword [rel g_q4kf_on], 0
    je      .ret
    cmp     r13, [rel q4kf_nf]
    jae     .ret
    mov     rdi, [rsp]
    mov     rsi, r12
    mov     rdx, r13
%ifdef QWEN35
    call    q4kf_quant                  ; --fast-prompt chunks: the q4kf inputs too
%else
    call    q4kf_quant_any              ; --fast-prompt chunks: the q4kf inputs too (VNNI or AVX2)
%endif
.ret:
    pop     rdi
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
%endif
%endif ; the batched kernels (Qwen3.5 builds too)

%ifndef QWEN35
%if Q8V
%include "matmul_fast.inc"
%include "matmul_q4kv.inc"
%include "matmul_q6k.inc"
%include "matmul_q4ka.inc"
%include "matmul_q8e.inc"
%include "matmul_q4kf.inc"
%include "matmul_q4kfa.inc"
%include "matmul_q4kf2.inc"
%endif

; Thread-pool entry: batched kernel while q8b_n != 0, else the 1-token kernel.
matmul_q8_0_range_any:
    cmp     qword [rel q8b_n], 0
    jne     matmul_q8_0_batch_range
    jmp     matmul_q8_0_range
; The same for a pool thread alone on its core: on Intel with AVX-512 VNNI
; its 1-token rows take q8v_range even when other threads of the pool share
; cores (g_q8v1_paired). The same bytes either way.
matmul_q8_0_range_any_lone:
    cmp     qword [rel q8b_n], 0
    jne     matmul_q8_0_batch_range
%if Q8V
    cmp     dword [rel g_wq4], 0
    jne     matmul_q8_0_range
    cmp     dword [rel g_q8vnni1], 0
    je      matmul_q8_0_range
    test    ecx, 127
    jz      q8v_k
%endif
    jmp     matmul_q8_0_range
%else
%if Q8V
%include "matmul_fast.inc"
%include "matmul_q4kv.inc"
%include "matmul_q4ka.inc"
%include "matmul_q8e.inc"
%endif
%if Q4KF35
%include "matmul_q4kf.inc"
%if Q8V
%include "matmul_q4kfa.inc"
%endif
%endif
matmul_q8_0_range_any:
matmul_q8_0_range_any_lone:
%if Q4KF35
    cmp     dword [rel q35_kf_on], 0
    jne     q4kf_batch_range            ; chunk tokens' Q4_K rows (q35_kf_prep, q35b)
%endif
    cmp     qword [rel q8b_n], 0
    jne     matmul_q8_0_batch_range     ; a Qwen3.5 prompt chunk (transformer.asm q35b)
    jmp     matmul_q8_0_range

%if Q4KF35
; ----------------------------------------------------------------------------
; void q35_kf_prep(const float *x, uint64 K): tp_matmul_q8_0, main thread,
; before the job. q35_kf_on = 1 and x quantized as q4kf's token 0 when the
; token is one the ARM engine reads in a prompt chunk (g_q35_kftok, set by
; transformer_prefill), fast mode reads the prompt (g_q35f_on), the CPU has
; AVX-512 VNNI, the matrix is Q4_K and no --no-q4k-batch; else 0 (exact).
; ----------------------------------------------------------------------------
q35_kf_prep:
    cmp     qword [rel q8b_n], 0
    jne     .keep                       ; a chunk: q35b set q35_kf_on and quantized
    xor     eax, eax
    cmp     dword [rel g_q35_kftok], 0
    je      .set
    cmp     dword [rel g_q35f_on], 0
    je      .set
    cmp     dword [rel g_q35vnni], 0
    je      .set
    cmp     dword [rel g_q4kf_off], 0
    jne     .set
    cmp     dword [rel g_wq4], 2
    jne     .set
    test    esi, 255
    jnz     .set
    cmp     rsi, PREFILL_MAX_K
    ja      .set
    mov     qword [rel q4kf_nf], 1
    xor     edx, edx                    ; token 0
    call    q4kf_quant
    mov     eax, 1
.set:
    mov     [rel q35_kf_on], eax
.keep:
    ret
%endif
%endif

%else
; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=0 (legacy): 4-row unrolled AVX2 + FMA Q8_0 x FP32 matmul
; (AVX1=1: the same structure through the isa.inc macros).
; Full FP32 activations (zero activation quantization noise).
; Auto-detects v1 FP32 scales vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    ; [rsp + 0]  = out_ptr
    ; [rsp + 8]  = rows_left (r1 - r0)
    ; [rsp + 16] = row_stride
    ; [rsp + 24] = stride4
    ; [rsp + 32] = base_w_cur
    ; [rsp + 40] = is_fp16 (0 or 1)

    mov     rax, r9
    sub     rax, r8                     ; rows_left = r1 - r0
    jle     .exit
    mov     [rsp + 8], rax

    mov     ebp, [rel g_fp16_scales]
    mov     [rsp + 40], rbp

    ; row_stride = K + (K >> (is_fp16 ? 4 : 3))
    mov     rbx, rcx
    test    ebp, ebp
    jnz     .stride_f16
    shr     rbx, 3
    jmp     .stride_done
.stride_f16:
    shr     rbx, 4
.stride_done:
    add     rbx, rcx
    mov     [rsp + 16], rbx
    lea     rax, [rbx * 4]
    mov     [rsp + 24], rax

    lea     rdx, [rdx + r8 * 4]
    mov     [rsp + 0], rdx

    mov     rax, r8
    imul    rax, rbx
    add     rdi, rax
    mov     [rsp + 32], rdi

    mov     r11, rsi                    ; x_ptr (float*)
    mov     r15, rcx                    ; K

.row4_lp:
    cmp     qword [rsp + 8], 4
    jb      .row1_check

    mov     rax, [rsp + 32]             ; w0
    mov     rbx, [rsp + 16]             ; row_stride
    lea     rcx, [rax + rbx]            ; w1
    lea     rdx, [rcx + rbx]            ; w2
    lea     rsi, [rdx + rbx]            ; w3

    lea     rdi, [rax + r15]            ; s0
    lea     r8,  [rcx + r15]            ; s1
    lea     r9,  [rdx + r15]            ; s2
    lea     r10, [rsi + r15]            ; s3

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3

    xor     r12d, r12d                  ; b_x = 0, 128, ...
    xor     r13d, r13d                  ; b_q = 0, 32,  ...
    xor     r14d, r14d                  ; b_idx = 0, 1, 2, ... (block index)
    mov     ebp, [rsp + 40]             ; is_fp16

.blk4_lp:
    vmovups ymm4, [r11 + r12]
    vmovups ymm5, [r11 + r12 + 32]
    vmovups ymm6, [r11 + r12 + 64]
    vmovups ymm7, [r11 + r12 + 96]

    ; --- Interleaved Rows 0 & 1 ---
    PMOVSXBD8 ymm8, xmm8, rax + r13, xmm9
    PMOVSXBD8 ymm12, xmm12, rcx + r13, xmm13
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    PMOVSXBD8 ymm9, xmm9, rax + r13 + 8, xmm10
    PMOVSXBD8 ymm13, xmm13, rcx + r13 + 8, xmm14
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    VFMADD231PS ymm8, ymm9, ymm5, ymm9
    VFMADD231PS ymm12, ymm13, ymm5, ymm13

    PMOVSXBD8 ymm10, xmm10, rax + r13 + 16, xmm11
    PMOVSXBD8 ymm14, xmm14, rcx + r13 + 16, xmm15
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    VFMADD231PS ymm8, ymm10, ymm6, ymm10
    VFMADD231PS ymm12, ymm14, ymm6, ymm14

    PMOVSXBD8 ymm11, xmm11, rax + r13 + 24, xmm9
    PMOVSXBD8 ymm15, xmm15, rcx + r13 + 24, xmm13
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    VFMADD231PS ymm8, ymm11, ymm7, ymm11
    VFMADD231PS ymm12, ymm15, ymm7, ymm15

    test    ebp, ebp
    jnz     .s01_f16
    vbroadcastss ymm9,  dword [rdi + r14*4]
    vbroadcastss ymm13, dword [r8 + r14*4]
    jmp     .s01_ok
.s01_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm9, ebx
    CVTPH2PS4 xmm9, xmm10
    VBROADCASTSS_R ymm9, xmm9
    movzx   ebx, word [r8 + r14*2]
    vmovd   xmm13, ebx
    CVTPH2PS4 xmm13, xmm14
    VBROADCASTSS_R ymm13, xmm13
.s01_ok:
    VFMADD231PS ymm0, ymm8, ymm9, ymm8
    VFMADD231PS ymm1, ymm12, ymm13, ymm12

    ; --- Interleaved Rows 2 & 3 ---
    PMOVSXBD8 ymm8, xmm8, rdx + r13, xmm9
    PMOVSXBD8 ymm12, xmm12, rsi + r13, xmm13
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    PMOVSXBD8 ymm9, xmm9, rdx + r13 + 8, xmm10
    PMOVSXBD8 ymm13, xmm13, rsi + r13 + 8, xmm14
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    VFMADD231PS ymm8, ymm9, ymm5, ymm9
    VFMADD231PS ymm12, ymm13, ymm5, ymm13

    PMOVSXBD8 ymm10, xmm10, rdx + r13 + 16, xmm11
    PMOVSXBD8 ymm14, xmm14, rsi + r13 + 16, xmm15
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    VFMADD231PS ymm8, ymm10, ymm6, ymm10
    VFMADD231PS ymm12, ymm14, ymm6, ymm14

    PMOVSXBD8 ymm11, xmm11, rdx + r13 + 24, xmm9
    PMOVSXBD8 ymm15, xmm15, rsi + r13 + 24, xmm13
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    VFMADD231PS ymm8, ymm11, ymm7, ymm11
    VFMADD231PS ymm12, ymm15, ymm7, ymm15

    test    ebp, ebp
    jnz     .s23_f16
    vbroadcastss ymm9,  dword [r9 + r14*4]
    vbroadcastss ymm13, dword [r10 + r14*4]
    jmp     .s23_ok
.s23_f16:
    movzx   ebx, word [r9 + r14*2]
    vmovd   xmm9, ebx
    CVTPH2PS4 xmm9, xmm10
    VBROADCASTSS_R ymm9, xmm9
    movzx   ebx, word [r10 + r14*2]
    vmovd   xmm13, ebx
    CVTPH2PS4 xmm13, xmm14
    VBROADCASTSS_R ymm13, xmm13
.s23_ok:
    VFMADD231PS ymm2, ymm8, ymm9, ymm8
    VFMADD231PS ymm3, ymm12, ymm13, ymm12

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk4_lp

    vhaddps ymm0, ymm0, ymm1
    vhaddps ymm2, ymm2, ymm3
    vhaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1

    mov     rax, [rsp + 0]
    vmovups [rax], xmm0
    add     rax, 16
    mov     [rsp + 0], rax

    mov     rax, [rsp + 24]
    add     [rsp + 32], rax
    sub     qword [rsp + 8], 4
    jmp     .row4_lp

.row1_check:
    cmp     qword [rsp + 8], 0
    je      .exit
.row1_lp:
    mov     rax, [rsp + 32]
    lea     rdi, [rax + r15]
    vxorps  ymm0, ymm0, ymm0
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r14d, r14d
    mov     ebp, [rsp + 40]
.blk1_lp:
    PMOVSXBD8 ymm8, xmm8, rax + r13, xmm12
    PMOVSXBD8 ymm9, xmm9, rax + r13 + 8, xmm12
    PMOVSXBD8 ymm10, xmm10, rax + r13 + 16, xmm12
    PMOVSXBD8 ymm11, xmm11, rax + r13 + 24, xmm12
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm11, ymm11
    vmulps    ymm8,  ymm8,  [r11 + r12]
    VFMADD231PS ymm8, ymm9, [r11 + r12 + 32], ymm9
    VFMADD231PS ymm8, ymm10, [r11 + r12 + 64], ymm10
    VFMADD231PS ymm8, ymm11, [r11 + r12 + 96], ymm11
    test    ebp, ebp
    jnz     .s1_f16
    vbroadcastss ymm12, dword [rdi + r14*4]
    jmp     .s1_ok
.s1_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm12, ebx
    CVTPH2PS4 xmm12, xmm13
    VBROADCASTSS_R ymm12, xmm12
.s1_ok:
    VFMADD231PS ymm0, ymm8, ymm12, ymm8

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk1_lp

    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    mov     rax, [rsp + 0]
    vmovss  [rax], xmm0
    add     rax, 4
    mov     [rsp + 0], rax
    mov     rax, [rsp + 16]
    add     [rsp + 32], rax
    dec     qword [rsp + 8]
    jnz     .row1_lp

.exit:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

%if FAST_Q8 == 0
matmul_q8_0_range_any:
matmul_q8_0_range_any_lone:
    jmp     matmul_q8_0_range
%endif

; ----------------------------------------------------------------------------
; float dot_f32_avx2(const float *a, const float *b, uint64 n) -> xmm0
; rdi = a, rsi = b, rdx = n (multiple of 32, e.g. head_dim = 128)
; ----------------------------------------------------------------------------
dot_f32_avx2:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .red
    vmovups ymm4, [rdi + rax]
    vmovups ymm5, [rdi + rax + 32]
    vmovups ymm6, [rdi + rax + 64]
    vmovups ymm7, [rdi + rax + 96]
    VFMADD231PS ymm0, ymm4, [rsi + rax], ymm4
    VFMADD231PS ymm1, ymm5, [rsi + rax + 32], ymm5
    VFMADD231PS ymm2, ymm6, [rsi + rax + 64], ymm6
    VFMADD231PS ymm3, ymm7, [rsi + rax + 96], ymm7
    add     rax, 128
    jmp     .lp
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void saxpy_f32_avx2(float *dst, const float *src, uint64 n, float alpha)
; rdi = dst, rsi = src, rdx = n (multiple of 32, e.g. head_dim = 128), xmm0 = alpha
; dst[i] += alpha * src[i]
; ----------------------------------------------------------------------------
saxpy_f32_avx2:
    VBROADCASTSS_R ymm0, xmm0
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .done
    vmovups ymm1, [rdi + rax]
    vmovups ymm2, [rdi + rax + 32]
    vmovups ymm3, [rdi + rax + 64]
    vmovups ymm4, [rdi + rax + 96]
    VFMADD231PS ymm1, ymm0, [rsi + rax], ymm5
    VFMADD231PS ymm2, ymm0, [rsi + rax + 32], ymm6
    VFMADD231PS ymm3, ymm0, [rsi + rax + 64], ymm7
    VFMADD231PS ymm4, ymm0, [rsi + rax + 96], ymm8
    vmovups [rdi + rax], ymm1
    vmovups [rdi + rax + 32], ymm2
    vmovups [rdi + rax + 64], ymm3
    vmovups [rdi + rax + 96], ymm4
    add     rax, 128
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; float dot_f32h_avx2(const float *a, const uint16 *b, uint64 n) -> xmm0
; void saxpy_f32h_avx2(float *dst, const uint16 *src, uint64 n, float alpha)
; dot_f32_avx2 and saxpy_f32_avx2 with b / src a row of 16-bit floats (the
; KV cache with --kv f16): each value is widened exactly to float32 and then
; goes through the same operations in the same order, so the result is the
; float32 routine's on the widened row.
; ----------------------------------------------------------------------------
dot_f32h_avx2:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    shl     rdx, 2
    xor     eax, eax
    xor     ecx, ecx
.lp:
    cmp     rax, rdx
    jae     .red
    vmovups ymm4, [rdi + rax]
    vmovups ymm5, [rdi + rax + 32]
    vmovups ymm6, [rdi + rax + 64]
    vmovups ymm7, [rdi + rax + 96]
    vcvtph2ps ymm8, [rsi + rcx]
    vcvtph2ps ymm9, [rsi + rcx + 16]
    vcvtph2ps ymm10, [rsi + rcx + 32]
    vcvtph2ps ymm11, [rsi + rcx + 48]
    VFMADD231PS ymm0, ymm4, ymm8, ymm4
    VFMADD231PS ymm1, ymm5, ymm9, ymm5
    VFMADD231PS ymm2, ymm6, ymm10, ymm6
    VFMADD231PS ymm3, ymm7, ymm11, ymm7
    add     rax, 128
    add     rcx, 64
    jmp     .lp
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

saxpy_f32h_avx2:
    VBROADCASTSS_R ymm0, xmm0
    shl     rdx, 2
    xor     eax, eax
    xor     ecx, ecx
.lp:
    cmp     rax, rdx
    jae     .done
    vmovups ymm1, [rdi + rax]
    vmovups ymm2, [rdi + rax + 32]
    vmovups ymm3, [rdi + rax + 64]
    vmovups ymm4, [rdi + rax + 96]
    vcvtph2ps ymm9, [rsi + rcx]
    vcvtph2ps ymm10, [rsi + rcx + 16]
    vcvtph2ps ymm11, [rsi + rcx + 32]
    vcvtph2ps ymm12, [rsi + rcx + 48]
    VFMADD231PS ymm1, ymm0, ymm9, ymm5
    VFMADD231PS ymm2, ymm0, ymm10, ymm6
    VFMADD231PS ymm3, ymm0, ymm11, ymm7
    VFMADD231PS ymm4, ymm0, ymm12, ymm8
    vmovups [rdi + rax], ymm1
    vmovups [rdi + rax + 32], ymm2
    vmovups [rdi + rax + 64], ymm3
    vmovups [rdi + rax + 96], ymm4
    add     rax, 128
    add     rcx, 64
    jmp     .lp
.done:
    ret

; ----------------------------------------------------------------------------
; void saxpy_f32q_avx2(float *dst, const int8 *row, uint64 n, float alpha)
; saxpy_f32_avx2 with src an 8-bit cached row (--kv
; q8: n int8, then a 16-bit scale per block of 32): each value is widened
; exactly to float32 (int8 * scale, a product float32 holds exactly) and
; goes through the same operations in the same order. Not in the AVX1 build
; (--kv q8 is refused there).
; ----------------------------------------------------------------------------
%if AVX1 == 0
saxpy_f32q_avx2:
    VBROADCASTSS_R ymm0, xmm0
    lea     rcx, [rsi + rdx]            ; the scales
    shr     rdx, 5
.lp:
    test    rdx, rdx
    jz      .done
    vmovups ymm1, [rdi]
    vmovups ymm2, [rdi + 32]
    vmovups ymm3, [rdi + 64]
    vmovups ymm4, [rdi + 96]
    vpbroadcastw xmm13, [rcx]
    vcvtph2ps ymm13, xmm13
    vpmovsxbd ymm9, [rsi]
    vpmovsxbd ymm10, [rsi + 8]
    vpmovsxbd ymm11, [rsi + 16]
    vpmovsxbd ymm12, [rsi + 24]
    vcvtdq2ps ymm9, ymm9
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm12, ymm12
    vmulps  ymm9, ymm9, ymm13
    vmulps  ymm10, ymm10, ymm13
    vmulps  ymm11, ymm11, ymm13
    vmulps  ymm12, ymm12, ymm13
    VFMADD231PS ymm1, ymm0, ymm9, ymm5
    VFMADD231PS ymm2, ymm0, ymm10, ymm6
    VFMADD231PS ymm3, ymm0, ymm11, ymm7
    VFMADD231PS ymm4, ymm0, ymm12, ymm8
    vmovups [rdi], ymm1
    vmovups [rdi + 32], ymm2
    vmovups [rdi + 64], ymm3
    vmovups [rdi + 96], ymm4
    add     rdi, 128
    add     rsi, 32
    add     rcx, 2
    dec     rdx
    jmp     .lp
.done:
    ret
%endif

; ----------------------------------------------------------------------------
; uint32 matmul_isa_init(uint64 mode)
; Where the CPU and the OS support AVX-512 VNNI (AVX512F/DQ/BW/VL +
; AVX512_VNNI, ZMM state in XCR0):
;   mode 0: the VNNI batched kernel (prompt chunks, batched decode) and the
;           VNNI 1-token Q4_K rows (q4k1v_body); the VNNI 1-token Q8_0 kernel
;           (decode) only on Intel CPUs, where it was measured faster than
;           the AVX2 one (Sapphire Rapids); on Zen 4 4-thread decode was
;           slower with it, so other CPUs keep AVX2 for Q8_0
;   mode 1: AVX2 only
;   mode 2: both VNNI kernels on any CPU that has them
; Returns bit 0: batched kernel on, bit 1: 1-token kernel on. Builds
; without the VNNI kernels return 0. The output bytes are the same either way.
; rsi = fast: 1 for fast mode (matmul_fast.inc): then bit 2 is set too, and
; bit 3 when the batched kernel uses AMX (mode 0 on a CPU with AMX-INT8 that
; the kernel lets this process use). Without AVX-512 VNNI, or with mode 1,
; fast mode is the AVX2 one: Q4_K prompt chunks on q4kf2 (matmul_q4kf2.inc,
; q4kf's bytes), Q6_K rows on q6v2, everything else on the exact AVX2
; kernels; it returns 4. Fast mode that cannot be had returns -1 and changes
; nothing.
; rsi = 2 (--fast-prompt): the same, but the fast kernels run only between
; q8_prompt(1) and q8_prompt(0), while a prompt is read.
; ----------------------------------------------------------------------------
matmul_isa_init:
    push    rbx
    xor     r8d, r8d
%if Q8V && !Q4KF35
    mov     r11d, esi                   ; fast
    mov     [rel g_q8freq], esi         ; (r11 does not survive q8f_amx_init's syscall)
    mov     r9d, edi                    ; mode
    cmp     r9d, 1
    je      .set
    xor     eax, eax
    cpuid
    xor     r10d, r10d                  ; GenuineIntel
    cmp     ebx, 'Genu'
    jne     .vendor
    cmp     edx, 'ineI'
    jne     .vendor
    cmp     ecx, 'ntel'
    jne     .vendor
    mov     r10d, 1
.vendor:
    mov     [rel g_cpu_intel], r10d
    cmp     eax, 7
    jb      .set
    mov     eax, 1
    cpuid
    test    ecx, 1 << 27                ; OSXSAVE
    jz      .set
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    mov     eax, ebx
    and     eax, 0xC0030000             ; AVX512F(16) DQ(17) BW(30) VL(31)
    cmp     eax, 0xC0030000
    jne     .set
    test    ecx, 1 << 11                ; AVX512_VNNI
    jz      .set
    xor     ecx, ecx
    xgetbv
    and     eax, 0xE6                   ; SSE, AVX, opmask, ZMM_Hi256, Hi16_ZMM
    cmp     eax, 0xE6
    jne     .set
    mov     r8d, 1
    cmp     r9d, 2
    je      .both
    test    r10d, r10d
    jz      .set
.both:
    mov     r8d, 3
.set:
    test    r8d, 1
    jnz     .a5
    test    r11d, r11d
    jz      .store
%ifdef QWEN35
    jmp     .nofast                     ; fast mode needs AVX-512 VNNI here
%else
    ; fast mode without AVX-512 VNNI (or --kernel avx2): Q4_K prompt chunks
    ; on q4kf2 (AVX2, the same bytes as q4kf), every other matmul exact's
    xor     eax, eax
    mov     [rel g_q8vnni], eax
    mov     [rel g_q8vnni1], eax
    mov     [rel g_q8f_on], eax
    mov     [rel g_q8prep1], eax
    mov     [rel g_q8amx], eax
    mov     [rel g_q4kv1], eax
    mov     [rel g_q8fast], r11d        ; 1 --fast, 2 --fast-prompt
    cmp     r11d, 1
    sete    al
    mov     [rel g_q4f_on], eax
    mov     dword [rel g_q4kf_ok], 1
    mov     eax, 4                      ; fast mode on
    jmp     .ret
%endif
.a5:
    or      r8d, 4                      ; Q8_0 on the VNNI/AMX A5 kernels, every mode
    cmp     r9d, 2
    je      .store                      ; --kernel vnni: no AMX
    call    q8f_amx_init
    test    eax, eax
    jz      .store
    or      r8d, 8
.store:
    mov     eax, r8d
    and     eax, 1
    mov     [rel g_q8vnni], eax
    mov     [rel g_q4kf_ok], eax
    mov     [rel g_q4kv1], eax          ; 1-token Q4_K rows: VNNI where the batched kernel is
    mov     eax, r8d
    shr     eax, 1
    and     eax, 1
    mov     [rel g_q8vnni1], eax
    xor     eax, eax
    test    r8d, 4
    cmovnz  eax, [rel g_q8freq]         ; 1 --fast, 2 --fast-prompt
    mov     [rel g_q8fast], eax
    xor     ecx, ecx
    cmp     eax, 1
    sete    cl
    mov     [rel g_q4f_on], ecx         ; Q4_K chunks fast: --fast; --fast-prompt: q8_prompt
    mov     ecx, r8d
    shr     ecx, 2
    and     ecx, 1
    mov     [rel g_q8f_on], ecx         ; Q8_0 on the A5 VNNI/AMX kernels (exact)
    mov     eax, r8d
    shr     eax, 1
    and     eax, 1
    mov     [rel g_q8prep1], eax        ; q8v_range reads q8v_xc1 (g_q8vnni1)
    mov     eax, r8d
    shr     eax, 3
    and     eax, 1
    mov     [rel g_q8amx], eax
    mov     eax, r8d
    jmp     .ret
.nofast:
    mov     eax, -1
    jmp     .ret
%endif
%if Q4KF35
    ; the Qwen3.5 build: AVX-512 VNNI (F, DQ, BW, VL, VNNI, ZMM state) for
    ; q4kf; rsi = fast as above (1 --fast, 2 --fast-prompt). Without it every
    ; mode reads Q4_K matrices with the exact kernels.
    mov     r11d, esi
%if Q8V
    mov     dword [rel g_q4kv1], 0
%endif
    cmp     edi, 1
    je      .q35n                       ; --kernel avx2
    xor     eax, eax
    cpuid
    cmp     eax, 7
    jb      .q35n
    mov     eax, 1
    cpuid
    test    ecx, 1 << 27                ; OSXSAVE
    jz      .q35n
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    mov     eax, ebx
    and     eax, 0xC0030000
    cmp     eax, 0xC0030000
    jne     .q35n
    test    ecx, 1 << 11
    jz      .q35n
    xor     ecx, ecx
    xgetbv
    and     eax, 0xE6
    cmp     eax, 0xE6
    jne     .q35n
    mov     dword [rel g_q35vnni], 1
    mov     [rel g_q35fast], r11d
%if Q8V
    ; prompt chunks (q35b): Q8_0 rows on q8f_batch_range (AMX where the CPU
    ; has AMX-INT8 and --kernel vnni is not given, else VNNI), Q4_K rows of
    ; exact chunks on q4kv_batch_range: exact arithmetic, the same bytes
    mov     [rel g_q8freq], r11d
    push    r11
    push    rdi
    xor     eax, eax
    cpuid
    xor     r10d, r10d
    cmp     ebx, 'Genu'
    jne     .q35v
    cmp     edx, 'ineI'
    jne     .q35v
    cmp     ecx, 'ntel'
    jne     .q35v
    mov     r10d, 1
.q35v:
    mov     [rel g_cpu_intel], r10d
    mov     dword [rel g_q8vnni], 1
    mov     dword [rel g_q8f_on], 1
    mov     dword [rel g_q4kv1], 1      ; 1-token Q4_K rows on q4k1v_body
    ; decode: the 1-token Q8_0 rows on q8v_range on Intel or with --kernel
    ; vnni, as in the other builds (the same bytes as the AVX2 rows)
    mov     eax, r10d
    cmp     dword [rsp], 2
    jne     .q35k1
    mov     eax, 1
.q35k1:
    mov     [rel g_q8vnni1], eax
    mov     [rel g_q8prep1], eax
    pop     rdi
    cmp     edi, 2
    je      .q35na                      ; --kernel vnni: no AMX
    call    q8f_amx_init
    mov     [rel g_q8amx], eax
.q35na:
    pop     r11
%endif
    xor     ecx, ecx
    cmp     r11d, 1
    sete    cl
    mov     [rel g_q35f_on], ecx        ; --fast: on; --fast-prompt: q8_prompt
.q35n:
%endif
    mov     eax, r8d
.ret:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; matmul_kernel_name() -> rax = the name of the matmul kernels matmul_isa_init
; chose, for the cpu line and the statistics line (docs/USAGE.md "The cpu
; line"): avx2; vnni (AVX-512 VNNI for prompt chunks and one token); vnni-avx2
; (VNNI chunks, AVX2 for one token's Q8_0 rows: not Intel, no --kernel vnni;
; its Q4_K rows take q4k1v_body up to 2 pool threads per L3 domain); amx-vnni,
; amx-avx2 (AMX-INT8 for chunks). Builds without the choice: avx2, avx (AVX1),
; f32 (FAST_Q8=0), with edx = 1 (else 0). Leaf; clobbers rcx, rdx.
; ----------------------------------------------------------------------------
matmul_kernel_name:
%if Q8V
    xor     edx, edx
    lea     rax, [rel kn_s_avx2]
    cmp     dword [rel g_q8vnni], 0
    je      .r
    mov     ecx, [rel g_q8vnni1]
    cmp     dword [rel g_q8amx], 0
    jne     .amx
    lea     rax, [rel kn_s_vnni_avx2]
    test    ecx, ecx
    jz      .r
    lea     rax, [rel kn_s_vnni]
    ret
.amx:
    lea     rax, [rel kn_s_amx_avx2]
    test    ecx, ecx
    jz      .r
    lea     rax, [rel kn_s_amx_vnni]
.r:
    ret
%else
    mov     edx, 1
%if AVX1
    lea     rax, [rel kn_s_avx]
%elif FAST_Q8
    lea     rax, [rel kn_s_avx2]
%else
    lea     rax, [rel kn_s_f32]
%endif
    ret
%endif

section .rodata
kn_s_avx2:      db "avx2", 0             ; matmul_kernel_name
kn_s_avx:       db "avx", 0
kn_s_f32:       db "f32", 0
kn_s_vnni:      db "vnni", 0
kn_s_vnni_avx2: db "vnni-avx2", 0
kn_s_amx_vnni:  db "amx-vnni", 0
kn_s_amx_avx2:  db "amx-avx2", 0
section .text

; ----------------------------------------------------------------------------
; uint32 q8_prompt(uint32 on): with --fast-prompt, on = 1 puts the Q8_0
; matmuls on the fast kernels (a prompt is being read), 0 back on the exact
; ones. Returns the previous state; does nothing in other modes and builds.
; Call it from the main thread between pool jobs.
; ----------------------------------------------------------------------------
q8_prompt:
    xor     eax, eax
%if Q8V
    cmp     dword [rel g_q8fast], 2
    jne     .ret
    mov     eax, [rel g_q4f_on]
    mov     [rel g_q4f_on], edi
.ret:
%endif
%if Q4KF35
    cmp     dword [rel g_q35fast], 2
    jne     .ret35
    mov     eax, [rel g_q35f_on]
    mov     [rel g_q35f_on], edi
.ret35:
%endif
    ret

%if FAST_Q8
%if !AVX1
section Q8X_TEXT
%if Q8V
%include "matmul_q4k1v.inc"
%endif
; q8b_avx2: matmul_q8_0_batch_range's AVX2 rows (Q8B_ROWS), entered with its
; registers set up and leaving through its exit
q8b_avx2:
    mov     r14, rcx
    shr     r14, 3
    cmp     dword [rel g_fp16_scales], 0
    jne     .h
    add     r14, rcx                    ; row_stride (fp32 scales)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
    Q8B_ROWS 0
    jmp     q8_batch_rows.bexit
.h:
    shr     r14, 1
    add     r14, rcx                    ; row_stride (fp16 scales)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
    Q8B_ROWS 1
    jmp     q8_batch_rows.bexit
%endif
%if Q8V
; ----------------------------------------------------------------------------
; q8v_k: q8v_range, except that on Granite Rapids (Intel family 6, model
; 0xAD or 0xAE) rows below K = Q8V_R4K take the AVX2 rows (q8_range_rows):
; q8v_range reads those two a pass, slower there than the AVX2 rows (Xeon
; 6975P-C, Qwen3-0.6B Q8_0 decode, mostly K = 1024); from K = Q8V_R4K its
; four-row passes are the faster ones. The same bytes either way.
; g_q8v2_avx2: 0 not known yet, 1 no, 2 yes (cpuid on the first call).
; ----------------------------------------------------------------------------
q8v_k:
    cmp     ecx, Q8V_R4K
    jae     q8v_range
    mov     eax, [rel g_q8v2_avx2]
    test    eax, eax
    jnz     .known
    push    rbx
    push    rcx
    push    rdx
    xor     eax, eax
    cpuid
    xor     r10d, r10d
    cmp     ebx, 'Genu'
    jne     .set
    cmp     edx, 'ineI'
    jne     .set
    cmp     ecx, 'ntel'
    jne     .set
    mov     eax, 1
    cpuid
    mov     ecx, eax
    shr     ecx, 8
    and     ecx, 0xF
    cmp     ecx, 6                      ; family 6
    jne     .set
    mov     ecx, eax
    shr     ecx, 4
    and     ecx, 0xF
    shr     eax, 12
    and     eax, 0xF0
    or      ecx, eax                    ; extended model << 4 | model
    cmp     ecx, 0xAD
    je      .gnr
    cmp     ecx, 0xAE
    jne     .set
.gnr:
    mov     r10d, 1
.set:
    lea     eax, [r10 + 1]
    mov     [rel g_q8v2_avx2], eax
    pop     rdx
    pop     rcx
    pop     rbx
.known:
    cmp     eax, 2
    je      q8_range_rows.a5rows
    jmp     q8v_range
%endif

%if !AVX1
; ----------------------------------------------------------------------------
; q4b_avx2: q4_batch_range without the VNNI kernels. Rows in tiles of
; Q4B_TILE; per tile the tokens two at a time (q4kb2_rows, q40b2_rows: the
; 1-token rows of matmul_q4k_range / matmul_q4_0_range for both tokens,
; sharing each load of the codes, their nibbles and the Q4_K scales), an odd
; last token on the 1-token rows (matmul_q4*_range_b). Each token's
; operations and their order are the 1-token kernel's: the same bytes.
; ----------------------------------------------------------------------------
%ifndef Q4B_TILE
%define Q4B_TILE 16
%endif
q4b_avx2:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     rbx, rdi                    ; W
    mov     rbp, rdx                    ; out (token 0)
    mov     r12, rcx                    ; K
    mov     r13, r8                     ; tile start
    mov     r14, r9                     ; r1
    xor     eax, eax                    ; first token: 0, or q4kf_nf where q4kf2
%if Q8V                                 ; read the tokens before it (q4kf2_split)
    cmp     dword [rel g_q4kf_on], 0
    je      .t0
    cmp     dword [rel g_wq4], 2
    jne     .t0
    cmp     dword [rel g_q8vnni], 0
    jne     .t0
    test    ecx, 255
    jnz     .t0
    mov     rax, [rel q4kf_nf]
.t0:
%endif
    mov     [rsp + 8], rax
.tile:
    cmp     r13, r14
    jae     .done
    lea     r15, [r13 + Q4B_TILE]
    cmp     r15, r14
    cmova   r15, r14                    ; tile end
    mov     rax, [rsp + 8]
    mov     [rsp], rax                  ; token
.tok:
    mov     rsi, [rsp]
    cmp     rsi, [rel q8b_n]
    jae     .next
    mov     rdx, rsi
    imul    rdx, [rel q8b_out_stride]
    add     rdx, rbp
    mov     rdi, rbx
    mov     rcx, r12
    mov     r8, r13
    mov     r9, r15
    lea     rax, [rsi + 2]
    cmp     rax, [rel q8b_n]
    ja      .one
    cmp     dword [rel g_wq4], 2
    je      .k2
    call    q40b2_rows
    jmp     .tok2
.k2:
    call    q4kb2_rows
.tok2:
    add     qword [rsp], 2
    jmp     .tok
.one:
    cmp     dword [rel g_wq4], 2
    je      .k1
    call    matmul_q4_0_range_b
    jmp     .next
.k1:
    call    matmul_q4k_range_b
.next:
    mov     r13, r15
    jmp     .tile
.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Q4KB2_GROUP: Q4KA5_GROUP %1, %2 for the token at r11 (lanes ymm%3, ymm%4)
; and the next slot (ymm%5, ymm%6) on one load of the codes
%macro Q4KB2_GROUP 6
    vmovdqu    ymm6, [rax + r10 + %1]
    vpsrlw     ymm7, ymm6, 4
    vpand      ymm6, ymm6, ymm14
    vpand      ymm7, ymm7, ymm14
    vpmaddubsw ymm%3, ymm6, [r11 + rbx + %2]
    vpmaddubsw ymm%4, ymm7, [r11 + rbx + %2 + 32]
    vpmaddubsw ymm%5, ymm6, [r11 + rbx + Q8B_XQ_STRIDE + %2]
    vpmaddubsw ymm%6, ymm7, [r11 + rbx + Q8B_XQ_STRIDE + %2 + 32]
    vpmaddwd   ymm%3, ymm%3, ymm15
    vpmaddwd   ymm%4, ymm%4, ymm15
    vpmaddwd   ymm%5, ymm%5, ymm15
    vpmaddwd   ymm%6, ymm%6, ymm15
%endmacro

; A5_T4 of both tokens, their first two blocks' lanes already paired in
; ymm0 / ymm2, the other two in ymm1, ymm8 / ymm3, ymm9 -> xmm0 / xmm2
%macro Q4B2_T4 0
    vphaddd ymm1, ymm1, ymm8
    vphaddd ymm3, ymm3, ymm9
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vcvtdq2ps xmm0, xmm0
    vextracti128 xmm3, ymm2, 1
    vpaddd  xmm2, xmm2, xmm3
    vcvtdq2ps xmm2, xmm2
%endmacro

; q4kb2_rows(W rdi, out rdx, K rcx, r0 r8, r1 r9, token rsi): rows [r0, r1)
; of matmul_q4k_range for batch slots rsi (out) and rsi + 1 (out +
; q8b_out_stride)
q4kb2_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    imul    r13, rsi, Q8B_XS_STRIDE
    imul    r11, rsi, Q8B_XQ_STRIDE
    lea     rax, [rel q8b_xq]
    add     r11, rax
    lea     rbp, [rel q8b_xs]
    add     rbp, r13
    lea     rax, [rel q8b_xsum]
    add     r13, rax
    mov     rsi, r9
    sub     rsi, r8                     ; rows_left
    jle     .exit
    lea     rdx, [rdx + r8 * 4]
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
    mov     r15, rcx                    ; K
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    add     r14, rax                    ; row_stride = K/2 + K/16
    mov     rcx, rax                    ; K/2 = header area offset
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; w_cur

align 16
.row:
    lea     r12, [rax + r14]            ; w_next
    lea     r8,  [rax + rcx]            ; super-block headers
    vxorps  xmm4, xmm4, xmm4            ; F0..F3, first token
    vxorps  xmm5, xmm5, xmm5            ; F0..F3, second token
    vxorps  xmm10, xmm10, xmm10         ; G0..G3, first token
    vxorps  xmm11, xmm11, xmm11         ; G0..G3, second token
    xor     ebx, ebx                    ; activation offset: 0, 256, ...
    xor     r10d, r10d                  ; packed offset: 0, 128, ...
    xor     r9d, r9d                    ; header offset: 0, 16, ...
    xor     edi, edi                    ; xs / xsum offset: 0, 32, ...

align 16
.sb:
    Q8_PREFETCH [r8 + r10]
    Q8_PREFETCH [r8 + r10 + 64]
    vmovd      xmm0, dword [r8 + r9]            ; d, dmin (fp16)
    vcvtph2ps  xmm0, xmm0
    vpmovzxbd  ymm1, qword [r8 + r9 + 4]        ; 8 x (sc_lo | m_lo << 4)
    vpbroadcastd ymm2, dword [r8 + r9 + 12]     ; high bits
    vpsrlvd    ymm3, ymm2, [rel q4k_sh_sc]
    vpsrlvd    ymm2, ymm2, [rel q4k_sh_m]
    vpand      ymm3, ymm3, [rel q4k_dw3]
    vpand      ymm2, ymm2, [rel q4k_dw3]
    vpslld     ymm3, ymm3, 4
    vpslld     ymm2, ymm2, 4
    vpand      ymm6, ymm1, ymm14                ; sc_lo
    vpsrld     ymm7, ymm1, 4                    ; m_lo
    vpor       ymm6, ymm6, ymm3                 ; sc_j (0..63)
    vpor       ymm7, ymm7, ymm2                 ; m_j  (0..63)
    vcvtdq2ps  ymm6, ymm6
    vcvtdq2ps  ymm7, ymm7
    vbroadcastss ymm8, xmm0                     ; d
    vmovshdup  xmm9, xmm0
    vbroadcastss ymm9, xmm9                     ; dmin
    vmulps     ymm6, ymm6, ymm8
    vmulps     ymm12, ymm6, [rbp + rdi]         ; S_j, first token
    vmulps     ymm13, ymm6, [rbp + rdi + Q8B_XS_STRIDE]  ; second token
    vmulps     ymm7, ymm7, ymm9                 ; M_j = fl(m_j*dmin)
    vfmadd231ps xmm10, xmm7, [r13 + rdi]        ; G += M_j * xsum_j, j = 0..3
    vfmadd231ps xmm11, xmm7, [r13 + rdi + Q8B_XS_STRIDE]
    vextractf128 xmm7, ymm7, 1
    vfmadd231ps xmm10, xmm7, [r13 + rdi + 16]   ; j = 4..7
    vfmadd231ps xmm11, xmm7, [r13 + rdi + Q8B_XS_STRIDE + 16]

    Q4KB2_GROUP 0,  0,   0, 1, 2, 3
    vphaddd    ymm0, ymm0, ymm1
    vphaddd    ymm2, ymm2, ymm3
    Q4KB2_GROUP 32, 64,  1, 8, 3, 9
    Q4B2_T4                                     ; T0..T3
    vfmadd231ps xmm4, xmm0, xmm12
    vfmadd231ps xmm5, xmm2, xmm13
    Q4KB2_GROUP 64, 128, 0, 1, 2, 3
    vphaddd    ymm0, ymm0, ymm1
    vphaddd    ymm2, ymm2, ymm3
    Q4KB2_GROUP 96, 192, 1, 8, 3, 9
    Q4B2_T4                                     ; T4..T7
    vextractf128 xmm1, ymm12, 1
    vfmadd231ps xmm4, xmm0, xmm1
    vextractf128 xmm3, ymm13, 1
    vfmadd231ps xmm5, xmm2, xmm3

    add     rbx, 256
    add     r10, 128
    add     r9, 16
    add     rdi, 32
    cmp     rbx, r15
    jb      .sb

    vhaddps xmm0, xmm4, xmm4
    vhaddps xmm0, xmm0, xmm0            ; (F0+F1)+(F2+F3)
    vhaddps xmm1, xmm10, xmm10
    vhaddps xmm1, xmm1, xmm1            ; (G0+G1)+(G2+G3)
    vsubss  xmm0, xmm0, xmm1
    vhaddps xmm2, xmm5, xmm5
    vhaddps xmm2, xmm2, xmm2
    vhaddps xmm3, xmm11, xmm11
    vhaddps xmm3, xmm3, xmm3
    vsubss  xmm2, xmm2, xmm3
    mov     rbx, [rel q8b_out_stride]
    vmovss  [rdx], xmm0
    vmovss  [rdx + rbx], xmm2
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ymm%1 = Q4-A5 lanes of signed codes ymm%2 against the activations at [%3]
; (Q4A5_GROUP's operations for one block). Clobbers ymm8.
%macro Q40B2_X 3
    vmovdqa    ymm8, [%3]
    vpabsb     ymm%1, ymm8
    vpsignb    ymm8, ymm%2, ymm8
    vpmaddubsw ymm%1, ymm%1, ymm8
    vpmaddwd   ymm%1, ymm%1, ymm15
%endmacro
; Q40B2_GROUP: Q4A5_GROUP %1, %2 for the token at r11 (lanes ymm%3, ymm%4)
; and the next slot (ymm%5, ymm%6) on one load of the codes
%macro Q40B2_GROUP 6
    vmovdqu    ymm6, [rax + %1]
    vpsrlw     ymm7, ymm6, 4
    vpand      ymm6, ymm6, ymm14        ; low nibbles : weights +0 .. +31
    vpand      ymm7, ymm7, ymm14        ; high nibbles: weights +32 .. +63
    vpsubb     ymm6, ymm6, ymm13        ; -> signed [-8, 7]
    vpsubb     ymm7, ymm7, ymm13
    Q40B2_X    %3, 6, r11 + %2
    Q40B2_X    %4, 7, r11 + %2 + 32
    Q40B2_X    %5, 6, r11 + Q8B_XQ_STRIDE + %2
    Q40B2_X    %6, 7, r11 + Q8B_XQ_STRIDE + %2 + 32
%endmacro
; Q4A5_T %1, %2 into t = xmm%4, the activation scales %3 bytes after rbp's
%macro Q40B2_T 4
    vextracti128 xmm8, ymm%1, 1
    vpaddd  xmm8, xmm8, xmm%1
    vpshufd xmm9, xmm8, 0x4E
    vpaddd  xmm8, xmm8, xmm9
    vpshufd xmm9, xmm8, 0xB1
    vpaddd  xmm8, xmm8, xmm9
    vcvtdq2ps xmm8, xmm8
    vpbroadcastw xmm9, word [r8 + r9*2 + 2*%2]
    vcvtph2ps xmm9, xmm9
    vmulss  xmm9, xmm9, [rbp + r9*4 + 4*%2 + %3]
    vfmadd231ss xmm%4, xmm8, xmm9
%endmacro

; q40b2_rows(W rdi, out rdx, K rcx, r0 r8, r1 r9, token rsi): rows [r0, r1)
; of matmul_q4_0_range for batch slots rsi (out) and rsi + 1 (out +
; q8b_out_stride)
q40b2_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    imul    rbp, rsi, Q8B_XS_STRIDE
    imul    r11, rsi, Q8B_XQ_STRIDE
    lea     rax, [rel q8b_xq]
    add     r11, rax
    lea     rax, [rel q8b_xs]
    add     rbp, rax
    mov     rsi, r9
    sub     rsi, r8                     ; rows_left
    jle     .exit
    lea     rdx, [rdx + r8 * 4]
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
    vpbroadcastb ymm13, [rel q4_eight]
    mov     r15, rcx                    ; K
    mov     r13, rcx
    and     r13, -128                   ; K_128
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    add     r14, rax                    ; row_stride = K/2 + K/16
    mov     rcx, rax                    ; K/2 (scales start inside a row)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; w_cur

align 16
.row:
    lea     r12, [rax + r14]            ; w_next
    lea     r8,  [rax + rcx]            ; s_cur (fp16)
    vxorps  xmm4, xmm4, xmm4            ; F0..F3, first token
    vxorps  xmm5, xmm5, xmm5            ; F0..F3, second token
    vxorps  xmm10, xmm10, xmm10         ; t, first token
    vxorps  xmm11, xmm11, xmm11         ; t, second token
    xor     ebx, ebx                    ; activation offset: 0, 128, ...
    xor     r9d, r9d                    ; block index
    xor     r10d, r10d                  ; packed offset: 0, 64, ...
    test    r13, r13
    jz      .tail

align 16
.blk4:
    Q8_PREFETCH [r8 + r10]
    Q40B2_GROUP r10, rbx, 0, 1, 2, 3
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    Q40B2_GROUP r10 + 32, rbx + 64, 1, 9, 3, 12
    vphaddd ymm1, ymm1, ymm9
    vphaddd ymm3, ymm3, ymm12
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1            ; [T0 T1 T2 T3], first token
    vcvtdq2ps xmm0, xmm0
    vextracti128 xmm3, ymm2, 1
    vpaddd  xmm2, xmm2, xmm3            ; second token
    vcvtdq2ps xmm2, xmm2
    vcvtph2ps xmm8, qword [r8 + r9*2]
    vmulps  xmm1, xmm8, [rbp + r9*4]    ; ws * xs
    vfmadd231ps xmm4, xmm0, xmm1
    vmulps  xmm3, xmm8, [rbp + Q8B_XS_STRIDE + r9*4]
    vfmadd231ps xmm5, xmm2, xmm3
    add     rbx, 128
    add     r9, 4
    add     r10, 64
    cmp     rbx, r13
    jb      .blk4

.tail:                                  ; K % 128 == 64: its two blocks into t
    cmp     rbx, r15
    jae     .red
    Q40B2_GROUP r10, rbx, 0, 1, 2, 3
    Q40B2_T 0, 0, 0, 10
    Q40B2_T 1, 1, 0, 10
    Q40B2_T 2, 0, Q8B_XS_STRIDE, 11
    Q40B2_T 3, 1, Q8B_XS_STRIDE, 11
    add     rbx, 64
    add     r9, 2
    add     r10, 32
    jmp     .tail

.red:
    vhaddps xmm0, xmm4, xmm4            ; F0+F1, F2+F3
    vhaddps xmm0, xmm0, xmm0            ; (F0+F1)+(F2+F3)
    vaddss  xmm0, xmm0, xmm10           ; + t
    vhaddps xmm2, xmm5, xmm5
    vhaddps xmm2, xmm2, xmm2
    vaddss  xmm2, xmm2, xmm11
    mov     rbx, [rel q8b_out_stride]
    vmovss  [rdx], xmm0
    vmovss  [rdx + rbx], xmm2
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

section .rodata
align 32
q8_pack_perm: dd 0, 4, 1, 5, 2, 6, 3, 7
q8_abs_mask:  dd 0x7FFFFFFF
q8_f127:      dd 127.0
q8_inv_127:   dd 0.007874015748031496       ; 1.0f / 127.0f
q8_one16:     dw 1
q8_min_i8:    db -127
%if AVX1
align 16
q8_one16x8:   times 8 dw 1
q8_min_i8x16: times 16 db -127
%endif
q4_mask0f:    db 0x0F
%if Q8V && !Q4KF35
q6_mask30:    db 0x30                   ; matmul_q6k.inc
q6_c32:       db 32
align 2
q6c_w32:      dw 32
align 4
q6c_one:      dd 1.0
q6c_254:      dd 254.0
q6c_b15:      dd 0x38000000             ; 2^-15
q6c_abs:      dd 0x7FFFFFFF
q6c_sgn:      dd 0x80000000
align 32
q6c_127x8:    times 8 dd 127.0
q6c_254x8:    times 8 dd 254.0
q6c_ffff:     times 8 dd 0xFFFF
align 64
q6v_shl:      times 16 dw 4             ; qh to bits 4-5: weights l, l + 32
              times 16 dw 2
q6v_shr:      times 16 dw 0             ; ... weights l + 64, l + 96
              times 16 dw 2
q6v_iw:                                 ; 64-weight chunk c: word i -> sc[4c + i / 8]
%assign c 0
%rep 4
%assign i 0
%rep 32
              dw 4*c + i/8
%assign i i+1
%endrep
%assign c c+1
%endrep
q6v_it:       dd 0, 4, 8, 12, 1, 5, 9, 13, 0, 0, 0, 0, 0, 0, 0, 0
q6v_i4:       dd 0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
q6c_im:       dd 0, 4, 8, 12, 2, 6, 10, 14, 0, 0, 0, 0, 0, 0, 0, 0
q6c_iw:                                 ; block b: weight i -> sc[2b + i / 16]
%assign b 0
%rep 8
%assign i 0
%rep 32
              dw 2*b + i/16
%assign i i+1
%endrep
%assign b b+1
%endrep
%endif
q4_eight:     db 8
q8_one8:      db 1
%if Q8V
align 64
q8f_tr:       dd 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15  ; [q][i] -> [i][q]
q8f_pick:     dd 0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
q8v_x80:      db 0x80
align 64
q8a5_perm:    dd 0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
align 2
q8v_m128w:    dw -128
%endif
align 32
q4k_sh_sc:    dd 0, 2, 4, 6, 8, 10, 12, 14
q4k_sh_m:     dd 16, 18, 20, 22, 24, 26, 28, 30
q4k_dw3:      times 8 dd 3
align 64
q4kv_idx:     times 8 dd 0
              times 8 dd 1
              times 8 dd 2
              times 8 dd 3
              times 8 dd 4
              times 8 dd 5
              times 8 dd 6
              times 8 dd 7
%if Q8V || Q4KF35
q4kf_iota:    dd 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
q4kf_abs:     dd 0x7FFFFFFF
q4kf_m127:    dd -127
q4kf_p127:    dd 127
q4kf_inv127:  dd 0x3C010204             ; fl(1/127)
q4kf_f127:    dd 127.0
q4kf_dw15:    dd 15
q4e_magic:    dd 0x4B400000             ; 1.5 * 2^23 (matmul_q4kv.inc)
q4kfa_w0f:    dd 0x000F000F             ; q4kfa_range: a nibble per word
q4kfa_wff:    dd 0x00FF00FF             ; ... a byte per word
%if Q8V
align 64
q4k1v_widx:   dw 0, 0, 0, 0, 8, 8, 8, 8, 16, 16, 16, 16, 24, 24, 24, 24   ; matmul_q4k1v.inc: d
              dw 1, 1, 1, 1, 9, 9, 9, 9, 17, 17, 17, 17, 25, 25, 25, 25   ; ... dmin
q4k1v_pick:   dd 0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
q4k1v_b0:     db 4, 0x80, 0x80, 0x80, 5, 0x80, 0x80, 0x80, 6, 0x80, 0x80, 0x80, 7, 0x80, 0x80, 0x80
q4k1v_b1:     db 8, 0x80, 0x80, 0x80, 9, 0x80, 0x80, 0x80, 10, 0x80, 0x80, 0x80, 11, 0x80, 0x80, 0x80
q4k1v_s0:     dd 0, 2, 4, 6
q4k1v_s1:     dd 8, 10, 12, 14
q4k1v_m0:     dd 16, 18, 20, 22
q4k1v_m1:     dd 24, 26, 28, 30
%endif
align 64
q4kf_plo:     dq 0, 1, 8, 9, 4, 5, 12, 13      ; q4kf_batch_range: chunks of two
q4kf_phi:     dq 2, 3, 10, 11, 6, 7, 14, 15    ; registers interleaved
%endif
align 8
q8_xq_ptr:    dq q8_xq                  ; for unit tests (test_q4)
q8_xs_ptr:    dq q8_xs
q8_xsum_ptr:  dq q8_xsum
%endif

%if AVX1
section .rodata
align 16
f16_sign_mask: times 4 dd 0x00008000
f16_magic:     times 4 dd 0x77800000    ; 2^112
%endif

section .bss
alignb 64
g_fp16_scales: resd 1
g_wq4:        resd 1                    ; 0 = Q8_0, 1 = Q4_0, 2 = Q4_K, 3 = Q6_K, 4 = Q4_K | Q6_K, 5 = MXFP4 (FAST_Q8 only)
%if FAST_Q8
alignb 64
q8_xq:        resb Q8_MAX_K
alignb 64
q8_xs:        resb (Q8_MAX_K / 32) * 4
alignb 64
q8_xsum:      resb (Q8_MAX_K / 32) * 4
%if 1
alignb 4096
q8b_xq:       resb Q8B_SLOTS * Q8B_XQ_STRIDE
alignb 64
q8b_xs:       resb Q8B_SLOTS * Q8B_XS_STRIDE
alignb 64
q8b_xsum:     resb Q8B_SLOTS * Q8B_XS_STRIDE    ; per token: the Q4_K kernels' block sums
%if Q8V
q8f_xcs:      resb Q8B_SLOTS * Q8B_XS_STRIDE    ; per token: the blocks' xc totals (q8f_vnni_range)
%endif
%endif
%if Q8V
; xq, xc and se of a token are read at the same offsets: the three tables
; start 1 KiB apart modulo 4 KiB so that they do not share L1 sets
alignb 4096
              resb 1024
q8v_xc:       resb Q8B_MAX_N * (PREFILL_MAX_K + 64)
alignb 64
q8e_c:        resb Q8B_MAX_N * (PREFILL_MAX_K + 64) ; per token: 1.5 * 2^23 - xc as floats (q8e_batch_range)
alignb 4096
              resb 2048
q8v_se:       resb Q8B_MAX_N * (PREFILL_MAX_K + 64)
alignb 4096
q8f_b:        resb (Q8B_MAX_N / 16) * Q8F_BG_STRIDE ; fast mode, AMX: B tiles per 16 tokens
alignb 64
q8f_s:        resb (Q8B_MAX_N / 16) * Q8F_SG_STRIDE ; ... their block scales
alignb 64
q8f_m:        resb (Q8B_MAX_N / 16) * Q8F_SG_STRIDE ; ... their block sums (q4ka_range)
alignb 64
q8v_xc1:      resb Q8_MAX_K             ; the 1-token vector's (q8v_quant1)
alignb 64
q8v_se1:      resb Q8_MAX_K
alignb 64
q8v_cb1:      resb Q8_MAX_K / 8         ; its block sums of xc (q8v_quant1, K >= Q8V_R4K)
alignb 4096
q4kf_xq:      resb Q8B_MAX_N * Q8B_XQ_STRIDE        ; q4kf inputs (matmul_q4kf.inc)
alignb 64
q4kf_s:       resb (Q8B_MAX_N / 16) * PREFILL_MAX_K
alignb 64
q4kf_xs:      resb (Q8B_MAX_N / 16) * (PREFILL_MAX_K / 256) * 64
%endif
%endif
alignb 8
q8b_n:          resq 1                  ; 0 = 1-token matmul, else batch size
q8b_out_stride: resq 1                  ; bytes between tokens' output vectors
%if Q8V
g_q8vnni:       resd 1                  ; 1: q8v_batch_range (matmul_isa_init)
g_q8v2_avx2:    resd 1                  ; q8v_k: 0 not known, 1 no, 2 Granite Rapids
g_q8vnni1:      resd 1                  ; 1: q8v_range, the 1-token kernel
g_q8fast:       resd 1                  ; 1: --fast, 2: --fast-prompt (matmul_fast.inc)
g_q8f_on:       resd 1                  ; 1: the Q8_0 matmuls on the A5 VNNI/AMX kernels (matmul_fast.inc)
g_q4f_on:       resd 1                  ; 1: Q4_K prompt chunks on q4kf now (--fast, --fast-prompt while reading)
g_q8freq:       resd 1                  ; matmul_isa_init's fast argument
g_q8prep1:      resd 1                  ; 1: quantize_x_q8_0 also writes q8v_xc1 / q8v_se1
g_q8amx:        resd 1                  ; 1: fast batched kernel on AMX
g_q4kf_on:      resd 1                  ; 1: Q4_K chunks through q4kf (matmul_q4kf_set)
g_q4kf_ok:      resd 1                  ; 1: q4kf can run: the VNNI kernels, or q4kf2 in fast mode
g_q4kv1:        resd 1                  ; 1: 1-token Q4_K rows on q4k1v_body (matmul_q4k1v.inc)
alignb 8
q4kf_nf:        resq 1                  ; its tokens: 0 .. q4kf_nf - 1
%endif
q4k_tstart:     resq 1                  ; q4kv_batch_range's first token
g_q4kf_off:     resd 1                  ; 1: --no-q4k-batch (no q4kf)
%if Q4KF35
%if Q8V == 0
alignb 4096
q4kf_xq:      resb Q8B_MAX_N * Q8B_XQ_STRIDE   ; q4kf inputs: a chunk's tokens (q35b), or token 0
alignb 64
q4kf_s:       resb (Q8B_MAX_N / 16) * PREFILL_MAX_K
alignb 64
q4kf_xs:      resb (Q8B_MAX_N / 16) * (PREFILL_MAX_K / 256) * 64
alignb 8
q4kf_nf:      resq 1
%endif
g_q35_kftok:  resd 1                    ; 1: the token is one ARM reads in a chunk
q35_kf_on:    resd 1                    ; 1: this matmul through q4kf (q35_kf_prep)
g_q35vnni:    resd 1
g_q35fast:    resd 1                    ; 1 --fast, 2 --fast-prompt (with g_q35vnni)
g_q35f_on:    resd 1                    ; 1: fast Q4_K prompt arithmetic now
%endif
%if Q8V
g_cpu_intel:    resd 1                  ; 1: GenuineIntel (matmul_isa_init)
%endif

global g_q8v1_paired
global g_q4kv1_dense
section .bss
alignb 4
g_q8v1_paired:  resd 1                  ; 1: threads share cores (tp_init): no q8v_range
g_q4kv1_dense:  resd 1                  ; 1: over 2 pool threads per L3 domain (tp_init): no q4k1v_body on AMD
%if Q8V && !Q4KF35
section .bss
alignb 8
g_q6w:        resq 1                    ; g_wq4 = 3: the Q6_K rows (matmul_q6k.inc)
g_q6nq8:      resd 1                    ; ... 1: no Q8_0 rows besides them (the LM head)
alignb 8
g_q4mw:       resq 1                    ; g_wq4 = 4: the Q4_K rows (rows below g_q6split)
g_q6split:    resq 1                    ; ... its first Q6_K row (at g_q6w + row * row bytes)
%endif
