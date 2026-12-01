// ============================================================================
// test_math.s -- AArch64 port of 01-qwen3-inference/test_math.asm.
// Zero-libc standalone binary to unit-test the pure-asm math primitives
// (fast_expf_avx2, fast_sincosf, init_rope_freqs, rmsnorm_avx2, silu_mul_avx2,
// quantize_x_q8_0, matmul_q8_0_range) against scripts/test_math.py.
// Identical stdin/stdout protocol to the x86 binary:
//   stdin : [64 f32 exp] [64 f32 sincos] [128 f32 x + 128 f32 w rmsnorm]
//           [64 f32 gate + 64 f32 up silu] [160 f32 x_vec + 8x160 Q8_0 v1 rows
//           (1440 B) + 8x160 Q8_0 v2 rows (1360 B)]
//   stdout: [64 exp] [64 sin] [64 cos] [64 rope_inv_freq f64] [128 rmsnorm]
//           [64 silu] [8 matmul_v1] [8 matmul_v2]
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .equ    IN_TOTAL_BYTES, (2048 + 640 + 1440 + 1360)

        .text
        .global _start

// read_all(x0 = buf, x1 = len) from fd 0
read_all:
        mov     x9, x0
        mov     x10, x1
1:
        cbz     x10, 2f
        mov     x0, #0
        mov     x1, x9
        mov     x2, x10
        mov     x8, #SYS_read
        svc     #0
        cmn     x0, #4
        b.eq    1b
        cmp     x0, #0
        b.le    2f
        add     x9, x9, x0
        sub     x10, x10, x0
        b       1b
2:
        ret

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

.macro  WRITE sym, len
        mov     x0, #1
        ADDR    x1, \sym
        mov     x2, #\len
        bl      sys_write_all
.endm

_start:
        mov     x9, sp
        and     x9, x9, #~15
        mov     sp, x9

        ADDR    x0, in_exp
        mov     x1, #IN_TOTAL_BYTES
        bl      read_all

        // 1. fast_expf_avx2 on 64 floats (8 x 8)
        mov     x19, #0
1:
        cmp     x19, #256
        b.hs    2f
        ADDR    x9, in_exp
        add     x9, x9, x19
        ldp     q0, q1, [x9]
        bl      fast_expf_avx2
        ADDR    x9, out_exp
        add     x9, x9, x19
        stp     q0, q1, [x9]
        add     x19, x19, #32
        b       1b
2:
        // 2. fast_sincosf on 64 floats
        mov     x19, #0
3:
        cmp     x19, #64
        b.hs    4f
        ADDR    x9, in_sc
        ldr     s0, [x9, x19, lsl #2]
        bl      fast_sincosf
        ADDR    x9, out_sin
        str     s0, [x9, x19, lsl #2]
        ADDR    x9, out_cos
        str     s1, [x9, x19, lsl #2]
        add     x19, x19, #1
        b       3b
4:
        // 3. init_rope_freqs(out_rope, 128, 1000000.0f)
        ADDR    x0, out_rope
        mov     x1, #128
        ADDR    x9, f_theta
        ldr     s0, [x9]
        bl      init_rope_freqs

        // 4. rmsnorm_avx2(out_rms, in_rms_x, in_rms_w, 128, 1e-6f)
        ADDR    x0, out_rms
        ADDR    x1, in_rms_x
        ADDR    x2, in_rms_w
        mov     x3, #128
        ADDR    x9, f_eps
        ldr     s0, [x9]
        bl      rmsnorm_avx2

        // 5. silu_mul_avx2(in_gate, in_up, 64)
        ADDR    x0, in_gate
        ADDR    x1, in_up
        mov     x2, #64
        bl      silu_mul_avx2

        // 6. matmul_q8_0_range (8 rows x 160 cols): v1 fp32 + v2 fp16 scales
        ADDR    x0, in_mm_x
        mov     x1, #160
        bl      quantize_x_q8_0
        mov     x0, #0
        bl      matmul_set_fp16
        ADDR    x0, in_mm_w
        ADDR    x1, in_mm_x
        ADDR    x2, out_mm
        mov     x3, #160
        mov     x4, #0
        mov     x5, #8
        bl      matmul_q8_0_range

        mov     x0, #1
        bl      matmul_set_fp16
        ADDR    x0, in_mm_w16
        ADDR    x1, in_mm_x
        ADDR    x2, out_mm16
        mov     x3, #160
        mov     x4, #0
        mov     x5, #8
        bl      matmul_q8_0_range

        WRITE   out_exp, 256
        WRITE   out_sin, 256
        WRITE   out_cos, 256
        WRITE   out_rope, 512
        WRITE   out_rms, 512
        WRITE   in_gate, 256
        WRITE   out_mm, 32
        WRITE   out_mm16, 32

        mov     x0, #0
        bl      sys_exit_group

        .section .rodata
        .balign 4
f_theta: .word  0x49742400              // 1000000.0f
f_eps:   .word  0x358637BD              // 1.0e-6f

        .bss
        .balign 64
// Contiguous input block (read in one read_all)
in_exp:    .skip 256
in_sc:     .skip 256
in_rms_x:  .skip 512
in_rms_w:  .skip 512
in_gate:   .skip 256
in_up:     .skip 256
in_mm_x:   .skip 640
in_mm_w:   .skip 1440
in_mm_w16: .skip 1360

        .balign 64
out_exp:   .skip 256
out_sin:   .skip 256
out_cos:   .skip 256
out_rope:  .skip 512
out_rms:   .skip 512
out_mm:    .skip 32
out_mm16:  .skip 32
