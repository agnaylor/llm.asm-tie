// ============================================================================
// kt_a64.s -- golden-vector kernel driver for the AArch64 port.
// Static, zero libc. Same record protocol as kt_x86.asm (see there):
//   +0 op, +8 rec_len, +16 out_off, +24 out_len, +32 a[12]
//
// Extra checks done only on A64:
//  * Every kernel call goes through call_checked, which loads canaries into
//    x19-x29 and d8-d15, calls the kernel and verifies they (and sp) are
//    unchanged afterwards (AAPCS64 callee-saved contract). Violation: message
//    on stderr, exit 3.
//  * op 50 (contract): calls one of the NON-STANDARD math helpers with every
//    GPR (except x16-x18, x30) and all 32 vector registers (both 64-bit halves)
//    set to canaries and reports the first register that changed although the
//    helper's documented contract says it is preserved. Output u64: 0 = ok,
//    r+1 for GPR xr, 101+r for vector vr.
// Exit codes: 0 ok, 2 bad op, 3 AAPCS violation, 4 input too large, 5 sp moved.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .equ    IN_MAX, (96 * 1024 * 1024)
        .equ    R_OUTOFF, 16
        .equ    R_OUTLEN, 24
        .equ    A0, 32
        .equ    A1, 40
        .equ    A2, 48
        .equ    A3, 56
        .equ    A4, 64
        .equ    A5, 72
        .equ    A6, 80
        .equ    A7, 88
        .equ    NOPS, 51

// P reg, field : reg = rec + [rec + field]     (rec in x19)
.macro  P reg, field
        ldr     \reg, [x19, #\field]
        add     \reg, \reg, x19
.endm
.macro  OUTP reg
        ldr     \reg, [x19, #R_OUTOFF]
        add     \reg, \reg, x19
.endm
.macro  CALLK fn
        adrp    x16, \fn
        add     x16, x16, :lo12:\fn
        bl      call_checked
.endm
.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

        .text
        .global _start
        .weak   q8_test_setup                   // tests/kt_sel.s (run-time selection build)
_start:
        mov     x0, sp
        ldr     x9, =q8_test_setup              // 0 unless kt_sel.o is linked
        cbz     x9, 0f
        blr     x9
0:
        ADDR    x20, inbuf
        mov     x21, #0                         // total read
1:
        mov     x0, #0
        add     x1, x20, x21
        movz    x2, #(IN_MAX >> 16), lsl #16
        sub     x2, x2, x21
        cbz     x2, L_too_big
        mov     x8, #SYS_read
        svc     #0
        cmn     x0, #4
        b.eq    1b
        cmp     x0, #0
        b.le    2f
        add     x21, x21, x0
        b       1b
2:
        add     x21, x20, x21                   // end
L_rec:
        cmp     x20, x21
        b.hs    L_end
        mov     x19, x20
        ldr     x9, [x19]
        cmp     x9, #NOPS
        b.hs    L_bad
        ADDR    x10, jt
        ldr     x9, [x10, x9, lsl #3]
        br      x9
L_after:
        ldr     x2, [x19, #R_OUTLEN]
        cbz     x2, 3f
        mov     x0, #1
        OUTP    x1
        bl      sys_write_all
3:
        ldr     x9, [x19, #8]
        add     x20, x20, x9
        b       L_rec
L_end:
        mov     x0, #0
        bl      sys_exit_group
L_bad:
        mov     x0, #2
        bl      sys_exit_group
L_too_big:
        mov     x0, #4
        bl      sys_exit_group

// ---------------------------------------------------------------- math ----
h_expf8:
        P       x9, A0
        ldp     q0, q1, [x9]
        CALLK   fast_expf_avx2
        OUTP    x9
        stp     q0, q1, [x9]
        b       L_after
h_expf1:
        ldr     s0, [x19, #A0]
        CALLK   fast_expf_scalar
        OUTP    x9
        str     s0, [x9]
        b       L_after
h_sincos64:
        ldr     d0, [x19, #A0]
        CALLK   fast_sincos_f64
        OUTP    x9
        stp     d0, d1, [x9]
        b       L_after
h_sincosf:
        ldr     s0, [x19, #A0]
        CALLK   fast_sincosf
        OUTP    x9
        stp     s0, s1, [x9]
        b       L_after
h_log64:
        ldr     d0, [x19, #A0]
        CALLK   log_f64
        OUTP    x9
        str     d0, [x9]
        b       L_after
h_exp64:
        ldr     d0, [x19, #A0]
        CALLK   exp_f64
        OUTP    x9
        str     d0, [x9]
        b       L_after
h_initrope:
        OUTP    x0
        ldr     x1, [x19, #A0]
        ldr     s0, [x19, #A1]
        CALLK   init_rope_freqs
        b       L_after
h_ropecs:
        OUTP    x0
        P       x1, A3
        P       x2, A0
        ldr     x3, [x19, #A1]
        ldr     x4, [x19, #A2]
        CALLK   compute_rope_cs
        b       L_after
h_ropeapply:
        OUTP    x0
        P       x1, A0
        P       x2, A1
        ldr     x3, [x19, #A2]
        ldr     x4, [x19, #A3]
        CALLK   rope_apply_avx2
        b       L_after
h_rms:
        OUTP    x0
        P       x1, A0
        P       x2, A1
        ldr     x3, [x19, #A2]
        ldr     s0, [x19, #A3]
        CALLK   rmsnorm_avx2
        b       L_after
h_softmax:
        OUTP    x0
        ldr     x1, [x19, #A0]
        CALLK   softmax_avx2
        b       L_after
h_silu:
        OUTP    x0
        P       x1, A0
        ldr     x2, [x19, #A1]
        CALLK   silu_mul_avx2
        b       L_after
h_vecadd:
        OUTP    x0
        P       x1, A0
        ldr     x2, [x19, #A1]
        CALLK   vec_add_avx2
        b       L_after
h_sigmul:
        OUTP    x0
        P       x1, A0
        ldr     x2, [x19, #A1]
        CALLK   sigmoid_mul_avx2
        b       L_after
h_scalef:
        OUTP    x0
        ldr     x1, [x19, #A0]
        ldr     s0, [x19, #A1]
        CALLK   scale_f32_avx2
        b       L_after
h_conv4:                                        // output: x [n], then the 3 history rows
        OUTP    x0
        P       x1, A0
        P       x2, A1
        ldr     x3, [x19, #A2]
        CALLK   conv4_step_avx2
        b       L_after
h_dnhead:                                       // output: S [128][128], o [128], delta scratch [128]
        OUTP    x0
        P       x1, A0
        P       x2, A1
        P       x3, A2
        add     x4, x0, #65536
        add     x5, x4, #512
        ldr     s0, [x19, #A3]
        ldr     s1, [x19, #A4]
        CALLK   deltanet_head_avx2
        b       L_after
h_ssmscan:                                      // output: S [N][P], then y [P]
        OUTP    x0
        P       x1, A0
        P       x2, A1
        P       x3, A2
        ldr     x5, [x19, #A3]
        ldr     x6, [x19, #A4]
        mul     x4, x5, x6
        add     x4, x0, x4, lsl #2
        ldr     s0, [x19, #A5]
        ldr     s1, [x19, #A6]
        ldr     s2, [x19, #A7]
        CALLK   ssm_scan_head
        b       L_after
h_argmax:
        P       x0, A0
        ldr     x1, [x19, #A1]
        CALLK   argmax_f32
        OUTP    x9
        str     x0, [x9]
        b       L_after
h_sample:
        P       x0, A0
        OUTP    x1
        add     x1, x1, #16
        ldr     x2, [x19, #A1]
        ldr     s0, [x19, #A2]
        ldr     s1, [x19, #A3]
        OUTP    x3
        add     x3, x3, #8
        CALLK   sample_top_p
        OUTP    x9
        str     x0, [x9]
        b       L_after

// -------------------------------------------------------------- matmul ----
h_setfp16:
        ldr     x0, [x19, #A0]
        CALLK   matmul_set_fp16
        ADDR    x9, g_fp16_scales
        ldr     w9, [x9]
        OUTP    x10
        str     w9, [x10]
        b       L_after
h_quant:
        P       x0, A0
        ldr     x1, [x19, #A1]
        CALLK   quantize_x_q8_0
        OUTP    x0
        ADDR    x1, q8_xq
        ldr     x2, [x19, #A1]
        bl      memcpy_
        ldr     x2, [x19, #A1]
        OUTP    x0
        add     x0, x0, x2
        ADDR    x1, q8_xs
        lsr     x2, x2, #3
        bl      memcpy_
        b       L_after
h_dequant:
        ldr     x0, [x19, #A0]
        CALLK   matmul_set_fp16
        P       x0, A1
        OUTP    x1
        ldr     x2, [x19, #A2]
        CALLK   dequant_row_q8_0
        b       L_after
h_matmul:
        ldr     x0, [x19, #A0]
        CALLK   matmul_set_fp16
        P       x0, A2
        ldr     x1, [x19, #A3]
        CALLK   quantize_x_q8_0
        P       x0, A1
        P       x1, A2
        OUTP    x2
        ldr     x3, [x19, #A3]
        ldr     x4, [x19, #A4]
        ldr     x5, [x19, #A5]
        CALLK   matmul_q8_0_range
        b       L_after
// op 22: quantize, output xq (K), xs (K/8 bytes), xsum (K/8 bytes)
h_quant4:
        P       x0, A0
        ldr     x1, [x19, #A1]
        CALLK   quantize_x_q8_0
        OUTP    x0
        ADDR    x1, q8_xq
        ldr     x2, [x19, #A1]
        bl      memcpy_
        ldr     x2, [x19, #A1]
        OUTP    x0
        add     x0, x0, x2
        ADDR    x1, q8_xs
        lsr     x2, x2, #3
        bl      memcpy_
        ldr     x2, [x19, #A1]
        OUTP    x0
        add     x0, x0, x2
        add     x0, x0, x2, lsr #3
        ADDR    x1, q8_xsum
        lsr     x2, x2, #3
        bl      memcpy_
        b       L_after
// op 23: dequant_row_q4_0(row = P a0, out, K = a1)
h_dequant4:
        P       x0, A0
        OUTP    x1
        ldr     x2, [x19, #A1]
        CALLK   dequant_row_q4_0
        b       L_after
// op 24: Q4 matmul: a0 = wtype (1 Q4_0, 2 Q4_K), a1 = W, a2 = x, a3 = K,
// a4 = r0, a5 = r1 (fp16 scales)
h_matmul4:
        mov     x0, #1
        CALLK   matmul_set_fp16
        P       x0, A2
        ldr     x1, [x19, #A3]
        CALLK   quantize_x_q8_0
        ldr     x0, [x19, #A0]
        CALLK   matmul_set_wq4
        P       x0, A1
        P       x1, A2
        OUTP    x2
        ldr     x3, [x19, #A3]
        ldr     x4, [x19, #A4]
        ldr     x5, [x19, #A5]
        CALLK   matmul_q8_0_range
        mov     x0, #0
        CALLK   matmul_set_wq4
        b       L_after
h_dot:
        P       x0, A0
        P       x1, A1
        ldr     x2, [x19, #A2]
        CALLK   dot_f32_avx2
        OUTP    x9
        str     s0, [x9]
        b       L_after
h_saxpy:
        OUTP    x0
        P       x1, A0
        ldr     x2, [x19, #A1]
        ldr     s0, [x19, #A2]
        CALLK   saxpy_f32_avx2
        b       L_after

// ------------------------------------------------------------ syscalls ----
h_strlen:
        P       x0, A0
        CALLK   str_len
        OUTP    x9
        str     x0, [x9]
        b       L_after
h_streq:
        P       x0, A0
        P       x1, A1
        CALLK   str_eq
        OUTP    x9
        str     x0, [x9]
        b       L_after
h_parseu64:
        P       x0, A0
        CALLK   parse_u64
        OUTP    x9
        str     x0, [x9]
        b       L_after
h_parsef32:
        P       x0, A0
        CALLK   parse_f32
        OUTP    x9
        str     s0, [x9]
        b       L_after
h_writeu64:
        mov     x0, #1
        ldr     x1, [x19, #A0]
        CALLK   write_u64
        b       L_after
h_writef64:
        mov     x0, #1
        ldr     d0, [x19, #A0]
        CALLK   write_f64_2dp
        b       L_after
h_writecstr:
        mov     x0, #1
        P       x1, A0
        CALLK   write_cstr
        b       L_after
h_file:
        P       x0, A0
        CALLK   sys_openat_wr
        mov     x22, x0
        mov     x0, x22
        P       x1, A1
        ldr     x2, [x19, #A2]
        CALLK   sys_write_all
        mov     x0, x22
        CALLK   sys_close
        P       x0, A0
        CALLK   sys_openat_ro
        mov     x22, x0
        ADDR    x1, statbuf
        CALLK   sys_fstat
        ADDR    x9, statbuf
        ldr     x23, [x9, #STAT_ST_SIZE]
        mov     x0, x23
        bl      write_q
        mov     x0, x23
        mov     x1, x22
        CALLK   sys_mmap_file
        mov     x24, x0
        mov     x0, #1
        mov     x1, x24
        mov     x2, x23
        CALLK   sys_write_all
        mov     x0, x24
        mov     x1, x23
        CALLK   sys_munmap
        mov     x0, x22
        CALLK   sys_close
        mov     x0, #65536
        CALLK   sys_mmap_anon
        mov     x24, x0
        mov     x9, #0
        mov     x10, #0
4:
        ldr     x11, [x24, x10]
        orr     x9, x9, x11
        add     x10, x10, #8
        cmp     x10, #65536
        b.lo    4b
        str     x9, [x24, #4096]
        mov     x0, x9
        bl      write_q
        mov     x0, x24
        mov     x1, #65536
        CALLK   sys_munmap
        CALLK   sys_clock_ns
        mov     x22, x0
        CALLK   sys_clock_ns
        mov     x9, #0
        cbz     x22, 5f
        cmp     x0, x22
        b.lo    5f
        mov     x9, #1
5:
        mov     x0, x9
        bl      write_q
        b       L_after

// --------------------------------------------- op 50: register contract ----
h_contract:
        ldr     x9, [x19, #A0]                  // which
        P       x10, A1                         // input (32 bytes)
        bl      contract_run
        OUTP    x9
        str     x0, [x9]
        b       L_after

// write_q(x0): write 8-byte value to stdout
write_q:
        stp     x29, x30, [sp, #-16]!
        ADDR    x9, tmpq
        str     x0, [x9]
        mov     x0, #1
        mov     x1, x9
        mov     x2, #8
        bl      sys_write_all
        ldp     x29, x30, [sp], #16
        ret

// memcpy_(x0 dst, x1 src, x2 n) bytewise
memcpy_:
        cbz     x2, 2f
1:
        ldrb    w9, [x1], #1
        strb    w9, [x0], #1
        subs    x2, x2, #1
        b.ne    1b
2:
        ret

// ----------------------------------------------------------------------------
// call_checked: x16 = kernel; args in x0-x7 / v0-v7 pass through untouched.
// ----------------------------------------------------------------------------
call_checked:
        stp     x29, x30, [sp, #-176]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8, d9, [sp, #96]
        stp     d10, d11, [sp, #112]
        stp     d12, d13, [sp, #128]
        stp     d14, d15, [sp, #144]
        ADDR    x17, cc_sp
        mov     x9, sp
        str     x9, [x17]
        .irp    r, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29
        movz    x\r, #0xCA5E, lsl #48
        movk    x\r, #\r
        .endr
        .irp    r, 8, 9, 10, 11, 12, 13, 14, 15
        movz    x9, #0xD00D, lsl #48
        movk    x9, #\r
        fmov    d\r, x9
        .endr
        blr     x16
        ADDR    x17, cc_sp
        ldr     x17, [x17]
        mov     x16, sp
        cmp     x16, x17
        b.ne    cc_sp_fail
        .irp    r, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29
        movz    x16, #0xCA5E, lsl #48
        movk    x16, #\r
        cmp     x\r, x16
        b.ne    cc_fail
        .endr
        .irp    r, 8, 9, 10, 11, 12, 13, 14, 15
        movz    x16, #0xD00D, lsl #48
        movk    x16, #\r
        fmov    x17, d\r
        cmp     x17, x16
        b.ne    cc_fail
        .endr
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     d8, d9, [sp, #96]
        ldp     d10, d11, [sp, #112]
        ldp     d12, d13, [sp, #128]
        ldp     d14, d15, [sp, #144]
        ldp     x29, x30, [sp], #176
        ret
cc_fail:
        mov     x0, #2
        ADDR    x1, msg_aapcs
        bl      write_cstr
        mov     x0, #3
        bl      sys_exit_group
cc_sp_fail:
        mov     x0, #5
        bl      sys_exit_group

// ----------------------------------------------------------------------------
// contract_run: x9 = which (0..5), x10 = input ptr -> x0 = status
// Frame: 0..175 saved regs, 176..431 GPR dump (x0..x31 slots), 432..943 vec dump
// ----------------------------------------------------------------------------
        .equ    CT_FRAME, 960
        .equ    CT_GPR, 176
        .equ    CT_VEC, 432
contract_run:
        sub     sp, sp, #CT_FRAME
        stp     x29, x30, [sp]
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8, d9, [sp, #96]
        stp     d10, d11, [sp, #112]
        stp     d12, d13, [sp, #128]
        stp     d14, d15, [sp, #144]
        ADDR    x11, ct_state
        str     x9, [x11]                       // which
        mov     x12, sp
        str     x12, [x11, #8]                  // sp
        ADDR    x12, ct_table
        add     x12, x12, x9, lsl #4            // 16-byte entries {fn, which-flags}
        ldr     x16, [x12]
        // vector canaries v0..v31 (lo = 0x5EC0<<48 | r, hi = 0x5EC1<<48 | r)
        .irp    r, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        movz    x12, #0x5EC0, lsl #48
        movk    x12, #\r
        movz    x13, #0x5EC1, lsl #48
        movk    x13, #\r
        fmov    d\r, x12
        mov     v\r\().d[1], x13
        .endr
        // inputs: q0 always; q1 too for fast_expf_avx2 (which == 0)
        ldr     q0, [x10]
        cbnz    x9, 1f
        ldr     q1, [x10, #16]
1:
        // GPR canaries (0xC0DE<<48 | r); x16 = target, x18 untouched, x30 = LR
        .irp    r, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,17,19,20,21,22,23,24,25,26,27,28,29
        movz    x\r, #0xC0DE, lsl #48
        movk    x\r, #\r
        .endr
        blr     x16
        ADDR    x16, ct_state
        ldr     x16, [x16, #8]
        mov     x17, sp
        cmp     x16, x17
        b.ne    cc_sp_fail
        stp     x0, x1, [sp, #CT_GPR + 0]
        stp     x2, x3, [sp, #CT_GPR + 16]
        stp     x4, x5, [sp, #CT_GPR + 32]
        stp     x6, x7, [sp, #CT_GPR + 48]
        stp     x8, x9, [sp, #CT_GPR + 64]
        stp     x10, x11, [sp, #CT_GPR + 80]
        stp     x12, x13, [sp, #CT_GPR + 96]
        stp     x14, x15, [sp, #CT_GPR + 112]
        stp     x16, x17, [sp, #CT_GPR + 128]
        stp     x18, x19, [sp, #CT_GPR + 144]
        stp     x20, x21, [sp, #CT_GPR + 160]
        stp     x22, x23, [sp, #CT_GPR + 176]
        stp     x24, x25, [sp, #CT_GPR + 192]
        stp     x26, x27, [sp, #CT_GPR + 208]
        stp     x28, x29, [sp, #CT_GPR + 224]
        str     x30, [sp, #CT_GPR + 240]
        stp     q0, q1, [sp, #CT_VEC + 0]
        stp     q2, q3, [sp, #CT_VEC + 32]
        stp     q4, q5, [sp, #CT_VEC + 64]
        stp     q6, q7, [sp, #CT_VEC + 96]
        stp     q8, q9, [sp, #CT_VEC + 128]
        stp     q10, q11, [sp, #CT_VEC + 160]
        stp     q12, q13, [sp, #CT_VEC + 192]
        stp     q14, q15, [sp, #CT_VEC + 224]
        stp     q16, q17, [sp, #CT_VEC + 256]
        stp     q18, q19, [sp, #CT_VEC + 288]
        stp     q20, q21, [sp, #CT_VEC + 320]
        stp     q22, q23, [sp, #CT_VEC + 352]
        stp     q24, q25, [sp, #CT_VEC + 384]
        stp     q26, q27, [sp, #CT_VEC + 416]
        stp     q28, q29, [sp, #CT_VEC + 448]
        stp     q30, q31, [sp, #CT_VEC + 480]
        // compare
        ADDR    x9, ct_state
        ldr     x9, [x9]
        ADDR    x12, ct_table
        add     x12, x12, x9, lsl #4
        ldr     w13, [x12, #8]                  // allowed-clobber GPR mask
        ldr     w14, [x12, #12]                 // allowed-clobber vector mask
        mov     x0, #0
        mov     x10, #0                         // r
2:
        cmp     x10, #30
        b.hs    3f
        cmp     x10, #16
        b.eq    21f
        cmp     x10, #17
        b.eq    21f
        cmp     x10, #18
        b.eq    21f
        lsr     w11, w13, w10
        tbnz    w11, #0, 21f
        add     x11, sp, #CT_GPR
        ldr     x11, [x11, x10, lsl #3]
        movz    x15, #0xC0DE, lsl #48
        orr     x15, x15, x10
        cmp     x11, x15
        b.eq    21f
        add     x0, x10, #1
        b       9f
21:
        add     x10, x10, #1
        b       2b
3:
        mov     x10, #0
4:
        cmp     x10, #32
        b.hs    9f
        lsr     w11, w14, w10
        tbnz    w11, #0, 41f
        add     x11, sp, #CT_VEC
        add     x11, x11, x10, lsl #4
        ldp     x11, x12, [x11]
        movz    x15, #0x5EC0, lsl #48
        orr     x15, x15, x10
        cmp     x11, x15
        b.ne    42f
        movz    x15, #0x5EC1, lsl #48
        orr     x15, x15, x10
        cmp     x12, x15
        b.eq    41f
42:
        add     x0, x10, #101
        b       9f
41:
        add     x10, x10, #1
        b       4b
9:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     d8, d9, [sp, #96]
        ldp     d10, d11, [sp, #112]
        ldp     d12, d13, [sp, #128]
        ldp     d14, d15, [sp, #144]
        ldp     x29, x30, [sp]
        add     sp, sp, #CT_FRAME
        ret

        .section .rodata
        .balign 8
jt:
        .quad   L_bad, h_expf8, h_expf1, h_sincos64, h_sincosf, h_log64, h_exp64   // 0-6
        .quad   h_initrope, h_ropecs, h_ropeapply, h_rms, h_softmax, h_silu        // 7-12
        .quad   h_vecadd, h_argmax, h_sample, h_setfp16, h_quant, h_dequant        // 13-18
        .quad   h_matmul, h_dot, h_saxpy                                           // 19-21
        .quad   h_sigmul, h_scalef, h_conv4, h_dnhead                              // 22-25
        .quad   h_quant4, h_dequant4, h_matmul4, h_ssmscan                         // 26-29
        .quad   h_strlen, h_streq, h_parseu64, h_parsef32, h_writeu64, h_writef64  // 30-35
        .quad   h_writecstr, h_file                                                // 36-37
        .quad   L_bad, L_bad, L_bad, L_bad, L_bad, L_bad, L_bad, L_bad, L_bad, L_bad, L_bad, L_bad // 38-49
        .quad   h_contract                                                         // 50
        .if     (. - jt) / 8 - NOPS
        .error  "jump table size != NOPS"
        .endif

        // {fn, u32 allowed GPR clobber mask, u32 allowed vector clobber mask}
        .balign 16
ct_table:
        .quad   fast_expf_avx2
        .word   (1 << 9), 0xFF0000FF            // x9 ; v0-v7, v24-v31
        .quad   fast_expf_scalar
        .word   (1 << 9), 0xFF0000FF
        .quad   fast_sincos_f64
        .word   (1 << 9) | (1 << 10), 0x3F      // x9, x10 ; v0-v5
        .quad   fast_sincosf
        .word   (1 << 9) | (1 << 10), 0x3F
        .quad   log_f64
        .word   (1 << 9) | (1 << 10) | (1 << 11), 0x1F   // x9-x11 ; v0-v4
        .quad   exp_f64
        .word   (1 << 9) | (1 << 10), 0x0F      // x9, x10 ; v0-v3

msg_aapcs:
        .asciz  "kt_a64: AAPCS64 callee-saved register violated\n"

        .bss
        .balign 64
inbuf:  .skip   IN_MAX
        .balign 64
statbuf: .skip  256
tmpq:   .skip   8
cc_sp:  .skip   8
ct_state: .skip 16
