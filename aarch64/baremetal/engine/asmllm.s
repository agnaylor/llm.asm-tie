// ============================================================================
// asmllm.s -- engine interface (docs/BAREMETAL.md) for the asm-llm inference engine.
//
// The engine objects of aarch64/*.s are linked in and run as a guest program
// (linux_abi.s) in worker mode: `asm-llm -m FILE --worker`. Before that, and
// before the platform leaves the firmware, engine_load calls the engine's
// loader directly (aarch64/loader.s), so the model file is read once, into
// the layouts of the kernels the guest will run.
// This file is the other end of the worker protocol (aarch64/DESIGN.md,
// "Worker mode"): engine_generate renders the chat template into a GENERATE
// frame, resumes the guest and turns its TOKEN / DONE / ERROR frames into the
// callbacks and results of the interface. The template is the one of
// server/template.go: Qwen3 token ids for .asmbin v1 / v2 models, and for a
// v3 model (Qwen3.5) the ids its READY frame carries.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    W_MAX_PAYLOAD,  65536
        .equ    WT_GENERATE,    0x01
        .equ    WT_CANCEL,      0x02
        .equ    WT_READY,       0x81
        .equ    WT_TOKEN,       0x82
        .equ    WT_DONE,        0x83
        .equ    WT_ERROR,       0x84
        .equ    WF_RESET,       1
        .equ    WF_THINK,       2
        .equ    WF_SEED,        4
        .equ    SEG_TOKENS,     1
        .equ    SEG_TEXT,       2
        .equ    WE_PROMPT_LEN,  8
        .equ    RX_SIZE,        W_MAX_PAYLOAD + 4096
        .equ    MAX_ARGS,       32

        // template table (g_tmpl, u32 each); T_SYSTEM = 0: send "system" as text
        .equ    T_IM_START,     0
        .equ    T_IM_END,       4
        .equ    T_THINK_START,  8
        .equ    T_THINK_END,    12
        .equ    T_USER,         16
        .equ    T_ASSISTANT,    20
        .equ    T_NL,           24
        .equ    T_NL2,          28
        .equ    T_SYSTEM,       32
        .equ    T_THINK_NL,     36              // thinking: the prompt ends in <think> \n
        .equ    READY_V3,       76              // READY payload of a v3 model

        // Qwen3 template tokens (as server/template.go)
        .equ    TOK_IM_START,   151644
        .equ    TOK_IM_END,     151645
        .equ    TOK_THINK_START, 151667
        .equ    TOK_THINK_END,  151668
        .equ    TOK_NL,         198
        .equ    TOK_NL2,        271
        .equ    TOK_SYSTEM,     8948
        .equ    TOK_USER,       872
        .equ    TOK_ASSISTANT,  77091

        .text
        .global engine_load, engine_init, engine_info, engine_generate
        .global guest_stdin, guest_stdout, guest_poll

// ----------------------------------------------------------------------------
// build_argv(x0 = plat_env): the engine's command line, once:
// asm-llm -m NAME [-t N] [-c N] --worker [engine= words]. g_argc = its length.
// ----------------------------------------------------------------------------
        .type build_argv, %function
build_argv:
        ENTER
        mov     x19, x0
        LDG     x9, g_argc
        cbnz    x9, 6f
        ADRL    x20, g_argv
        mov     x21, #0
.macro  ARG reg
        str     \reg, [x20, x21, lsl #3]
        add     x21, x21, #1
.endm
        ADRL    x9, s_arg0
        ARG     x9
        ADRL    x9, s_m
        ARG     x9
        ldr     x9, [x19, #ENV_NAME]
        ARG     x9
        ldr     x0, [x19, #ENV_THREADS]
        cbz     x0, 1f
        ADRL    x1, g_num_t
        bl      fmt_u
        ADRL    x9, s_t
        ARG     x9
        ADRL    x9, g_num_t
        ARG     x9
1:      ldr     x0, [x19, #ENV_CTX]
        cbz     x0, 2f
        ADRL    x1, g_num_c
        bl      fmt_u
        ADRL    x9, s_c
        ARG     x9
        ADRL    x9, g_num_c
        ARG     x9
2:      ADRL    x9, s_worker
        ARG     x9
        // engine= words are appended as further arguments (split in place)
        ldr     x22, [x19, #ENV_OPTIONS]
        cbz     x22, 5f
3:      ldrb    w9, [x22]
        cbz     w9, 5f
        cmp     w9, #' '
        b.ne    31f
        add     x22, x22, #1
        b       3b
31:     cmp     x21, #MAX_ARGS - 5              // room for the kernel names of engine_init
        b.hs    5f
        ARG     x22
4:      ldrb    w9, [x22]
        cbz     w9, 5f
        cmp     w9, #' '
        b.eq    41f
        add     x22, x22, #1
        b       4b
41:     strb    wzr, [x22], #1
        b       3b
5:      STG     x21, g_argc
6:      LEAVE
        .size build_argv, . - build_argv

// ----------------------------------------------------------------------------
// engine_load(x0 = plat_env) -> LOAD_DONE, LOAD_WHOLE, or negative with
// ENV_ERRMSG. Runs before the platform leaves the firmware, on the boot core,
// as plain calls: nothing here or below it makes a system call.
//
// The model goes straight from the file into the layouts of the kernels the
// engine will run (aarch64/loader.s), so they are chosen here, the way
// main.s does: --kernel / --q4-kernel among the engine= words, or the
// selection table for this CPU and thread count. engine_init then names the
// same kernels on the engine's command line. Whatever the engine itself must
// refuse (an unknown kernel name, a kernel this CPU cannot run) is left to
// it: LOAD_WHOLE, and the engine says so when it starts.
// ----------------------------------------------------------------------------
        .type engine_load, %function
engine_load:
        ENTER
        mov     x19, x0
        ldr     x9, [x19, #ENV_FILE_SIZE]
        cbz     x9, .Lel_whole
        bl      build_argv
        ADRL    x20, g_argv
        LDG     x21, g_argc
        mov     x22, #0                         // --kernel value
        mov     x23, #0                         // --q4-kernel value
        mov     x24, #1
1:      add     x9, x24, #1
        cmp     x9, x21
        b.hs    3f
        ldr     x0, [x20, x24, lsl #3]
        ADRL    x1, s_kernel
        bl      str_eq
        cbz     x0, 2f
        add     x9, x24, #1
        ldr     x22, [x20, x9, lsl #3]
2:      ldr     x0, [x20, x24, lsl #3]
        ADRL    x1, s_q4kernel
        bl      str_eq
        cbz     x0, 21f
        add     x9, x24, #1
        ldr     x23, [x20, x9, lsl #3]
21:     add     x24, x24, #1
        b       1b
3:      mov     x27, #-1                        // --exact / --fast / --fast-prompt among the
        mov     x24, #1                         // engine= words (the last wins, as in main.s):
30:     cmp     x24, x21                        // the mode before q8_rt_init and the load
        b.hs    34f
        ldr     x0, [x20, x24, lsl #3]
        ADRL    x1, s_exact
        bl      str_eq
        cbz     x0, 31f
        mov     x27, #0
31:     ldr     x0, [x20, x24, lsl #3]
        ADRL    x1, s_fast
        bl      str_eq
        cbz     x0, 32f
        mov     x27, #1
32:     ldr     x0, [x20, x24, lsl #3]
        ADRL    x1, s_fastp
        bl      str_eq
        cbz     x0, 33f
        mov     x27, #2
33:     add     x24, x24, #1
        b       30b
34:     mov     x0, x27
        bl      mm_mode_set
        tbnz    x0, #63, .Lel_whole             // a one-mode build: the engine refuses it
        mov     x25, #-1
        mov     x26, #-1
        cbz     x22, 4f
        mov     x0, x22
        bl      q8_kernel_lookup
        tbnz    x0, #63, .Lel_whole
        mov     x25, x0
4:      cbz     x23, 5f
        mov     x0, x23
        bl      q4_kernel_lookup
        tbnz    x0, #63, .Lel_whole
        mov     x26, x0
5:      ldr     x24, [x19, #ENV_THREADS]        // threads=, or the engine's rule:
        cbnz    x24, 6f                         // every core, 1 to 32
        bl      plat_ncpus
        mov     x24, x0
        mov     x9, #1
        cmp     x24, #1
        csel    x24, x9, x24, lo
        mov     x9, #32
        cmp     x24, x9
        csel    x24, x9, x24, hi
6:      mov     x9, #64
        cmp     x24, x9
        csel    x24, x9, x24, hi
        bl      la_midr
        mov     x27, x0
        bl      la_hwcap2
        mov     x1, x24
        mov     x2, x25
        mov     x3, x27
        mov     x4, x26
        bl      q8_rt_init
        cbnz    x0, .Lel_whole
        add     x0, x19, #ENV_READ              // read, alloc, free: the loader's three
        ldr     x1, [x19, #ENV_FILE_SIZE]
        mov     x2, #0                          // nothing can be mapped here
        bl      model_load
        cbz     x0, 8f
        ADRL    x9, s_load_err
        cmn     x0, #5                          // -5: the loader's own line
        b.ne    7f
        LDG     x9, g_model_err
7:      str     x9, [x19, #ENV_ERRMSG]
        mov     x0, #-1
        b       9f
8:      mov     w9, #1
        STG     w9, g_preloaded
        mov     x0, #LOAD_DONE
        b       9f
.Lel_whole:
        mov     x0, #LOAD_WHOLE
9:      LEAVE
        .size engine_load, . - engine_load

// ----------------------------------------------------------------------------
// engine_init(x0 = plat_env) -> x0 = 0, or negative
// ----------------------------------------------------------------------------
        .type engine_init, %function
engine_init:
        ENTER
        mov     x19, x0
        ldp     x1, x2, [x19, #ENV_PAYLOAD]
        cbz     x1, 1f                          // engine_load took the file
        ldr     x0, [x19, #ENV_NAME]
        bl      la_add_file
1:      mov     x0, x19
        bl      build_argv
        ADRL    x20, g_argv
        LDG     x21, g_argc
        LDG     w9, g_preloaded                 // the kernels the model was laid out for
        cbz     w9, 5f
        bl      q8_kernel_name
        cbz     x0, 5f                          // a build without kernel selection
        ADRL    x9, s_kernel
        ARG     x9
        ARG     x0
        bl      q4_kernel_name
        ADRL    x9, s_q4kernel
        ARG     x9
        ARG     x0
5:      mov     x0, x21
        mov     x1, x20
        bl      la_start
        tbnz    x0, #63, 9f
        bl      la_resume                       // loads the model, sends READY
        cbnz    x0, 8f
        LDG     w9, g_have_ready
        cbz     w9, 8f
        // template ids: Qwen3's, or the ones a v3 model's READY frame carries
        ADRL    x9, g_tmpl
        ADRL    x10, qwen3_tmpl
        ldp     x11, x12, [x10]
        stp     x11, x12, [x9]
        ldp     x11, x12, [x10, #16]
        stp     x11, x12, [x9, #16]
        ldr     x11, [x10, #32]
        str     x11, [x9, #32]
        LDG     x10, g_ready_len
        cmp     x10, #READY_V3
        b.lo    7f
        ADRL    x10, g_ready                    // u32 9..16: the eight ids, 18: think newline
        add     x10, x10, #36
        ldp     w11, w12, [x10]
        stp     w11, w12, [x9]
        ldp     w11, w12, [x10, #8]
        stp     w11, w12, [x9, #8]
        ldp     w11, w12, [x10, #16]
        stp     w11, w12, [x9, #16]
        ldp     w11, w12, [x10, #24]
        stp     w11, w12, [x9, #24]
        sub     x10, x10, #36
        str     wzr, [x9, #T_SYSTEM]
        ldr     w11, [x10, #72]
        str     w11, [x9, #T_THINK_NL]
7:      mov     x0, #0
        b       9f
8:      LDG     x0, g_la_exit_code
        neg     x0, x0
        sub     x0, x0, #1
9:      LEAVE
        .size engine_init, . - engine_init

// fmt_u(x0 = value, x1 = buffer of 24 bytes): decimal, NUL-terminated
fmt_u:
        add     x9, x1, #23
        strb    wzr, [x9]
        mov     x11, #10
1:      udiv    x12, x0, x11
        msub    x13, x12, x11, x0
        add     w13, w13, #'0'
        strb    w13, [x9, #-1]!
        mov     x0, x12
        cbnz    x0, 1b
2:      ldrb    w13, [x9], #1                   // move to the front
        strb    w13, [x1], #1
        cbnz    w13, 2b
        ret

// ----------------------------------------------------------------------------
// engine_info(x0 = struct engine_info *)
// ----------------------------------------------------------------------------
        .type engine_info, %function
engine_info:
        ADRL    x9, s_model_id
        LDG     x10, g_ready_len
        cmp     x10, #READY_V3
        b.lo    1f
        ADRL    x9, s_model_id_v3
1:      str     x9, [x0, #EI_NAME]
        ADRL    x10, g_ready                    // READY payload
        ldr     w9, [x10, #8]
        str     x9, [x0, #EI_CTX]
        ldr     w9, [x10, #16]
        str     x9, [x0, #EI_MAX_TOKENS]
        ldr     w9, [x10, #32]
        str     x9, [x0, #EI_THREADS]
        ret
        .size engine_info, . - engine_info

// ----------------------------------------------------------------------------
// engine_generate(x0 = gen_req) -> x0 = GEN_* status, negative if the engine
// is gone. Prompt layout (Qwen3 template):
//   <|im_start|>{role}\n{content}<|im_end|>\n   per message
//   <|im_start|>assistant\n  and, unless thinking is on, <think>\n\n</think>\n\n
// Earlier assistant messages keep only the text after their last </think>.
// x20 = write pointer, x21 = payload end, x22 = open TOKENS segment or 0,
// x23 = segments
// ----------------------------------------------------------------------------
.macro  TOK which
        ADRL    x9, g_tmpl
        ldr     w0, [x9, #\which]
        bl      .Ladd_tok
.endm
        .type engine_generate, %function
engine_generate:
        ENTER
        mov     x19, x0
        str     xzr, [x19, #GR_ERRMSG]
        ADRL    x24, g_tx
        add     x20, x24, #8 + 32
        add     x21, x24, #8
        add     x21, x21, #W_MAX_PAYLOAD
        mov     x22, #0
        mov     x23, #0
        ldr     x25, [x19, #GR_NMSG]
        ldr     x26, [x19, #GR_MSGS]
.Lmsg:  cbz     x25, .Lmsgs_done
        TOK     T_IM_START
        ldr     x9, [x26, #MSG_ROLE]
        ADRL    x10, g_tmpl
        ldr     w0, [x10, #T_USER]
        cmp     x9, #ROLE_USER
        b.eq    1f
        ldr     w0, [x10, #T_ASSISTANT]
        cmp     x9, #ROLE_ASSISTANT
        b.eq    1f
        ldr     w0, [x10, #T_SYSTEM]
        cbnz    w0, 1f
        mov     x22, #0                         // no id for "system": the role name as text
        add     x9, x20, #8 + 6
        cmp     x9, x21
        b.hi    .Ltoo_long
        mov     w9, #SEG_TEXT
        mov     w10, #6
        stp     w9, w10, [x20], #8
        add     x23, x23, #1
        ldr     w9, =0x74737973                 // "syst"
        str     w9, [x20], #4
        mov     w9, #0x6D65                     // "em"
        strh    w9, [x20], #2
        b       11f
1:      bl      .Ladd_tok
11:     TOK     T_NL
        ldp     x27, x28, [x26, #MSG_TEXT]      // text, length
        ldr     x9, [x26, #MSG_ROLE]
        cmp     x9, #ROLE_ASSISTANT
        b.ne    4f
        // keep what follows the last "</think>", without leading newlines
        cmp     x28, #8
        b.lo    4f
        sub     x10, x28, #8                    // candidate offset, from the end
2:      add     x11, x27, x10
        ldr     x12, [x11]
        ldr     x13, =0x3E6B6E6968742F3C        // "</think>"
        cmp     x12, x13
        b.eq    3f
        cbz     x10, 4f
        sub     x10, x10, #1
        b       2b
3:      add     x10, x10, #8
        add     x27, x27, x10
        sub     x28, x28, x10
31:     cbz     x28, 4f
        ldrb    w9, [x27]
        cmp     w9, #'\n'
        b.ne    4f
        add     x27, x27, #1
        sub     x28, x28, #1
        b       31b
4:      cbz     x28, 5f
        mov     x22, #0                         // close the TOKENS segment
        add     x9, x20, #8
        add     x9, x9, x28
        cmp     x9, x21
        b.hi    .Ltoo_long
        mov     w9, #SEG_TEXT
        stp     w9, w28, [x20], #8
        add     x23, x23, #1
        mov     x0, x20
        mov     x1, x27
        mov     x2, x28
        bl      k_memcpy
        mov     x20, x0
5:      TOK     T_IM_END
        TOK     T_NL
        add     x26, x26, #MSG_SIZE
        sub     x25, x25, #1
        b       .Lmsg
.Lmsgs_done:
        TOK     T_IM_START
        TOK     T_ASSISTANT
        TOK     T_NL
        ldr     x9, [x19, #GR_FLAGS]
        tbnz    x9, #0, 60f
        TOK     T_THINK_START
        TOK     T_NL2
        TOK     T_THINK_END
        TOK     T_NL2
        b       6f
60:     ADRL    x9, g_tmpl                      // thinking: Qwen3.5 opens the block itself
        ldr     w9, [x9, #T_THINK_NL]
        cbz     w9, 6f
        TOK     T_THINK_START
        TOK     T_NL
6:      // frame header and the fixed part of the request
        sub     x9, x20, x24
        sub     x9, x9, #8
        str     w9, [x24]                       // payload length
        mov     w9, #(1 | (WT_GENERATE << 8))   // version 1, GENERATE
        str     w9, [x24, #4]
        mov     w9, #(WF_RESET | WF_SEED)
        ldr     x10, [x19, #GR_FLAGS]
        tbz     x10, #0, 7f
        orr     w9, w9, #WF_THINK
7:      str     w9, [x24, #8]
        ldr     x9, [x19, #GR_MAX_TOKENS]
        str     w9, [x24, #12]
        ldr     x9, [x19, #GR_TEMP]             // temperature, top_p
        str     x9, [x24, #16]
        ldr     x9, [x19, #GR_SEED]
        str     x9, [x24, #24]
        str     w23, [x24, #32]
        str     wzr, [x24, #36]
        sub     x9, x20, x24
        STG     x9, g_tx_len
        STG     xzr, g_tx_pos
        STG     x19, g_req
        STG     xzr, g_done
        STG     xzr, g_err
        STG     xzr, g_cancel
        bl      la_resume
        STG     xzr, g_req
        cbz     x0, 8f
        mov     x0, #-1                         // the engine exited
        b       .Lgen_ret
8:      LDG     x9, g_done
        cbz     x9, 9f
        mov     x0, #GEN_OK
        b       .Lgen_ret
9:      LDG     x9, g_err
        cmp     x9, #WE_PROMPT_LEN
        b.eq    .Ltoo_long
        ADRL    x9, g_errmsg
        str     x9, [x19, #GR_ERRMSG]
        mov     x0, #GEN_BAD_REQUEST
        b       .Lgen_ret
.Ltoo_long:
        mov     x0, #GEN_TOO_LONG
.Lgen_ret:
        LEAVE

// append token w0 to the open TOKENS segment (start one if needed)
.Ladd_tok:
        cbnz    x22, 1f
        add     x9, x20, #12
        cmp     x9, x21
        b.hi    2f
        mov     x22, x20
        mov     w9, #SEG_TOKENS
        stp     w9, wzr, [x20], #8
        add     x23, x23, #1
1:      add     x9, x20, #4
        cmp     x9, x21
        b.hi    2f
        str     w0, [x20], #4
        ldr     w9, [x22, #4]
        add     w9, w9, #1
        str     w9, [x22, #4]
        ret
2:      mov     x0, #GEN_TOO_LONG               // unwinds engine_generate
        b       .Lgen_ret
        .size engine_generate, . - engine_generate
        .ltorg

// ----------------------------------------------------------------------------
// guest_stdin(x0 = buf, x1 = n) -> bytes copied, or -1: nothing queued
// ----------------------------------------------------------------------------
        .type guest_stdin, %function
guest_stdin:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        LDG     x9, g_tx_pos
        LDG     x10, g_tx_len
        subs    x11, x10, x9
        b.hi    1f
        mov     x0, #-1
        b       2f
1:      cmp     x1, x11
        csel    x19, x1, x11, lo
        add     x10, x9, x19
        STG     x10, g_tx_pos
        ADRL    x1, g_tx
        add     x1, x1, x9
        mov     x2, x19
        bl      k_memcpy
        mov     x0, x19
2:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size guest_stdin, . - guest_stdin

// guest_poll() -> 1 once when the request should stop (a CANCEL frame is queued)
        .type guest_poll, %function
guest_poll:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDG     x9, g_req
        cbz     x9, 8f
        LDG     x10, g_cancel
        cmp     x10, #2
        b.eq    8f                              // already sent
        cbnz    x10, 1f
        ldr     x10, [x9, #GR_POLL]
        cbz     x10, 8f
        ldr     x0, [x9, #GR_CTX]
        blr     x10
        cbz     x0, 8f
1:      mov     x9, #2
        STG     x9, g_cancel
        ADRL    x9, g_tx
        movz    x10, #(1 | (WT_CANCEL << 8)), lsl #32
        str     x10, [x9]                       // length 0, version 1, CANCEL
        mov     x10, #8
        STG     x10, g_tx_len
        STG     xzr, g_tx_pos
        mov     x0, #1
        b       9f
8:      mov     x0, #0
9:      ldp     x29, x30, [sp], #16
        ret
        .size guest_poll, . - guest_poll

// ----------------------------------------------------------------------------
// guest_stdout(x0 = buf, x1 = n): collect bytes, act on every complete frame
// ----------------------------------------------------------------------------
        .type guest_stdout, %function
guest_stdout:
        ENTER
        ADRL    x19, g_rx
        LDG     x20, g_rx_len
        add     x9, x20, x1
        cmp     x9, #RX_SIZE
        b.hi    9f                              // cannot happen with a sane guest
        mov     x21, x1
        mov     x1, x0
        add     x0, x19, x20
        mov     x2, x21
        bl      k_memcpy
        add     x20, x20, x21
        mov     x22, #0                         // start of the current frame
1:      sub     x9, x20, x22
        cmp     x9, #8
        b.lo    8f
        add     x23, x19, x22                   // frame
        ldr     w24, [x23]                      // payload length
        add     x10, x24, #8
        cmp     x9, x10
        b.lo    8f
        ldrb    w9, [x23, #5]
        add     x25, x23, #8                    // payload
        add     x22, x22, x10
        cmp     w9, #WT_TOKEN
        b.eq    .Ltoken
        cmp     w9, #WT_DONE
        b.eq    .Ldone
        cmp     w9, #WT_ERROR
        b.eq    .Lerror
        cmp     w9, #WT_READY
        b.ne    1b
        ADRL    x0, g_ready
        mov     x1, x25
        mov     x2, #READY_V3                   // 36 bytes, or 76 from a v3 model
        cmp     x24, x2
        csel    x2, x24, x2, lo
        STG     x2, g_ready_len
        bl      k_memcpy
        mov     w9, #1
        STG     w9, g_have_ready
        b       1b
.Ltoken:
        LDG     x26, g_req
        cbz     x26, 1b
        ldr     x9, [x26, #GR_EMIT]
        cbz     x9, 1b
        ldr     x0, [x26, #GR_CTX]
        add     x1, x25, #8
        ldr     w2, [x25, #4]
        blr     x9
        cbz     x0, 1b
        LDG     x9, g_cancel
        cbnz    x9, 1b
        mov     x9, #1
        STG     x9, g_cancel
        b       1b
.Ldone:
        LDG     x26, g_req
        cbz     x26, 1b
        ldr     w9, [x25, #0]                   // 1 EOS, 2 max, 3 ctx full, 4 cancelled
        mov     x10, #GS_STOP
        cmp     w9, #1
        b.eq    2f
        mov     x10, #GS_CANCELLED
        cmp     w9, #4
        b.hs    2f
        mov     x10, #GS_LENGTH
2:      str     x10, [x26, #GR_STOP]
        ldr     w9, [x25, #8]
        str     x9, [x26, #GR_NPROMPT]
        ldr     w9, [x25, #12]
        str     x9, [x26, #GR_NGEN]
        ldr     x9, [x25, #16]
        str     x9, [x26, #GR_PREFILL_NS]
        ldr     x9, [x25, #24]
        str     x9, [x26, #GR_DECODE_NS]
        mov     x9, #1
        STG     x9, g_done
        b       1b
.Lerror:
        ldr     w9, [x25, #0]
        STG     x9, g_err
        ldr     w2, [x25, #4]
        cmp     w2, #127
        mov     w9, #127
        csel    w2, w2, w9, lo
        ADRL    x0, g_errmsg
        add     x1, x25, #8
        mov     x26, x2
        bl      k_memcpy
        ADRL    x9, g_errmsg
        strb    wzr, [x9, x26]
        b       1b
8:      // keep the incomplete tail at the front
        sub     x2, x20, x22
        STG     x2, g_rx_len
        cbz     x22, 9f
        mov     x0, x19
        add     x1, x19, x22
        bl      k_memcpy                        // forward copy: overlap is safe
9:      LEAVE
        .size guest_stdout, . - guest_stdout

        .section .rodata
s_arg0:         .asciz "asm-llm"
s_m:            .asciz "-m"
s_t:            .asciz "-t"
s_c:            .asciz "-c"
s_worker:       .asciz "--worker"
s_kernel:       .asciz "--kernel"
s_q4kernel:     .asciz "--q4-kernel"
s_exact:        .asciz "--exact"
s_fast:         .asciz "--fast"
s_fastp:        .asciz "--fast-prompt"
s_load_err:     .asciz "error: failed to load .asmbin model\n"
s_model_id:     .asciz "qwen3"
s_model_id_v3:  .asciz "qwen3.5"
        .balign 4
qwen3_tmpl:     .long TOK_IM_START, TOK_IM_END, TOK_THINK_START, TOK_THINK_END
                .long TOK_USER, TOK_ASSISTANT, TOK_NL, TOK_NL2, TOK_SYSTEM, 0

        .bss
        .balign 16
g_argv:         .skip 8 * MAX_ARGS
g_argc:         .quad 0
g_preloaded:    .quad 0                         // engine_load loaded the model
g_num_t:        .skip 24
g_num_c:        .skip 24
g_ready:        .skip 80
g_ready_len:    .quad 0
g_tmpl:         .skip 40
g_have_ready:   .quad 0
g_req:          .quad 0
g_done:         .quad 0
g_err:          .quad 0
g_cancel:       .quad 0
g_tx_len:       .quad 0
g_tx_pos:       .quad 0
g_rx_len:       .quad 0
g_errmsg:       .skip 128
g_tx:           .skip 8 + W_MAX_PAYLOAD + 8
g_rx:           .skip RX_SIZE
