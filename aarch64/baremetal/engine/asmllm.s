// ============================================================================
// asmllm.s -- engine interface (docs/BAREMETAL.md) for the asm-llm inference engine.
//
// The engine objects of aarch64/*.s are linked in and run as a guest program
// (linux_abi.s) in worker mode: `asm-llm -m FILE --worker`. Before that, and
// before the platform leaves the firmware, engine_load calls the engine's
// loader directly (aarch64/loader.s), so the model file is read once, into
// the layouts of the kernels the guest will run.
// This file is the other end of the worker protocol (aarch64/DESIGN.md,
// "Worker mode"): engine_start renders the chat template into a GENERATE
// frame for a slot (`--slots N`, slots= in LLM.CFG), engine_step resumes the
// guest for one step (it yields at its poll between steps), and the TOKEN /
// DONE / ERROR frames of each slot become the callbacks and results of that
// slot's request. engine_generate is one request to its end (the console).
// The template is the one of
// server/template.go: Qwen3 token ids for .asmbin v1 / v2 models, and for a
// v3 model (Qwen3.5) the ids its READY frame carries.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    W_MAX_PAYLOAD,  65536           // a frame from the engine
        .equ    W_MAX_REQUEST,  1048576         // a frame to it (GENERATE), as the engines read
        .equ    WT_GENERATE,    0x01
        .equ    WT_CANCEL,      0x02
        .equ    WT_READY,       0x81
        .equ    WT_TOKEN,       0x82
        .equ    WT_DONE,        0x83
        .equ    WT_ERROR,       0x84
        .equ    WF_RESET,       1
        .equ    WF_THINK,       2
        .equ    WF_SEED,        4
        .equ    WF_GRAMMAR,     32
        .equ    WE_SCHEMA,      14
        .equ    SEG_TOKENS,     1
        .equ    SEG_TEXT,       2
        .equ    WE_PROMPT_LEN,  8
        .equ    RX_SIZE,        W_MAX_PAYLOAD + 4096
        .equ    MAX_ARGS,       32
        .equ    DEF_SLOTS,      4               // slots= absent (server/'s SLOTS default)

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
        ldr     x0, [x19, #ENV_SLOTS]           // slots=, default DEF_SLOTS: --slots N
        cmp     x0, #0
        mov     x9, #DEF_SLOTS
        csel    x0, x9, x0, eq
        STG     x0, g_want_slots
        cmp     x0, #2
        b.lo    21f
        ADRL    x1, g_num_s
        bl      fmt_u
        ADRL    x9, s_slots
        ARG     x9
        ADRL    x9, g_num_s
        ARG     x9
21:     // engine= words are appended as further arguments (split in place)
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
        mov     x28, #0                         // 1: x25 is the slots rule
        cbz     x22, 35f
        mov     x0, x22
        bl      q8_kernel_lookup
        tbnz    x0, #63, .Lel_whole
        mov     x25, x0
        b       4f
35:     // slots: il8mmla throughout where the CPU has i8mm, as main.s picks it
        // for --slots (batched decode needs it; same tokens batched or alone)
        LDG     x9, g_want_slots
        cmp     x9, #2
        b.lo    4f
        bl      la_hwcap2
        tbz     x0, #13, 4f                     // HWCAP2_I8MM
        ADRL    x0, s_il8mmla
        bl      q8_kernel_lookup
        tbnz    x0, #63, 4f                     // a build without it
        mov     x25, x0
        mov     x28, #1
4:      cbz     x23, 5f
        mov     x0, x23
        bl      q4_kernel_lookup
        tbnz    x0, #63, .Lel_whole
        mov     x26, x0
5:      ldr     x24, [x19, #ENV_THREADS]        // threads=, or the engine's rule:
        cbnz    x24, 6f                         // every core, 1 to 64
        bl      plat_ncpus
        mov     x24, x0
        mov     x9, #1
        cmp     x24, #1
        csel    x24, x9, x24, lo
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
        mov     x5, x28
        bl      q8_rt_init
        cbnz    x0, .Lel_whole
        bl      q8_sel_hold                     // the engine's startup line names
                                                // this choice, not its own --kernel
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
5:      mov     x9, #1
        STG     x9, g_nslots
        mov     x0, x21
        mov     x1, x20
        bl      la_start
        tbnz    x0, #63, 9f
        bl      la_resume                       // loads the model, sends READY
        STG     x0, g_gstate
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
        LDG     x9, g_nslots
        str     x9, [x0, #EI_SLOTS]
        ret
        .size engine_info, . - engine_info

// engine_slots() -> x0 = requests engine_start can run at once (the engine's
// READY frame: 1 without --slots, or for a model without batched decode)
        .global engine_slots
        .type engine_slots, %function
engine_slots:
        LDG     x0, g_nslots
        ret
        .size engine_slots, . - engine_slots

// ----------------------------------------------------------------------------
// build_generate(x0 = gen_req, x1 = slot) -> x0 = 0 and the GENERATE frame
// in g_tx (g_tx_len), or GEN_TOO_LONG. Prompt layout (Qwen3 template):
//   <|im_start|>{role}\n{content}<|im_end|>\n   per message
//   <|im_start|>assistant\n  and, unless thinking is on, <think>\n\n</think>\n\n
// Earlier assistant messages keep only the text after their last </think>.
// x20 = write pointer, x21 = payload end, x22 = open TOKENS segment or 0,
// x23 = segments; the slot at [sp, #96]
// ----------------------------------------------------------------------------
.macro  TOK which
        ADRL    x9, g_tmpl
        ldr     w0, [x9, #\which]
        bl      .Ladd_tok
.endm
        .type build_generate, %function
build_generate:
        ENTER   16
        mov     x19, x0
        str     x1, [sp, #96]
        ADRL    x24, g_tx
        add     x20, x24, #8 + 32
        add     x21, x24, #8
        add     x21, x21, #W_MAX_REQUEST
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
6:      ldr     w9, [x19, #GR_GKIND]            // structured output: the grammar block
        cbz     w9, 61f
        mov     w10, #0
        cmp     w9, #2
        b.ne    62f
        ldr     w10, [x19, #GR_SCHEMA_LEN]
62:     add     x11, x20, #8
        add     x11, x11, x10
        cmp     x11, x21
        b.hi    .Ltoo_long
        stp     w9, w10, [x20], #8
        mov     x0, x20
        ldr     x1, [x19, #GR_SCHEMA]
        mov     x2, x10
        add     x20, x20, x10
        cbz     x2, 61f
        bl      k_memcpy
61:     // frame header and the fixed part of the request
        sub     x9, x20, x24
        sub     x9, x9, #8
        str     w9, [x24]                       // payload length
        mov     w9, #(1 | (WT_GENERATE << 8))   // version 1, GENERATE, the slot
        ldr     x10, [sp, #96]
        orr     w9, w9, w10, lsl #16
        str     w9, [x24, #4]
        mov     w9, #(WF_RESET | WF_SEED)
        ldr     x10, [x19, #GR_FLAGS]
        tbz     x10, #0, 7f
        orr     w9, w9, #WF_THINK
7:      ldr     w10, [x19, #GR_GKIND]
        cbz     w10, 71f
        orr     w9, w9, #WF_GRAMMAR
71:     str     w9, [x24, #8]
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
        mov     x0, #0
        b       .Lgen_ret
.Ltoo_long:
        mov     x0, #GEN_TOO_LONG
.Lgen_ret:
        LEAVE   16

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
2:      mov     x0, #GEN_TOO_LONG               // unwinds build_generate
        b       .Lgen_ret
        .size build_generate, . - build_generate
        .ltorg

// ----------------------------------------------------------------------------
// engine_start(x0 = gen_req, x1 = slot) -> x0 = 0: the request runs in the slot
// (free: no request since its GR_DONE); GEN_TOO_LONG: it does not fit a frame;
// START_AGAIN: frames are still queued for the guest, call again after
// engine_step; negative: the engine is gone. Output comes through GR_EMIT
// while engine_step runs; at the end GR_STOP, the counts and times, GR_STATUS
// and GR_DONE = 1 are stored.
// ----------------------------------------------------------------------------
        .global engine_start
        .type engine_start, %function
engine_start:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        LDG     x9, g_dead
        mov     x0, #-1
        cbnz    x9, 9f
        LDG     x9, g_tx_len
        mov     x0, #START_AGAIN
        cbnz    x9, 9f                          // GENERATE only into an empty queue
        str     wzr, [x19, #GR_DONE]
        str     wzr, [x19, #GR_STATUS]
        str     xzr, [x19, #GR_ERRMSG]
        mov     x0, x19
        mov     x1, x20
        bl      build_generate
        cbnz    x0, 9f
        ADRL    x9, g_sl_req
        str     x19, [x9, x20, lsl #3]
        ADRL    x9, g_sl_cancel
        str     xzr, [x9, x20, lsl #3]
        mov     x0, #0
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size engine_start, . - engine_start

// engine_cancel(x0 = slot): the slot's request is to stop (once; a CANCEL
// frame for the guest). Leaf; clobbers x9-x13.
        .global engine_cancel
        .type engine_cancel, %function
engine_cancel:
        cmp     x0, #MAX_SLOTS
        b.hs    9f
        ADRL    x9, g_sl_req
        ldr     x10, [x9, x0, lsl #3]
        cbz     x10, 9f
        ADRL    x9, g_sl_cancel
        ldr     x10, [x9, x0, lsl #3]
        cbnz    x10, 9f
        mov     x10, #1
        str     x10, [x9, x0, lsl #3]
        LDG     x11, g_tx_len
        ADRL    x12, g_tx
        movz    x13, #(1 | (WT_CANCEL << 8)), lsl #32   // length 0, version 1, CANCEL
        orr     x13, x13, x0, lsl #48           // the slot
        str     x13, [x12, x11]
        add     x11, x11, #8
        STG     x11, g_tx_len
9:      ret
        .size engine_cancel, . - engine_cancel

// engine_step() -> x0 = 1: the engine has more to do; 0: it waits for a
// request; negative: it is gone (every running request is ended with
// GR_STATUS -1). Runs the guest until its next poll between two steps (one
// prompt chunk of each slot reading its prompt and one token of every slot
// generating), or until it waits for input.
        .global engine_step
        .type engine_step, %function
engine_step:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDG     x9, g_dead
        cbnz    x9, 8f
        LDG     x9, g_gstate
        cmp     x9, #2
        b.eq    1f                              // between two steps: go on
        LDG     x10, g_tx_len                   // waiting for input: only if there is some
        cbz     x10, 7f
1:      bl      la_resume
        cmp     x0, #1
        b.eq    6f
        STG     x0, g_gstate
        cmp     x0, #2
        cset    x0, eq
        b       9f
6:      mov     x9, #1                          // the guest has exited
        STG     x9, g_dead
        ADRL    x9, g_sl_req
        mov     x10, #0
        mov     w11, #1
        mov     w12, #-1
61:     ldr     x13, [x9, x10, lsl #3]
        cbz     x13, 62f
        str     w12, [x13, #GR_STATUS]
        str     w11, [x13, #GR_DONE]
        str     xzr, [x9, x10, lsl #3]
62:     add     x10, x10, #1
        cmp     x10, #MAX_SLOTS
        b.lo    61b
8:      mov     x0, #-1
        b       9f
7:      mov     x0, #0
9:      ldp     x29, x30, [sp], #16
        ret
        .size engine_step, . - engine_step

// engine_generate(x0 = gen_req) -> x0 = GEN_* status, negative if the engine
// is gone: one request in slot 0, to its end (the console). GR_POLL is asked
// between steps; nonzero cancels the request.
        .type engine_generate, %function
engine_generate:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
1:      mov     x0, x19
        mov     x1, #0
        bl      engine_start
        cmp     x0, #START_AGAIN
        b.ne    2f
        bl      engine_step
        tbz     x0, #63, 1b
        b       9f
2:      cbnz    x0, 9f
3:      bl      engine_step
        ldr     w9, [x19, #GR_DONE]
        cbnz    w9, 8f
        tbnz    x0, #63, 9f
        ldr     x9, [x19, #GR_POLL]
        cbz     x9, 3b
        ldr     x0, [x19, #GR_CTX]
        blr     x9
        cbz     x0, 3b
        mov     x0, #0
        bl      engine_cancel
        b       3b
8:      ldrsw   x0, [x19, #GR_STATUS]
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size engine_generate, . - engine_generate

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
        LDG     x9, g_tx_pos                    // all taken: the queue starts over
        LDG     x10, g_tx_len
        cmp     x9, x10
        b.lo    11f
        STG     xzr, g_tx_pos
        STG     xzr, g_tx_len
11:     mov     x0, x19
2:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size guest_stdin, . - guest_stdin

// guest_poll() -> 2 the first time (the guest polls between two steps: the
// platform runs first, linux_abi asks again when it is resumed), then 1 if
// frames are queued (GENERATE, CANCEL), else 0. Leaf.
        .type guest_poll, %function
guest_poll:
        LDG     x9, g_pyield
        cbnz    x9, 1f
        mov     x9, #1
        STG     x9, g_pyield
        mov     x0, #2
        ret
1:      STG     xzr, g_pyield
        LDG     x9, g_tx_pos
        LDG     x10, g_tx_len
        cmp     x10, x9
        cset    x0, hi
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
        ldrh    w27, [x23, #6]                  // the slot
        add     x25, x23, #8                    // payload
        add     x22, x22, x10
        mov     x26, #0                         // the slot's request, or 0
        cmp     x27, #MAX_SLOTS
        b.hs    10f
        ADRL    x10, g_sl_req
        ldr     x26, [x10, x27, lsl #3]
10:     cmp     w9, #WT_TOKEN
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
        LDG     x9, g_want_slots                // with --slots, the u32 after the
        cmp     x9, #2                          // 36, 64 or 76 bytes: the slots
        b.lo    1b
        mov     x10, #36
        cmp     x24, #68
        b.lo    11f
        mov     x10, #64
        cmp     x24, #80
        b.lo    11f
        mov     x10, #76
11:     add     x11, x10, #4
        cmp     x24, x11
        b.lo    1b
        ldr     w9, [x25, x10]
        cbz     w9, 1b
        cmp     w9, #MAX_SLOTS
        b.hi    1b
        STG     x9, g_nslots
        b       1b
.Ltoken:
        cbz     x26, 1b
        ldr     x9, [x26, #GR_EMIT]
        cbz     x9, 1b
        ldr     x0, [x26, #GR_CTX]
        add     x1, x25, #8
        ldr     w2, [x25, #4]
        blr     x9
        cbz     x0, 1b
        mov     x0, x27                         // the receiver wants no more
        bl      engine_cancel
        b       1b
.Ldone:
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
        mov     w9, #GEN_OK
        b       .Lended
.Lerror:                                        // a refused request: its message, kept
        cbz     x26, 1b                         // per slot (a refused schema's after
        ADRL    x0, g_errmsg                    // "response_format: ")
        add     x0, x0, x27, lsl #8
        mov     x28, #0
        mov     w3, #255
        ldr     w10, [x25, #0]
        cmp     w10, #WE_SCHEMA
        b.ne    12f
        ADRL    x1, s_rf_prefix
        mov     x2, #17
        mov     x28, #17
        bl      k_memcpy
        mov     w3, #255 - 17
12:     ldr     w2, [x25, #4]
        cmp     w2, w3
        csel    w2, w2, w3, lo
        add     x1, x25, #8
        add     x28, x28, x2
        bl      k_memcpy
        ADRL    x9, g_errmsg
        add     x9, x9, x27, lsl #8
        strb    wzr, [x9, x28]
        str     x9, [x26, #GR_ERRMSG]
        ldr     w10, [x25, #0]
        mov     w9, #GEN_BAD_SCHEMA
        cmp     w10, #WE_SCHEMA
        b.eq    .Lended
        mov     w9, #GEN_BAD_REQUEST
        cmp     w10, #WE_PROMPT_LEN
        b.ne    .Lended
        mov     w9, #GEN_TOO_LONG
.Lended:                                        // w9 = status: the request is over,
        str     w9, [x26, #GR_STATUS]           // the slot free
        mov     w9, #1
        str     w9, [x26, #GR_DONE]
        ADRL    x10, g_sl_req
        str     xzr, [x10, x27, lsl #3]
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
s_rf_prefix:    .ascii "response_format: "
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
s_slots:        .asciz "--slots"
s_il8mmla:      .asciz "il8mmla"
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
g_num_s:        .skip 24
        .global g_want_slots                    // transformer.s (BM_KV): KV caches for these
g_want_slots:   .quad 0                         // slots asked for (--slots when 2 or more)
g_nslots:       .quad 0                         // slots the engine has (READY)
g_gstate:       .quad 0                         // the guest: 0 waits for input, 2 between two steps
g_pyield:       .quad 0                         // guest_poll has yielded once for this poll
g_dead:         .quad 0                         // the guest has exited
g_sl_req:       .skip 8 * MAX_SLOTS             // the request of each slot, or 0
g_sl_cancel:    .skip 8 * MAX_SLOTS             // its CANCEL is queued
g_tx_len:       .quad 0                         // frames for the guest: g_tx[pos, len)
g_tx_pos:       .quad 0
g_rx_len:       .quad 0
g_errmsg:       .skip 256 * MAX_SLOTS
g_tx:           .skip 8 + W_MAX_REQUEST + 8 * MAX_SLOTS + 64
g_rx:           .skip RX_SIZE
