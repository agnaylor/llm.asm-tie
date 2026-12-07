// ============================================================================
// echo.s -- a model-free engine: the smallest implementation of the engine
// interface (docs/BAREMETAL.md), written directly against the platform services.
// It answers with the last message in upper case, 16 bytes per "token", one
// piece per engine_step for each of its slots= requests at once.
// The conversion runs through plat_parallel_for, so booting this engine
// exercises the platform, the HTTP path and the core pool without any model.
// Build with BM_ENGINE=echo.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    PIECE,          16
        .equ    CHUNK,          256             // bytes per parallel-for index
        .equ    BUF_SIZE,       262144
        .equ    CHECK_N,        1000
        .equ    DEF_SLOTS,      4
        // a slot: its request, the upper-cased text, how much of it is out
        .equ    ES_REQ,         0
        .equ    ES_LEN,         8
        .equ    ES_SENT,        16
        .equ    ES_PIECES,      24
        .equ    ES_CANCEL,      32
        .equ    ES_BUF,         40              // BUF_SIZE bytes
        .equ    ES_SIZE,        48

        .text
        .global engine_load, engine_init, engine_info, engine_generate
        .global engine_slots, engine_start, engine_cancel, engine_step

// engine_load(x0 = plat_env) -> LOAD_WHOLE: no model here; a payload file, if
// there is one, arrives whole in ENV_PAYLOAD as before.
        .type engine_load, %function
engine_load:
        mov     x0, #LOAD_WHOLE
        ret
        .size engine_load, . - engine_load

// engine_init(x0 = plat_env) -> 0. Checks the pool: CHECK_N indices, each
// adding its number to one sum, must give CHECK_N * (CHECK_N - 1) / 2.
        .type engine_init, %function
engine_init:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ldr     x19, [x0, #ENV_SLOTS]           // slots=: requests at once
        mov     x9, #DEF_SLOTS
        cmp     x19, #0
        csel    x19, x9, x19, eq
        STG     x19, g_nslots
        ADRL    x20, g_es                       // a buffer for each
1:      mov     x0, #BUF_SIZE
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x20, #ES_BUF]
        add     x20, x20, #ES_SIZE
        subs    x19, x19, #1
        b.ne    1b
        STG     xzr, g_sum
        ADRL    x0, check_fn
        mov     x1, #0
        mov     x2, #CHECK_N
        bl      plat_parallel_for
        LDG     x9, g_sum
        ldr     x10, =CHECK_N * (CHECK_N - 1) / 2
        cmp     x9, x10
        b.ne    8f
        mov     x0, #0
        b       9f
8:      mov     x0, #-1
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size engine_init, . - engine_init
        .ltorg

// (arg, index, worker)
check_fn:
        ADRL    x9, g_sum
        ldaddal x1, x10, [x9]
        ret

        .type engine_info, %function
engine_info:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        ADRL    x9, s_name
        str     x9, [x19, #EI_NAME]
        mov     x9, #BUF_SIZE
        str     x9, [x19, #EI_CTX]
        mov     x9, #32768
        str     x9, [x19, #EI_MAX_TOKENS]
        bl      plat_ncpus
        str     x0, [x19, #EI_THREADS]
        LDG     x9, g_nslots
        str     x9, [x19, #EI_SLOTS]
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size engine_info, . - engine_info

// engine_slots() -> x0 = requests at once (slots=, default 4, at most MAX_SLOTS)
        .type engine_slots, %function
engine_slots:
        LDG     x0, g_nslots
        ret
        .size engine_slots, . - engine_slots

// engine_start(x0 = gen_req, x1 = slot) -> 0, GEN_BAD_REQUEST, GEN_TOO_LONG.
// The last message is upper-cased into the slot's buffer now; engine_step
// emits it a piece at a time.
        .type engine_start, %function
engine_start:
        ENTER
        mov     x19, x0
        mov     x20, x1
        str     wzr, [x19, #GR_DONE]
        str     wzr, [x19, #GR_STATUS]
        str     xzr, [x19, #GR_ERRMSG]
        ldr     x9, [x19, #GR_NMSG]
        cbnz    x9, 1f
        mov     x0, #GEN_BAD_REQUEST
        b       9f
1:      ldr     x10, [x19, #GR_MSGS]
        sub     x9, x9, #1
        mov     x11, #MSG_SIZE
        madd    x10, x9, x11, x10
        ldp     x21, x22, [x10, #MSG_TEXT]      // last message
        cmp     x22, #BUF_SIZE
        b.ls    2f
        mov     x0, #GEN_TOO_LONG
        b       9f
2:      ADRL    x23, g_es
        mov     x9, #ES_SIZE
        madd    x23, x20, x9, x23               // the slot
        STG     x21, g_src
        STG     x22, g_len
        ldr     x9, [x23, #ES_BUF]
        STG     x9, g_buf
        ADRL    x0, upper_fn
        mov     x1, #0
        add     x2, x22, #CHUNK - 1
        lsr     x2, x2, #8
        bl      plat_parallel_for
        str     x22, [x23, #ES_LEN]
        stp     xzr, xzr, [x23, #ES_SENT]       // and ES_PIECES
        str     xzr, [x23, #ES_CANCEL]
        str     x19, [x23, #ES_REQ]
        mov     x0, #0
9:      LEAVE
        .size engine_start, . - engine_start

// engine_cancel(x0 = slot)
        .type engine_cancel, %function
engine_cancel:
        cmp     x0, #MAX_SLOTS
        b.hs    1f
        ADRL    x9, g_es
        mov     x10, #ES_SIZE
        madd    x9, x0, x10, x9
        mov     x10, #1
        str     x10, [x9, #ES_CANCEL]
1:      ret
        .size engine_cancel, . - engine_cancel

// engine_step() -> x0 = 1 while a request runs, 0 when none does: each running
// request gets one piece (or ends: all sent, max_tokens, cancelled, or its
// receiver wants no more)
        .type engine_step, %function
engine_step:
        ENTER
        ADRL    x19, g_es
        mov     x20, #0                         // slot
        mov     x21, #0                         // still running
1:      ldr     x22, [x19, #ES_REQ]
        cbz     x22, 8f
        ldp     x23, x24, [x19, #ES_SENT]       // bytes emitted, pieces
        ldr     x25, [x19, #ES_LEN]
        mov     x26, #GS_CANCELLED
        ldr     x9, [x19, #ES_CANCEL]
        cbnz    x9, 6f
        mov     x26, #GS_STOP
        cmp     x23, x25
        b.hs    6f
        mov     x26, #GS_LENGTH
        ldr     x9, [x22, #GR_MAX_TOKENS]
        cmp     x24, x9
        b.hs    6f
        sub     x2, x25, x23
        mov     x9, #PIECE
        cmp     x2, x9
        csel    x2, x2, x9, lo
        mov     x27, x2
        ldr     x0, [x22, #GR_CTX]
        ldr     x1, [x19, #ES_BUF]
        add     x1, x1, x23
        ldr     x9, [x22, #GR_EMIT]
        blr     x9
        add     x23, x23, x27
        add     x24, x24, #1
        stp     x23, x24, [x19, #ES_SENT]
        mov     x26, #GS_CANCELLED
        cbnz    x0, 6f
        mov     x21, #1
        b       8f
6:      str     x26, [x22, #GR_STOP]
        str     x25, [x22, #GR_NPROMPT]
        str     x24, [x22, #GR_NGEN]
        str     xzr, [x22, #GR_PREFILL_NS]
        str     xzr, [x22, #GR_DECODE_NS]
        str     wzr, [x22, #GR_STATUS]
        mov     w9, #1
        str     w9, [x22, #GR_DONE]
        str     xzr, [x19, #ES_REQ]
8:      add     x19, x19, #ES_SIZE
        add     x20, x20, #1
        cmp     x20, #MAX_SLOTS
        b.lo    1b
        mov     x0, x21
        LEAVE
        .size engine_step, . - engine_step

// engine_generate(x0 = gen_req) -> GEN_*: one request in slot 0, to its end
// (the console); GR_POLL between pieces, nonzero cancels
        .type engine_generate, %function
engine_generate:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        mov     x1, #0
        bl      engine_start
        cbnz    x0, 9f
1:      ldr     w9, [x19, #GR_DONE]
        cbnz    w9, 8f
        ldr     x9, [x19, #GR_POLL]
        cbz     x9, 2f
        ldr     x0, [x19, #GR_CTX]
        blr     x9
        cbz     x0, 2f
        mov     x0, #0
        bl      engine_cancel
2:      bl      engine_step
        b       1b
8:      mov     x0, #GEN_OK
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size engine_generate, . - engine_generate

// (arg, index, worker): upper-case CHUNK bytes of the source into the buffer
upper_fn:
        LDG     x9, g_src
        LDG     x10, g_len
        LDG     x11, g_buf
        lsl     x12, x1, #8
        add     x13, x12, #CHUNK
        cmp     x13, x10
        csel    x13, x13, x10, lo
1:      cmp     x12, x13
        b.hs    2f
        ldrb    w14, [x9, x12]
        sub     w15, w14, #'a'
        cmp     w15, #25
        sub     w15, w14, #32
        csel    w14, w15, w14, ls
        strb    w14, [x11, x12]
        add     x12, x12, #1
        b       1b
2:      ret

        .section .rodata
s_name: .asciz "echo"

        .bss
        .balign 8
g_buf:  .quad 0
g_sum:  .quad 0
g_src:  .quad 0
g_len:  .quad 0
g_nslots: .quad 0
g_es:   .skip MAX_SLOTS * ES_SIZE
