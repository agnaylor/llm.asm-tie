// ============================================================================
// main.s -- what the machine does once the platform is up: start the engine,
// then serve HTTP (default) or fall back to the serial console.
// Talks to the payload only through the engine interface (docs/BAREMETAL.md).
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    LINE_MAX,       4096

        .text
        .global plat_main, g_engine_info, env_fill, g_unprot, g_allow_unprot

// ----------------------------------------------------------------------------
// Memory protection. Without page tables of our own (mmu.s found no memory
// for them) the firmware's map stays: no write-xor-execute, no guard pages.
// The image then refuses to serve unless told otherwise: a line
// TIE_ALLOW_UNPROTECTED_MEMORY=1 in the cloud's user data (metadata.s; any other
// value there refuses), else allow_unprotected_memory=1 in LLM.CFG. Allowed, it
// serves with a warning, and /readyz names what is missing.
// ----------------------------------------------------------------------------

// prot_note(): what is missing, in g_unprot (0: nothing)
        .type prot_note, %function
prot_note:
        ENTER
        LDG     x9, g_mmu_fw
        cbz     x9, 1f
        ADRL    x9, s_no_pt
        STG     x9, g_unprot
        KPUTS   "warning: no memory protection (no page tables): the image will not serve unless TIE_ALLOW_UNPROTECTED_MEMORY=1\n"
1:      LEAVE
        .size prot_note, . - prot_note

// prot_gate(): returns if protected or allowed, otherwise refuses and stops
        .type prot_gate, %function
prot_gate:
        ENTER
        LDG     x19, g_unprot
        cbz     x19, 9f
        LDG     x9, g_allow_unprot              // from the user data: 1 allowed, 2 not
        cbnz    x9, 2f
        ADRL    x9, g_cfg
        ldr     x0, [x9, #CFG_UNPROT]
        ADRL    x1, s_one
        cbz     x0, 1f
        bl      k_streq
        cbz     x0, 1f
        mov     x9, #1
        b       2f
1:      mov     x9, #2
2:      cmp     x9, #1
        b.ne    3f
        KPUTS   "\n**********************************************************************\n"
        KPUTS   "WARNING: SERVING WITHOUT MEMORY PROTECTION ("
        mov     x0, x19
        bl      kputs
        KPUTS   ")\nTIE_ALLOW_UNPROTECTED_MEMORY is set: a memory-safety bug in the request path\n"
        KPUTS   "can take over the machine. /readyz reports it.\n"
        KPUTS   "**********************************************************************\n"
        b       9f
3:      KPUTS   "error: refusing to serve without memory protection ("
        mov     x0, x19
        bl      kputs
        KPUTS   "); TIE_ALLOW_UNPROTECTED_MEMORY=1 in the user data or allow_unprotected_memory=1 in LLM.CFG overrides\n"
        mov     x0, #3
        bl      plat_exit
9:      LEAVE
        .size prot_gate, . - prot_gate

        .type plat_main, %function
plat_main:
        ENTER
        KPUTS   "platform: EL"
        LDG     w9, g_el2
        add     x0, x9, #1
        bl      kputu
        KPUTS   ", "
        bl      plat_ncpus
        bl      kputu
        KPUTS   " cpus, "
        bl      plat_mem_total
        lsr     x0, x0, #20
        bl      kputu
        KPUTS   " MiB free, payload "
        LDG     x0, g_payload_len
        bl      kputu
        KPUTS   " bytes, loaded "
        ADRL    x9, g_load
        ldr     x0, [x9, #LOAD_MEM]
        bl      kputu
        KPUTS   " bytes\n"
        bl      prot_note
        ADRL    x19, g_cfg
.ifdef BM_SELFTEST
        ldr     x0, [x19, #CFG_SELFTEST]
        cbz     x0, 0f
        bl      selftest_run
0:
.endif
        ADRL    x20, g_env                      // filled before engine_load (env_fill)
        LDG     x9, g_payload
        LDG     x10, g_payload_len
        stp     x9, x10, [x20, #ENV_PAYLOAD]
        stp     xzr, xzr, [x20, #ENV_READ]      // the load step is over
        str     xzr, [x20, #ENV_FREE]
        ADRL    x9, g_load
        ldr     x9, [x9, #LOAD_FAILED]
        cbz     x9, 0f
        ldr     x0, [x20, #ENV_ERRMSG]          // said on the firmware's console already
        cbz     x0, 1f
        bl      kputs
1:      KPUTS   "engine_load failed\n"
        mov     x0, #2
        bl      plat_exit
0:
        mov     w0, #MEM_ENGINE0
        bl      boot_mem_mark
        bl      plat_mem_total                  // what the platform needs after the engine
        ldr     x9, [x20, #ENV_SLOTS]           // has started stays out of its reach:
        mov     x10, #BM_DEF_SLOTS              // answer buffers for the slots asked for,
        cmp     x9, #0                          // network rings, a margin
        csel    x9, x10, x9, eq
        mov     x10, #MEM_PER_SLOT
        mov     x11, #MEM_SPARE
        madd    x9, x9, x10, x11
        subs    x0, x0, x9
        csel    x0, xzr, x0, ls
        STG     x0, g_mem_cap
        mov     x0, x20
        bl      engine_init
        mov     x21, x0
        STG     xzr, g_mem_cap
        mov     w0, #MEM_ENGINE1
        bl      boot_mem_mark
        mov     w0, #BOOT_ENGINE
        bl      boot_mark
        mov     x0, x21
        cbz     x0, 1f
        KPUTS   "engine_init failed\n"
        mov     x0, #2
        bl      plat_exit
1:      ADRL    x21, g_engine_info
        mov     x0, x21
        bl      engine_info
        ldr     x9, [x19, #CFG_NAME]            // name= overrides the model id
        cbz     x9, 2f
        str     x9, [x21, #EI_NAME]
2:      KPUTS   "engine: "
        ldr     x0, [x21, #EI_NAME]
        bl      kputs
        KPUTS   ", context "
        ldr     x0, [x21, #EI_CTX]
        bl      kputu
        KPUTS   ", threads "
        ldr     x0, [x21, #EI_THREADS]
        bl      kputu
        KPUTS   "\n"

        ldr     x9, [x19, #CFG_MODE]
        ldrb    w9, [x9]
        cmp     w9, #'s'
        b.ne    .Lconsole
        bl      net_start
        cbnz    x0, 3f
        bl      md_token                        // TIE_TOKEN from the cloud's user data
        bl      prot_gate
        bl      tcp_cap_note                    // the TCP per-peer cap (tcp.s)
        bl      http_serve                      // does not return
3:      KPUTS   "no network: serial console\n"
        mov     w0, #0
        bl      boot_print

.Lconsole:
        bl      prot_gate
        ADRL    x22, g_req
        ADRL    x23, g_msg
        mov     x9, #1
        str     x9, [x22, #GR_NMSG]
        str     x23, [x22, #GR_MSGS]
        mov     x9, #ROLE_USER
        str     x9, [x23, #MSG_ROLE]
        ldr     x0, [x19, #CFG_MAXTOK]
        bl      cfg_num
        cbnz    x0, 4f
        mov     x0, #128
4:      str     x0, [x22, #GR_MAX_TOKENS]
        movz    w9, #0x3333
        movk    w9, #0x3F73, lsl #16            // top_p 0.95, temperature 0
        str     wzr, [x22, #GR_TEMP]
        str     w9, [x22, #GR_TOP_P]
        mov     x9, #42
        str     x9, [x22, #GR_SEED]
        str     xzr, [x22, #GR_FLAGS]
        ADRL    x9, console_poll
        str     x9, [x22, #GR_POLL]

        ldr     x24, [x19, #CFG_PROMPT]
        cbz     x24, .Lrepl
        // one prompt, raw bytes between two marker lines, then exit
        mov     x0, x24
        bl      k_strlen
        stp     x24, x0, [x23, #MSG_TEXT]
        ADRL    x9, emit_raw
        str     x9, [x22, #GR_EMIT]
        KPUTS   "[generate]\n"
        mov     x0, x22
        bl      engine_generate
        mov     x25, x0
        bl      print_done
        mov     x0, x25
        bl      plat_exit

.Lrepl:
        ADRL    x9, emit_text
        str     x9, [x22, #GR_EMIT]
        KPUTS   "one prompt per line, Ctrl-D to stop\n"
5:      KPUTS   "> "
        ADRL    x0, g_line
        mov     x1, #LINE_MAX
        bl      con_readline
        tbnz    x0, #63, 6f
        cbz     x0, 5b
        ADRL    x9, g_line
        stp     x9, x0, [x23, #MSG_TEXT]
        mov     x0, x22
        bl      engine_generate
        mov     x25, x0
        bl      print_done
        tbz     x25, #63, 5b
6:      mov     x0, #0
        bl      plat_exit
        .size plat_main, . - plat_main

// "[done status=S stop=R prompt=P completion=C]"; x25 = status, x22 = request
print_done:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        KPUTS   "\n[done status="
        mov     x0, x25
        tbz     x25, #63, 1f
        KPUTS   "-"
        neg     x0, x25
1:      bl      kputu
        KPUTS   " stop="
        ldr     x0, [x22, #GR_STOP]
        bl      kputu
        KPUTS   " prompt="
        ldr     x0, [x22, #GR_NPROMPT]
        bl      kputu
        KPUTS   " completion="
        ldr     x0, [x22, #GR_NGEN]
        bl      kputu
        KPUTS   "]\n"
        ldp     x29, x30, [sp], #16
        ret

// poll callback of the console: a stop request cuts the answer short after
// stop_ms
console_poll:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      power_poll
        cbz     x0, 1f
        bl      power_expired
1:      ldp     x29, x30, [sp], #16
        ret

// emit callbacks of the console: (ctx, bytes, n) -> 0
emit_raw:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x1
        add     x20, x1, x2
1:      cmp     x19, x20
        b.hs    2f
        ldrb    w0, [x19], #1
        bl      kputc
        b       1b
2:      mov     x0, #0
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
emit_text:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x0, x1
        mov     x1, x2
        bl      kwrite
        mov     x0, #0
        ldp     x29, x30, [sp], #16
        ret

// env_fill() -> x0 = g_env with what LLM.CFG says (name, threads, context,
// engine options). Called by efi.s before engine_load.
        .type env_fill, %function
env_fill:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADRL    x19, g_cfg
        ADRL    x20, g_env
        ldr     x9, [x19, #CFG_MODEL]
        str     x9, [x20, #ENV_NAME]
        ldr     x0, [x19, #CFG_THREADS]
        bl      cfg_num
        str     x0, [x20, #ENV_THREADS]
        ldr     x0, [x19, #CFG_CTX]
        bl      cfg_num
        str     x0, [x20, #ENV_CTX]
        ldr     x9, [x19, #CFG_ENGINE]
        str     x9, [x20, #ENV_OPTIONS]
        ldr     x0, [x19, #CFG_SLOTS]
        bl      cfg_num
        mov     x9, #MAX_SLOTS
        cmp     x0, x9
        csel    x0, x9, x0, hi
        str     x0, [x20, #ENV_SLOTS]
        mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size env_fill, . - env_fill

// cfg_num(x0 = decimal string or 0) -> x0 = value (0 if absent)
        .global cfg_num
cfg_num:
        cbz     x0, 1f
        b       k_atou
1:      ret

        .section .rodata
s_no_pt:        .asciz "no page tables"
s_one:          .asciz "1"

        .bss
        .balign 16
g_unprot:       .quad 0                         // what memory protection is missing (text), 0: none
g_allow_unprot: .quad 0                         // TIE_ALLOW_UNPROTECTED_MEMORY in the user data: 1 = "1", 2 = other
g_env:          .skip ENV_SIZE
g_engine_info:  .skip EI_SIZE
g_req:          .skip GR_SIZE
g_msg:          .skip MSG_SIZE
g_line:         .skip LINE_MAX
