// ============================================================================
// main.s -- AArch64 port of 01-qwen3-inference/main.asm (FAST_Q8=1).
// Pure A64 Linux ELF entrypoint (_start), CLI and generation loop.
//
// Zero libc, zero libm, zero dynamic libraries. Same CLI flags, same --chat
// REPL and byte-identical stdout/stderr as the x86 binary, except:
//   - the usage banner names the architecture ("pure AArch64 NEON");
//   - a startup CPU feature check (AT_HWCAP: ASIMDDP + ATOMICS) that prints
//     msg_err_cpu and exits 4 on CPUs lacking dotprod or LSE.
//   - default -t (no -t, or -t 0): one thread per usable CPU, min(MAX_THREADS, U)
//     with U = usable CPUs (affinity mask and cgroup CPU quota,
//     tp_default_threads), computed before tp_init for the kernel choice.
//     --cpus <n> (replaces U),
//     --cgroup-root <dir> (quota files under dir instead of /sys/fs/cgroup)
//     and --proc-cgroup <file> (instead of /proc/self/cgroup) are test hooks.
//   - fast default build only: --kernel <name> forces a Q8 kernel,
//     --q4-kernel <name> the kernel for Q4_0 / Q4_K matrices, and the
//     decode statistics line ends with ", kernel=<name>" (q8sel.inc), plus
//     ", q4=<name>" when the model holds Q4 tensors; other
//     builds reject --kernel and print no kernel name. --midr <hex> replaces
//     the MIDR_EL1 value read from sysfs (test hook for the selection table).
//     --no-q4k-batch: prompt chunks read Q4_K matrices with the one-vector
//     Q4 kernel (the bytes of one token at a time) instead of q4kb.
//     --print-prompt-chunks also prints at startup how prompt chunks run
//     the matmuls ("PROMPT_MATMUL: batched|plain|off", test hook).
//     --numa-interleave=0|1 turns the interleaved placement of the weights
//     off / on (default: on when more than one NUMA node is online and
//     -t >= 3, Q8_NUMA_MIN_THREADS in q8sel.inc; --numa-online
//     <list> replaces the sysfs node list, a test hook).
//   - --no-pretok / --pretok: do not / do cut text into the pieces of the
//     reference tokenizer's pre-tokenizer before BPE (pretok.s). Default: on,
//     in both builds and in the x86 engine (shared/pretok.asm).
//   - the startup line "cpu: arm64 · ..." on stderr once the model is loaded (cpu_line, the grammar
//     in docs/USAGE.md "The cpu line"; the x86 engine prints its own), and
//     --cpu-info: that line on stdout, then exit 0, no model needed.
//     None of these options is in the usage text (the usage cases compare it).
// ============================================================================

        .ifdef A64_PORTABLE
        .arch   armv8-a
        .else
        .arch   armv8.2-a+dotprod
        .endif
        .include "constants.inc"

        // AT_HWCAP (include/uapi/linux/auxvec.h) and the arm64 bits we need
        // (arch/arm64/include/uapi/asm/hwcap.h: HWCAP_ASIMD = 1 << 1,
        //  HWCAP_ATOMICS = 1 << 8, HWCAP_ASIMDDP = 1 << 20).
        .equ    AT_NULL,        0
        .equ    AT_HWCAP,       16
        .equ    AT_HWCAP2,      26              // include/uapi/linux/auxvec.h
        .ifdef  A64_PORTABLE
        .equ    HWCAP_ASIMD_BIT, 1
        .endif
        .equ    HWCAP_ATOMICS_BIT, 8
        .equ    HWCAP_ASIMDDP_BIT, 20
        .equ    EXIT_CPU,       4

        // ---- Worker mode (--worker): framed protocol on stdin/stdout ----
        // Specified in aarch64/DESIGN.md, "Worker mode". All integers are
        // little-endian. Frame = 8-byte header {u32 payload_len, u8 version,
        // u8 type, u16 reserved = 0} + payload.
        .equ    SYS_ppoll,      73              // asm-generic
        .equ    W_VERSION,      1
        .equ    W_MAX_PAYLOAD,  65536           // a frame the engine sends (HIDDEN)
        .equ    W_MAX_REQUEST,  1048576         // a frame the engine reads
        .equ    W_MAX_SEGMENTS, 4096
        .equ    W_REQ_FIXED,    32              // fixed part of a GENERATE payload
        .equ    WT_GENERATE,    0x01            // front end -> engine
        .equ    WT_CANCEL,      0x02
        .equ    WT_SCORE,       0x03
        .equ    WT_POINT,       0x04
        .equ    WT_SPEC,        0x05            // speculative decoding step
        .equ    WT_SPECD,       0x88
        .equ    SF_PROMPT,      4               // SPEC flags (RESET, THINK as GENERATE)
        .equ    SF_DRAFT,       8
        .equ    W_SPEC_MAX,     16              // tokens per verify pass / draft
        .equ    W_SPEC_RING,    17              // DeltaNet states kept for going back
        .equ    WT_READY,       0x81            // engine -> front end
        .equ    WT_TOKEN,       0x82
        .equ    WT_DONE,        0x83
        .equ    WT_ERROR,       0x84
        .equ    WT_SCORED,      0x85
        .equ    WT_LOGPROBS,    0x86
        .equ    WT_HIDDEN,      0x87
        .equ    W_MAX_TOP,      20              // top_logprobs of a GENERATE
        .equ    W_MAX_BIAS,     1024            // logit bias entries of a GENERATE
        .equ    W_LP_BYTES,     255             // longest token text in a LOGPROBS frame
        .equ    W_SCORE_FIXED,  16              // fixed part of a SCORE or POINT payload
        .equ    W_MAX_MARKS,    1024            // GROUP + CAND segments of one SCORE
        .equ    W_FEAT_SCORE_IN_SLOT, 1         // READY feature word: SCORE and POINT in a slot
        .equ    WF_RESET,       1               // GENERATE flags
        .equ    WF_THINK,       2
        .equ    WF_SEED,        4
        .equ    WF_LOGPROBS,    8
        .equ    WF_BIAS,        16
        .equ    WF_GRAMMAR,     32              // a grammar block follows (structured output)
        .equ    SEG_TOKENS,     1               // segment kinds
        .equ    SEG_TEXT,       2
        .equ    SEG_CHAT,       3
        .equ    SEG_GROUP,      4               // SCORE only: a group starts (no data)
        .equ    SEG_CAND,       5               // SCORE only: a candidate starts (no data)
        .equ    SEG_MARK,       6               // POINT only: report the token before it (no data)
        .equ    WS_EOS,         1               // DONE stop reasons
        .equ    WS_MAX_TOKENS,  2
        .equ    WS_CTX_FULL,    3
        .equ    WS_CANCELLED,   4
        .equ    WS_ERROR,       5
        .equ    WS_SCORED,      6
        .equ    WS_POINTED,     7
        .equ    WD_CTX_RESET,   1               // DONE flags
        .equ    WD_KV_DISCARDED, 2
        .equ    WE_FRAME,       1               // ERROR codes (index into w_err_tab)
        .equ    WE_VERSION,     2
        .equ    WE_TOO_LARGE,   3
        .equ    WE_TYPE,        4
        .equ    WE_FIELD,       5
        .equ    WE_SEGMENT,     6
        .equ    WE_TOKEN,       7
        .equ    WE_PROMPT_LEN,  8
        .equ    WE_EMPTY,       9
        .equ    WE_PROTOCOL,    10
        .equ    WE_TRUNCATED,   11
        .equ    WE_NOMEM,       12
        .equ    WE_BUSY,        13              // --slots: the slot is in use
        .equ    WE_SCHEMA,      14              // the grammar block's schema is refused
        .equ    EXIT_WORKER,    5               // exit code after a fatal protocol error

        // worker slots (--slots): an entry of sl_tab ("Worker slots" below);
        // here because the frame loop reads them before that section
        .equ    SL_STATE,   0                   // u32 0 free, 1 prompt, 2 generating, 3 SCORE / POINT
        .equ    SL_DESC,    4                   // u32 its tfb slot (moves)
        .equ    SL_FLAGS,   8                   // u32 DONE flags
        .equ    SL_POS,     16
        .equ    SL_NPROMPT, 24                  // prompt tokens
        .equ    SL_DONEP,   32                  // prompt tokens read (SCORE / POINT: passes)
        .equ    SL_NGEN,    40                  // TOKEN (SCORED, HIDDEN) frames
        .equ    SL_MAXTOK,  48
        .equ    SL_TOK,     56                  // token to feed next
        .equ    SL_RNG,     64
        .equ    SL_TEMP,    72
        .equ    SL_TOPP,    76
        .equ    SL_LP,      80                  // 0, or top_n + 1
        .equ    SL_NBIAS,   84
        .equ    SL_T0,      88                  // request accepted
        .equ    SL_T1,      96                  // prompt read, first token picked (prefix read)
        // SCORE / POINT (state 3): the passes run as runs of prompt tokens
        // [SL_TI, SL_TEND) from KV position SL_POS, the last one's output
        // (SL_OUT: 0 none, 1 logits, 2 final-norm vector) read by SL_PHASE
        .equ    SL_MODE,    104                 // u32 1 SCORE, 2 POINT
        .equ    SL_PHASE,   108                 // u32 WD_*: what the run is for
        .equ    SL_NMARKS,  112                 // u32 markers (in sl_marks)
        .equ    SL_GIDX,    116                 // u32 group, from -1
        .equ    SL_CIDX,    120                 // u32 candidate or mark within the group
        .equ    SL_OUT,     124                 // u32
        .equ    SL_MI,      128                 // marker being worked on
        .equ    SL_TI,      136                 // next token of the run
        .equ    SL_TEND,    144                 // end of the run
        .equ    SL_PFX,     152                 // prefix length
        .equ    SL_GPOS,    160                 // SCORE: position after the group's own tokens
        .equ    SL_GRAM,    168                 // its grammar (jgram.s arena), or 0
        .equ    SL_SZ,      192
        .equ    WD_PFX,     0                   // phases: the shared prefix
        .equ    WD_GROUP,   1                   // SCORE: a group's own tokens
        .equ    WD_CAND,    2                   // SCORE: one pass of a candidate
        .equ    WD_MARK,    3                   // POINT: the tokens up to a MARK
        .equ    WS_MARKS_SZ, W_MAX_MARKS * 8
        .equ    WS_MAX,     16
        .equ    WS_BIAS_SZ, W_MAX_BIAS * 8
        .equ    JG_ERR,     1536                // jgram.s: the message of a refused schema

        .text
        .global _start
        .global g_chat_pos

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// x0 = fd, write NUL-terminated string at sym
.macro  PUTS fd, sym
        mov     x0, #\fd
        ADDR    x1, \sym
        bl      write_cstr
.endm

// store 64-bit / 32-bit value reg into global sym (x9 scratch)
.macro  STQ reg, sym
        adrp    x9, \sym
        str     \reg, [x9, :lo12:\sym]
.endm
.macro  LDQ reg, sym
        adrp    x9, \sym
        ldr     \reg, [x9, :lo12:\sym]
.endm

// if (str_eq(x22, flag) == 0) goto next
.macro  FLAG sym, next
        mov     x0, x22
        ADDR    x1, \sym
        bl      str_eq
        cbz     x0, \next
.endm

// ++idx; if idx >= argc: "missing value for <flag>"; x0 = argv[idx]
.macro  NEXTARG
        add     x21, x21, #1
        cmp     x21, x19
        b.hs    .Lerr_missing_value
        ldr     x0, [x20, x21, lsl #3]
.endm

_start:
        // Linux AArch64 initial stack: [sp] = argc, [sp+8] = argv[0], ...,
        // NULL, envp..., NULL, auxv pairs. sp is 16-byte aligned at entry.
        ldr     x19, [sp]                       // argc
        add     x20, sp, #8                     // argv

        // ---- CPU feature check: walk past argv and envp to the auxv ----
        add     x9, x20, x19, lsl #3
        add     x9, x9, #8                      // envp
1:
        ldr     x10, [x9], #8
        cbz     x10, 14f                        // x9 -> auxv
        ADDR    x11, env_date                   // TIE_DATE=YYYY-MM-DD: gpt-oss's
        mov     x12, #0                         // system message date (tpl_date)
11:
        ldrb    w13, [x11, x12]
        cbz     w13, 12f
        ldrb    w14, [x10, x12]
        cmp     w13, w14
        b.ne    1b
        add     x12, x12, #1
        b       11b
12:
        add     x11, x10, x12                   // the value: 10 bytes, then its end
        mov     x12, #0
13:
        ldrb    w13, [x11, x12]
        cbz     w13, 1b
        add     x12, x12, #1
        cmp     x12, #10
        b.lo    13b
        ldrb    w13, [x11, x12]
        cbnz    w13, 1b
        adrp    x12, g_tie_date
        str     x11, [x12, :lo12:g_tie_date]
        b       1b
14:
        mov     x11, #0                         // hwcap (0 if absent)
        mov     x13, #0                         // hwcap2 (0 if absent)
2:
        ldp     x10, x12, [x9], #16
        cbz     x10, 3f                         // AT_NULL
        cmp     x10, #AT_HWCAP2
        csel    x13, x12, x13, eq
        cmp     x10, #AT_HWCAP
        b.ne    2b
        mov     x11, x12
        b       2b
3:
        STQ     x13, g_hwcap2
        STQ     x11, g_hwcap
        // Without i8mm (Neoverse N1: Graviton2, Ampere Altra) prompt attention
        // over a 16-bit KV cache widens each block of K and V rows once for
        // all of an item's queries (g_gb_widen); faster there, not on V1 / V2.
        // The ARMv8.0 build (other cores, not measured) keeps the old path.
        .ifndef A64_PORTABLE
        tbnz    x13, #13, 4f                    // HWCAP2_I8MM
        mov     x10, #1
        STQ     x10, g_gb_widen
4:
        .endif
        .ifdef A64_PORTABLE
        tbz     x11, #HWCAP_ASIMD_BIT, .Lerr_cpu
        .else
        tbz     x11, #HWCAP_ASIMDDP_BIT, .Lerr_cpu
        tbz     x11, #HWCAP_ATOMICS_BIT, .Lerr_cpu
        .endif

        // ---- default CLI options ----
        STQ     xzr, opt_model
        ADDR    x10, def_prompt
        STQ     x10, opt_prompt
        mov     x10, #128
        STQ     x10, opt_max_tok
        STQ     xzr, opt_threads                // 0 = auto: set after parsing
        mov     x10, #2048
        STQ     x10, opt_ctx_len
        STQ     wzr, opt_think
        STQ     wzr, opt_raw
        STQ     wzr, opt_chat
        STQ     wzr, opt_has_prompt
        STQ     wzr, opt_print_toks
        STQ     wzr, opt_worker
        STQ     xzr, g_chat_pos
        STQ     xzr, opt_tokens_csv
        STQ     xzr, opt_dump_logits
        STQ     xzr, opt_embed
        STQ     xzr, opt_kernel
        STQ     xzr, opt_batch
        STQ     wzr, opt_nopfb
        STQ     xzr, opt_pfcount
        STQ     xzr, opt_slots
        STQ     xzr, opt_mem_share
        STQ     xzr, opt_midr
        STQ     xzr, opt_cpuinfo
        STQ     xzr, g_ksel_rule
        STQ     xzr, opt_numa_online
        STQ     xzr, opt_cpus
        STQ     xzr, opt_cg_root
        STQ     xzr, opt_proc_cg
        mov     x10, #-1
        STQ     x10, opt_numa                   // -1: by NUMA node count
        STQ     x10, opt_mode                   // -1: the build's default (exact)
        STQ     wzr, opt_temp                   // 0.0f = greedy argmax
        movz    w10, #0x3333
        movk    w10, #0x3F73, lsl #16           // 0.95f
        STQ     w10, opt_topp
        mov     x10, #42
        STQ     x10, opt_rng

        // ---- parse argv[1 .. argc-1] ----
        mov     x21, #1
.Larg_lp:
        cmp     x21, x19
        b.hs    .Largs_done
        ldr     x22, [x20, x21, lsl #3]         // arg

        FLAG    flg_m, .Lchk_p
        NEXTARG
        STQ     x0, opt_model
        b       .Larg_next
.Lchk_p:
        FLAG    flg_p, .Lchk_n
        NEXTARG
        STQ     x0, opt_prompt
        mov     w10, #1
        STQ     w10, opt_has_prompt
        b       .Larg_next
.Lchk_n:
        FLAG    flg_n, .Lchk_t
        NEXTARG
        bl      parse_u64
        mov     x10, #MAX_GEN_TOKENS            // capacity of CTX_BUF_GEN (as x86)
        cmp     x0, x10
        csel    x0, x10, x0, hi
        STQ     x0, opt_max_tok
        b       .Larg_next
.Lchk_t:
        FLAG    flg_t, .Lchk_c
        NEXTARG
        bl      parse_u64
        STQ     x0, opt_threads
        b       .Larg_next
.Lchk_c:
        FLAG    flg_c, .Lchk_think
        NEXTARG
        bl      parse_u64
        STQ     x0, opt_ctx_len
        b       .Larg_next
.Lchk_think:
        FLAG    flg_think, .Lchk_raw
        mov     w10, #1
        STQ     w10, opt_think
        b       .Larg_next
.Lchk_raw:
        FLAG    flg_raw, .Lchk_tokens
        mov     w10, #1
        STQ     w10, opt_raw
        b       .Larg_next
.Lchk_tokens:
        FLAG    flg_tokens, .Lchk_temp
        NEXTARG
        STQ     x0, opt_tokens_csv
        b       .Larg_next
.Lchk_temp:
        FLAG    flg_temp, .Lchk_topp
        NEXTARG
        bl      parse_f32
        STQ     s0, opt_temp
        b       .Larg_next
.Lchk_topp:
        FLAG    flg_topp, .Lchk_seed
        NEXTARG
        bl      parse_f32
        STQ     s0, opt_topp
        b       .Larg_next
.Lchk_seed:
        FLAG    flg_seed, .Lchk_dump
        NEXTARG
        bl      parse_u64
        cbnz    x0, 4f
        mov     x0, #1                          // xorshift64* state must be non-zero
4:
        STQ     x0, opt_rng
        b       .Larg_next
.Lchk_dump:
        FLAG    flg_dump_exp, .Lchk_dump0       // test hook: the experts each token picks
        NEXTARG
        bl      sys_openat_wr
        ADDR    x9, g_moe_dump_fd
        str     x0, [x9]
        b       .Larg_next
.Lchk_dump0:
        FLAG    flg_dump_all, .Lchk_dump1
        NEXTARG
        STQ     x0, opt_dump_all
        b       .Larg_next
.Lchk_dump1:
        FLAG    flg_dump, .Lchk_embed
        NEXTARG
        STQ     x0, opt_dump_logits
        b       .Larg_next
.Lchk_embed:
        FLAG    flg_embed, .Lchk_ptoks
        NEXTARG
        STQ     x0, opt_embed
        b       .Larg_next
.Lchk_ptoks:
        FLAG    flg_ptoks, .Lchk_chat
        mov     w10, #1
        STQ     w10, opt_print_toks
        b       .Larg_next
.Lchk_chat:
        FLAG    flg_chat, .Lchk_worker
        mov     w10, #1
        STQ     w10, opt_chat
        b       .Larg_next
.Lchk_worker:
        FLAG    flg_worker, .Lchk_kernel
        mov     w10, #1
        STQ     w10, opt_worker
        b       .Larg_next
.Lchk_kernel:
        FLAG    flg_batch, .Lchk_kernel2
        NEXTARG
        bl      parse_u64
        STQ     x0, opt_batch
        b       .Larg_next
.Lchk_kernel2:
        FLAG    flg_slots, .Lchk_slots
        NEXTARG
        bl      parse_u64
        STQ     x0, opt_slots
        b       .Larg_next
.Lchk_slots:
        FLAG    flg_memshare, .Lchk_memshare
        NEXTARG
        bl      parse_u64
        STQ     x0, opt_mem_share
        b       .Larg_next
.Lchk_memshare:
        FLAG    flg_nobatch, .Lchk_nopfb        // --no-batch: x86's name
        b       .Lnopfb
.Lchk_nopfb:
        FLAG    flg_nopfb, .Lchk_pfcount
.Lnopfb:
        mov     w10, #1
        STQ     w10, opt_nopfb
        b       .Larg_next
.Lchk_pfcount:
        FLAG    flg_noq4kb, .Lchk_pfcount2
        mov     x10, #1
        STQ     x10, q4kb_off
        b       .Larg_next
.Lchk_pfcount2:
        FLAG    flg_pfcount, .Lchk_kernel3
        mov     x10, #1
        STQ     x10, opt_pfcount
        b       .Larg_next
.Lchk_kernel3:
        // --exact (the default), --fast, --fast-prompt: as on x86 (mmdual.s)
        FLAG    flg_exact, .Lchk_fast
        STQ     xzr, opt_mode
        b       .Larg_next
.Lchk_fast:
        FLAG    flg_fast, .Lchk_fastp
        mov     x10, #1
        STQ     x10, opt_mode
        b       .Larg_next
.Lchk_fastp:
        FLAG    flg_fastp, .Lchk_fastn
        mov     x10, #2
        STQ     x10, opt_mode
        b       .Larg_next
.Lchk_fastn:
        FLAG    flg_fastn, .Lchk_kv            // --fast-native: --fast-prompt, and
        mov     x10, #3                         // generating reads Q6_K rows (gguf.s)
        STQ     x10, opt_mode
        b       .Larg_next
.Lchk_kv:
        // --kv f16 | f32 | q8: the KV cache in 16-bit or 32-bit floats or 8-bit
        // blocks (q8_0); without it, 16-bit with --fast / --fast-prompt and
        // 32-bit with --exact
        FLAG    flg_kv, .Lchk_kernel4
        NEXTARG
        mov     x22, x0
        mov     x10, #2
        STQ     x10, opt_kv
        FLAG    kv_f16n, .Lchk_kv32
        b       .Larg_next
.Lchk_kv32:
        mov     x10, #1
        STQ     x10, opt_kv
        FLAG    kv_f32n, .Lchk_kvq8
        b       .Larg_next
.Lchk_kvq8:
        mov     x10, #3
        STQ     x10, opt_kv
        FLAG    kv_q8n, .Lusage
        b       .Larg_next
.Lchk_kernel4:
        FLAG    flg_kernel, .Lchk_q4kernel
        NEXTARG
        STQ     x0, opt_kernel
        b       .Larg_next
.Lchk_q4kernel:
        FLAG    flg_q4kernel, .Lchk_midr
        NEXTARG
        STQ     x0, opt_q4_kernel
        b       .Larg_next
.Lchk_midr:
        FLAG    flg_midr, .Lchk_cpuinfo
        NEXTARG
        STQ     x0, opt_midr
        b       .Larg_next
.Lchk_cpuinfo:
        FLAG    flg_cpuinfo, .Lchk_numa0
        mov     x10, #1
        STQ     x10, opt_cpuinfo
        b       .Larg_next
.Lchk_numa0:
        FLAG    flg_numa0, .Lchk_numa1
        STQ     xzr, opt_numa
        b       .Larg_next
.Lchk_numa1:
        FLAG    flg_numa1, .Lchk_numa_online
        mov     x10, #1
        STQ     x10, opt_numa
        b       .Larg_next
.Lchk_numa_online:
        FLAG    flg_numa_online, .Lchk_cpus
        NEXTARG
        STQ     x0, opt_numa_online
        b       .Larg_next
.Lchk_cpus:
        FLAG    flg_cpus, .Lchk_cg_root
        NEXTARG
        bl      parse_u64
        STQ     x0, opt_cpus
        b       .Larg_next
.Lchk_cg_root:
        FLAG    flg_cg_root, .Lchk_proc_cg
        NEXTARG
        STQ     x0, opt_cg_root
        b       .Larg_next
.Lchk_proc_cg:
        FLAG    flg_proc_cg, .Lchk_pretok
        NEXTARG
        STQ     x0, opt_proc_cg
        b       .Larg_next
.Lchk_pretok:
        FLAG    flg_pretok, .Lchk_nopretok
        mov     x10, #1
        STQ     x10, g_tok_pretok
        b       .Larg_next
.Lchk_nopretok:
        FLAG    flg_nopretok, .Lchk_trace
        STQ     xzr, g_tok_pretok
        b       .Larg_next
.Lchk_trace:
        .ifdef  A64_TRACE
        FLAG    flg_trace_pairs, .Lchk_help     // trace build: phase items of two sequences
        mov     x10, #1
        ADDR    x9, trc_pairs
        str     x10, [x9]
        b       .Larg_next
        .endif
.Lchk_help:
        mov     x0, x22
        ADDR    x1, flg_h
        bl      str_eq
        cbnz    x0, .Lhelp
        mov     x0, x22
        ADDR    x1, flg_help
        bl      str_eq
        cbnz    x0, .Lhelp
        ADDR    x1, msg_err_operand             // anything else: an error
        ldrb    w9, [x22]
        cmp     w9, #'-'
        b.ne    .Lerr_arg
        ADDR    x1, msg_err_option
        b       .Lerr_arg
.Larg_next:
        add     x21, x21, #1
        b       .Larg_lp

.Largs_done:
        LDQ     x0, opt_cpuinfo                 // --cpu-info: no model
        cbnz    x0, 1f
        LDQ     x0, opt_model
        cbz     x0, .Lusage
1:
        LDQ     x0, opt_mode                    // before q8_rt_init and model_init
        cmp     x0, #3                          // --fast-native: --fast-prompt, and Q6_K
        cset    x10, eq                         // matrices keep their rows for generating
        STQ     x10, g_gg_q6                    // (gguf.s)
        sub     x0, x0, x10
        bl      mm_mode_set
        tbnz    x0, #63, .Lerr_mode
        // KV cache precision (g_kv_f16: 0 f32, 1 f16 by default, 2 --kv f16,
        // 3 --kv q8; model_init settles it)
        LDQ     x10, opt_kv
        mov     x11, x10
        cmp     x10, #2
        b.hs    1f
        cmp     x0, #1
        cset    x11, ge                         // the mode in effect: fast
        cmp     x10, #1
        csel    x11, xzr, x11, eq               // --kv f32
1:      STQ     x11, g_kv_f16

        // Usable CPUs (affinity mask and cgroup CPU quota; --cpus,
        // --cgroup-root and --proc-cgroup are test hooks). They set the
        // pool's spin budgets and, without -t or with -t 0, the thread count:
        // tp_default_threads (one per usable CPU, max 32). See DESIGN.md.
        LDQ     x0, opt_cpus
        bl      tp_set_cpus
        LDQ     x0, opt_cg_root
        bl      tp_set_cgroup_root
        LDQ     x0, opt_proc_cg
        bl      tp_set_proc_cgroup
        LDQ     x0, opt_threads
        cbnz    x0, 1f
        bl      tp_default_threads
        STQ     x0, opt_threads
1:

        // Q8 kernel: forced (--kernel) or chosen from MIDR_EL1 and the thread
        // count (fast default build; a no-op stub in the others). Before
        // model_init: the loader lays the weights out for the selected kernels.
        mov     x24, #-1
        LDQ     x0, opt_kernel
        cbz     x0, 1f
        ADDR    x1, kname_avx2                  // the x86 engine's names: the automatic
        bl      str_eq                          // choice, as x86 keeps it for ARM's
        cbnz    x0, 1f
        LDQ     x0, opt_kernel
        ADDR    x1, kname_vnni
        bl      str_eq
        cbnz    x0, 1f
        LDQ     x0, opt_kernel
        bl      q8_kernel_lookup
        cmn     x0, #2
        b.eq    .Lerr_kernel_build
        tbnz    x0, #63, .Lerr_kernel_name
        mov     x24, x0
        b       2f
1:
        // worker slots: il8mmla throughout where the CPU has it, so that a
        // request gives the same tokens whether its steps run batched or alone
        LDQ     w10, opt_worker
        cbz     w10, 2f
        LDQ     x10, opt_slots
        cmp     x10, #2
        b.lo    2f
        LDQ     x10, g_hwcap2
        tbz     x10, #13, 2f                    // HWCAP2_I8MM
        ADDR    x0, kname_il8mmla
        bl      q8_kernel_lookup
        tbnz    x0, #63, 2f                     // not the fast build
        mov     x24, x0
        mov     x10, #1                         // the engine's rule, not --kernel
        STQ     x10, g_ksel_rule
2:
        mov     x0, #-1                         // Q4 kernel: forced (--q4-kernel) or from the table
        STQ     x0, opt_q4_id
        LDQ     x0, opt_q4_kernel
        cbz     x0, 1f
        bl      q4_kernel_lookup
        cmn     x0, #2
        b.eq    .Lerr_q4kernel_build
        tbnz    x0, #63, .Lerr_q4kernel_name
        STQ     x0, opt_q4_id
1:
        LDQ     x1, opt_threads                 // clamp as tp_init (signed)
        cmp     x1, #1
        b.ge    2f
        mov     x1, #1
2:
        cmp     x1, #MAX_THREADS
        b.le    3f
        mov     x1, #MAX_THREADS
3:
        LDQ     w9, opt_nopfb                   // prompts in chunks: prefer il8mmla
        eor     w9, w9, #1
        ADDR    x10, q8_prefer_mmla
        str     x9, [x10]
        LDQ     x0, g_hwcap2
        mov     x2, x24
        LDQ     x3, opt_midr
        LDQ     x4, opt_q4_id
        LDQ     x5, g_ksel_rule
        bl      q8_rt_init
        cbnz    x0, .Lerr_kernel_cpu
        LDQ     x0, opt_cpuinfo                 // the cpu line: --cpu-info alone on
        cbz     x0, 6f                          // stdout, else on stderr at startup
        mov     x0, #1
        bl      cpu_line
        mov     x0, #0
        bl      sys_exit_group
6:
        LDQ     x2, opt_threads                 // clamp as tp_init (signed)
        cmp     x2, #1
        b.ge    4f
        mov     x2, #1
4:
        cmp     x2, #MAX_THREADS
        b.le    5f
        mov     x2, #MAX_THREADS
5:
        LDQ     x0, opt_numa                    // NUMA weight copy (fast default build)
        LDQ     x1, opt_numa_online
        bl      q8_numa_init
        cbnz    x0, .Lerr_numa_build
        LDQ     x0, opt_model

        // KV cache memory check (ctx_mem_cap): every slot's copy, times
        // --mem-share (engines sharing the machine)
        LDQ     x11, opt_slots                  // (LDQ uses x9)
        cmp     x11, #1
        csinc   x11, x11, xzr, hi
        LDQ     x12, opt_mem_share
        cmp     x12, #1
        csinc   x12, x12, xzr, hi
        mul     x11, x11, x12
        ADDR    x10, g_mem_div
        str     x11, [x10]

        // Load the model
        LDQ     x1, opt_ctx_len
        bl      model_init
        tbnz    x0, #63, .Lerr_model
        mov     x0, #2                          // the cpu line, once the model is in
        bl      cpu_line
        ADDR    x9, g_mem_low                   // the context lowered to what memory holds
        ldr     x9, [x9]
        cbz     x9, 1f
        mov     x0, #2
        ADDR    x1, msg_memcap1
        bl      write_cstr
        mov     x0, #2
        ADDR    x9, g_ctx
        ldr     x1, [x9, #CTX_MAX_SEQ]
        bl      write_u64
        mov     x0, #2
        ADDR    x1, msg_memcap2
        bl      write_cstr
        mov     x0, #2
        ADDR    x9, g_mem_low
        ldr     x1, [x9]
        bl      write_u64
        mov     x0, #2
        ADDR    x1, msg_memcap3
        bl      write_cstr
1:

        // Start thread pool
        LDQ     x0, opt_threads
        bl      tp_init
        STQ     x0, opt_threads                 // threads in the pool (as x86)

        ADDR    x23, g_ctx
        LDQ     x10, opt_batch
        cmp     x10, #1
        b.hi    batch_bench
        // prompts read up to TFB_PF_MAX tokens at a time where the model
        // allows it; no memory for the buffers: say so, one at a time
        LDQ     w10, opt_nopfb
        cbnz    w10, 1f
        mov     x0, #TFB_PF_MAX
        bl      tfb_prefill_init
        cmn     x0, #4
        b.ne    3f
        PUTS    2, msg_pfb_nomem
3:
        ADDR    x23, g_ctx
1:
        // --print-prompt-chunks (test hook): how prompt chunks run the
        // matmuls: batched (q8b_range), plain (one vector at a time) or off
        LDQ     x10, opt_pfcount
        cbz     x10, 5f
        PUTS    2, msg_pfmm
        ADDR    x1, s_off
        ADDR    x10, tfb_pf_max
        ldr     x10, [x10]
        cbz     x10, 4f
        bl      q8b_pf_batched
        ADDR    x1, s_plain
        cbz     x0, 4f
        ADDR    x1, s_batched
4:
        mov     x0, #2
        bl      write_cstr
        PUTS    2, msg_nl_z
5:
        .ifdef  A64_TRACE
        LDQ     x0, opt_threads                 // trace build: startup line
        LDQ     x1, g_hwcap2
        bl      trc_init
        .endif
        ADDR    x23, g_ctx
        LDQ     w10, opt_worker
        cbz     w10, 2f
        bl      ws_init                         // --slots: requests side by side
        b       worker_main
2:
        LDQ     w10, opt_chat
        cbnz    w10, .Lenter_chat

        // ====================================================================
        // SINGLE-SHOT MODE
        // ====================================================================
        LDQ     x10, opt_tokens_csv
        cbnz    x10, .Lparse_csv

        LDQ     x0, opt_prompt
        ldr     x1, [x23, #CTX_BUF_PROMPT]
        LDQ     x2, g_prompt_cap
        LDQ     w3, opt_raw
        LDQ     w4, opt_think
        bl      tok_build_chat_prompt
        tbnz    x0, #63, .Lerr_prompt_long      // TOK_TOO_LONG
        mov     x19, x0                         // n_prompt
        b       .Lhave_prompt

.Lparse_csv:
        // x10 = csv ptr, x11 = prompt buffer, x19 = count
        ldr     x11, [x23, #CTX_BUF_PROMPT]
        mov     x19, #0
        mov     x14, #10
        LDQ     x15, g_prompt_cap
.Lcsv_lp:
        ldrb    w12, [x10]
        cbz     w12, .Lhave_prompt
        cmp     x19, x15
        b.hs    .Lhave_prompt
        mov     x13, #0
.Lcsv_num:
        ldrb    w12, [x10]
        sub     w12, w12, #'0'
        cmp     w12, #9
        b.hi    .Lcsv_sep
        madd    x13, x13, x14, x12              // rax = rax*10 + digit (mod 2^64)
        add     x10, x10, #1
        b       .Lcsv_num
.Lcsv_sep:
        str     w13, [x11, x19, lsl #2]
        add     x19, x19, #1
        ldrb    w12, [x10]
        cmp     w12, #','
        b.ne    .Lcsv_chk_end
        add     x10, x10, #1
        b       .Lcsv_lp
.Lcsv_chk_end:
        cbz     w12, .Lhave_prompt
        add     x10, x10, #1
        b       .Lcsv_lp

.Lhave_prompt:
        cbz     x19, .Lerr_prompt
        mov     x0, x19
        bl      run_tokens
        b       .Lshutdown

        // ====================================================================
        // INTERACTIVE MULTI-TURN CHAT MODE (--chat, raw stdin/stdout)
        // ====================================================================
.Lenter_chat:
        PUTS    2, msg_chat_help

        // -p "..." with --chat: run it as turn 1 and keep its KV-cache
        LDQ     w10, opt_has_prompt
        cbz     w10, .Lchat_loop
        LDQ     x0, opt_prompt
        ldr     x1, [x23, #CTX_BUF_PROMPT]
        LDQ     x2, g_prompt_cap
        LDQ     w3, opt_raw
        LDQ     w4, opt_think
        bl      tok_build_chat_prompt
        tbnz    x0, #63, .Lerr_prompt_long      // TOK_TOO_LONG
        cbz     x0, .Lchat_loop
        bl      run_tokens

.Lchat_loop:
        PUTS    2, msg_chat_prompt

        ADDR    x0, g_line_buf
        mov     x1, #4096
        bl      read_stdin_line
        tbnz    x0, #63, .Lshutdown             // EOF / Ctrl-D

        // Trim leading spaces / tabs
        ADDR    x19, g_line_buf
5:
        ldrb    w10, [x19]
        cmp     w10, #' '
        b.eq    6f
        cmp     w10, #9
        b.ne    7f
6:
        add     x19, x19, #1
        b       5b
7:
        mov     x0, x19
        bl      str_len
        cbz     x0, .Lchat_loop                 // empty line
        add     x10, x19, x0
        sub     x10, x10, #1
8:
        cmp     x10, x19
        b.lo    .Lchk_chat_cmd
        ldrb    w11, [x10]
        cmp     w11, #' '
        b.eq    9f
        cmp     w11, #9
        b.ne    .Lchk_chat_cmd
9:
        strb    wzr, [x10]
        sub     x10, x10, #1
        b       8b

.Lchk_chat_cmd:
        // /quit, /exit, exit
        mov     x22, x19
        FLAG    cmd_quit, 10f
        b       .Lshutdown
10:
        FLAG    cmd_exit_slash, 11f
        b       .Lshutdown
11:
        FLAG    cmd_exit, 12f
        b       .Lshutdown
12:
        // /clear, /new, /reset
        FLAG    cmd_clear, 13f
        b       .Ldo_clear
13:
        FLAG    cmd_new, 14f
        b       .Ldo_clear
14:
        FLAG    cmd_reset, 15f
        b       .Ldo_clear
15:
        // /think
        FLAG    cmd_think, 16f
        mov     w10, #1
        STQ     w10, opt_think
        PUTS    2, msg_think_on
        b       .Lchat_loop
16:
        FLAG    cmd_nothink, .Lchat_infer
        STQ     wzr, opt_think
        PUTS    2, msg_think_off
        b       .Lchat_loop

.Ldo_clear:
        STQ     xzr, g_chat_pos
        PUTS    2, msg_chat_cleared
        mov     x0, #2
        ldr     x1, [x23, #CTX_MAX_SEQ]
        bl      write_u64
        PUTS    2, msg_close_nl
        b       .Lchat_loop

.Lchat_infer:
        mov     x0, x19
        ldr     x1, [x23, #CTX_BUF_PROMPT]
        LDQ     x2, g_prompt_cap
        LDQ     w3, opt_raw
        LDQ     w4, opt_think
        bl      tok_build_chat_prompt
        cbz     x0, .Lchat_loop
        tbnz    x0, #63, .Lchat_long            // TOK_TOO_LONG (not with a line of g_line_buf)
        bl      run_tokens
        b       .Lchat_loop
.Lchat_long:
        PUTS    2, msg_err_prompt_long
        b       .Lchat_loop

.Lshutdown:
        bl      tp_shutdown
        bl      model_free
        mov     x0, #0
        bl      sys_exit_group

.Lerr_missing_value:
        ADDR    x1, msg_err_missing_value
.Lerr_arg:                                      // x1 = message, x22 = the argument
        mov     x0, #2
        bl      write_cstr
        mov     x0, #2
        mov     x1, x22
        bl      write_cstr
        PUTS    2, msg_nl_z
.Lusage:
        PUTS    2, msg_usage
        mov     x0, #1
        bl      sys_exit_group

.Lhelp:
        PUTS    1, msg_usage
        mov     x0, #0
        bl      sys_exit_group

.Lerr_model:
        cmn     x0, #5                          // -5: model_check's own line
        b.ne    1f
        adrp    x1, g_model_err
        ldr     x1, [x1, :lo12:g_model_err]
        mov     x0, #2
        bl      write_cstr
        b       2f
1:
        PUTS    2, msg_err_model
2:
        mov     x0, #2
        bl      sys_exit_group

.Lerr_prompt:
        PUTS    2, msg_err_prompt
        mov     x0, #3
        bl      sys_exit_group

.Lerr_prompt_long:
        PUTS    2, msg_err_prompt_long
        mov     x0, #3
        bl      sys_exit_group

.Lerr_cpu:
        PUTS    2, msg_err_cpu
        mov     x0, #EXIT_CPU
        bl      sys_exit_group

.Lerr_mode:
        PUTS    2, msg_err_mode
        mov     x0, #1
        bl      sys_exit_group

.Lerr_kernel_build:
        PUTS    2, msg_err_kbuild
        mov     x0, #1
        bl      sys_exit_group

.Lerr_numa_build:
        PUTS    2, msg_err_nbuild
        mov     x0, #1
        bl      sys_exit_group

.Lerr_kernel_name:
        PUTS    2, msg_err_kname                // the same line as the x86 engine's
        mov     x0, #1
        bl      sys_exit_group

.Lerr_q4kernel_build:
        PUTS    2, msg_err_q4build
        mov     x0, #1
        bl      sys_exit_group

.Lerr_q4kernel_name:
        PUTS    2, msg_err_q4name
        mov     x19, #0
1:
        mov     x0, x19
        bl      q4_kernel_name_of
        cbz     x0, 2f
        mov     x20, x0
        PUTS    2, msg_space
        mov     x0, #2
        mov     x1, x20
        bl      write_cstr
        add     x19, x19, #1
        b       1b
2:
        PUTS    2, msg_nl_z
        mov     x0, #1
        bl      sys_exit_group

.Lerr_kernel_cpu:
        PUTS    2, msg_err_kcpu
        mov     x0, #EXIT_CPU
        bl      sys_exit_group

// ============================================================================
// void run_tokens(uint64 n_prompt in x0)
// Prefill (from g_chat_pos) + streaming decode + optional KV-cache close.
// x19 = i / max_tok (rbx), x20 = n_prompt (r12), x21 = pos (r13),
// x22 = prompt buf / next_tok (r14), x23 = n_gen (r15), x24 = g_ctx (rbp),
// x25 = last_tok_unfed
// ============================================================================
        .type run_tokens, %function
run_tokens:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]

        // --embed: the prompt ends with <|endoftext|>, whose final-norm
        // vector is the embedding (Qwen3-Embedding's last-token pooling)
        LDQ     x10, opt_embed
        cbz     x10, 1f
        LDQ     x11, g_prompt_cap
        cmp     x0, x11
        b.hs    1f
        ADDR    x11, g_ctx
        ldr     x12, [x11, #CTX_BUF_PROMPT]
        ldr     x13, [x11, #CTX_EOS_2]
        str     w13, [x12, x0, lsl #2]
        add     x0, x0, #1
1:
        mov     x20, x0                         // n_prompt
        ADDR    x24, g_ctx

        // Multi-turn KV-cache bounds check (chat mode only)
        LDQ     w10, opt_chat
        cbz     w10, 1f
        LDQ     x10, g_chat_pos
        cbz     x10, 1f
        add     x11, x10, x20
        add     x11, x11, #64
        ldr     x12, [x24, #CTX_MAX_SEQ]
        cmp     x11, x12
        b.lo    1f
        STQ     xzr, g_chat_pos
        mov     w10, #WD_CTX_RESET
        STQ     w10, w_flags
        LDQ     w10, opt_worker
        cbnz    w10, 1f
        PUTS    2, msg_ctx_full
1:
        ldr     x10, [x24, #CTX_MAX_SEQ]
        cmp     x20, x10
        b.ls    2f
        mov     x20, x10
2:
        // PROMPT_TOKENS if requested
        LDQ     w10, opt_print_toks
        cbz     w10, 3f
        PUTS    2, msg_ptoks
        ldr     x0, [x24, #CTX_BUF_PROMPT]
        mov     x1, x20
        bl      write_tok_csv_stderr
3:
        // ===================== PREFILL =====================
        bl      sys_clock_ns
        STQ     x0, tm_prefill_start
        mov     x0, #1
        bl      mm_prompt_q6                       // --fast-prompt: fast kernels while reading

        // Optional: --dump-all-logits writes float32 logits of every prompt position
        mov     x0, #-1
        STQ     x0, dump_all_fd
        LDQ     x0, opt_dump_all
        cbz     x0, 31f
        bl      sys_openat_wr
        STQ     x0, dump_all_fd
31:
        LDQ     x21, g_chat_pos                 // pos
        mov     x19, #0                         // i
        ldr     x22, [x24, #CTX_BUF_PROMPT]
4:
        cmp     x19, x20
        b.hs    5f
        LDQ     w10, opt_worker
        cbz     w10, .Lpf_tok
        bl      w_poll_cancel
        cbnz    x0, .Lrt_prefill_cancel
.Lpf_tok:
        // up to tfb_pf_max tokens at a time through the batched path, all but
        // the last prompt token (whose logits are needed)
        ADDR    x10, tfb_pf_max
        ldr     x10, [x10]
        cbz     x10, .Lpf_one
        LDQ     x11, dump_all_fd
        tbz     x11, #63, .Lpf_one              // --dump-all-logits: one at a time
        sub     x12, x20, x19
        sub     x12, x12, #1
        cmp     x12, #2
        b.lo    .Lpf_one
        cmp     x12, x10
        csel    x12, x10, x12, hi
        mov     x26, x12
        add     x0, x22, x19, lsl #2
        mov     x1, x12
        mov     x2, x21
        bl      tfb_prefill
        add     x19, x19, x26
        add     x21, x21, x26
        LDQ     x10, pf_chunked
        add     x10, x10, x26
        STQ     x10, pf_chunked
        b       4b
.Lpf_one:
        ldr     w0, [x22, x19, lsl #2]          // token_id (zero-extended)
        mov     x1, x21
        add     x10, x19, #1
        cmp     x10, x20
        cset    x2, eq                          // compute_logits = (i == n_prompt - 1)
        LDQ     x10, opt_embed
        cbz     x10, 40f
        lsl     x2, x2, #1                      // --embed: stop at the final RMSNorm
40:
        LDQ     x10, dump_all_fd
        tbnz    x10, #63, 41f
        mov     x2, #1                          // dump-all: logits at every position
41:
        bl      transformer_forward
        LDQ     x0, dump_all_fd
        tbnz    x0, #63, 42f
        ldr     x1, [x24, #CTX_BUF_LOGITS]
        ldr     x2, [x24, #CTX_VOCAB_SIZE]
        lsl     x2, x2, #2
        bl      sys_write_all
42:
        add     x19, x19, #1
        add     x21, x21, #1
        b       4b
5:
        mov     x0, #0
        bl      mm_prompt_q6                       // exact kernels for generating
        bl      sys_clock_ns
        STQ     x0, tm_prefill_end
        // --print-prompt-chunks (not in the usage text, for tests): the
        // prompt tokens read so far through the chunked path
        LDQ     x10, opt_pfcount
        cbz     x10, .Lpf_counted
        PUTS    2, msg_pfcount
        mov     x0, #2
        LDQ     x1, pf_chunked
        bl      write_u64
        PUTS    2, msg_nl_z
.Lpf_counted:
        .ifdef  A64_TRACE
        bl      trc_summary                     // trace build: totals over the chunks
        .endif

        // --embed <path>: the final-norm vector of the last prompt token,
        // L2-normalised, as dim float32 values; no generation
        LDQ     x0, opt_embed
        cbz     x0, .Lno_embed
        ldr     x9, [x24, #CTX_BUF_X]
        ldr     x10, [x24, #CTX_DIM]
        movi    v0.2s, #0
        mov     x11, #0
1:
        ldr     s1, [x9, x11, lsl #2]
        fmadd   s0, s1, s1, s0
        add     x11, x11, #1
        cmp     x11, x10
        b.lo    1b
        fsqrt   s0, s0
        fcmp    s0, #0.0
        b.eq    3f
        fmov    s2, #1.0
        fdiv    s2, s2, s0
        mov     x11, #0
2:
        ldr     s1, [x9, x11, lsl #2]
        fmul    s1, s1, s2
        str     s1, [x9, x11, lsl #2]
        add     x11, x11, #1
        cmp     x11, x10
        b.lo    2b
3:
        bl      sys_openat_wr
        tbnz    x0, #63, 4f
        mov     x23, x0
        ldr     x1, [x24, #CTX_BUF_X]
        ldr     x2, [x24, #CTX_DIM]
        lsl     x2, x2, #2
        bl      sys_write_all
        mov     x0, x23
        bl      sys_close
        mov     x0, #0
        bl      sys_exit_group
4:
        PUTS    2, msg_embed_open
        mov     x0, #1
        bl      sys_exit_group
.Lno_embed:
        // Optional: dump raw float32 logits after prefill
        LDQ     x0, opt_dump_logits
        cbz     x0, 6f
        bl      sys_openat_wr
        tbnz    x0, #63, 6f
        mov     x23, x0                         // dump fd
        ldr     x1, [x24, #CTX_BUF_LOGITS]
        ldr     x2, [x24, #CTX_VOCAB_SIZE]
        lsl     x2, x2, #2
        bl      sys_write_all                   // w0 = fd
        mov     x0, x23
        bl      sys_close
6:
        // First generated token from prefill logits
        bl      pick_next_token
        mov     x22, x0                         // next_tok

        // ===================== DECODE =====================
        bl      sys_clock_ns
        STQ     x0, tm_decode_start

        mov     x25, #0                         // last_tok_unfed = 0
        STQ     xzr, go_state                   // gpt-oss: a reply starts outside any message
        mov     x23, #0                         // n_gen = 0
        LDQ     x19, opt_max_tok
.Ldec_lp:
        cmp     x23, x19
        b.hs    .Lstop_max
        // Stop on EOS (<|im_end|> or <|endoftext|>)
        ldr     x10, [x24, #CTX_EOS_1]
        cmp     x22, x10
        b.eq    .Lstop_eos
        ldr     x10, [x24, #CTX_EOS_2]
        cmp     x22, x10
        b.eq    .Lstop_eos

        // Record & stream token to stdout (worker: TOKEN frame, then cancel poll)
        ldr     x10, [x24, #CTX_BUF_GEN]
        str     w22, [x10, x23, lsl #2]
        add     x23, x23, #1
        mov     x0, x22
        LDQ     w10, opt_worker
        cbnz    w10, .Ldec_emit_w
        bl      go_emit
        b       .Ldec_emitted
.Ldec_emit_w:
        LDQ     w10, w_lp_on
        cbz     w10, 1f
        mov     x0, x22
        bl      w_emit_logprobs
1:
        mov     x0, x22
        bl      w_emit_token
        cbnz    x0, .Ldec_done_unfed            // cancelled; w_stop already set
.Ldec_emitted:

        cmp     x23, x19
        b.hs    .Lstop_max_unfed
        ldr     x10, [x24, #CTX_MAX_SEQ]
        cmp     x21, x10
        b.hs    .Lstop_ctx

        mov     x0, x22
        mov     x1, x21
        mov     x2, #1                          // compute_logits = 1
        bl      transformer_forward
        add     x21, x21, #1

        bl      pick_next_token
        mov     x22, x0
        b       .Ldec_lp

.Lstop_max_unfed:
        mov     w10, #WS_MAX_TOKENS
        STQ     w10, w_stop
        b       .Ldec_done_unfed
.Lstop_max:
        mov     w10, #WS_MAX_TOKENS
        STQ     w10, w_stop
        b       .Ldec_done
.Lstop_eos:
        mov     w10, #WS_EOS
        STQ     w10, w_stop
        b       .Ldec_done
.Lstop_ctx:
        mov     w10, #WS_CTX_FULL
        STQ     w10, w_stop
        b       .Ldec_done
.Ldec_done_unfed:
        mov     x25, #1
.Ldec_done:
        STQ     x22, w_next                     // SPEC: the next token, not fed
        bl      sys_clock_ns
        STQ     x0, tm_decode_end

        // Trailing newline on stdout (not in worker mode)
        LDQ     w10, opt_worker
        cbnz    w10, .Lnl_done
        mov     x0, #1
        ADDR    x1, msg_nl
        mov     x2, #1
        bl      sys_write_all
.Lnl_done:

        // --chat: close assistant turn in KV-cache with <|im_end|> + \n
        LDQ     w10, opt_chat
        cbz     w10, .Lafter_kv_close
        cbz     x25, .Lclose_eot
        ldr     x10, [x24, #CTX_MAX_SEQ]
        cmp     x21, x10
        b.hs    .Lsave_chat_pos
        mov     x0, x22
        mov     x1, x21
        mov     x2, #0
        bl      transformer_forward
        add     x21, x21, #1
.Lclose_eot:
        LDQ     w10, opt_raw
        cbnz    w10, .Lsave_chat_pos
        LDQ     x10, g_tok_tpl                  // a llama / qwen2 / granite GGUF file: its template's
        cbnz    x10, .Lclose_tpl                // end of an assistant turn
        add     x10, x21, #2
        ldr     x11, [x24, #CTX_MAX_SEQ]
        cmp     x10, x11
        b.hs    .Lsave_chat_pos
        ldr     w0, [x24, #CTX_TOK_IM_END]      // header ids (v3) or the Qwen3 ids
        mov     x1, x21
        mov     x2, #0
        bl      transformer_forward
        add     x21, x21, #1
        ldr     w0, [x24, #CTX_TOK_NL]
        mov     x1, x21
        mov     x2, #0
        bl      transformer_forward
        add     x21, x21, #1
        b       .Lsave_chat_pos
.Lclose_tpl:
        ADDR    x0, w_close_toks
        mov     x1, #16
        bl      tok_tpl_close
        tbz     x0, #63, 2f                     // TOK_TOO_LONG: not with the built-in
        mov     x0, #0                          // templates (arch.s), whose ends fit in 16
2:
        STQ     x0, w_close_n
        STQ     xzr, w_close_i
1:
        LDQ     x10, w_close_i
        LDQ     x11, w_close_n
        cmp     x10, x11
        b.hs    .Lsave_chat_pos
        add     x12, x21, #1
        ldr     x13, [x24, #CTX_MAX_SEQ]
        cmp     x12, x13
        b.hs    .Lsave_chat_pos
        ADDR    x12, w_close_toks
        ldr     w0, [x12, x10, lsl #2]
        add     x10, x10, #1
        STQ     x10, w_close_i
        mov     x1, x21
        mov     x2, #0
        bl      transformer_forward
        add     x21, x21, #1
        b       1b
.Lsave_chat_pos:
        STQ     x21, g_chat_pos
.Lafter_kv_close:
        LDQ     w10, opt_worker
        cbnz    w10, .Lrt_worker_ret

        // GEN_TOKENS if requested
        LDQ     w10, opt_print_toks
        cbz     w10, 7f
        PUTS    2, msg_gtoks
        ldr     x0, [x24, #CTX_BUF_GEN]
        mov     x1, x23
        bl      write_tok_csv_stderr
7:
        // ---- performance summary to stderr ----
        PUTS    2, msg_prefill
        mov     x0, #2
        mov     x1, x20
        bl      write_u64
        PUTS    2, msg_in

        LDQ     x10, tm_prefill_end
        LDQ     x11, tm_prefill_start
        subs    x10, x10, x11
        b.ne    8f
        mov     x10, #1
8:
        scvtf   d0, x10                         // dt_ns
        ADDR    x11, d_consts
        ldr     d1, [x11, #0]                   // 1e6
        fdiv    d1, d0, d1                      // ms
        STQ     d0, tm_tmp
        mov     x0, #2
        fmov    d0, d1
        bl      write_f64_2dp
        PUTS    2, msg_ms_open
        scvtf   d0, x20
        ADDR    x11, d_consts
        ldr     d1, [x11, #8]                   // 1e9
        fmul    d0, d0, d1
        LDQ     d1, tm_tmp
        fdiv    d0, d0, d1                      // tok/s
        mov     x0, #2
        bl      write_f64_2dp
        PUTS    2, msg_tps_end

        PUTS    2, msg_decode
        mov     x0, #2
        mov     x1, x23
        bl      write_u64
        PUTS    2, msg_in

        LDQ     x10, tm_decode_end
        LDQ     x11, tm_decode_start
        subs    x10, x10, x11
        b.ne    9f
        mov     x10, #1
9:
        scvtf   d0, x10                         // dt_ns
        STQ     d0, tm_tmp
        ADDR    x11, d_consts
        ldr     d1, [x11, #0]
        fdiv    d0, d0, d1                      // ms
        mov     x0, #2
        bl      write_f64_2dp
        PUTS    2, msg_ms_open
        mov     x10, x23
        cmp     x10, #1
        b.ls    10f
        sub     x10, x10, #1                    // exact number of decode forward passes
10:
        scvtf   d0, x10
        ADDR    x11, d_consts
        ldr     d1, [x11, #8]
        fmul    d0, d0, d1
        LDQ     d1, tm_tmp
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        PUTS    2, msg_tps_thr
        mov     x0, #2
        LDQ     x1, opt_threads
        bl      write_u64
        bl      q8_kernel_name                  // fast default build only
        cbz     x0, .Lno_kname
        PUTS    2, msg_kernel_lbl
        bl      q8_kernel_name
        mov     x1, x0
        mov     x0, #2
        bl      write_cstr
        ldr     w10, [x24, #CTX_Q4_LAYERS]      // files with Q4 tensors: the Q4 kernel too
        ldr     w11, [x24, #CTX_Q4_EMBED]
        orr     w10, w10, w11
        cbz     w10, .Lno_kname
        PUTS    2, msg_q4kernel_lbl
        bl      q4_kernel_name
        mov     x1, x0
        mov     x0, #2
        bl      write_cstr
.Lno_kname:

        LDQ     w10, opt_chat
        cbz     w10, 11f
        PUTS    2, msg_ctx_lbl
        mov     x0, #2
        mov     x1, x21
        bl      write_u64
        PUTS    2, msg_slash
        mov     x0, #2
        ldr     x1, [x24, #CTX_MAX_SEQ]
        bl      write_u64
        mov     x0, #2
        ADDR    x1, msg_nl
        mov     x2, #1
        bl      sys_write_all
        b       12f
11:
        PUTS    2, msg_close_nl
12:
.Lrt_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #96
        ret

        // Worker mode: cancel (or EOF on stdin) during prefill. The KV cache
        // holds a partial prompt, so it is discarded (g_chat_pos = 0).
.Lrt_prefill_cancel:
        mov     x0, #0
        bl      mm_prompt_q6
        bl      sys_clock_ns
        STQ     x0, tm_prefill_end
        STQ     x0, tm_decode_start
        STQ     x0, tm_decode_end
        mov     x20, x19                        // prompt tokens processed
        mov     x23, #0
        mov     x21, #0
        STQ     xzr, g_chat_pos
        LDQ     w10, w_flags
        orr     w10, w10, #WD_KV_DISCARDED
        STQ     w10, w_flags
        // fall through
.Lrt_worker_ret:
        STQ     x20, w_n_prompt
        STQ     x23, w_n_gen
        STQ     x21, w_pos
        b       .Lrt_ret
        .size run_tokens, . - run_tokens

// ----------------------------------------------------------------------------
// uint64 run_spec(x0 n) -> 0, or an ERROR code (nothing sent). A SPEC frame
// (worker mode, one slot), its n tokens in CTX_BUF_PROMPT, the fixed part in
// w_rx. Greedy only. See DESIGN.md "Speculative decoding".
//   PROMPT (with RESET): the tokens are a prompt, read as run_tokens reads
//     one; the next token is the greedy pick of its last logits.
//   target (no DRAFT): PROMPT starts a sequence of at most max_tokens
//     generated tokens; without PROMPT the tokens are drafts d1..dk after the
//     pending token g. g, d1..dk are read in one pass with logits at each
//     (tfb_verify), and the target's own tokens are emitted (TOKEN frames)
//     for as long as the drafts agree with them, with run_tokens' stop rules:
//     the tokens and stops of generating alone. The KV cache keeps the tokens
//     that agreed; the last emitted token is the new pending one, not fed.
//   DRAFT: without PROMPT the KV position goes back to keep and the tokens
//     are fed; then max_tokens (1..16) tokens are generated greedily, each
//     but the last fed. Nothing is emitted; SPECD lists them.
// SPECD: {u32 stop (0: the sequence goes on), u32 tokens emitted / listed,
// u32 drafts accepted, u32 KV position, u32 pending token, u32 generated in
// the sequence, then the listed ids}.
// ----------------------------------------------------------------------------
        .equ    RSP_RAW, 96
        .equ    RSP_FRAME, 112
        .type run_spec, %function
run_spec:
        stp     x29, x30, [sp, #-RSP_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x20, x0                         // n
        ADDR    x24, w_rx
        ldr     w19, [x24, #0]                  // flags
        ADDR    x23, g_ctx
        STQ     wzr, w_stop
        STQ     wzr, w_flags
        STQ     wzr, w_exit
        STQ     wzr, w_lp_on
        STQ     wzr, opt_temp                   // greedy
        STQ     xzr, w_gram                     // no grammar
        STQ     xzr, spec_nemit
        STQ     xzr, spec_acc
        mov     x27, #0                         // ids listed (DRAFT)
        tbz     w19, #2, .Lsp_cont              // SF_PROMPT

        // ---- a prompt ----
        mov     w0, #WE_FIELD
        tbz     w19, #0, .Lsp_err               // with RESET only
        mov     w0, #WE_EMPTY
        cbz     x20, .Lsp_err
        mov     w0, #WE_PROMPT_LEN
        ldr     x10, [x23, #CTX_MAX_SEQ]
        cmp     x20, x10
        b.hi    .Lsp_err
        STQ     xzr, spec_on
        mov     w0, #WE_NOMEM                   // DeltaNet layers: the states to go back to
        bl      spec_ring_map
        cbnz    x0, .Lsp_err
        STQ     xzr, g_chat_pos
        STQ     xzr, opt_max_tok                // prefill and the first pick only
        LDQ     w10, opt_raw                    // nothing fed after it
        str     w10, [sp, #RSP_RAW]
        mov     w10, #1
        STQ     w10, opt_raw
        mov     x0, x20
        bl      run_tokens
        ldr     w10, [sp, #RSP_RAW]
        STQ     w10, opt_raw
        LDQ     w0, w_stop                      // cancelled / EOF during the prompt
        cmp     w0, #WS_MAX_TOKENS
        b.ne    .Lsp_stopped
        STQ     wzr, w_stop
        LDQ     x22, w_next
        LDQ     x21, g_chat_pos
        sub     x0, x21, #1                     // the state after the prompt
        bl      spec_save
        tbnz    w19, #3, .Lsp_gen               // SF_DRAFT
        ldr     w10, [x24, #4]
        STQ     x10, spec_max
        STQ     xzr, spec_ngen
        mov     x0, x22
        mov     x1, x21
        bl      spec_emit
        cbnz    x0, .Lsp_stopped
        STQ     x22, spec_pend
        mov     x10, #1
        STQ     x10, spec_on
        // SPECD's accepted field of a prompt: the drafts one pass can check
        // (0: none; no batched path, which would make a pass cost a token
        // each)
        mov     x10, #(W_SPEC_MAX - 1)
        ADDR    x11, tfb_pf_max
        ldr     x11, [x11]
        cmp     x11, #0
        csel    x10, xzr, x10, eq
        ADDR    x11, g_gm_on                    // Gemma 4: its prompt chunks keep no
        ldr     x11, [x11]                      // logits but the last
        cmp     x11, #0
        csel    x10, xzr, x10, ne
        STQ     x10, spec_acc
        b       .Lsp_reply

.Lsp_cont:
        tbnz    w19, #3, .Lsp_dcont

        // ---- target: verify drafts d1..dk after the pending token g ----
        mov     w0, #WE_FIELD
        LDQ     x10, spec_on
        cbz     x10, .Lsp_err
        LDQ     x21, g_chat_pos                 // pos (< max_seq)
        LDQ     x22, spec_pend                  // g
        mov     x25, x20                        // k = min(n, 15, max_seq - 1 - pos)
        cmp     x25, #(W_SPEC_MAX - 1)
        mov     x10, #(W_SPEC_MAX - 1)
        csel    x25, x10, x25, hi
        ldr     x10, [x23, #CTX_MAX_SEQ]
        sub     x10, x10, x21
        sub     x10, x10, #1
        cmp     x25, x10
        csel    x25, x10, x25, hi
        ADDR    x26, spec_tok
        str     w22, [x26]
        ldr     x11, [x23, #CTX_BUF_PROMPT]
        mov     x12, #0
1:
        cmp     x12, x25
        b.hs    2f
        ldr     w13, [x11, x12, lsl #2]
        add     x14, x12, #1
        str     w13, [x26, x14, lsl #2]
        add     x12, x12, #1
        b       1b
2:
        add     x28, x25, #1                    // tokens read: g, d1..dk
        ADDR    x10, tfb_pf_max
        ldr     x10, [x10]
        cbz     x10, .Lsp_one
        cmp     x28, #2
        b.lo    .Lsp_one
        // DeltaNet layers: the state after each draft goes to the ring
        // (spec_snapv, read by the chunk's DeltaNet code through g_dn_snapv)
        ldr     x10, [x23, #CTX_DN_ZERO_BYTES]
        cbz     x10, 12f
        ADDR    x11, spec_snapv
        LDQ     x12, spec_ring
        ADDR    x13, spec_ringpos
        mov     x14, #0
11:
        str     xzr, [x11, x14, lsl #3]
        cmp     x14, x25                        // tokens 0..k-1 (k: the live state)
        b.hs    13f
        add     x15, x21, x14                   // its position
        mov     x16, #W_SPEC_RING
        udiv    x17, x15, x16
        msub    x17, x17, x16, x15
        str     x15, [x13, x17, lsl #3]
        madd    x16, x17, x10, x12
        str     x16, [x11, x14, lsl #3]
13:
        add     x14, x14, #1
        cmp     x14, x28
        b.lo    11b
        ADDR    x10, g_dn_snapv
        str     x11, [x10]
12:
        mov     x0, x26
        mov     x1, x28
        mov     x2, x21
        ADDR    x3, spec_ids
        bl      tfb_verify
        ADDR    x10, g_dn_snapv
        str     xzr, [x10]
        b       .Lsp_acc
.Lsp_one:
        mov     x27, #0
3:
        ldr     w0, [x26, x27, lsl #2]
        add     x1, x21, x27
        mov     x2, #1
        bl      transformer_forward
        add     x0, x21, x27
        bl      spec_save
        ldr     x0, [x23, #CTX_BUF_LOGITS]
        ldr     x1, [x23, #CTX_SAMPLE_N]
        bl      argmax_f32
        ADDR    x10, spec_ids
        str     w0, [x10, x27, lsl #2]
        add     x27, x27, #1
        cmp     x27, x28
        b.lo    3b
        mov     x27, #0
.Lsp_acc:
        // generating alone would take ids[0]; then while the token it takes
        // is the next draft, the logits after that draft are ids[i]
        ADDR    x10, spec_ids
        ldr     w22, [x10]
        mov     x25, #1                         // i
4:
        mov     x0, x22
        add     x1, x21, x25
        bl      spec_emit
        cbnz    x0, 5f
        cmp     x25, x28
        b.hs    6f
        ldr     w10, [x26, x25, lsl #2]
        cmp     w10, w22
        b.ne    6f
        ADDR    x10, spec_ids
        ldr     w22, [x10, x25, lsl #2]
        add     x25, x25, #1
        b       4b
5:
        mov     x26, x0                         // stopped
        add     x21, x21, x25
        STQ     x21, g_chat_pos
        sub     x10, x25, #1
        STQ     x10, spec_acc
        mov     x0, x26
        b       .Lsp_stopped
6:
        cmp     x25, x28                        // a draft disagreed: the DeltaNet
        b.hs    7f                              // state of the last token kept
        add     x0, x21, x25
        bl      spec_restore
7:
        add     x21, x21, x25
        STQ     x21, g_chat_pos
        sub     x10, x25, #1
        STQ     x10, spec_acc
        STQ     x22, spec_pend
        b       .Lsp_reply

        // ---- draft: back to keep, feed the tokens, then generate ----
.Lsp_dcont:
        mov     w0, #WE_EMPTY
        cbz     x20, .Lsp_err
        mov     w0, #WE_FIELD
        ldr     w21, [x24, #8]                  // keep
        LDQ     x10, g_chat_pos
        cmp     x21, x10
        b.hi    .Lsp_err
        b.eq    1f
        mov     x0, x21                         // DeltaNet layers: the state there
        bl      spec_restore
        mov     x10, x0
        mov     w0, #WE_FIELD
        cbnz    x10, .Lsp_err
1:
        mov     w0, #WE_PROMPT_LEN
        add     x10, x21, x20
        ldr     x11, [x23, #CTX_MAX_SEQ]
        cmp     x10, x11
        b.hi    .Lsp_err
        ldr     x26, [x23, #CTX_BUF_PROMPT]
        mov     x25, #0
        // all but the last two in prompt chunks (catching up costs about a
        // step); a DeltaNet draft never goes back before them, since it
        // keeps the state after the last one and after each it generates
15:
        ADDR    x10, tfb_pf_max
        ldr     x10, [x10]
        cbz     x10, 2f
        sub     x12, x20, x25
        sub     x12, x12, #2
        cmp     x12, #2
        b.lt    2f
        cmp     x12, x10
        csel    x12, x10, x12, hi
        mov     x27, x12
        add     x0, x26, x25, lsl #2
        mov     x1, x12
        mov     x2, x21
        bl      tfb_prefill
        add     x21, x21, x27
        add     x25, x25, x27
        mov     x27, #0
        b       15b
2:
        add     x10, x25, #1
        cmp     x10, x20
        cset    x2, eq                          // logits at the last one
        ldr     w0, [x26, x25, lsl #2]
        mov     x1, x21
        bl      transformer_forward
        mov     x0, x21
        bl      spec_save
        add     x21, x21, #1
        add     x25, x25, #1
        cmp     x25, x20
        b.lo    2b
        ldr     x0, [x23, #CTX_BUF_LOGITS]
        ldr     x1, [x23, #CTX_SAMPLE_N]
        bl      argmax_f32
        mov     x22, x0
.Lsp_gen:
        ldr     w26, [x24, #4]                  // tokens to list, 1..16
        cmp     x26, #W_SPEC_MAX
        mov     x10, #W_SPEC_MAX
        csel    x26, x10, x26, hi
        cmp     x26, #1
        csinc   x26, x26, xzr, hs
        ADDR    x25, spec_ids
        mov     x27, #0
7:
        // x22: the next token, picked from the logits in CTX_BUF_LOGITS.
        // With p_min, a token the draft gives a probability below it ends
        // the list (llama.cpp's --draft-p-min): softmax in place.
        ldr     s0, [x24, #12]
        fcmp    s0, #0.0
        b.eq    14f
        ldr     x0, [x23, #CTX_BUF_LOGITS]
        ldr     x1, [x23, #CTX_SAMPLE_N]
        bl      softmax_avx2
        ldr     x10, [x23, #CTX_BUF_LOGITS]
        ldr     s1, [x10, x22, lsl #2]
        ldr     s0, [x24, #12]
        fcmp    s1, s0
        b.lt    8f
14:
        str     w22, [x25, x27, lsl #2]
        add     x27, x27, #1
        cmp     x27, x26
        b.hs    8f
        ldr     x10, [x23, #CTX_EOS_1]
        cmp     x22, x10
        b.eq    8f
        ldr     x10, [x23, #CTX_EOS_2]
        cmp     x22, x10
        b.eq    8f
        ldr     x10, [x23, #CTX_MAX_SEQ]
        cmp     x21, x10
        b.hs    8f
        mov     x0, x22
        mov     x1, x21
        mov     x2, #1
        bl      transformer_forward
        mov     x0, x21
        bl      spec_save
        add     x21, x21, #1
        ldr     x0, [x23, #CTX_BUF_LOGITS]
        ldr     x1, [x23, #CTX_SAMPLE_N]
        bl      argmax_f32
        mov     x22, x0
        b       7b
8:
        STQ     x21, g_chat_pos
        mov     x22, #0
        b       .Lsp_reply

.Lsp_stopped:                                   // w0 = stop reason
        STQ     xzr, spec_on
        LDQ     x21, g_chat_pos
        mov     x22, #0
        b       .Lsp_send
.Lsp_reply:
        mov     w0, #0
.Lsp_send:
        ADDR    x15, w_tx
        str     w0, [x15, #8]
        LDQ     x10, spec_nemit
        cmp     x27, #0
        csel    x10, x27, x10, ne
        str     w10, [x15, #12]
        LDQ     x10, spec_acc
        str     w10, [x15, #16]
        str     w21, [x15, #20]
        str     w22, [x15, #24]
        LDQ     x10, spec_ngen
        str     w10, [x15, #28]
        ADDR    x10, spec_ids
        mov     x11, #0
9:
        cmp     x11, x27
        b.hs    10f
        ldr     w12, [x10, x11, lsl #2]
        add     x13, x15, x11, lsl #2
        str     w12, [x13, #32]
        add     x11, x11, #1
        b       9b
10:
        mov     w0, #WT_SPECD
        mov     x1, #24
        add     x1, x1, x27, lsl #2
        bl      w_send_tx
        mov     x0, #0
.Lsp_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #RSP_FRAME
        ret
.Lsp_err:
        STQ     xzr, spec_on
        b       .Lsp_ret
        .size run_spec, . - run_spec

// uint64 spec_emit(x0 token, x1 the position it would be fed at) -> 0, or
// the stop reason: run_tokens' checks around one generated token, in its
// order (max_tokens, EOS, TOKEN frame and cancel poll, max_tokens, context).
        .type spec_emit, %function
spec_emit:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        LDQ     x10, spec_ngen
        LDQ     x11, spec_max
        mov     x0, #WS_MAX_TOKENS
        cmp     x10, x11
        b.hs    9f
        ADDR    x12, g_ctx
        mov     x0, #WS_EOS
        ldr     x10, [x12, #CTX_EOS_1]
        cmp     x19, x10
        b.eq    9f
        ldr     x10, [x12, #CTX_EOS_2]
        cmp     x19, x10
        b.eq    9f
        mov     x0, x19
        bl      w_emit_token
        cbz     x0, 1f
        LDQ     w0, w_stop                      // cancelled, EOF or another frame
        b       9f
1:
        LDQ     x10, spec_ngen
        add     x10, x10, #1
        STQ     x10, spec_ngen
        LDQ     x10, spec_nemit
        add     x10, x10, #1
        STQ     x10, spec_nemit
        LDQ     x11, spec_max
        mov     x0, #WS_MAX_TOKENS
        LDQ     x10, spec_ngen
        cmp     x10, x11
        b.hs    9f
        ADDR    x12, g_ctx
        ldr     x10, [x12, #CTX_MAX_SEQ]
        mov     x0, #WS_CTX_FULL
        cmp     x20, x10
        b.hs    9f
        mov     x0, #0
9:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size spec_emit, . - spec_emit

// DeltaNet state ring of SPEC steps: W_SPEC_RING copies of the recurrent
// state and conv history (CTX_DN_ZERO_BYTES each), slot pos % W_SPEC_RING
// holding the state after position pos (spec_ringpos), so that a step can
// go back to any position of the last W_SPEC_RING - 1. Nothing for models
// without DeltaNet layers.
// uint64 spec_ring_map(void) -> 0, or WE_NOMEM: maps the ring once.
        .type spec_ring_map, %function
spec_ring_map:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x10, g_ctx
        ldr     x0, [x10, #CTX_DN_ZERO_BYTES]
        cbz     x0, 2f
        LDQ     x10, spec_ring
        cbnz    x10, 1f
        mov     x10, #W_SPEC_RING
        mul     x0, x0, x10
        bl      sys_mmap_anon
        tbnz    x0, #63, 3f
        STQ     x0, spec_ring
1:
        ADDR    x10, spec_ringpos               // nothing kept yet
        mov     x11, #-1
        mov     x12, #W_SPEC_RING
4:
        str     x11, [x10], #8
        subs    x12, x12, #1
        b.ne    4b
2:
        mov     x0, #0
        ldp     x29, x30, [sp], #16
        ret
3:
        mov     x0, #WE_NOMEM
        ldp     x29, x30, [sp], #16
        ret
        .size spec_ring_map, . - spec_ring_map

// void spec_save(x0 pos): the state after position pos into the ring (leaf).
        .type spec_save, %function
spec_save:
        ADDR    x10, g_ctx
        ldr     x12, [x10, #CTX_DN_ZERO_BYTES]  // multiple of 64
        cbz     x12, 2f
        LDQ     x14, spec_ring
        cbz     x14, 2f
        mov     x11, #W_SPEC_RING
        udiv    x13, x0, x11
        msub    x13, x13, x11, x0
        ADDR    x15, spec_ringpos
        str     x0, [x15, x13, lsl #3]
        madd    x14, x13, x12, x14
        ldr     x13, [x10, #CTX_BUF_DN_STATE]
1:
        ldp     q0, q1, [x13]
        ldp     q2, q3, [x13, #32]
        stp     q0, q1, [x14]
        stp     q2, q3, [x14, #32]
        add     x13, x13, #64
        add     x14, x14, #64
        subs    x12, x12, #64
        b.ne    1b
2:
        ret
        .size spec_save, . - spec_save

// uint64 spec_restore(x0 keep) -> 0, or 1 when the ring does not hold the
// state after position keep - 1: that state back (leaf).
        .type spec_restore, %function
spec_restore:
        ADDR    x10, g_ctx
        ldr     x12, [x10, #CTX_DN_ZERO_BYTES]
        cbz     x12, 2f
        cbz     x0, 3f
        sub     x0, x0, #1
        LDQ     x14, spec_ring
        cbz     x14, 3f
        mov     x11, #W_SPEC_RING
        udiv    x13, x0, x11
        msub    x13, x13, x11, x0
        ADDR    x15, spec_ringpos
        ldr     x15, [x15, x13, lsl #3]
        cmp     x15, x0
        b.ne    3f
        madd    x14, x13, x12, x14
        ldr     x13, [x10, #CTX_BUF_DN_STATE]
1:
        ldp     q0, q1, [x14]
        ldp     q2, q3, [x14, #32]
        stp     q0, q1, [x13]
        stp     q2, q3, [x13, #32]
        add     x13, x13, #64
        add     x14, x14, #64
        subs    x12, x12, #64
        b.ne    1b
2:
        mov     x0, #0
        ret
3:
        mov     x0, #1
        ret
        .size spec_restore, . - spec_restore


// ----------------------------------------------------------------------------
// batch_bench (--batch B, not in the usage text): B copies of the -p prompt,
// sequence s without its first s tokens (so that the sequences differ and
// each can be checked against a single run of the same tokens), each
// prefilled on its own (transformer_forward, slot by slot), then -n
// decode steps of all B together (transformer_forward_batch), greedy. Writes
// each sequence's generated ids to stderr (GEN_TOKENS lines, as
// --print-tokens), then the decode time and total tokens per second. No stop
// at EOS: every sequence runs -n steps. Exits through .Lshutdown.
// ----------------------------------------------------------------------------
        .equ    BB_TOK, 0                       // u32[16] next tokens
        .equ    BB_POS, 64                      // u64[16] positions
        .equ    BB_FRAME, 192
batch_bench:
        sub     sp, sp, #BB_FRAME
        LDQ     x0, opt_batch
        bl      tfb_init
        cbnz    x0, .Lbb_err
        LDQ     x0, opt_prompt
        ldr     x1, [x23, #CTX_BUF_PROMPT]
        LDQ     x2, g_prompt_cap
        LDQ     w3, opt_raw
        LDQ     w4, opt_think
        bl      tok_build_chat_prompt
        tbnz    x0, #63, .Lerr_prompt_long      // TOK_TOO_LONG
        mov     x19, x0                         // n_prompt
        cbz     x19, .Lerr_prompt
        LDQ     x24, opt_batch
        ldr     x21, [x23, #CTX_BUF_PROMPT]     // slot 0's buffer holds the prompt
        // prefill, sequence by sequence (each in its own buffers)
        bl      sys_clock_ns
        STQ     x0, tm_prefill_start
        mov     x25, #0
1:
        mov     x0, x25
        bl      tfb_swap
        sub     x10, x19, #1                    // sequence s skips the first s prompt
        cmp     x25, x10                        // tokens (at most n - 1), so that the
        csel    x22, x25, x10, lo               // sequences differ
        mov     x26, x22
2:
        ldr     w0, [x21, x26, lsl #2]
        sub     x1, x26, x22
        add     x10, x26, #1
        cmp     x10, x19
        cset    x2, eq
        bl      transformer_forward
        add     x26, x26, #1
        cmp     x26, x19
        b.lo    2b
        bl      pick_next_token
        add     x9, sp, #BB_TOK
        str     w0, [x9, x25, lsl #2]
        ldr     x9, [x23, #CTX_BUF_GEN]
        str     w0, [x9]
        add     x9, sp, #BB_POS
        sub     x10, x19, x22
        str     x10, [x9, x25, lsl #3]
        add     x25, x25, #1
        cmp     x25, x24
        b.lo    1b
        mov     x0, #0
        bl      tfb_swap
        bl      sys_clock_ns
        STQ     x0, tm_prefill_end
        // decode: -n - 1 batched steps (the first token came from prefill)
        bl      sys_clock_ns
        STQ     x0, tm_decode_start
        LDQ     x27, opt_max_tok
        mov     x28, #1                         // tokens per sequence so far
3:
        cmp     x28, x27
        b.hs    6f
        add     x0, sp, #BB_TOK
        add     x1, sp, #BB_POS
        bl      transformer_forward_batch
        .ifdef  TFB_PROF
        mrs     x12, cntvct_el0
        STQ     x12, tm_tmp
        .endif
        mov     x25, #0
4:
        mov     x0, x25
        bl      tfb_swap
        bl      pick_next_token
        add     x9, sp, #BB_TOK
        str     w0, [x9, x25, lsl #2]
        ldr     x9, [x23, #CTX_BUF_GEN]
        str     w0, [x9, x28, lsl #2]
        add     x9, sp, #BB_POS
        ldr     x10, [x9, x25, lsl #3]
        add     x10, x10, #1
        str     x10, [x9, x25, lsl #3]
        add     x25, x25, #1
        cmp     x25, x24
        b.lo    4b
        .ifdef  TFB_PROF
        mrs     x12, cntvct_el0
        LDQ     x10, tm_tmp
        sub     x9, x12, x10
        ADDR    x10, tfb_prof
        ldr     x11, [x10, #32]
        add     x11, x11, x9
        str     x11, [x10, #32]
        .endif
        add     x28, x28, #1
        b       3b
6:
        bl      sys_clock_ns
        STQ     x0, tm_decode_end
        mov     x25, #0
7:
        mov     x0, x25
        bl      tfb_swap
        PUTS    2, msg_gtoks
        ldr     x0, [x23, #CTX_BUF_GEN]
        mov     x1, x28
        bl      write_tok_csv_stderr
        add     x25, x25, #1
        cmp     x25, x24
        b.lo    7b
        mov     x0, #0
        bl      tfb_swap
        // [asm-llm] batch B: decode N steps in T ms (X tok/s in all, threads=..)
        PUTS    2, msg_bb_a
        mov     x0, #2
        mov     x1, x24
        bl      write_u64
        PUTS    2, msg_bb_b
        sub     x20, x28, #1                    // batched steps
        mov     x0, #2
        mov     x1, x20
        bl      write_u64
        PUTS    2, msg_bb_c
        LDQ     x10, tm_decode_end
        LDQ     x11, tm_decode_start
        subs    x10, x10, x11
        b.ne    8f
        mov     x10, #1
8:
        scvtf   d0, x10
        STQ     d0, tm_tmp
        ADDR    x11, d_consts
        ldr     d1, [x11, #0]
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        PUTS    2, msg_bb_d
        mul     x10, x20, x24
        scvtf   d0, x10
        ADDR    x11, d_consts
        ldr     d1, [x11, #8]
        fmul    d0, d0, d1
        LDQ     d1, tm_tmp
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        PUTS    2, msg_tps_thr
        mov     x0, #2
        LDQ     x1, opt_threads
        bl      write_u64
        PUTS    2, msg_close_nl
        .ifdef  TFB_PROF
        PUTS    2, msg_prof
        mov     x25, #0
9:
        ADDR    x10, tfb_prof
        ldr     x1, [x10, x25, lsl #3]
        mov     x0, #2
        bl      write_u64
        PUTS    2, msg_sp
        add     x25, x25, #1
        cmp     x25, #5
        b.lo    9b
        mrs     x1, cntfrq_el0
        mov     x0, #2
        bl      write_u64
        PUTS    2, msg_nl1
        .endif
        add     sp, sp, #BB_FRAME
        b       .Lshutdown
.Lbb_err:
        PUTS    2, msg_bb_err
        mov     x0, #1
        bl      sys_exit_group

// ----------------------------------------------------------------------------
// int64 read_stdin_line(char *buf in x0, uint64 max_len in x1)
// Raw SYS_read(0, ..., 1) line reader. Returns len >= 0, or -1 on EOF.
// Leaf: x9 = buf, x10 = max_len - 1, x11 = count, byte buffer at [sp].
// ----------------------------------------------------------------------------
        .type read_stdin_line, %function
read_stdin_line:
        sub     sp, sp, #16
        mov     x9, x0
        sub     x10, x1, #1
        mov     x11, #0
1:
        mov     x0, #0                          // fd = 0 (stdin)
        mov     x1, sp
        mov     x2, #1
        mov     x8, #SYS_read
        svc     #0
        cmn     x0, #4                          // EINTR
        b.eq    1b
        cmp     x0, #0
        b.le    2f
        ldrb    w12, [sp]
        cmp     w12, #10                        // '\n'
        b.eq    3f
        cmp     w12, #13                        // '\r'
        b.eq    1b
        cmp     x11, x10
        b.hs    1b
        strb    w12, [x9, x11]
        add     x11, x11, #1
        b       1b
2:
        cbnz    x11, 3f
        mov     x0, #-1
        add     sp, sp, #16
        ret
3:
        strb    wzr, [x9, x11]
        mov     x0, x11
        add     sp, sp, #16
        ret
        .size read_stdin_line, . - read_stdin_line

// ----------------------------------------------------------------------------
// go_emit(x0 token): a generated token to stdout. A gpt-oss chat reply (the
// harmony template, not --raw) is messages: <|channel|> NAME <|message|>
// TEXT <|end|> <|start|> assistant ...; only the text of the final channel
// is written, and with --think the other channels' text too, each between
// "<think>\n" and "\n</think>\n\n" (the shape a Qwen3 reply with thinking
// has). Control tokens are never written. Every other reply: tok_write_stdout.
// go_state: 0 outside a message, 1 after <|channel|> (its first token names
// the channel), 2 writing a message, 3 a message not written; go_fin: the
// channel is final. Ids from g_tpl_seq (arch.s template 13).
// ----------------------------------------------------------------------------
        .equ    GO_SEQ, TPL_ITEMS * 16          // bytes of a g_tpl_seq sequence
        .type go_emit, %function
go_emit:
        LDQ     x9, g_tok_tpl
        cmp     x9, #13
        b.ne    tok_write_stdout
        LDQ     w9, opt_raw
        cbnz    w9, tok_write_stdout
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ADDR    x20, g_tpl_seq
        ldr     x9, [x20, #(4 * GO_SEQ + 8)]    // <|channel|>
        cmp     x19, x9
        b.eq    .Lge_chan
        ldr     x9, [x20, #(1 * GO_SEQ + 40)]   // <|message|>
        cmp     x19, x9
        b.eq    .Lge_msg
        ldr     x9, [x20, #(3 * GO_SEQ + 8)]    // <|end|>
        cmp     x19, x9
        b.eq    .Lge_end
        ldr     x9, [x20, #(1 * GO_SEQ + 8)]    // <|start|>
        cmp     x19, x9
        b.eq    .Lge_end
        LDQ     x9, go_state
        cmp     x9, #1
        b.eq    .Lge_name
        cmp     x9, #2
        b.ne    .Lge_ret
        mov     x0, x19
        bl      tok_write_stdout
        b       .Lge_ret
.Lge_chan:
        mov     x10, #1
        STQ     x10, go_state
        mov     x10, #2                         // 2: the name's first token not seen yet
        STQ     x10, go_fin
        b       .Lge_ret
.Lge_name:                                      // the channel's first token: "final"?
        LDQ     x9, go_fin
        cmp     x9, #2
        b.ne    .Lge_ret
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_TOK_OFFS_PTR]
        add     x10, x10, x19, lsl #2
        ldp     w11, w12, [x10]
        sub     x12, x12, x11
        mov     x13, #0
        cmp     x12, #5
        b.ne    1f
        ldr     x10, [x9, #CTX_TOK_BYTES_PTR]
        add     x10, x10, x11
        ldr     w11, [x10]
        movz    w14, #0x6966                    // "fina"
        movk    w14, #0x616e, lsl #16
        cmp     w11, w14
        b.ne    1f
        ldrb    w11, [x10, #4]
        cmp     w11, #'l'
        cset    x13, eq
1:
        STQ     x13, go_fin
        b       .Lge_ret
.Lge_msg:
        LDQ     x9, go_state
        cmp     x9, #1
        b.ne    .Lge_ret
        LDQ     x10, go_fin
        cmp     x10, #1
        mov     x12, #2
        b.eq    2f
        LDQ     w11, opt_think
        mov     x12, #3
        cbz     w11, 2f
        mov     x0, #1                          // --think: an analysis message, framed
        ADDR    x1, go_think_open
        mov     x2, #8
        bl      sys_write_all
        mov     x12, #2
2:
        STQ     x12, go_state
        b       .Lge_ret
.Lge_end:
        LDQ     x9, go_state
        cmp     x9, #2
        b.ne    3f
        LDQ     x10, go_fin
        cmp     x10, #1
        b.eq    3f
        mov     x0, #1                          // the end of a written analysis message
        ADDR    x1, go_think_close
        mov     x2, #11
        bl      sys_write_all
3:
        STQ     xzr, go_state
.Lge_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size go_emit, . - go_emit

// ----------------------------------------------------------------------------
// uint64 pick_next_token(void) -> x0
// Greedy argmax when !(opt_temp > 0.0f) (NaN -> greedy, as vucomiss/ja),
// else temperature + top-p sampling.
// ----------------------------------------------------------------------------
        .type pick_next_token, %function
pick_next_token:
        ADDR    x10, g_ctx
        LDQ     w11, w_nbias                    // worker requests with a logit bias
        cbz     w11, 2f
        LDQ     x12, w_bias_ptr
        ldr     x13, [x10, #CTX_BUF_LOGITS]
3:
        ldr     w14, [x12], #4
        ldr     s1, [x12], #4
        ldr     s0, [x13, x14, lsl #2]
        fadd    s0, s0, s1
        str     s0, [x13, x14, lsl #2]
        subs    w11, w11, #1
        b.ne    3b
2:
        LDQ     x11, w_gram                     // a worker request with a grammar
        cbnz    x11, pick_gram
        LDQ     s0, opt_temp
        fcmp    s0, #0.0
        b.gt    1f
        ldr     x0, [x10, #CTX_BUF_LOGITS]
        ldr     x1, [x10, #CTX_SAMPLE_N]        // v3: ids below the header's argmax_limit
        b       argmax_f32                      // tail call
1:
        ldr     x0, [x10, #CTX_BUF_LOGITS]
        ldr     x1, [x10, #CTX_BUF_PROBS]
        ldr     x2, [x10, #CTX_SAMPLE_N]
        LDQ     s1, opt_topp
        ADDR    x3, opt_rng
        b       sample_top_p                    // tail call
        .size pick_next_token, . - pick_next_token

// ----------------------------------------------------------------------------
// pick_gram (x10 = g_ctx, x11 = grammar; the bias already added): the next
// token under the request's grammar (jgram.s). Greedy without LOGPROBS: the
// model's own pick when the grammar allows it (the argmax of the masked
// logits is then the same id), else the mask. Otherwise the mask first: the
// logits of the ids it refuses become -inf, then the usual pick. The token
// is fed to the grammar. Same ids on every CPU and thread count: the mask is
// integer work on the bytes of the vocabulary.
// ----------------------------------------------------------------------------
        .type pick_gram, %function
pick_gram:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x11
        mov     x20, x10
        LDQ     s0, opt_temp
        fcmp    s0, #0.0
        cset    w21, gt                         // sampling
        LDQ     w9, w_lp_on
        orr     w9, w9, w21
        cbnz    w9, 1f
        ldr     x0, [x20, #CTX_BUF_LOGITS]
        ldr     x1, [x20, #CTX_SAMPLE_N]
        bl      argmax_f32
        mov     x22, x0
        mov     x0, x19
        mov     x1, x22
        bl      jg_check
        cbnz    x0, 5f
1:
        bl      jg_maskbuf
        mov     x22, x0
        mov     x1, x0
        mov     x0, x19
        bl      jg_mask
        ldr     x9, [x20, #CTX_BUF_LOGITS]      // refused ids: -inf
        ldr     x10, [x20, #CTX_SAMPLE_N]
        mov     w11, #0xFF800000
        dup     v16.4s, w11
        mov     x12, #0                         // first id of the word
2:
        cmp     x12, x10
        b.hs    4f
        ldr     x13, [x22], #8
        mvn     x13, x13
        cmn     x13, #1                         // 64 refused ids: 16 stores
        b.ne    3f
        add     x14, x12, #64
        cmp     x14, x10
        b.hi    3f
        add     x14, x9, x12, lsl #2
        .rept   8
        stp     q16, q16, [x14], #32
        .endr
        b       31f
3:
        cbz     x13, 31f
        rbit    x14, x13
        clz     x14, x14
        add     x14, x14, x12
        cmp     x14, x10
        b.hs    31f
        str     w11, [x9, x14, lsl #2]
        sub     x15, x13, #1
        and     x13, x13, x15
        b       3b
31:
        add     x12, x12, #64
        b       2b
4:
        ldr     x0, [x20, #CTX_BUF_LOGITS]
        cbnz    w21, 41f
        ldr     x1, [x20, #CTX_SAMPLE_N]
        bl      argmax_f32
        b       42f
41:
        ldr     x1, [x20, #CTX_BUF_PROBS]
        ldr     x2, [x20, #CTX_SAMPLE_N]
        LDQ     s0, opt_temp
        LDQ     s1, opt_topp
        ADDR    x3, opt_rng
        bl      sample_top_p
42:
        mov     x22, x0
5:
        mov     x0, x19
        mov     x1, x22
        bl      jg_accept
        mov     x0, x22
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size pick_gram, . - pick_gram

// ----------------------------------------------------------------------------
// int64 w_gram_compile(w0 = kind, x1 = schema text, x2 = length) -> x0 = 0
// (w_gram_new = the grammar), -1 (the schema refused: its message at
// w_gram_new + JG_ERR) or -2 (no memory). The grammar lives in the request's
// slot's arena, made the first time; the vocabulary tables of jgram.s are
// made with the first grammar of the process.
// ----------------------------------------------------------------------------
        .type w_gram_compile, %function
w_gram_compile:
        stp     x29, x30, [sp, #-128]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     w19, w0
        mov     x20, x1
        mov     x21, x2
        ADDR    x9, g_ctx                       // the vocabulary descriptor
        add     x10, sp, #48
        ldr     x11, [x9, #CTX_TOK_OFFS_PTR]
        str     x11, [x10, #0]
        ldr     x11, [x9, #CTX_TOK_BYTES_PTR]
        str     x11, [x10, #8]
        ldr     x11, [x9, #CTX_VOCAB_SIZE]
        str     x11, [x10, #16]
        ldr     x11, [x9, #CTX_SAMPLE_N]
        str     x11, [x10, #24]
        ldr     x11, [x9, #CTX_EOS_1]
        str     x11, [x10, #32]
        str     x11, [x10, #48]                 // no more excluded ids: eos1 again
        str     x11, [x10, #56]
        str     x11, [x10, #64]
        str     x11, [x10, #72]
        ldr     x11, [x9, #CTX_EOS_2]
        str     x11, [x10, #40]
        mov     x0, x10
        bl      jg_vocab
        tbnz    x0, #63, 8f
        LDQ     w9, w_nslots                    // the slot's arena
        mov     w22, #0
        cmp     w9, #1
        b.ls    1f
        LDQ     w22, w_slot
1:
        ADDR    x9, w_gram_arenas
        ldr     x0, [x9, x22, lsl #3]
        cbnz    x0, 2f
        bl      jg_new
        cbz     x0, 8f
        ADDR    x9, w_gram_arenas
        str     x0, [x9, x22, lsl #3]
2:
        STQ     x0, w_gram_new
        mov     w1, w19
        mov     x2, x20
        mov     x3, x21
        bl      jg_compile
        b       9f
8:
        mov     x0, #-2
9:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #128
        ret
        .size w_gram_compile, . - w_gram_compile

// ----------------------------------------------------------------------------
// void write_tok_csv_stderr(const uint32 *toks, uint64 count)
// ----------------------------------------------------------------------------
        .type write_tok_csv_stderr, %function
write_tok_csv_stderr:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x20, x0
        mov     x21, x1
        mov     x19, #0
1:
        cmp     x19, x21
        b.hs    3f
        cbz     x19, 2f
        mov     x0, #2
        ADDR    x1, msg_comma
        mov     x2, #1
        bl      sys_write_all
2:
        mov     x0, #2
        ldr     w1, [x20, x19, lsl #2]
        bl      write_u64
        add     x19, x19, #1
        b       1b
3:
        mov     x0, #2
        ADDR    x1, msg_nl
        mov     x2, #1
        bl      sys_write_all
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size write_tok_csv_stderr, . - write_tok_csv_stderr


// ============================================================================
// Worker mode (--worker). Entered from _start after model_init + tp_init with
// x23 = g_ctx; never returns. Serves one GENERATE request at a time through
// run_tokens (opt_chat = 1, so the KV cache persists between requests unless
// the request sets WF_RESET, exactly like the --chat REPL). Clean EOF on
// stdin between frames -> .Lshutdown (exit 0). Fatal protocol errors -> ERROR
// frame, exit EXIT_WORKER. See DESIGN.md "Worker mode".
// Registers: x19 = payload length, x24 = w_rx, x25 = payload offset,
// x26 = prompt token count, x27 = segments left, x28 = prompt buffer.
// ============================================================================
worker_main:
        mov     w10, #1
        STQ     w10, opt_chat
        STQ     wzr, opt_print_toks
        STQ     xzr, opt_dump_logits
        STQ     xzr, opt_dump_all
        STQ     xzr, g_chat_pos

        // READY: {u32 version, vocab, max_seq, max_prompt, max_gen, eos1,
        //         eos2, threads (as threads=), pool threads} (36 bytes)
        ADDR    x24, w_tx
        mov     w10, #W_VERSION
        str     w10, [x24, #8]
        ldr     x10, [x23, #CTX_VOCAB_SIZE]
        str     w10, [x24, #12]
        ldr     x10, [x23, #CTX_MAX_SEQ]
        str     w10, [x24, #16]
        LDQ     w10, g_prompt_cap
        str     w10, [x24, #20]
        mov     w10, #MAX_GEN_TOKENS
        str     w10, [x24, #24]
        ldr     x10, [x23, #CTX_EOS_1]
        str     w10, [x24, #28]
        ldr     x10, [x23, #CTX_EOS_2]
        str     w10, [x24, #32]
        LDQ     x10, opt_threads
        str     w10, [x24, #36]
        bl      tp_get_nthreads
        str     w0, [x24, #40]
        mov     x1, #36
        // .asmbin v3: 40 more bytes, what a front end needs to build the chat
        // template: ids of <|im_start|>, <|im_end|>, <think>, </think>,
        // "user", "assistant", "\n", "\n\n", then the sampling limit and
        // 1 if --think / THINK appends "<think>\n" to the prompt
        ldr     x10, [x23, #CTX_VERSION]
        cmp     x10, #ASMBIN_VERSION_V3
        b.ne    2f
        add     x11, x23, #CTX_TOK_IM_START
        add     x12, x24, #44
        mov     x13, #8
1:
        ldr     x10, [x11], #8
        str     w10, [x12], #4
        subs    x13, x13, #1
        b.ne    1b
        ldr     x10, [x23, #CTX_SAMPLE_N]
        str     w10, [x24, #76]
        ldr     x10, [x23, #CTX_TPL_THINK_NL]
        str     w10, [x24, #80]
        mov     x1, #76
2:
        // a llama / qwen2 / granite GGUF file: 28 more bytes (64 in all), its chat
        // template: the kind (gg_tpl_sniff), then its special-token ids in
        // the order they first appear in g_tpl_seq, 0-padded to 6
        LDQ     x10, g_tok_tpl
        cbz     x10, 6f
        str     w10, [x24, #44]
        add     x12, x24, #48
        stp     wzr, wzr, [x12]
        stp     wzr, wzr, [x12, #8]
        stp     wzr, wzr, [x12, #16]
        ADDR    x11, g_tpl_seq
        mov     x13, #0                         // ids written
        mov     x14, #(TPL_SEQS * TPL_ITEMS)    // items in all (kind 0: none)
4:
        ldp     x15, x10, [x11], #16
        cmp     x15, #1
        b.ne    5f
        mov     x15, #0
7:
        cmp     x15, x13
        b.hs    8f
        ldr     w16, [x12, x15, lsl #2]
        cmp     x16, x10
        b.eq    5f
        add     x15, x15, #1
        b       7b
8:
        cmp     x13, #6
        b.hs    5f
        str     w10, [x12, x13, lsl #2]
        add     x13, x13, #1
5:
        subs    x14, x14, #1
        b.ne    4b
        mov     x1, #64
6:
        LDQ     x10, opt_slots                  // --slots: one more u32, the slots
        cbz     x10, 3f
        add     x11, x24, #8
        LDQ     w10, w_nslots
        str     w10, [x11, x1]
        add     x1, x1, #4
        cmp     w10, #1                         // more than one: the feature word,
        b.ls    3f                              // SCORE and POINT run in a slot
        mov     w10, #W_FEAT_SCORE_IN_SLOT
        str     w10, [x11, x1]
        add     x1, x1, #4
3:
        mov     w0, #WT_READY
        bl      w_send_tx

.Lw_loop:
        LDQ     w10, w_active                   // slots at work: step them until
        cbz     w10, 20f                        // a frame comes in
        bl      ws_pending
        cbnz    x0, 20f
        bl      ws_step
        b       .Lw_loop
20:
        ADDR    x0, w_rx_hdr
        mov     x1, #8
        bl      w_read_exact
        cbz     x0, 1f
        cmp     x0, #1
        b.eq    .Lw_eof                         // EOF at a frame boundary
        mov     w0, #WE_TRUNCATED
        b       .Lw_fatal
1:
        ADDR    x9, w_rx_hdr
        ldr     w19, [x9]                       // payload length
        ldrb    w20, [x9, #4]                   // version
        ldrb    w21, [x9, #5]                   // type
        ldrh    w22, [x9, #6]                   // reserved
        cmp     w20, #W_VERSION
        b.eq    2f
        mov     w0, #WE_VERSION
        b       .Lw_fatal
2:
        mov     w10, #W_MAX_REQUEST
        cmp     w19, w10
        b.ls    3f
        mov     w0, #WE_TOO_LARGE
        b       .Lw_fatal
3:
        cbz     w19, 4f
        ADDR    x0, w_rx
        mov     x1, x19
        bl      w_read_exact
        cbz     x0, 4f
        mov     w0, #WE_TRUNCATED
        b       .Lw_fatal
4:
        STQ     wzr, w_tag
        mov     w0, #WE_FRAME
        LDQ     w10, w_nslots
        cmp     w10, #1
        b.hi    41f
        cbnz    w22, .Lw_err
        b       42f
41:
        cmp     w22, w10                        // slots: the reserved field is the slot
        b.hs    .Lw_err
        STQ     w22, w_tag
        STQ     w22, w_slot
42:
        cmp     w21, #WT_CANCEL
        b.ne    5f
        cbnz    w19, .Lw_err                    // CANCEL carries no payload
        LDQ     w10, w_nslots
        cmp     w10, #1
        b.ls    .Lw_loop                        // idle: nothing to cancel
        LDQ     w0, w_slot
        bl      ws_cancel
        b       .Lw_loop
5:
        cmp     w21, #WT_SCORE
        b.eq    .Lw_score
        cmp     w21, #WT_POINT
        b.eq    .Lw_score                       // same fixed part and segment list
        cmp     w21, #WT_SPEC
        b.eq    .Lw_spec
        mov     w0, #WE_TYPE
        cmp     w21, #WT_GENERATE
        b.ne    .Lw_err
        STQ     wzr, w_mode
        STQ     wzr, w_nbias
        STQ     xzr, w_gram_new
        LDQ     w10, w_nslots
        cmp     w10, #1
        b.ls    19f
        LDQ     w0, w_slot                      // slots: a free slot, its buffers
        bl      ws_slot_ptr
        ldr     w10, [x0, #SL_STATE]
        mov     w0, #WE_BUSY
        cbnz    w10, .Lw_err
        LDQ     w0, w_slot
        bl      ws_swap_in
19:

        // ---- GENERATE: validate the fixed part ----
        mov     w0, #WE_FIELD
        cmp     x19, #W_REQ_FIXED
        b.lo    .Lw_err
        ADDR    x24, w_rx
        ldr     w10, [x24, #0]                  // flags
        tst     w10, #0xFFFFFFC0
        b.ne    .Lw_err
        ldr     w10, [x24, #4]                  // max_tokens
        cmp     w10, #MAX_GEN_TOKENS
        b.hi    .Lw_err
        ldr     s0, [x24, #8]                   // temperature: 0 <= t <= 100 (NaN rejected)
        fcmp    s0, #0.0
        b.lt    .Lw_err
        ADDR    x10, w_fconsts
        ldr     s1, [x10]
        fcmp    s0, s1
        b.gt    .Lw_err
        ldr     s0, [x24, #12]                  // top_p: 0 < p <= 1 (NaN rejected)
        fcmp    s0, #0.0
        b.le    .Lw_err
        fmov    s1, #1.0
        fcmp    s0, s1
        b.gt    .Lw_err
        ldr     w10, [x24, #28]                 // top_n with LOGPROBS, else 0
        ldr     w11, [x24, #0]
        tbnz    w11, #3, 13f
        cbnz    w10, .Lw_err
13:
        cmp     w10, #W_MAX_TOP
        b.hi    .Lw_err
        mov     w0, #WE_SEGMENT
        ldr     w27, [x24, #24]                 // n_segments
        cbz     w27, .Lw_err
        cmp     w27, #W_MAX_SEGMENTS
        b.hi    .Lw_err

        // ---- segments -> prompt tokens in CTX_BUF_PROMPT ----
        mov     x25, #W_REQ_FIXED
        mov     x26, #0
        ldr     x28, [x23, #CTX_BUF_PROMPT]
.Lw_seg:
        cbz     x27, .Lw_seg_done
        mov     w0, #WE_SEGMENT
        add     x10, x25, #8
        cmp     x10, x19
        b.hi    .Lw_err
        add     x9, x24, x25
        ldr     w20, [x9]                       // kind
        ldr     w21, [x9, #4]                   // count (tokens) or length (bytes)
        mov     x25, x10                        // -> segment data
        cmp     w20, #SEG_GROUP
        b.hs    .Lw_seg_mark
        mov     x10, #W_MAX_REQUEST
        cmp     x21, x10
        b.hi    .Lw_err
        cmp     w20, #SEG_TOKENS
        b.ne    .Lw_seg_text
        add     x12, x25, x21, lsl #2           // end of data
        cmp     x12, x19
        b.hi    .Lw_err
        mov     w0, #WE_PROMPT_LEN
        LDQ     x13, g_prompt_cap
        sub     x13, x13, x26
        cmp     x21, x13
        b.hi    .Lw_err
        mov     w0, #WE_TOKEN
        ldr     x14, [x23, #CTX_VOCAB_SIZE]
        add     x9, x24, x25
        mov     x16, #0
6:
        cmp     x16, x21
        b.hs    7f
        ldr     w15, [x9, x16, lsl #2]
        cmp     x15, x14
        b.hs    .Lw_err
        str     w15, [x28, x26, lsl #2]
        add     x26, x26, #1
        add     x16, x16, #1
        b       6b
7:
        mov     x25, x12
        b       .Lw_seg_next
.Lw_seg_text:
        add     x12, x25, x21                   // end of data
        cmp     x12, x19
        b.hi    .Lw_err
        cmp     w20, #SEG_TEXT
        b.ne    .Lw_seg_chat
        // raw text: BPE without template, all of it in the free slots or
        // WE_PROMPT_LEN (tok_encode_bpe: TOK_TOO_LONG)
        LDQ     x13, g_prompt_cap
        sub     x13, x13, x26
        add     x0, x24, x25
        mov     x1, x21
        add     x2, x28, x26, lsl #2
        mov     x3, x13
        mov     x25, x12
        bl      tok_encode_bpe
        tbz     x0, #63, 1f
        mov     w0, #WE_PROMPT_LEN
        b       .Lw_err
1:
        add     x26, x26, x0
        b       .Lw_seg_next
.Lw_seg_chat:
        cmp     w20, #SEG_CHAT
        b.ne    .Lw_err
        // user turn through the CLI chat template (tok_build_chat_prompt):
        // it reserves 16 slots and would silently truncate longer text.
        mov     w0, #WE_PROMPT_LEN
        add     x13, x21, x26
        add     x13, x13, #16
        LDQ     x14, g_prompt_cap
        cmp     x13, x14
        b.hi    .Lw_err
        mov     w0, #WE_FIELD                   // NUL bytes are not allowed
        add     x9, x24, x25
        ADDR    x10, w_text
        mov     x16, #0
8:
        cmp     x16, x21
        b.hs    9f
        ldrb    w15, [x9, x16]
        cbz     w15, .Lw_err
        strb    w15, [x10, x16]
        add     x16, x16, #1
        b       8b
9:
        strb    wzr, [x10, x16]
        mov     x25, x12
        mov     x0, x10
        add     x1, x28, x26, lsl #2
        LDQ     x2, g_prompt_cap
        sub     x2, x2, x26
        ldr     w11, [x24, #0]                  // a GGUF template's start: first segment
        and     x11, x11, #WF_RESET             // of a new conversation (tok_tpl_chat)
        LDQ     x10, g_chat_pos
        cmp     x10, #0
        cset    x10, eq
        orr     x10, x10, x11
        cmp     x26, #0
        csel    x10, x10, xzr, eq
        STQ     x10, g_tpl_force
        mov     x3, #0                          // raw = 0
        ldr     w4, [x24, #0]
        and     x4, x4, #WF_THINK
        bl      tok_build_chat_prompt
        mov     x10, #-1
        STQ     x10, g_tpl_force
        tbz     x0, #63, 1f                     // TOK_TOO_LONG: a GGUF template gives the
        mov     w0, #WE_PROMPT_LEN              // text less room than the 16 above
        b       .Lw_err
1:
        add     x26, x26, x0
        b       .Lw_seg_next
        // SCORE: GROUP / CAND markers, kept with the token offset they stand at
.Lw_seg_mark:
        LDQ     w10, w_mode
        cbz     w10, .Lw_err
        cmp     w10, #3                         // SPEC: no markers
        b.eq    .Lw_err
        cmp     w20, #SEG_GROUP                 // GROUP: both; CAND: SCORE; MARK: POINT
        b.eq    17f
        add     w10, w10, #SEG_CAND - 1
        cmp     w20, w10
        b.ne    .Lw_err
17:
        cbnz    w21, .Lw_err
        LDQ     w11, w_nmarks
        cmp     w11, #W_MAX_MARKS
        b.hs    .Lw_err
        ADDR    x12, w_marks
        add     x12, x12, x11, lsl #3
        stp     w20, w26, [x12]
        add     w11, w11, #1
        STQ     w11, w_nmarks
.Lw_seg_next:
        sub     x27, x27, #1
        b       .Lw_seg
.Lw_seg_done:
        // GENERATE with BIAS: {u32 n, n x {u32 token id, f32 bias}} after
        // the segments; |bias| <= 100. The entries stay in w_rx.
        LDQ     w10, w_mode
        cbnz    w10, 16f
        ldr     w10, [x24, #0]
        tbz     w10, #4, 16f
        mov     w0, #WE_SEGMENT
        add     x10, x25, #4
        cmp     x10, x19
        b.hi    .Lw_err
        ldr     w11, [x24, x25]                 // n
        mov     x25, x10
        mov     w0, #WE_FIELD
        cbz     w11, .Lw_err
        cmp     w11, #W_MAX_BIAS
        b.hi    .Lw_err
        mov     w0, #WE_SEGMENT
        add     x10, x25, x11, lsl #3
        cmp     x10, x19
        b.hi    .Lw_err
        add     x12, x24, x25
        STQ     x12, w_bias_ptr
        mov     x25, x10
        ldr     x14, [x23, #CTX_VOCAB_SIZE]
        mov     w16, #0x42C80000                // 100.0f
        mov     x13, x11
14:
        ldp     w15, w17, [x12], #8
        mov     w0, #WE_TOKEN
        cmp     x15, x14
        b.hs    .Lw_err
        mov     w0, #WE_FIELD
        and     w17, w17, #0x7FFFFFFF           // NaN and infinity are larger
        cmp     w17, w16
        b.hi    .Lw_err
        subs    x13, x13, #1
        b.ne    14b
        STQ     w11, w_nbias
16:
        // GENERATE with GRAMMAR: {u32 kind (1 any JSON object, 2 a JSON
        // Schema), u32 n, n bytes of schema} after the segments and the bias
        // block; compiled here (jgram.s) into the slot's grammar
        LDQ     w10, w_mode
        cbnz    w10, 17f
        ldr     w10, [x24, #0]
        tbz     w10, #5, 17f
        mov     w0, #WE_SEGMENT
        add     x10, x25, #8
        cmp     x10, x19
        b.hi    .Lw_err
        add     x13, x24, x25
        ldp     w11, w12, [x13]                 // kind, n
        mov     w0, #WE_FIELD
        cmp     w11, #1
        b.ne    161f
        cbnz    w12, .Lw_err                    // any object: no schema text
        b       162f
161:    cmp     w11, #2
        b.ne    .Lw_err
162:    mov     w0, #WE_SEGMENT
        add     x14, x10, x12
        cmp     x14, x19
        b.hi    .Lw_err
        mov     x25, x14
        mov     w0, w11
        add     x1, x24, x10
        mov     x2, x12
        bl      w_gram_compile
        cmn     x0, #2
        mov     w9, w0
        mov     w0, #WE_NOMEM
        b.eq    .Lw_err
        tbnz    w9, #31, .Lw_err_schema
17:
        mov     w0, #WE_SEGMENT
        cmp     x25, x19                        // no trailing bytes
        b.ne    .Lw_err
        LDQ     w10, w_mode
        cmp     w10, #3
        b.eq    .Lw_spec_run
        cbnz    w10, .Lw_score_run
        mov     w0, #WE_EMPTY
        cbz     x26, .Lw_err
        mov     w0, #WE_PROMPT_LEN
        ldr     x10, [x23, #CTX_MAX_SEQ]
        cmp     x26, x10
        b.hi    .Lw_err
        LDQ     w10, w_nslots
        cmp     w10, #1
        b.ls    21f
        LDQ     w0, w_slot                      // slots: start it, back to the loop
        mov     x1, x26
        bl      ws_begin
        b       .Lw_loop
21:

        // ---- apply the request and run it ----
        ldr     w20, [x24, #0]                  // flags
        ldr     w10, [x24, #4]
        STQ     x10, opt_max_tok
        ldr     w10, [x24, #8]
        STQ     w10, opt_temp
        ldr     w10, [x24, #12]
        STQ     w10, opt_topp
        mov     w10, #0                         // LOGPROBS: top_n + 1
        tbz     w20, #3, 15f
        ldr     w10, [x24, #28]
        add     w10, w10, #1
15:
        STQ     w10, w_lp_on
        LDQ     x10, w_gram_new                 // its grammar, or none
        STQ     x10, w_gram
        tbz     w20, #2, 10f                    // WF_SEED: reseed (0 -> 1, as --seed)
        ldr     x10, [x24, #16]
        cbnz    x10, 11f
        mov     x10, #1
11:
        STQ     x10, opt_rng
10:
        tbz     w20, #0, 12f                    // WF_RESET: new conversation
        STQ     xzr, g_chat_pos
12:
        STQ     wzr, w_stop
        STQ     wzr, w_flags
        STQ     wzr, w_exit
        mov     x0, x26
        bl      run_tokens
        STQ     xzr, w_gram
.Lw_done:

        // DONE: {u32 stop, flags, n_prompt, n_gen, u64 prefill_ns, decode_ns,
        //        u32 ctx_pos, max_seq}
        ADDR    x24, w_tx
        LDQ     w10, w_stop
        str     w10, [x24, #8]
        LDQ     w10, w_flags
        str     w10, [x24, #12]
        LDQ     x10, w_n_prompt
        str     w10, [x24, #16]
        LDQ     x10, w_n_gen
        str     w10, [x24, #20]
        LDQ     x10, tm_prefill_end
        LDQ     x11, tm_prefill_start
        sub     x10, x10, x11
        str     x10, [x24, #24]
        LDQ     x10, tm_decode_end
        LDQ     x11, tm_decode_start
        sub     x10, x10, x11
        str     x10, [x24, #32]
        LDQ     x10, w_pos
        str     w10, [x24, #40]
        ldr     x10, [x23, #CTX_MAX_SEQ]
        str     w10, [x24, #44]
        mov     w0, #WT_DONE
        mov     x1, #40
        bl      w_send_tx
        LDQ     w10, w_exit
        cbz     w10, .Lw_loop
        cmp     w10, #1
        b.eq    .Lshutdown                      // stdin closed during generation
        mov     w0, #WE_PROTOCOL
        b       .Lw_fatal

        // ---- SCORE: {u32 flags (THINK only), u32 n_segments, u64 0}, then
        // segments: the shared prefix, then per group a GROUP marker, the
        // group's own prompt tokens, and per candidate a CAND marker and its
        // tokens ----
.Lw_score:
        LDQ     w10, w_nslots
        cmp     w10, #1
        b.ls    23f
        LDQ     w0, w_slot                      // slots: a free slot, its buffers
        bl      ws_slot_ptr
        ldr     w10, [x0, #SL_STATE]
        mov     w0, #WE_BUSY
        cbnz    w10, .Lw_err
        LDQ     w0, w_slot
        bl      ws_swap_in
23:
        mov     w0, #WE_FIELD
        cmp     x19, #W_SCORE_FIXED
        b.lo    .Lw_err
        ADDR    x24, w_rx
        ldr     w10, [x24, #0]                  // flags
        tst     w10, #0xFFFFFFFD
        b.ne    .Lw_err
        ldr     x10, [x24, #8]                  // reserved
        cbnz    x10, .Lw_err
        mov     w0, #WE_SEGMENT
        ldr     w27, [x24, #4]                  // n_segments
        cbz     w27, .Lw_err
        cmp     w27, #W_MAX_SEGMENTS
        b.hi    .Lw_err
        mov     w10, #1                         // w_mode: 1 SCORE, 2 POINT
        cmp     w21, #WT_POINT
        cinc    w10, w10, eq
        STQ     w10, w_mode
        STQ     wzr, w_nmarks
        mov     x25, #W_SCORE_FIXED
        mov     x26, #0
        ldr     x28, [x23, #CTX_BUF_PROMPT]
        b       .Lw_seg
.Lw_score_run:
        LDQ     w10, w_nslots
        cmp     w10, #1
        b.ls    24f
        mov     x0, x26                         // slots: check it, start it in its
        LDQ     w10, w_mode                     // slot, back to the loop
        cmp     w10, #2
        b.eq    25f
        bl      rs_check
        b       26f
25:
        bl      rp_check
26:
        cbnz    x0, .Lw_err
        LDQ     w0, w_slot
        mov     x1, x26
        bl      ws_dbegin
        b       .Lw_loop
24:
        STQ     wzr, w_stop
        STQ     wzr, w_flags
        STQ     wzr, w_exit
        mov     x0, x26
        LDQ     w10, w_mode
        cmp     w10, #2
        b.eq    18f
        bl      run_score
        cbz     x0, .Lw_done
        b       .Lw_err
18:
        bl      run_point
        cbz     x0, .Lw_done
        b       .Lw_err                         // request rejected

        // ---- SPEC: {u32 flags, u32 max_tokens, u32 keep, u32 0, u64 0,
        // u32 n_segments, u32 0}, then segments (run_spec) ----
.Lw_spec:
        mov     w0, #WE_TYPE                    // one sequence: not with --slots
        LDQ     w10, w_nslots
        cmp     w10, #1
        b.hi    .Lw_err
        mov     w0, #WE_FIELD
        cmp     x19, #W_REQ_FIXED
        b.lo    .Lw_err
        ADDR    x24, w_rx
        ldr     w10, [x24, #0]                  // flags
        tst     w10, #0xFFFFFFF0
        b.ne    .Lw_err
        ldr     w10, [x24, #4]                  // max_tokens
        cmp     w10, #MAX_GEN_TOKENS
        b.hi    .Lw_err
        ldr     w10, [x24, #12]                 // p_min: 0 <= p <= 1 (no NaN, no -0)
        mov     w11, #0x3F800000
        cmp     w10, w11
        b.hi    .Lw_err
        ldr     x11, [x24, #16]
        ldr     w12, [x24, #28]
        orr     x10, x11, x12
        cbnz    x10, .Lw_err
        mov     w0, #WE_SEGMENT
        ldr     w27, [x24, #24]                 // n_segments
        cbz     w27, .Lw_err
        cmp     w27, #W_MAX_SEGMENTS
        b.hi    .Lw_err
        mov     w10, #3
        STQ     w10, w_mode
        STQ     wzr, w_nbias
        mov     x25, #W_REQ_FIXED
        mov     x26, #0
        ldr     x28, [x23, #CTX_BUF_PROMPT]
        b       .Lw_seg
.Lw_spec_run:
        STQ     wzr, w_mode
        mov     x0, x26
        bl      run_spec
        cbnz    x0, .Lw_err
        LDQ     w10, w_exit
        cbz     w10, .Lw_loop
        cmp     w10, #1
        b.eq    .Lshutdown                      // stdin closed during the step
        mov     w0, #WE_PROTOCOL
        b       .Lw_fatal

.Lw_err:                                        // w0 = code; request rejected
        LDQ     w10, w_nslots
        cmp     w10, #1
        b.ls    22f
        mov     w20, w0                         // slots: slot 0's buffers back
        mov     x0, #0
        bl      tfb_swap
        mov     w0, w20
22:
        bl      w_send_error
        b       .Lw_loop
.Lw_err_schema:                                 // the schema refused: its message
        LDQ     w10, w_nslots
        cmp     w10, #1
        b.ls    25f
        mov     x0, #0
        bl      tfb_swap
25:
        mov     w0, #WE_SCHEMA
        LDQ     x1, w_gram_new
        add     x1, x1, #JG_ERR
        bl      w_send_error_msg
        b       .Lw_loop
.Lw_eof:                                        // stdin closed: running slots end
        bl      ws_cancel_all
        b       .Lshutdown
.Lw_fatal:                                      // w0 = code; cannot resync
        bl      w_send_error
        mov     x0, #EXIT_WORKER
        bl      sys_exit_group

// ----------------------------------------------------------------------------
// Worker slots (--slots N, 2..16): N requests side by side, each slot a
// sequence of its own (tfb_init: buffers, KV cache, prompt buffer). Frames
// carry the slot in the header's reserved field. Prompts are read slot by
// slot (32 tokens at a time where tfb_prefill can); every slot that is
// generating advances one token per step, the slots together in one batched
// step (tfb_step: each weight matrix read once for all of them). Every
// GENERATE starts at KV position 0. The slots' sampling state (temperature,
// top_p, generator, bias, logprobs) is put into the globals that
// pick_next_token and w_emit_logprobs read, around each call. A SCORE or
// POINT runs in its slot too (wd_step), read like a prompt, with the bytes
// of run_score and run_point.
// ----------------------------------------------------------------------------

// void ws_init(void): w_nslots = 1, or the slots --slots asked for, as far as
// tfb_init allows (Qwen3 Q8_0 with any kernel, in any mode; otherwise one slot,
// Q4 matrices included even where prompt chunks already set up buffers).
        .type ws_init, %function
ws_init:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w10, #1
        STQ     w10, w_nslots
        LDQ     x19, opt_slots
        cmp     x19, #2
        b.lo    9f
        bl      q8b_supported                   // prompt chunks alone are not
        cbz     x0, 9f                          // enough: batched decode
        ADDR    x10, g_ctx                      // needs Q8_0 weights too (a Q4
        ldr     w11, [x10, #CTX_Q4_LAYERS]      // model's chunk buffers are
        ldr     w12, [x10, #CTX_Q4_EMBED]       // there, so tfb_count alone
        orr     w11, w11, w12                   // does not tell)
        cbnz    w11, 9f
        ldr     x11, [x10, #CTX_N_LIN]          // nor does a Qwen3.5 model's
        ldr     x12, [x10, #CTX_GATE_DIM]       // (prompt chunks only)
        orr     x11, x11, x12
        cbnz    x11, 9f
        mov     x10, #WS_MAX
        cmp     x19, x10
        csel    x19, x10, x19, hi
        bl      tfb_count
        cbnz    x0, 1f
        mov     x0, x19                         // --no-batch-prompt: no buffers yet
        bl      tfb_init
        cbnz    x0, 9f
        bl      tfb_count
1:
        cmp     x0, #2
        b.lo    9f
        cmp     x19, x0
        csel    x19, x0, x19, hi
        STQ     w19, w_nslots
        ADDR    x10, ws_owner
        ADDR    x11, sl_tab
        LDQ     x12, opt_rng
        mov     x13, #0
2:
        cmp     x13, x19
        csinv   x14, x13, xzr, lo               // tfb slot i: slot i, or -1
        str     x14, [x10, x13, lsl #3]
        b.hs    3f
        str     wzr, [x11, #SL_STATE]
        str     w13, [x11, #SL_DESC]
        str     x12, [x11, #SL_RNG]
        add     x11, x11, #SL_SZ
3:
        add     x13, x13, #1
        cmp     x13, #WS_MAX
        b.lo    2b
9:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ws_init, . - ws_init

// x0 = &sl_tab[x0] (leaf, x9 x10)
        .type ws_slot_ptr, %function
ws_slot_ptr:
        ADDR    x9, sl_tab
        mov     x10, #SL_SZ
        madd    x0, x0, x10, x9
        ret
        .size ws_slot_ptr, . - ws_slot_ptr

// x0 = the most tokens a slot's prompt chunk takes in ws_step: tfb_pf_max,
// but at most WS_PF_SHARED while another slot is busy, so that slot's next
// token waits no longer than with chunks of 32 (leaf, x9..x13)
        .type ws_pf_cap, %function
ws_pf_cap:
        ADDR    x9, tfb_pf_max
        ldr     x0, [x9]
        cmp     x0, #WS_PF_SHARED
        b.ls    9f
        ADDR    x9, w_nslots
        ldr     w10, [x9]
        ADDR    x9, sl_tab
        mov     x11, #0                         // busy slots
1:      cbz     x10, 8f
        ldr     w12, [x9, #SL_STATE]
        cmp     w12, #0
        cinc    x11, x11, ne
        add     x9, x9, #SL_SZ
        sub     x10, x10, #1
        b       1b
8:      cmp     x11, #1
        b.ls    9f
        mov     x0, #WS_PF_SHARED
9:      ret
        .size ws_pf_cap, . - ws_pf_cap

// slot x0's buffers into g_ctx (leaf)
        .type ws_swap_in, %function
ws_swap_in:
        ADDR    x9, sl_tab
        mov     x10, #SL_SZ
        madd    x9, x0, x10, x9
        ldr     w0, [x9, #SL_DESC]
        b       tfb_swap
        .size ws_swap_in, . - ws_swap_in

// void ws_place(x0 slot, x1 tfb slot i): give slot x0 the buffers of tfb
// slot i (exchanging with whoever has them)
        .type ws_place, %function
ws_place:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x21, x1
        bl      ws_slot_ptr
        mov     x20, x0
        ldr     w22, [x20, #SL_DESC]
        cmp     x22, x21
        b.eq    9f
        mov     x0, x22
        mov     x1, x21
        bl      tfb_desc_swap
        ADDR    x10, ws_owner
        ldr     x11, [x10, x21, lsl #3]         // the slot that had tfb slot i
        str     x19, [x10, x21, lsl #3]
        str     x11, [x10, x22, lsl #3]
        str     w21, [x20, #SL_DESC]
        tbnz    x11, #63, 9f
        mov     x0, x11
        bl      ws_slot_ptr
        str     w22, [x0, #SL_DESC]
9:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size ws_place, . - ws_place

// x0 = 1 if stdin has a frame (or EOF) waiting (ppoll, zero timeout)
        .type ws_pending, %function
ws_pending:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     xzr, xzr, [sp, #16]
        mov     x10, #1
        lsl     x10, x10, #32                   // fd = 0, events = POLLIN
        str     x10, [sp, #32]
        add     x0, sp, #32
        mov     x1, #1
        add     x2, sp, #16
        mov     x3, #0
        mov     x4, #0
        mov     x8, #SYS_ppoll
        svc     #0
        cmp     x0, #0
        cset    x0, gt
        ldp     x29, x30, [sp], #48
        ret
        .size ws_pending, . - ws_pending

// void ws_begin(x0 slot, x1 prompt tokens): the GENERATE in w_rx (validated,
// its prompt in the slot's buffer) becomes the slot's request.
        .type ws_begin, %function
ws_begin:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x21, x1
        bl      ws_slot_ptr
        mov     x20, x0
        ADDR    x9, w_rx
        ldr     w10, [x9, #4]
        str     x10, [x20, #SL_MAXTOK]
        ldr     w10, [x9, #8]
        str     w10, [x20, #SL_TEMP]
        ldr     w10, [x9, #12]
        str     w10, [x20, #SL_TOPP]
        ldr     w11, [x9, #0]                   // flags
        mov     w10, #0
        tbz     w11, #3, 1f                     // LOGPROBS: top_n + 1
        ldr     w10, [x9, #28]
        add     w10, w10, #1
1:
        str     w10, [x20, #SL_LP]
        tbz     w11, #2, 2f                     // SEED (0 -> 1, as --seed)
        ldr     x10, [x9, #16]
        cbnz    x10, 3f
        mov     x10, #1
3:
        str     x10, [x20, #SL_RNG]
2:
        LDQ     w12, w_nbias                    // the bias entries, out of w_rx
        str     w12, [x20, #SL_NBIAS]
        cbz     w12, 5f
        LDQ     x13, w_bias_ptr
        ADDR    x14, sl_bias
        mov     x15, #WS_BIAS_SZ
        madd    x14, x19, x15, x14
4:
        ldr     x15, [x13], #8
        str     x15, [x14], #8
        subs    w12, w12, #1
        b.ne    4b
5:
        LDQ     x10, w_gram_new
        str     x10, [x20, #SL_GRAM]
        str     x21, [x20, #SL_NPROMPT]
        str     xzr, [x20, #SL_DONEP]
        str     xzr, [x20, #SL_POS]
        str     xzr, [x20, #SL_NGEN]
        str     wzr, [x20, #SL_FLAGS]
        bl      sys_clock_ns
        str     x0, [x20, #SL_T0]
        str     x0, [x20, #SL_T1]
        mov     w10, #1
        str     w10, [x20, #SL_STATE]
        LDQ     w10, w_active
        add     w10, w10, #1
        STQ     w10, w_active
        mov     x0, #0
        bl      tfb_swap
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size ws_begin, . - ws_begin

// x0 = the next token of slot x0 from the logits in g_ctx (its buffers),
// with the slot's sampling settings and generator
        .type ws_pick, %function
ws_pick:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        bl      ws_slot_ptr
        mov     x20, x0
        ldr     w10, [x20, #SL_TEMP]
        STQ     w10, opt_temp
        ldr     w10, [x20, #SL_TOPP]
        STQ     w10, opt_topp
        ldr     x10, [x20, #SL_RNG]
        STQ     x10, opt_rng
        ldr     w10, [x20, #SL_NBIAS]
        STQ     w10, w_nbias
        ADDR    x10, sl_bias
        mov     x11, #WS_BIAS_SZ
        madd    x10, x19, x11, x10
        STQ     x10, w_bias_ptr
        ldr     x10, [x20, #SL_GRAM]
        STQ     x10, w_gram
        ldr     w10, [x20, #SL_LP]
        STQ     w10, w_lp_on
        bl      pick_next_token
        STQ     xzr, w_gram
        LDQ     x10, opt_rng
        str     x10, [x20, #SL_RNG]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ws_pick, . - ws_pick

// void ws_after(x0 slot, x1 token just picked; the slot's buffers in g_ctx):
// what run_tokens does with a picked token: stop (max_tokens, EOS), or send
// it (LOGPROBS, TOKEN) and stop at max_tokens or a full context, or keep it
// to feed at the next step.
        .type ws_after, %function
ws_after:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x21, x1
        bl      ws_slot_ptr
        mov     x20, x0
        STQ     w19, w_tag
        str     x21, [x20, #SL_TOK]
        ldr     x10, [x20, #SL_NGEN]
        ldr     x11, [x20, #SL_MAXTOK]
        mov     w1, #WS_MAX_TOKENS
        cmp     x10, x11
        b.hs    8f
        ADDR    x12, g_ctx
        mov     w1, #WS_EOS
        ldr     x13, [x12, #CTX_EOS_1]
        cmp     x21, x13
        b.eq    8f
        ldr     x13, [x12, #CTX_EOS_2]
        cmp     x21, x13
        b.eq    8f
        ldr     w10, [x20, #SL_LP]
        STQ     w10, w_lp_on
        cbz     w10, 1f
        mov     x0, x21
        bl      w_emit_logprobs
1:
        mov     x0, x21
        bl      w_emit_token
        ldr     x10, [x20, #SL_NGEN]
        add     x10, x10, #1
        str     x10, [x20, #SL_NGEN]
        ldr     x11, [x20, #SL_MAXTOK]
        mov     w1, #WS_MAX_TOKENS
        cmp     x10, x11
        b.hs    8f
        ADDR    x12, g_ctx
        ldr     x10, [x20, #SL_POS]
        ldr     x11, [x12, #CTX_MAX_SEQ]
        mov     w1, #WS_CTX_FULL
        cmp     x10, x11
        b.hs    8f
        mov     w10, #2
        str     w10, [x20, #SL_STATE]
        b       9f
8:
        mov     x0, x19
        bl      ws_finish
9:
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size ws_after, . - ws_after

// void ws_finish(x0 slot, w1 stop reason; the slot's buffers in g_ctx):
// DONE for the slot, its KV pages given back, the slot free.
        .type ws_finish, %function
ws_finish:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     w22, w1
        bl      ws_slot_ptr
        mov     x20, x0
        STQ     w19, w_tag
        bl      sys_clock_ns
        mov     x21, x0
        ADDR    x9, w_tx
        str     w22, [x9, #8]
        ldr     w10, [x20, #SL_FLAGS]
        str     w10, [x9, #12]
        ldr     x10, [x20, #SL_DONEP]
        str     w10, [x9, #16]
        ldr     x10, [x20, #SL_NGEN]
        str     w10, [x9, #20]
        ldr     x10, [x20, #SL_T1]
        ldr     x11, [x20, #SL_T0]
        sub     x11, x10, x11
        str     x11, [x9, #24]
        sub     x10, x21, x10
        str     x10, [x9, #32]
        ldr     x10, [x20, #SL_POS]
        str     w10, [x9, #40]
        ADDR    x12, g_ctx
        ldr     x10, [x12, #CTX_MAX_SEQ]
        str     w10, [x9, #44]
        mov     w0, #WT_DONE
        mov     x1, #40
        bl      w_send_tx
        bl      tfb_kv_release
        str     wzr, [x20, #SL_STATE]
        LDQ     w10, w_active
        sub     w10, w10, #1
        STQ     w10, w_active
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size ws_finish, . - ws_finish

// void ws_cancel(x0 slot): CANCEL; during the prompt its KV cache is
// discarded (DONE flag bit 1, position 0), as in run_tokens, and always
// during a SCORE or POINT, as in run_score. A free slot: nothing to do.
        .type ws_cancel, %function
ws_cancel:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        bl      ws_slot_ptr
        mov     x20, x0
        ldr     w10, [x20, #SL_STATE]
        cbz     w10, 9f
        cmp     w10, #2
        b.eq    1f
        ldr     w11, [x20, #SL_FLAGS]
        orr     w11, w11, #WD_KV_DISCARDED
        str     w11, [x20, #SL_FLAGS]
        str     xzr, [x20, #SL_POS]
        cmp     w10, #3                         // SCORE / POINT: its prefix time stays
        b.eq    1f
        bl      sys_clock_ns
        str     x0, [x20, #SL_T1]
1:
        mov     x0, x19
        bl      ws_swap_in
        mov     x0, x19
        mov     w1, #WS_CANCELLED
        bl      ws_finish
        mov     x0, #0
        bl      tfb_swap
9:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ws_cancel, . - ws_cancel

        .type ws_cancel_all, %function
ws_cancel_all:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, #0
1:
        LDQ     w10, w_nslots
        cmp     x19, x10
        b.hs    2f
        mov     x0, x19
        bl      ws_cancel
        add     x19, x19, #1
        b       1b
2:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ws_cancel_all, . - ws_cancel_all

// void ws_dbegin(x0 slot, x1 prompt tokens): the SCORE or POINT of w_mode
// and w_marks (checked; its tokens in the slot's prompt buffer, the slot's
// buffers in g_ctx) becomes the slot's request. Its first run is the shared
// prefix from KV position 0; that run's last pass gives logits when the
// first group of a SCORE adds no tokens (as run_score).
        .type ws_dbegin, %function
ws_dbegin:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x21, x1
        bl      ws_slot_ptr
        mov     x20, x0
        LDQ     w12, w_nmarks                   // the markers, out of w_marks (2 or more)
        str     w12, [x20, #SL_NMARKS]
        ADDR    x13, w_marks
        ADDR    x14, sl_marks
        mov     x15, #WS_MARKS_SZ
        madd    x14, x19, x15, x14
1:
        ldr     x15, [x13], #8
        str     x15, [x14], #8
        subs    w12, w12, #1
        b.ne    1b
        LDQ     w10, w_mode
        str     w10, [x20, #SL_MODE]
        ADDR    x13, w_marks
        ldr     w11, [x13, #4]                  // prefix length
        str     x11, [x20, #SL_PFX]
        str     xzr, [x20, #SL_TI]
        str     x11, [x20, #SL_TEND]
        ldr     w12, [x13, #12]
        cmp     w11, w12
        cset    w12, eq
        cmp     w10, #1
        csel    w12, w12, wzr, eq
        str     w12, [x20, #SL_OUT]
        mov     w10, #WD_PFX
        str     w10, [x20, #SL_PHASE]
        mov     w10, #-1
        str     w10, [x20, #SL_GIDX]
        str     wzr, [x20, #SL_CIDX]
        str     xzr, [x20, #SL_MI]
        str     xzr, [x20, #SL_GPOS]
        str     x21, [x20, #SL_NPROMPT]
        str     xzr, [x20, #SL_DONEP]
        str     xzr, [x20, #SL_POS]
        str     xzr, [x20, #SL_NGEN]
        str     wzr, [x20, #SL_FLAGS]
        bl      sys_clock_ns
        str     x0, [x20, #SL_T0]
        str     x0, [x20, #SL_T1]
        mov     w10, #3
        str     w10, [x20, #SL_STATE]
        LDQ     w10, w_active
        add     w10, w10, #1
        STQ     w10, w_active
        mov     x0, #0
        bl      tfb_swap
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size ws_dbegin, . - ws_dbegin

// x0 = 1 when the run of slot x0 (its buffers in g_ctx, placed first) is
// done, the output of its last pass in g_ctx; 0 after one chunk of it. As a
// prompt in ws_step: the run's tokens but the last in chunks while there are
// two or more of them, the rest one pass each (SL_OUT at the last).
        .type wd_feed, %function
wd_feed:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        bl      ws_slot_ptr
        mov     x20, x0
        ADDR    x19, g_ctx
1:
        ldr     x21, [x20, #SL_TI]
        ldr     x22, [x20, #SL_TEND]
        cmp     x21, x22
        b.hs    8f
        bl      ws_pf_cap
        mov     x10, x0
        cbz     x10, 2f
        sub     x12, x22, x21
        sub     x12, x12, #1
        cmp     x12, #2
        b.lo    2f
        cmp     x12, x10
        csel    x22, x10, x12, hi               // the chunk
        ldr     x0, [x19, #CTX_BUF_PROMPT]
        add     x0, x0, x21, lsl #2
        mov     x1, x22
        ldr     x2, [x20, #SL_POS]
        bl      tfb_prefill_fp
        add     x21, x21, x22
        str     x21, [x20, #SL_TI]
        ldr     x10, [x20, #SL_POS]
        add     x10, x10, x22
        str     x10, [x20, #SL_POS]
        ldr     x10, [x20, #SL_DONEP]
        add     x10, x10, x22
        str     x10, [x20, #SL_DONEP]
        mov     x0, #0
        b       9f
2:
        ldr     x10, [x19, #CTX_BUF_PROMPT]
        ldr     w0, [x10, x21, lsl #2]
        ldr     x1, [x20, #SL_POS]
        add     x10, x21, #1
        cmp     x10, x22
        ldr     w2, [x20, #SL_OUT]
        csel    x2, x2, xzr, eq
        bl      transformer_forward
        add     x21, x21, #1
        str     x21, [x20, #SL_TI]
        ldr     x10, [x20, #SL_POS]
        add     x10, x10, #1
        str     x10, [x20, #SL_POS]
        ldr     x10, [x20, #SL_DONEP]
        add     x10, x10, #1
        str     x10, [x20, #SL_DONEP]
        cmp     x21, x22
        b.lo    1b
8:
        mov     x0, #1
9:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size wd_feed, . - wd_feed

// void wd_step(x0 slot; its buffers in g_ctx, placed first): one step of a
// SCORE or POINT in a slot. A chunk of its run, or the rest of the run and
// then what the run's last pass is for, in run_score's and run_point's order
// and arithmetic, and the markers after it up to the next run (or DONE).
// x19 slot, x20 slot entry, x21 its markers, x22 prompt buffer, x23 its
// log-probabilities, x24 marker index, x25 kind / index, x26 token offset,
// x27 end of the marker's tokens
        .type wd_step, %function
wd_step:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        bl      ws_slot_ptr
        mov     x20, x0
        ADDR    x21, sl_marks
        mov     x10, #WS_MARKS_SZ
        madd    x21, x19, x10, x21
        ADDR    x23, sl_lps
        madd    x23, x19, x10, x23
        ADDR    x10, g_ctx
        ldr     x22, [x10, #CTX_BUF_PROMPT]
        STQ     w19, w_tag
        mov     x0, x19
        bl      wd_feed
        cbz     x0, .Lwd_ret
        ldr     x24, [x20, #SL_MI]
        ldr     w10, [x20, #SL_PHASE]
        cmp     w10, #WD_GROUP
        b.eq    .Lwd_group
        cmp     w10, #WD_CAND
        b.eq    .Lwd_cand
        cmp     w10, #WD_MARK
        b.eq    .Lwd_mark
        bl      sys_clock_ns                    // the prefix is read
        str     x0, [x20, #SL_T1]
        b       .Lwd_enter

        // ---- SCORE group read: every candidate's first token from its logits ----
.Lwd_group:
        ldr     x10, [x20, #SL_POS]
        str     x10, [x20, #SL_GPOS]
        bl      rs_prep
        add     x25, x24, #1
1:
        ldr     w10, [x20, #SL_NMARKS]
        cmp     x25, x10
        b.hs    2f
        add     x9, x21, x25, lsl #3
        ldp     w10, w11, [x9]
        cmp     w10, #SEG_CAND
        b.ne    2f
        ldr     w0, [x22, x11, lsl #2]
        bl      rs_lp
        str     d0, [x23, x25, lsl #3]
        add     x25, x25, #1
        b       1b
2:
        add     x24, x24, #1
        b       .Lwd_enter

        // ---- SCORE candidate pass at token t: ln p of token t + 1 ----
.Lwd_cand:
        bl      rs_prep
        ldr     x26, [x20, #SL_TI]
        ldr     w0, [x22, x26, lsl #2]
        bl      rs_lp
        ldr     d1, [x23, x24, lsl #3]
        fadd    d1, d1, d0
        str     d1, [x23, x24, lsl #3]
        bl      .Lwd_end_of
        add     x10, x26, #1
        cmp     x10, x27
        b.hs    3f
        str     x10, [x20, #SL_TEND]            // the next token, one pass
        b       .Lwd_ret
3:
        bl      .Lwd_send_scored                // its last token is not fed
        add     x24, x24, #1
        b       .Lwd_enter

        // ---- POINT: the vector at the token before the MARK ----
.Lwd_mark:
        mov     x0, x20
        bl      wd_hidden
        add     x24, x24, #1

        // ---- marker x24: set up its run, or answer it from what is there ----
.Lwd_enter:
        str     x24, [x20, #SL_MI]
        ldr     w10, [x20, #SL_NMARKS]
        cmp     x24, x10
        b.hs    .Lwd_end
        add     x9, x21, x24, lsl #3
        ldp     w25, w26, [x9]                  // kind, token offset
        bl      .Lwd_end_of
        ldr     w10, [x20, #SL_MODE]
        cmp     w10, #2
        b.eq    .Lwd_enter_p
        cmp     w25, #SEG_GROUP
        b.ne    .Lwd_enter_c
        ldr     w10, [x20, #SL_GIDX]            // group: its own tokens after the
        add     w10, w10, #1                    // prefix, logits at the last
        str     w10, [x20, #SL_GIDX]
        str     wzr, [x20, #SL_CIDX]
        ldr     x10, [x20, #SL_PFX]
        str     x10, [x20, #SL_POS]
        str     x26, [x20, #SL_TI]
        str     x27, [x20, #SL_TEND]
        mov     w10, #1
        str     w10, [x20, #SL_OUT]
        mov     w10, #WD_GROUP
        str     w10, [x20, #SL_PHASE]
        cmp     x26, x27                        // none (the first group only):
        b.eq    .Lwd_group                      // the prefix's last pass gave them
        b       .Lwd_ret
.Lwd_enter_c:
        sub     x10, x27, x26                   // candidate of one token: its
        cmp     x10, #1                         // score is there already
        b.hi    4f
        bl      .Lwd_send_scored
        add     x24, x24, #1
        b       .Lwd_enter
4:
        ldr     x10, [x20, #SL_GPOS]            // more: one pass per token but
        str     x10, [x20, #SL_POS]             // the last, from the end of the group
        str     x26, [x20, #SL_TI]
        add     x10, x26, #1
        str     x10, [x20, #SL_TEND]
        mov     w10, #1
        str     w10, [x20, #SL_OUT]
        mov     w10, #WD_CAND
        str     w10, [x20, #SL_PHASE]
        b       .Lwd_ret
.Lwd_enter_p:
        cmp     w25, #SEG_GROUP
        b.ne    5f
        ldr     w10, [x20, #SL_GIDX]            // group: back to the end of the prefix
        add     w10, w10, #1
        str     w10, [x20, #SL_GIDX]
        str     wzr, [x20, #SL_CIDX]
        ldr     x10, [x20, #SL_PFX]
        str     x10, [x20, #SL_POS]
        str     x26, [x20, #SL_TI]
        add     x24, x24, #1
        b       .Lwd_enter
5:
        str     x26, [x20, #SL_TEND]            // MARK: the tokens up to it, the
        mov     w10, #2                         // last through the final norm
        str     w10, [x20, #SL_OUT]
        mov     w10, #WD_MARK
        str     w10, [x20, #SL_PHASE]
        b       .Lwd_ret

.Lwd_end:                                       // all answered: DONE, KV position 0
        str     xzr, [x20, #SL_POS]
        ldr     w10, [x20, #SL_MODE]
        cmp     w10, #2
        mov     w1, #WS_SCORED
        mov     w11, #WS_POINTED
        csel    w1, w11, w1, eq
        mov     x0, x19
        bl      ws_finish
.Lwd_ret:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// x27 = end of marker x24's tokens: the next marker's offset, or the last
// token (local to wd_step; x9 x10 x11)
.Lwd_end_of:
        ldr     x27, [x20, #SL_NPROMPT]
        add     x10, x24, #1
        ldr     w11, [x20, #SL_NMARKS]
        cmp     x10, x11
        b.hs    1f
        add     x9, x21, x10, lsl #3
        ldr     w27, [x9, #4]
1:
        ret

// SCORED for candidate marker x24 (local to wd_step; keeps x19..x28)
// {u32 group, u32 candidate, u32 n_tokens, u32 first token, f64 log-probability}
.Lwd_send_scored:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      .Lwd_end_of
        add     x9, x21, x24, lsl #3
        ldr     w11, [x9, #4]                   // first token
        ADDR    x12, w_tx
        ldr     w10, [x20, #SL_GIDX]
        str     w10, [x12, #8]
        ldr     w10, [x20, #SL_CIDX]
        str     w10, [x12, #12]
        add     w10, w10, #1
        str     w10, [x20, #SL_CIDX]
        sub     x10, x27, x11
        str     w10, [x12, #16]
        ldr     w10, [x22, x11, lsl #2]
        str     w10, [x12, #20]
        ldr     x10, [x23, x24, lsl #3]
        str     x10, [x12, #24]
        mov     w0, #WT_SCORED
        mov     x1, #24
        bl      w_send_tx
        ldr     x10, [x20, #SL_NGEN]
        add     x10, x10, #1
        str     x10, [x20, #SL_NGEN]
        ldp     x29, x30, [sp], #16
        ret
        .size wd_step, . - wd_step

// void wd_hidden(x0 slot entry; its buffers in g_ctx, w_tag its slot): the
// HIDDEN frame of a POINT in a slot, as run_point's: {u32 group, u32 mark,
// u32 dim, u32 position, dim x f32 from the residual buffer}
        .type wd_hidden, %function
wd_hidden:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ADDR    x20, g_ctx
        ADDR    x12, w_tx
        ldr     x11, [x20, #CTX_DIM]
        lsl     x13, x11, #2
        add     w10, w13, #16
        str     w10, [x12]
        mov     w10, #(W_VERSION | (WT_HIDDEN << 8))
        LDQ     w14, w_tag
        orr     w10, w10, w14, lsl #16
        str     w10, [x12, #4]
        ldr     w10, [x19, #SL_GIDX]
        str     w10, [x12, #8]
        ldr     w10, [x19, #SL_CIDX]
        str     w10, [x12, #12]
        add     w10, w10, #1
        str     w10, [x19, #SL_CIDX]
        str     w11, [x12, #16]
        ldr     x10, [x19, #SL_POS]
        sub     x10, x10, #1
        str     w10, [x12, #20]
        mov     x0, #1
        mov     x1, x12
        mov     x2, #24
        bl      sys_write_all
        cbnz    x0, w_write_failed
        mov     x0, #1
        ldr     x1, [x20, #CTX_BUF_X]
        ldr     x2, [x20, #CTX_DIM]
        lsl     x2, x2, #2
        bl      sys_write_all
        cbnz    x0, w_write_failed
        ldr     x10, [x19, #SL_NGEN]
        add     x10, x10, #1
        str     x10, [x19, #SL_NGEN]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size wd_hidden, . - wd_hidden

// void ws_step(void): every slot reading its prompt reads one chunk of it
// (or its last tokens, then picks its first token); then every generating
// slot advances one token, all of them in one batched step.
// x19 slot / index, x20 slot entry, x21 n_prompt / index, x22 tokens read,
// x23 g_ctx, x24 chunk, x25 generating slots
        .type ws_step, %function
ws_step:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x0, #1
        bl      mm_prompt_q6                       // --fast-prompt: slots reading prompts
        ADDR    x23, g_ctx
        mov     x19, #0
.Lws_pf:
        LDQ     w10, w_nslots
        cmp     x19, x10
        b.hs    .Lws_dec
        mov     x0, x19
        bl      ws_slot_ptr
        mov     x20, x0
        ldr     w10, [x20, #SL_STATE]
        cmp     w10, #3
        b.eq    .Lws_pf_dec
        cmp     w10, #1
        b.ne    .Lws_pf_next
        mov     x0, x19                         // tfb_prefill takes the sequence
        mov     x1, #0                          // in g_ctx as its slot 0 and lends
        bl      ws_place                        // slots 1.. (not this one twice)
        mov     x0, x19
        bl      ws_swap_in
.Lws_pf_tok:
        ldr     x21, [x20, #SL_NPROMPT]
        ldr     x22, [x20, #SL_DONEP]
        bl      ws_pf_cap                       // as run_tokens: chunks of all but
        mov     x10, x0                         // the last prompt token
        cbz     x10, .Lws_pf_one
        sub     x12, x21, x22
        sub     x12, x12, #1
        cmp     x12, #2
        b.lo    .Lws_pf_one
        cmp     x12, x10
        csel    x24, x10, x12, hi
        ldr     x0, [x23, #CTX_BUF_PROMPT]
        add     x0, x0, x22, lsl #2
        mov     x1, x24
        ldr     x2, [x20, #SL_POS]
        bl      tfb_prefill
        add     x22, x22, x24
        str     x22, [x20, #SL_DONEP]
        ldr     x10, [x20, #SL_POS]
        add     x10, x10, x24
        str     x10, [x20, #SL_POS]
        b       .Lws_pf_swap                    // one chunk per step
.Lws_pf_one:
        ldr     x10, [x23, #CTX_BUF_PROMPT]
        ldr     w0, [x10, x22, lsl #2]
        ldr     x1, [x20, #SL_POS]
        add     x10, x22, #1
        cmp     x10, x21
        cset    x2, eq                          // logits at the last prompt token
        bl      transformer_forward
        add     x22, x22, #1
        str     x22, [x20, #SL_DONEP]
        ldr     x10, [x20, #SL_POS]
        add     x10, x10, #1
        str     x10, [x20, #SL_POS]
        cmp     x22, x21
        b.lo    .Lws_pf_tok
        bl      sys_clock_ns                    // prompt read: the first token
        str     x0, [x20, #SL_T1]
        mov     x0, x19
        bl      ws_pick
        mov     x1, x0
        mov     x0, x19
        bl      ws_after
        b       .Lws_pf_swap
.Lws_pf_dec:                                    // SCORE / POINT: placed as a prompt,
        mov     x0, x19                         // its next run or part of one
        mov     x1, #0
        bl      ws_place
        mov     x0, x19
        bl      ws_swap_in
        mov     x0, #0                          // --fast-prompt: its chunks fast
        bl      mm_prompt_q6                       // (tfb_prefill_fp), its single
        mov     x0, x19                         // passes exact, as run_score and
        bl      wd_step                         // run_point without slots
        mov     x0, #1
        bl      mm_prompt_q6
.Lws_pf_swap:
        mov     x0, #0
        bl      tfb_swap
.Lws_pf_next:
        add     x19, x19, #1
        b       .Lws_pf

.Lws_dec:
        mov     x0, #0
        bl      mm_prompt_q6                       // generating slots: exact kernels
        mov     x19, #0
        mov     x25, #0
        ADDR    x26, ws_order
1:
        LDQ     w10, w_nslots
        cmp     x19, x10
        b.hs    2f
        mov     x0, x19
        bl      ws_slot_ptr
        ldr     w10, [x0, #SL_STATE]
        cmp     w10, #2
        b.ne    3f
        str     x19, [x26, x25, lsl #3]
        add     x25, x25, #1
3:
        add     x19, x19, #1
        b       1b
2:
        cbz     x25, .Lws_ret
        cmp     x25, #1
        b.ne    .Lws_batch
        ldr     x19, [x26]                      // one: the single-sequence pass
        mov     x0, x19
        bl      ws_slot_ptr
        mov     x20, x0
        mov     x0, x19
        bl      ws_swap_in
        ldr     x0, [x20, #SL_TOK]
        ldr     x1, [x20, #SL_POS]
        mov     x2, #1
        bl      transformer_forward
        ldr     x10, [x20, #SL_POS]
        add     x10, x10, #1
        str     x10, [x20, #SL_POS]
        mov     x0, x19
        bl      ws_pick
        mov     x1, x0
        mov     x0, x19
        bl      ws_after
        b       .Lws_swap0
.Lws_batch:
        // generating slots to the front: tfb slot i <- the i-th of them
        mov     x21, #0
4:
        cmp     x21, x25
        b.hs    6f
        ldr     x19, [x26, x21, lsl #3]
        mov     x0, x19
        bl      ws_slot_ptr
        mov     x20, x0
        mov     x0, x19
        mov     x1, x21
        bl      ws_place
        ldr     x10, [x20, #SL_TOK]
        ADDR    x11, ws_tok
        str     w10, [x11, x21, lsl #2]
        ldr     x10, [x20, #SL_POS]
        ADDR    x11, ws_pos
        str     x10, [x11, x21, lsl #3]
        add     x21, x21, #1
        b       4b
6:
        ADDR    x0, ws_tok
        ADDR    x1, ws_pos
        mov     x2, x25
        bl      tfb_step
        mov     x21, #0
8:
        cmp     x21, x25
        b.hs    .Lws_swap0
        ldr     x19, [x26, x21, lsl #3]
        mov     x0, x19
        bl      ws_slot_ptr
        ldr     x10, [x0, #SL_POS]
        add     x10, x10, #1
        str     x10, [x0, #SL_POS]
        mov     x0, x21
        bl      tfb_swap
        mov     x0, x19
        bl      ws_pick
        mov     x1, x0
        mov     x0, x19
        bl      ws_after
        add     x21, x21, #1
        b       8b
.Lws_swap0:
        mov     x0, #0
        bl      tfb_swap
.Lws_ret:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size ws_step, . - ws_step

// ----------------------------------------------------------------------------
// int64 w_read_exact(void *buf in x0, uint64 n in x1) -> x0
// Reads exactly n bytes from fd 0 (retries short reads and EINTR).
// 0 = done, 1 = EOF/error before the first byte, 2 = EOF/error after it.
// ----------------------------------------------------------------------------
        .type w_read_exact, %function
w_read_exact:
        mov     x9, x0
        mov     x10, x1
        mov     x11, #0                         // got
1:
        cmp     x11, x10
        b.hs    3f
        mov     x0, #0
        add     x1, x9, x11
        sub     x2, x10, x11
        mov     x8, #SYS_read
        svc     #0
        cmn     x0, #4                          // EINTR
        b.eq    1b
        cmp     x0, #0
        b.le    2f
        add     x11, x11, x0
        b       1b
2:
        cmp     x11, #0
        mov     x0, #1
        cinc    x0, x0, ne                      // 2 if some bytes were read
        ret
3:
        mov     x0, #0
        ret
        .size w_read_exact, . - w_read_exact

// ----------------------------------------------------------------------------
// void w_send_tx(uint32 type in w0, uint64 payload_len in x1)
// Sends the frame whose payload the caller put at w_tx + 8. Exits on a
// write error (front end gone).
// ----------------------------------------------------------------------------
        .type w_send_tx, %function
w_send_tx:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDQ     w10, w_tag
        ADDR    x9, w_tx
        str     w1, [x9]
        lsl     w0, w0, #8
        orr     w0, w0, #W_VERSION              // u8 version, u8 type, u16 slot
        orr     w0, w0, w10, lsl #16
        str     w0, [x9, #4]
        add     x2, x1, #8
        mov     x1, x9
        mov     x0, #1
        bl      sys_write_all
        cbnz    x0, w_write_failed
        ldp     x29, x30, [sp], #16
        ret
        .size w_send_tx, . - w_send_tx

w_write_failed:
        mov     x0, #EXIT_WORKER
        bl      sys_exit_group

// ----------------------------------------------------------------------------
// void w_send_error(uint32 code in w0): ERROR {u32 code, u32 len, msg}
// ----------------------------------------------------------------------------
        .type w_send_error, %function
w_send_error:
        ADDR    x10, w_err_tab
        ldr     x1, [x10, x0, lsl #3]           // message (code < table size)
        // fall through
// w_send_error_msg(w0 = code, x1 = NUL-terminated message, at most 255 bytes)
w_send_error_msg:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x9, w_tx
        str     w0, [x9, #8]
        mov     x19, x1
        mov     x0, x19
        bl      str_len
        mov     x9, #239                        // what w_tx holds
        cmp     x0, x9
        csel    x0, x9, x0, hi
        ADDR    x9, w_tx
        str     w0, [x9, #12]
        mov     x10, #0                         // copy message after the code
1:
        cmp     x10, x0
        b.hs    2f
        ldrb    w11, [x19, x10]
        add     x12, x9, x10
        strb    w11, [x12, #16]
        add     x10, x10, #1
        b       1b
2:
        add     x1, x0, #8
        mov     w0, #WT_ERROR
        bl      w_send_tx
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size w_send_error, . - w_send_error

// ----------------------------------------------------------------------------
// uint64 w_emit_token(uint64 token in x0) -> x0 = 1 to stop generation
// TOKEN frame {u32 id, u32 nbytes, bytes}, then w_poll_cancel.
// ----------------------------------------------------------------------------
        .type w_emit_token, %function
w_emit_token:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, #0                         // byte offset
        mov     x21, #0                         // byte count
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_VOCAB_SIZE]
        cmp     x19, x10
        b.hs    1f
        ldr     x10, [x9, #CTX_TOK_OFFS_PTR]
        add     x10, x10, x19, lsl #2
        ldp     w11, w12, [x10]
        cmp     w12, w11
        b.ls    1f
        mov     x20, x11
        sub     x21, x12, x11
1:
        ADDR    x1, w_tx
        add     w10, w21, #8
        str     w10, [x1]
        mov     w10, #(W_VERSION | (WT_TOKEN << 8))
        LDQ     w11, w_tag
        orr     w10, w10, w11, lsl #16
        str     w10, [x1, #4]
        str     w19, [x1, #8]
        str     w21, [x1, #12]
        mov     x0, #1
        mov     x2, #16
        bl      sys_write_all
        cbnz    x0, w_write_failed
        cbz     x21, 2f
        ADDR    x9, g_ctx
        ldr     x1, [x9, #CTX_TOK_BYTES_PTR]
        add     x1, x1, x20
        mov     x2, x21
        mov     x0, #1
        bl      sys_write_all
        cbnz    x0, w_write_failed
2:
        mov     x0, #0
        LDQ     w10, w_nslots                   // slots: the scheduler reads stdin
        cmp     w10, #1
        b.hi    3f
        bl      w_poll_cancel
3:
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size w_emit_token, . - w_emit_token

// ----------------------------------------------------------------------------
// uint64 w_poll_cancel(void) -> x0 = 1 to stop generation
// Non-blocking check of stdin between tokens (ppoll, zero timeout). A CANCEL
// frame for the request's slot (w_tag) stops with WS_CANCELLED; EOF stops with WS_CANCELLED and w_exit = 1
// (shut down after DONE); any other frame stops with WS_ERROR and w_exit = 2
// (DONE, then ERROR WE_PROTOCOL, then exit). Frame: [sp+16] timespec {0, 0},
// [sp+32] struct pollfd {fd 0, POLLIN}.
// ----------------------------------------------------------------------------
        .type w_poll_cancel, %function
w_poll_cancel:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     xzr, xzr, [sp, #16]
        mov     x10, #1
        lsl     x10, x10, #32                   // fd = 0, events = POLLIN, revents = 0
        str     x10, [sp, #32]
        add     x0, sp, #32
        mov     x1, #1
        add     x2, sp, #16
        mov     x3, #0
        mov     x4, #0
        mov     x8, #SYS_ppoll
        svc     #0
        cmp     x0, #0
        b.le    .Lpc_none                       // nothing pending (or EINTR / error)
        ADDR    x0, w_rx_hdr
        mov     x1, #8
        bl      w_read_exact
        cbz     x0, 1f
        mov     w10, #1                         // EOF: front end gone
        STQ     w10, w_exit
        mov     w10, #WS_CANCELLED
        b       .Lpc_stop
1:
        ADDR    x9, w_rx_hdr
        ldr     x10, [x9]
        movz    x11, #(W_VERSION | (WT_CANCEL << 8)), lsl #32
        LDQ     w12, w_tag
        orr     x11, x11, x12, lsl #48
        cmp     x10, x11                        // len 0, version 1, CANCEL, this slot
        mov     w10, #WS_CANCELLED
        b.eq    .Lpc_stop
        mov     w10, #2
        STQ     w10, w_exit
        mov     w10, #WS_ERROR
.Lpc_stop:
        STQ     w10, w_stop
        mov     x0, #1
        ldp     x29, x30, [sp], #48
        ret
.Lpc_none:
        mov     x0, #0
        ldp     x29, x30, [sp], #48
        ret
        .size w_poll_cancel, . - w_poll_cancel

// ----------------------------------------------------------------------------
// uint64 rs_check(uint64 n_tokens in x0) -> x0 = 0, or the WE_* code: the
// markers of the SCORE in w_marks and its tokens in the prompt buffer of
// g_ctx follow the rules (structure, lengths, candidate ids).
// ----------------------------------------------------------------------------
        .type rs_check, %function
rs_check:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x23, x0
        ADDR    x24, g_ctx
        ADDR    x19, w_marks
        LDQ     w20, w_nmarks
        ldr     x22, [x24, #CTX_BUF_PROMPT]
        // ---- validation: GROUP (CAND+) (GROUP (CAND+))* ----
        mov     w0, #WE_SEGMENT
        cmp     x20, #2
        b.lo    .Lrc_ret
        ldr     w10, [x19]
        cmp     w10, #SEG_GROUP
        b.ne    .Lrc_ret
        ldr     w26, [x19, #4]                  // prefix length
        mov     x25, #0
        mov     x12, #0                         // prefix + the group's own tokens
.Lrc_v:
        cmp     x25, x20
        b.hs    .Lrc_v_done
        add     x9, x19, x25, lsl #3
        ldp     w10, w11, [x9]                  // kind, first token
        mov     x13, x23                        // end of its tokens
        add     x14, x25, #1
        cmp     x14, x20
        b.hs    1f
        ldr     w13, [x9, #12]
1:
        sub     x15, x13, x11                   // token count
        cmp     w10, #SEG_GROUP
        b.ne    .Lrc_v_cand
        mov     w0, #WE_SEGMENT
        cmp     x14, x20                        // a group needs a candidate
        b.hs    .Lrc_ret
        ldr     w16, [x9, #8]
        cmp     w16, #SEG_CAND
        b.ne    .Lrc_ret
        add     x12, x26, x15
        cbnz    x15, 2f
        cbnz    x25, .Lrc_ret                   // only the first group may add nothing
2:
        mov     w0, #WE_EMPTY
        cbz     x12, .Lrc_ret
        mov     w0, #WE_PROMPT_LEN
        ldr     x16, [x24, #CTX_MAX_SEQ]
        cmp     x12, x16
        b.hi    .Lrc_ret
        b       .Lrc_v_next
.Lrc_v_cand:
        mov     w0, #WE_EMPTY
        cbz     x15, .Lrc_ret
        mov     w0, #WE_PROMPT_LEN              // all but its last token are fed
        add     x16, x12, x15
        sub     x16, x16, #1
        ldr     x17, [x24, #CTX_MAX_SEQ]
        cmp     x16, x17
        b.hi    .Lrc_ret
        mov     w0, #WE_TOKEN                   // ids the engine can generate
        ldr     x17, [x24, #CTX_SAMPLE_N]
3:
        cmp     x11, x13
        b.hs    .Lrc_v_next
        ldr     w16, [x22, x11, lsl #2]
        cmp     x16, x17
        b.hs    .Lrc_ret
        add     x11, x11, #1
        b       3b
.Lrc_v_next:
        add     x25, x25, #1
        b       .Lrc_v
.Lrc_v_done:
        mov     x0, #0
.Lrc_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
        .size rs_check, . - rs_check

// ----------------------------------------------------------------------------
// uint64 run_score(uint64 n_tokens in x0) -> x0 = 0 (ran, DONE fields
// stored) or a WE_* code (nothing ran).
// SCORE: one forward pass per prompt token, no generation. The prompt buffer
// holds the shared prefix, then per group its own prompt tokens and its
// candidates' tokens; w_marks says where each starts. Per candidate the
// log-probabilities of its tokens are summed; a candidate of one token costs
// no pass of its own. Always starts at KV position 0 and leaves it there.
// x19 = marks, x20 = n_marks, x21 = pos, x22 = prompt buffer, x23 = n_tokens,
// x24 = g_ctx, x25 = mark index, x26 = prefix length, x27 = token index,
// x28 = end of the mark's tokens / scratch
// ----------------------------------------------------------------------------
        .type run_score, %function
run_score:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x23, x0
        ADDR    x24, g_ctx
        ADDR    x19, w_marks
        LDQ     w20, w_nmarks
        ldr     x22, [x24, #CTX_BUF_PROMPT]

        mov     x0, x23
        bl      rs_check
        cbnz    x0, .Lrs_ret
        ldr     w26, [x19, #4]                  // prefix length
        // DeltaNet layers: room for two copies of the recurrent state
        ldr     x10, [x24, #CTX_DN_ZERO_BYTES]
        cbz     x10, 1f
        LDQ     x11, w_snap
        cbnz    x11, 1f
        lsl     x0, x10, #1
        bl      sys_mmap_anon
        mov     x10, x0
        mov     w0, #WE_NOMEM
        tbnz    x10, #63, .Lrs_ret
        STQ     x10, w_snap
1:
        bl      sys_clock_ns
        STQ     x0, tm_prefill_start
        STQ     x0, tm_prefill_end
        STQ     x0, tm_decode_start
        STQ     xzr, w_n_prompt
        STQ     xzr, w_n_gen
        mov     w10, #-1
        STQ     w10, rs_gidx

        // ---- shared prefix; logits only if the first group adds nothing ----
        ldr     w10, [x19, #4]
        ldr     w11, [x19, #12]
        cmp     w10, w11
        cset    x28, eq
        mov     x27, #0
.Lrs_pfx:
        cmp     x27, x26
        b.hs    .Lrs_pfx_done
        add     x0, x22, x27, lsl #2            // a prompt chunk of all but the last token
        sub     x1, x26, x27
        mov     x2, x27
        bl      rs_chunk
        tbnz    x0, #63, .Lrs_cancel
        cbz     x0, 8f
        add     x27, x27, x0
        b       .Lrs_pfx
8:
        add     x10, x27, #1
        cmp     x10, x26
        cset    x2, eq
        and     x2, x2, x28
        ldr     w0, [x22, x27, lsl #2]
        mov     x1, x27
        bl      rs_forward
        cbnz    x0, .Lrs_cancel
        add     x27, x27, #1
        b       .Lrs_pfx
.Lrs_pfx_done:
        bl      sys_clock_ns
        STQ     x0, tm_prefill_end
        STQ     x0, tm_decode_start
        mov     x0, #0
        mov     x1, #0
        bl      rs_state_copy

        mov     x25, #0
.Lrs_m:
        cmp     x25, x20
        b.hs    .Lrs_finish_ok
        add     x9, x19, x25, lsl #3
        ldp     w10, w27, [x9]                  // kind, first token
        mov     x28, x23
        add     x14, x25, #1
        cmp     x14, x20
        b.hs    1f
        ldr     w28, [x9, #12]
1:
        cmp     w10, #SEG_GROUP
        b.ne    .Lrs_cand

        // ---- group: back to the end of the prefix, then its own tokens ----
        LDQ     w10, rs_gidx
        add     w10, w10, #1
        STQ     w10, rs_gidx
        STQ     wzr, rs_cidx
        cbz     w10, 2f
        mov     x0, #0
        mov     x1, #1
        bl      rs_state_copy
2:
        mov     x21, x26
3:
        cmp     x27, x28
        b.hs    4f
        add     x0, x22, x27, lsl #2            // a prompt chunk of all but the last token
        sub     x1, x28, x27
        mov     x2, x21
        bl      rs_chunk
        tbnz    x0, #63, .Lrs_cancel
        cbz     x0, 8f
        add     x27, x27, x0
        add     x21, x21, x0
        b       3b
8:
        add     x10, x27, #1
        cmp     x10, x28
        cset    x2, eq
        ldr     w0, [x22, x27, lsl #2]
        mov     x1, x21
        bl      rs_forward
        cbnz    x0, .Lrs_cancel
        add     x27, x27, #1
        add     x21, x21, #1
        b       3b
4:
        STQ     x21, rs_gpos
        bl      rs_prep
        // first token of every candidate of the group, from these logits
        add     x27, x25, #1
        mov     x28, #0                         // candidates of more than one token
5:
        cmp     x27, x20
        b.hs    7f
        add     x9, x19, x27, lsl #3
        ldp     w10, w11, [x9]
        cmp     w10, #SEG_CAND
        b.ne    7f
        mov     x13, x23
        add     x14, x27, #1
        cmp     x14, x20
        b.hs    6f
        ldr     w13, [x9, #12]
6:
        sub     x13, x13, x11
        cmp     x13, #1
        cinc    x28, x28, hi
        ldr     w0, [x22, x11, lsl #2]
        bl      rs_lp
        ADDR    x10, w_lps
        str     d0, [x10, x27, lsl #3]
        add     x27, x27, #1
        b       5b
7:
        cbz     x28, .Lrs_m_next
        mov     x0, #1
        mov     x1, #0
        bl      rs_state_copy
        b       .Lrs_m_next

        // ---- candidate: its further tokens, one pass each ----
.Lrs_cand:
        sub     x10, x28, x27
        cmp     x10, #1
        b.ls    .Lrs_send
        mov     x0, #1
        mov     x1, #1
        bl      rs_state_copy
        LDQ     x21, rs_gpos
        sub     x28, x28, #1                    // the last token is not fed
1:
        cmp     x27, x28
        b.hs    2f
        ldr     w0, [x22, x27, lsl #2]
        mov     x1, x21
        mov     x2, #1
        bl      rs_forward
        cbnz    x0, .Lrs_cancel
        add     x21, x21, #1
        bl      rs_prep
        add     x27, x27, #1
        ldr     w0, [x22, x27, lsl #2]
        bl      rs_lp
        ADDR    x10, w_lps
        ldr     d1, [x10, x25, lsl #3]
        fadd    d1, d1, d0
        str     d1, [x10, x25, lsl #3]
        b       1b
2:
        add     x28, x28, #1
.Lrs_send:
        // SCORED {u32 group, u32 candidate, u32 n_tokens, u32 first token, f64 log-probability}
        add     x9, x19, x25, lsl #3
        ldr     w11, [x9, #4]
        ADDR    x12, w_tx
        LDQ     w10, rs_gidx
        str     w10, [x12, #8]
        LDQ     w10, rs_cidx
        str     w10, [x12, #12]
        add     w10, w10, #1
        STQ     w10, rs_cidx
        sub     x10, x28, x11
        str     w10, [x12, #16]
        ldr     w10, [x22, x11, lsl #2]
        str     w10, [x12, #20]
        ADDR    x10, w_lps
        ldr     x10, [x10, x25, lsl #3]
        str     x10, [x12, #24]
        mov     w0, #WT_SCORED
        mov     x1, #24
        bl      w_send_tx
        LDQ     x10, w_n_gen
        add     x10, x10, #1
        STQ     x10, w_n_gen
.Lrs_m_next:
        add     x25, x25, #1
        b       .Lrs_m

.Lrs_cancel:                                    // w_stop is set
        LDQ     w10, w_flags
        orr     w10, w10, #WD_KV_DISCARDED
        STQ     w10, w_flags
        b       .Lrs_finish
.Lrs_finish_ok:
        mov     w10, #WS_SCORED
        STQ     w10, w_stop
.Lrs_finish:
        bl      sys_clock_ns
        STQ     x0, tm_decode_end
        STQ     xzr, w_pos
        STQ     xzr, g_chat_pos
        mov     x0, #0
.Lrs_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret
        .size run_score, . - run_score


// ----------------------------------------------------------------------------
// uint64 rp_check(uint64 n_tokens in x0) -> x0 = 0, or the WE_* code: the
// markers of the POINT in w_marks follow the rules, the vector fits a frame.
// ----------------------------------------------------------------------------
        .type rp_check, %function
rp_check:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x23, x0
        ADDR    x24, g_ctx
        ADDR    x19, w_marks
        LDQ     w20, w_nmarks
        mov     w0, #WE_FIELD                   // a HIDDEN frame must fit
        ldr     x10, [x24, #CTX_DIM]
        lsl     x10, x10, #2
        add     x10, x10, #16
        cmp     x10, #W_MAX_PAYLOAD
        b.hi    .Lpk_ret
        mov     w0, #WE_SEGMENT
        cmp     x20, #2
        b.lo    .Lpk_ret
        ldr     w10, [x19]
        cmp     w10, #SEG_GROUP
        b.ne    .Lpk_ret
        ldr     w26, [x19, #4]                  // prefix length
        mov     w0, #WE_PROMPT_LEN              // the prefix leaves room for a token
        ldr     x16, [x24, #CTX_MAX_SEQ]
        cmp     x26, x16
        b.hs    .Lpk_ret
        mov     x25, #0
        mov     x12, x26                        // token offset of the marker before
        mov     x13, x26                        // token offset of the group
        mov     w14, #SEG_MARK                  // kind of the marker before
.Lpk_v:
        cmp     x25, x20
        b.hs    .Lpk_v_done
        add     x9, x19, x25, lsl #3
        ldp     w10, w11, [x9]                  // kind, token offset
        mov     w0, #WE_SEGMENT
        cmp     w10, #SEG_GROUP
        b.ne    1f
        cmp     w14, #SEG_MARK                  // the group before ended with a MARK
        b.ne    .Lpk_ret
        cmp     x11, x12                        // and has no token after it
        b.ne    .Lpk_ret
        mov     x13, x11
        b       2f
1:
        cmp     x11, x12                        // a MARK reports a token of its own
        b.ls    .Lpk_ret
        mov     w0, #WE_PROMPT_LEN              // prefix + the group's tokens fit
        sub     x15, x11, x13
        add     x15, x15, x26
        cmp     x15, x16
        b.hi    .Lpk_ret
2:
        mov     x12, x11
        mov     w14, w10
        add     x25, x25, #1
        b       .Lpk_v
.Lpk_v_done:
        mov     w0, #WE_SEGMENT
        cmp     w14, #SEG_MARK
        b.ne    .Lpk_ret
        cmp     x12, x23                        // no token after the last MARK
        b.ne    .Lpk_ret
        mov     x0, #0
.Lpk_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
        .size rp_check, . - rp_check

// ----------------------------------------------------------------------------
// uint64 run_point(uint64 n_tokens in x0) -> x0 = 0 (ran, DONE fields
// stored) or a WE_* code (nothing ran).
// POINT: the shared prefix once from KV position 0, then per GROUP its
// tokens after the prefix; after every token that a MARK follows, the
// final-norm hidden vector goes out in a HIDDEN frame. No LM head, no logits.
// Marks: GROUP (MARK+) (GROUP (MARK+))*; every MARK has at least one token
// since the marker before it, and a group's last token carries a MARK.
// x19 = marks, x20 = n_marks, x21 = pos, x22 = prompt buffer, x23 = n_tokens,
// x24 = g_ctx, x25 = mark index, x26 = prefix length, x27 = token index,
// x28 = token offset of the mark
// ----------------------------------------------------------------------------
        .type run_point, %function
run_point:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x23, x0
        ADDR    x24, g_ctx
        ADDR    x19, w_marks
        LDQ     w20, w_nmarks
        ldr     x22, [x24, #CTX_BUF_PROMPT]

        mov     x0, x23
        bl      rp_check
        cbnz    x0, .Lrp_ret
        ldr     w26, [x19, #4]                  // prefix length
        // DeltaNet layers: room for the copies of the recurrent state
        ldr     x10, [x24, #CTX_DN_ZERO_BYTES]
        cbz     x10, 1f
        LDQ     x11, w_snap
        cbnz    x11, 1f
        lsl     x0, x10, #1
        bl      sys_mmap_anon
        mov     x10, x0
        mov     w0, #WE_NOMEM
        tbnz    x10, #63, .Lrp_ret
        STQ     x10, w_snap
1:
        bl      sys_clock_ns
        STQ     x0, tm_prefill_start
        STQ     x0, tm_prefill_end
        STQ     x0, tm_decode_start
        STQ     xzr, w_n_prompt
        STQ     xzr, w_n_gen
        mov     w10, #-1
        STQ     w10, rs_gidx

        mov     x27, #0                         // ---- shared prefix ----
.Lrp_pfx:
        cmp     x27, x26
        b.hs    .Lrp_pfx_done
        add     x0, x22, x27, lsl #2            // a prompt chunk of all but the last token
        sub     x1, x26, x27
        mov     x2, x27
        bl      rs_chunk
        tbnz    x0, #63, .Lrp_cancel
        cbz     x0, 8f
        add     x27, x27, x0
        b       .Lrp_pfx
8:
        ldr     w0, [x22, x27, lsl #2]
        mov     x1, x27
        mov     x2, #0
        bl      rs_forward
        cbnz    x0, .Lrp_cancel
        add     x27, x27, #1
        b       .Lrp_pfx
.Lrp_pfx_done:
        bl      sys_clock_ns
        STQ     x0, tm_prefill_end
        STQ     x0, tm_decode_start
        mov     x0, #0
        mov     x1, #0
        bl      rs_state_copy

        mov     x25, #0
.Lrp_m:
        cmp     x25, x20
        b.hs    .Lrp_finish_ok
        add     x9, x19, x25, lsl #3
        ldp     w10, w28, [x9]                  // kind, token offset
        cmp     w10, #SEG_GROUP
        b.ne    .Lrp_mark
        // ---- group: back to the end of the prefix ----
        LDQ     w10, rs_gidx
        add     w10, w10, #1
        STQ     w10, rs_gidx
        STQ     wzr, rs_cidx
        cbz     w10, 1f
        mov     x0, #0
        mov     x1, #1
        bl      rs_state_copy
1:
        mov     x21, x26
        mov     x27, x28
        b       .Lrp_m_next
        // ---- mark: the tokens up to it; the last one through the final norm ----
.Lrp_mark:
        cmp     x27, x28
        b.hs    2f
        add     x0, x22, x27, lsl #2            // a prompt chunk of all but the last token
        sub     x1, x28, x27
        mov     x2, x21
        bl      rs_chunk
        tbnz    x0, #63, .Lrp_cancel
        cbz     x0, 8f
        add     x27, x27, x0
        add     x21, x21, x0
        b       .Lrp_mark
8:
        add     x10, x27, #1
        cmp     x10, x28
        cset    x2, eq
        lsl     x2, x2, #1
        ldr     w0, [x22, x27, lsl #2]
        mov     x1, x21
        bl      rs_forward
        cbnz    x0, .Lrp_cancel
        add     x27, x27, #1
        add     x21, x21, #1
        b       .Lrp_mark
2:
        // HIDDEN {u32 group, u32 mark, u32 dim, u32 position, dim x f32}
        ADDR    x12, w_tx
        ldr     x11, [x24, #CTX_DIM]
        lsl     x13, x11, #2
        add     w10, w13, #16
        str     w10, [x12]
        mov     w10, #(W_VERSION | (WT_HIDDEN << 8))
        LDQ     w14, w_tag
        orr     w10, w10, w14, lsl #16
        str     w10, [x12, #4]
        LDQ     w10, rs_gidx
        str     w10, [x12, #8]
        LDQ     w10, rs_cidx
        str     w10, [x12, #12]
        add     w10, w10, #1
        STQ     w10, rs_cidx
        str     w11, [x12, #16]
        sub     x10, x21, #1
        str     w10, [x12, #20]
        mov     x0, #1
        mov     x1, x12
        mov     x2, #24
        bl      sys_write_all
        cbnz    x0, w_write_failed
        mov     x0, #1
        ldr     x1, [x24, #CTX_BUF_X]
        ldr     x2, [x24, #CTX_DIM]
        lsl     x2, x2, #2
        bl      sys_write_all
        cbnz    x0, w_write_failed
        LDQ     x10, w_n_gen
        add     x10, x10, #1
        STQ     x10, w_n_gen
.Lrp_m_next:
        add     x25, x25, #1
        b       .Lrp_m

.Lrp_cancel:                                    // w_stop is set
        LDQ     w10, w_flags
        orr     w10, w10, #WD_KV_DISCARDED
        STQ     w10, w_flags
        b       .Lrp_finish
.Lrp_finish_ok:
        mov     w10, #WS_POINTED
        STQ     w10, w_stop
.Lrp_finish:
        bl      sys_clock_ns
        STQ     x0, tm_decode_end
        STQ     xzr, w_pos
        STQ     xzr, g_chat_pos
        mov     x0, #0
.Lrp_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret
        .size run_point, . - run_point

// int64 rs_chunk(x0 const u32 *tokens, x1 n, x2 pos) -> x0 = tokens read
// (all of tokens[0..n) but the last, up to tfb_pf_max) in one prompt chunk
// (tfb_prefill: no logits, the bytes of one pass per token), 0 when there is
// no chunk to read (prompt chunks off, fewer than 3 tokens, --dump-all-logits),
// -1 when a CANCEL (or the end of stdin) arrived instead. Counts the passes.
// tfb_prefill with the --fast-prompt fast kernels on, the previous state back
// after (x86 transformer_prefill: q8_prompt(1) ... q8_prompt(prev)).
        .type tfb_prefill_fp, %function
tfb_prefill_fp:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        str     x2, [sp, #32]
        mov     x0, #1
        bl      mm_prompt_q6
        str     x0, [sp, #40]
        ldp     x0, x1, [sp, #16]
        ldr     x2, [sp, #32]
        bl      tfb_prefill
        ldr     x0, [sp, #40]
        bl      mm_prompt_q6
        ldp     x29, x30, [sp], #48
        ret
        .size tfb_prefill_fp, . - tfb_prefill_fp

        .type rs_chunk, %function
rs_chunk:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADDR    x10, tfb_pf_max
        ldr     x10, [x10]
        cbz     x10, 8f
        LDQ     x11, opt_dump_all
        cbnz    x11, 8f
        sub     x12, x1, #1
        cmp     x12, #2
        b.lo    8f
        cmp     x12, x10
        csel    x20, x10, x12, hi
        mov     x19, x0
        mov     x21, x2
        bl      w_poll_cancel
        cbnz    x0, 9f
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        bl      tfb_prefill_fp
        LDQ     x10, w_n_prompt
        add     x10, x10, x20
        STQ     x10, w_n_prompt
        mov     x0, x20
        b       7f
8:
        mov     x0, #0
        b       7f
9:
        mov     x0, #-1
7:
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size rs_chunk, . - rs_chunk

// uint64 rs_forward(token in w0, pos in x1, compute_logits in x2) -> x0 = 1
// when a CANCEL (or the end of stdin) arrived instead; counts the pass.
        .type rs_forward, %function
rs_forward:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     w19, w0
        mov     x20, x1
        mov     x21, x2
        bl      w_poll_cancel
        cbnz    x0, 1f
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        bl      transformer_forward
        LDQ     x10, w_n_prompt
        add     x10, x10, #1
        STQ     x10, w_n_prompt
        mov     x0, #0
1:
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size rs_forward, . - rs_forward

// void rs_prep(void): from the logits of the last pass, over the ids the
// engine can generate: rs_lmax = the largest logit, rs_logz = ln of its
// probability (softmax_avx2 on a copy in the probability buffer), so that
// ln p(t) = (logit[t] - rs_lmax) + rs_logz.
        .type rs_prep, %function
rs_prep:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x19, g_ctx
        ldr     x10, [x19, #CTX_BUF_LOGITS]
        ldr     x11, [x19, #CTX_BUF_PROBS]
        ldr     x12, [x19, #CTX_SAMPLE_N]
1:
        ldr     w13, [x10], #4
        str     w13, [x11], #4
        subs    x12, x12, #1
        b.ne    1b
        ldr     x0, [x19, #CTX_BUF_PROBS]
        ldr     x1, [x19, #CTX_SAMPLE_N]
        bl      softmax_avx2
        ldr     x0, [x19, #CTX_BUF_LOGITS]
        ldr     x1, [x19, #CTX_SAMPLE_N]
        bl      argmax_f32
        ldr     x10, [x19, #CTX_BUF_LOGITS]
        ldr     w11, [x10, x0, lsl #2]
        STQ     w11, rs_lmax
        ldr     x10, [x19, #CTX_BUF_PROBS]
        ldr     s0, [x10, x0, lsl #2]
        fcvt    d0, s0
        bl      log_f64
        STQ     d0, rs_logz
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size rs_prep, . - rs_prep

// double rs_lp(token in w0) -> d0 = ln p(token), after rs_prep.
// Clobbers only x9, x10, v0, v1.
        .type rs_lp, %function
rs_lp:
        ADDR    x10, g_ctx
        ldr     x10, [x10, #CTX_BUF_LOGITS]
        ldr     s0, [x10, x0, lsl #2]
        LDQ     s1, rs_lmax
        fcvt    d0, s0
        fcvt    d1, s1
        fsub    d0, d0, d1
        LDQ     d1, rs_logz
        fadd    d0, d0, d1
        ret
        .size rs_lp, . - rs_lp

// void w_emit_logprobs(token in x0): LOGPROBS frame for the token about to be
// sent: {f64 ln p(token), u32 n, u32 0, n x {u32 id, u32 nbytes, f64 ln p,
// bytes}}, the n = top_n most likely ids in falling order (argmax_f32 with
// the ids already listed masked out, so ties go to the lower id). Over the
// ids the engine can generate, from the logits the token was picked from
// (after the bias, before the temperature). A token text over W_LP_BYTES
// bytes is sent as 0 bytes. Frame: [sp + 64] = top_n x {u32 id, u32 logit}.
        .type w_emit_logprobs, %function
w_emit_logprobs:
        stp     x29, x30, [sp, #-224]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        ADDR    x20, g_ctx
        ADDR    x21, w_lpb
        bl      rs_prep
        mov     w0, w19
        bl      rs_lp
        str     d0, [x21, #8]
        LDQ     w22, w_lp_on
        sub     w22, w22, #1                    // top_n
        str     w22, [x21, #16]
        str     wzr, [x21, #20]
        mov     x23, #24                        // bytes in w_lpb
        mov     x24, #0
1:
        cmp     x24, x22
        b.hs    4f
        ldr     x0, [x20, #CTX_BUF_LOGITS]
        ldr     x1, [x20, #CTX_SAMPLE_N]
        bl      argmax_f32
        ldr     x10, [x20, #CTX_BUF_LOGITS]
        ldr     w11, [x10, x0, lsl #2]
        add     x12, sp, #64
        add     x12, x12, x24, lsl #3
        stp     w0, w11, [x12]
        add     x13, x21, x23                   // entry
        str     w0, [x13]
        mov     x14, #0                         // text offset, length
        mov     x15, #0
        ldr     x16, [x20, #CTX_TOK_OFFS_PTR]
        add     x16, x16, x0, lsl #2
        ldp     w16, w17, [x16]
        cmp     w17, w16
        b.ls    2f
        mov     x14, x16
        sub     x15, x17, x16
        cmp     x15, #W_LP_BYTES
        b.ls    2f
        mov     x15, #0
2:
        str     w15, [x13, #4]
        ldr     x16, [x20, #CTX_TOK_BYTES_PTR]
        add     x16, x16, x14
        add     x17, x13, #16
        mov     x11, x15
3:
        cbz     x11, 5f
        ldrb    w8, [x16], #1
        strb    w8, [x17], #1
        sub     x11, x11, #1
        b       3b
5:
        add     x23, x23, #16
        add     x23, x23, x15
        bl      rs_lp                           // w0 = id; keeps x12, x13
        str     d0, [x13, #8]
        ldr     x10, [x20, #CTX_BUF_LOGITS]
        ldr     w0, [x12]
        mov     w11, #0xFF800000                // -inf: not picked again
        str     w11, [x10, x0, lsl #2]
        add     x24, x24, #1
        b       1b
4:
        ldr     x10, [x20, #CTX_BUF_LOGITS]     // put the logits back, last first
6:
        cbz     x24, 7f
        sub     x24, x24, #1
        add     x12, sp, #64
        add     x12, x12, x24, lsl #3
        ldp     w0, w11, [x12]
        str     w11, [x10, x0, lsl #2]
        b       6b
7:
        sub     x10, x23, #8
        str     w10, [x21]
        mov     w10, #(W_VERSION | (WT_LOGPROBS << 8))
        LDQ     w11, w_tag
        orr     w10, w10, w11, lsl #16
        str     w10, [x21, #4]
        mov     x0, #1
        mov     x1, x21
        mov     x2, x23
        bl      sys_write_all
        cbnz    x0, w_write_failed
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #224
        ret
        .size w_emit_logprobs, . - w_emit_logprobs

// void rs_state_copy(slot in x0, restore in x1): the DeltaNet state and conv
// history to (0) or from (1) copy `slot` of w_snap. Nothing to do for a model
// without DeltaNet layers: its only state is the KV cache, indexed by position.
        .type rs_state_copy, %function
rs_state_copy:
        ADDR    x10, g_ctx
        ldr     x12, [x10, #CTX_DN_ZERO_BYTES]  // multiple of 64
        cbz     x12, 3f
        ldr     x13, [x10, #CTX_BUF_DN_STATE]
        LDQ     x14, w_snap
        madd    x14, x0, x12, x14
        cbz     x1, 1f
        mov     x15, x13
        mov     x13, x14
        mov     x14, x15
1:
        ldp     q0, q1, [x13]
        ldp     q2, q3, [x13, #32]
        stp     q0, q1, [x14]
        stp     q2, q3, [x14, #32]
        add     x13, x13, #64
        add     x14, x14, #64
        subs    x12, x12, #64
        b.ne    1b
3:
        ret
        .size rs_state_copy, . - rs_state_copy


// ============================================================================
// The cpu line (docs/USAGE.md "The cpu line"), the same grammar as the x86
// engine's:
//   cpu: arm64 · <chip> (0x<impl>/0x<part>) · <features> · kernels <q8> + <q4> (<why>)
// <chip>: cpu_names below, else "unknown". <features>: dotprod i8mm bf16 sve
// sve2 as AT_HWCAP / AT_HWCAP2 have them, or "none". A build without run-time
// selection: "kernel fixed (build)". Startup only: nothing here runs per token.
// ============================================================================
.macro  CLCAT sym
        mov     x0, x21
        ADDR    x1, \sym
        bl      cl_cat
        mov     x21, x0
.endm
.macro  CLFEAT reg, bit, sym
        tbz     \reg, #\bit, 1f
        CLCAT   \sym
1:
.endm

// cpu_line(x0 = fd): the line, in one write.
        .type cpu_line, %function
cpu_line:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x0, [sp, #48]                   // fd
        bl      cpu_midr
        mov     x20, x0
        ADDR    x21, cl_buf
        CLCAT   cl_s_head
        ubfx    x10, x20, #24, #8               // implementer
        ubfx    x11, x20, #4, #12               // part number
        ADDR    x9, cpu_names
1:      ldr     x14, [x9, #8]
        cbz     x14, 3f
        ldrh    w12, [x9]
        ldrh    w13, [x9, #2]
        cmp     x12, x10
        b.ne    2f
        mov     w15, #0xFFFF                    // any part
        cmp     w13, w15
        b.eq    4f
        cmp     x13, x11
        b.eq    4f
2:      add     x9, x9, #16
        b       1b
3:      ADDR    x14, cl_s_unknown
4:      mov     x0, x21
        mov     x1, x14
        bl      cl_cat
        mov     x21, x0
        CLCAT   cl_s_id0
        mov     x0, x21
        ubfx    x1, x20, #24, #8
        mov     x2, #2
        bl      cl_hex
        mov     x21, x0
        CLCAT   cl_s_id1
        mov     x0, x21
        ubfx    x1, x20, #4, #12
        mov     x2, #3
        bl      cl_hex
        mov     x21, x0
        CLCAT   cl_s_id2
        mov     x22, x21
        LDQ     x19, g_hwcap
        CLFEAT  x19, 20, cl_f_dotprod
        LDQ     x20, g_hwcap2
        CLFEAT  x20, 13, cl_f_i8mm
        CLFEAT  x20, 14, cl_f_bf16
        CLFEAT  x19, 22, cl_f_sve
        CLFEAT  x20, 1, cl_f_sve2
        cmp     x21, x22
        b.ne    5f
        CLCAT   cl_f_none
5:      sub     x21, x21, #1                    // the last feature's blank
        CLCAT   cl_s_sep
        bl      q8_kernel_name
        cbz     x0, 6f
        mov     x20, x0
        CLCAT   cl_s_kernels
        mov     x0, x21
        mov     x1, x20
        bl      cl_cat
        mov     x21, x0
        CLCAT   cl_s_plus
        bl      q4_kernel_name
        mov     x1, x0
        mov     x0, x21
        bl      cl_cat
        mov     x21, x0
        b       7f
6:      CLCAT   cl_s_kfixed
7:      bl      q8_sel_why
        cmp     x0, #6
        mov     x9, #6
        csel    x0, x9, x0, hi
        ADDR    x9, cl_why_tab
        ldr     x1, [x9, x0, lsl #3]
        mov     x0, x21
        bl      cl_cat
        mov     x21, x0
        ldr     x0, [sp, #48]                   // fd
        ADDR    x1, cl_buf
        sub     x2, x21, x1
        bl      sys_write_all
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size cpu_line, . - cpu_line

// cl_cat(x0 = dst, x1 = NUL-terminated src) -> x0 = dst past the copy. Leaf.
        .type cl_cat, %function
cl_cat:
1:      ldrb    w9, [x1], #1
        cbz     w9, 2f
        strb    w9, [x0], #1
        b       1b
2:      ret
        .size cl_cat, . - cl_cat

// cl_hex(x0 = dst, x1 = value, x2 = digits) -> x0 past them, lowercase. Leaf.
        .type cl_hex, %function
cl_hex:
        add     x0, x0, x2
        mov     x10, x0
1:      cbz     x2, 2f
        and     w9, w1, #15
        cmp     w9, #10
        add     w11, w9, #'0'
        add     w9, w9, #'a' - 10
        csel    w9, w11, w9, lo
        strb    w9, [x10, #-1]!
        lsr     x1, x1, #4
        sub     x2, x2, #1
        b       1b
2:      ret
        .size cl_hex, . - cl_hex

// cpu_midr() -> x0 = MIDR_EL1: --midr, else the sysfs file (the bare-metal
// image serves it, linux_abi.s), else 0.
        .type cpu_midr, %function
cpu_midr:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]             // buffer at sp+32 .. sp+95
        LDQ     x0, opt_midr
        cbnz    x0, 3f
        ADDR    x0, cl_midr_path
        bl      sys_openat_ro
        mov     x19, x0
        mov     x0, #0
        tbnz    x19, #63, 9f
        mov     x0, x19
        add     x1, sp, #32
        mov     x2, #63
        mov     x8, #SYS_read
        svc     #0
        mov     x20, x0
        mov     x0, x19
        bl      sys_close
        mov     x0, #0
        tbnz    x20, #63, 9f
        add     x0, sp, #32
        strb    wzr, [x0, x20]
3:      // optional blanks, optional 0x, hex digits
        mov     x9, x0
        mov     x0, #0
4:      ldrb    w10, [x9]
        cmp     w10, #' '
        b.eq    41f
        cmp     w10, #9
        b.ne    5f
41:     add     x9, x9, #1
        b       4b
5:      cmp     w10, #'0'
        b.ne    6f
        ldrb    w10, [x9, #1]
        orr     w10, w10, #0x20
        cmp     w10, #'x'
        b.ne    6f
        add     x9, x9, #2
6:      ldrb    w10, [x9], #1
        sub     w11, w10, #'0'
        cmp     w11, #9
        b.ls    7f
        orr     w10, w10, #0x20
        sub     w11, w10, #'a'
        cmp     w11, #5
        b.hi    9f
        add     w11, w11, #10
7:      lsl     x0, x0, #4
        add     x0, x0, x11
        b       6b
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size cpu_midr, . - cpu_midr

        .section .rodata

// The cpu line's chip names: implementer, part (0xFFFF: any), name. A chip
// with a row in q8_sel_tab (q8sel.inc) gets its name here; then the makers of
// those rows for their other parts. Anything else is "unknown".
        .balign 8
cpu_names:
        .hword  0x41, 0xd0c
        .word   0
        .quad   cn_n1
        .hword  0x41, 0xd40
        .word   0
        .quad   cn_v1
        .hword  0x41, 0xd4f
        .word   0
        .quad   cn_v2
        .hword  0x41, 0xd84
        .word   0
        .quad   cn_v3
        .hword  0x51, 0x001
        .word   0
        .quad   cn_oryon
        .hword  0x61, 0xFFFF
        .word   0
        .quad   cn_apple
        .hword  0x41, 0xFFFF
        .word   0
        .quad   cn_arm
        .hword  0x51, 0xFFFF
        .word   0
        .quad   cn_qcom
        .quad   0, 0
cl_why_tab:                                     // q8sel.inc Q8_WHY_*
        .quad   cl_w_table, cl_w_feat, cl_w_forced, cl_w_norow, cl_w_nomidr, cl_w_noi8mm, cl_w_build
cn_n1:          .asciz "Neoverse N1"
cn_v1:          .asciz "Neoverse V1"
cn_v2:          .asciz "Neoverse V2"
cn_v3:          .asciz "Neoverse V3"
cn_oryon:       .asciz "Qualcomm Oryon"
cn_apple:       .asciz "Apple"
cn_arm:         .asciz "Arm"
cn_qcom:        .asciz "Qualcomm"
cl_s_unknown:   .asciz "unknown"
cl_s_head:      .asciz "cpu: arm64 \302\267 "
cl_s_id0:       .asciz " (0x"
cl_s_id1:       .asciz "/0x"
cl_s_id2:       .asciz ") \302\267 "
cl_s_sep:       .asciz " \302\267 "
cl_s_kernels:   .asciz "kernels "
cl_s_plus:      .asciz " + "
cl_s_kfixed:    .asciz "kernel fixed"
cl_f_dotprod:   .asciz "dotprod "
cl_f_i8mm:      .asciz "i8mm "
cl_f_bf16:      .asciz "bf16 "
cl_f_sve:       .asciz "sve "
cl_f_sve2:      .asciz "sve2 "
cl_f_none:      .asciz "none "
cl_w_table:     .asciz " (table)\n"
cl_w_feat:      .asciz " (features)\n"
cl_w_forced:    .asciz " (forced)\n"
cl_w_norow:     .asciz " (fallback: chip not recognized)\n"
cl_w_nomidr:    .asciz " (fallback: MIDR unreadable)\n"
cl_w_noi8mm:    .asciz " (fallback: no i8mm)\n"
cl_w_build:     .asciz " (build)\n"
cl_midr_path:   .asciz "/sys/devices/system/cpu/cpu0/regs/identification/midr_el1"
        .balign 8
d_consts:
        .quad   0x412E848000000000              // +0 d_1e6 = 1000000.0
        .quad   0x41CDCD6500000000              // +8 d_1e9 = 1000000000.0

        .balign 4
w_fconsts:
        .word   0x42C80000                      // 100.0f, max temperature
        .balign 8
w_err_tab:
        .quad   w_e0, w_e1, w_e2, w_e3, w_e4, w_e5, w_e6, w_e7, w_e8, w_e9, w_e10, w_e11, w_e12, w_e13
        .quad   w_e14
w_e0:           .asciz "ok"
w_e1:           .asciz "bad frame header"
w_e2:           .asciz "unsupported protocol version"
w_e3:           .asciz "frame too large"
w_e4:           .asciz "unknown frame type"
w_e5:           .asciz "invalid request field"
w_e6:           .asciz "malformed segment list"
w_e7:           .asciz "token id out of range"
w_e8:           .asciz "prompt too long"
w_e9:           .asciz "empty prompt"
w_e10:          .asciz "unexpected frame during generation"
w_e11:          .asciz "truncated frame"
w_e12:          .asciz "out of memory"
w_e13:          .asciz "slot busy"
w_e14:          .asciz "invalid schema"

flg_m:          .asciz "-m"
flg_p:          .asciz "-p"
flg_n:          .asciz "-n"
flg_t:          .asciz "-t"
flg_c:          .asciz "-c"
flg_think:      .asciz "--think"
flg_raw:        .asciz "--raw"
flg_tokens:     .asciz "--tokens"
flg_temp:       .asciz "--temp"
flg_topp:       .asciz "--topp"
flg_seed:       .asciz "--seed"
flg_dump:       .asciz "--dump-logits"
flg_embed:      .asciz "--embed"
msg_embed_open: .asciz "error: cannot open the --embed output file\n"
flg_ptoks:      .asciz "--print-tokens"
flg_chat:       .asciz "--chat"
flg_worker:     .asciz "--worker"
flg_kernel:     .asciz "--kernel"
flg_fast:       .asciz "--fast"
flg_fastp:      .asciz "--fast-prompt"
flg_fastn:      .asciz "--fast-native"
flg_exact:      .asciz "--exact"
flg_kv:         .asciz "--kv"
kv_f16n:        .asciz "f16"
kv_f32n:        .asciz "f32"
kv_q8n:         .asciz "q8"
flg_batch:      .asciz "--batch"
flg_nopfb:      .asciz "--no-batch-prompt"
flg_noq4kb:     .asciz "--no-q4k-batch"
flg_nobatch:    .asciz "--no-batch"
flg_pfcount:    .asciz "--print-prompt-chunks"
flg_slots:      .asciz "--slots"
flg_memshare:   .asciz "--mem-share"
msg_memcap1:    .asciz "[asm-llm] context: "
msg_memcap2:    .asciz " tokens, what the memory available holds of the KV cache (asked for "
msg_memcap3:    .asciz ")\n"
kname_il8mmla:  .asciz "il8mmla"
kname_avx2:     .asciz "avx2"
kname_vnni:     .asciz "vnni"
flg_q4kernel:   .asciz "--q4-kernel"
flg_dump_all:   .asciz "--dump-all-logits"
flg_dump_exp:   .asciz "--dump-experts"
flg_midr:       .asciz "--midr"
flg_cpuinfo:    .asciz "--cpu-info"
s_batched:      .asciz "batched"
s_plain:        .asciz "plain"
s_off:          .asciz "off"
msg_pfmm:       .asciz "PROMPT_MATMUL: "
flg_numa0:      .asciz "--numa-interleave=0"
flg_numa1:      .asciz "--numa-interleave=1"
flg_numa_online: .asciz "--numa-online"
flg_cpus:       .asciz "--cpus"
flg_cg_root:    .asciz "--cgroup-root"
flg_proc_cg:    .asciz "--proc-cgroup"
flg_pretok:     .asciz "--pretok"
flg_nopretok:   .asciz "--no-pretok"
        .ifdef  A64_TRACE
flg_trace_pairs: .asciz "--trace-phase-pairs"
        .endif
flg_h:          .asciz "-h"
flg_help:       .asciz "--help"

cmd_quit:       .asciz "/quit"
cmd_exit_slash: .asciz "/exit"
cmd_exit:       .asciz "exit"
cmd_clear:      .asciz "/clear"
cmd_new:        .asciz "/new"
cmd_reset:      .asciz "/reset"
cmd_think:      .asciz "/think"
cmd_nothink:    .asciz "/nothink"

def_prompt:     .asciz "Hello!"
env_date:       .asciz "TIE_DATE="
go_think_open:  .ascii "<think>\n"
go_think_close: .ascii "\n</think>\n\n"
msg_nl:         .byte  10
msg_comma:      .ascii ","
msg_slash:      .asciz "/"
msg_ptoks:      .asciz "PROMPT_TOKENS:"
msg_gtoks:      .asciz "GEN_TOKENS:"
msg_pfcount:    .asciz "PROMPT_CHUNKED:"
msg_prefill:    .asciz "[asm-llm] prefill: "
msg_decode:     .asciz "[asm-llm] decode : "
msg_bb_a:       .asciz "[asm-llm] batch "
msg_bb_b:       .asciz ": decode "
msg_bb_c:       .asciz " steps in "
msg_bb_d:       .asciz " ms ("
msg_pfb_nomem:  .asciz "[asm-llm] prompt chunks: no memory for their buffers, reading prompts one token at a time\n"
msg_bb_err:     .asciz "error: --batch needs 2 to 16 sequences and a Qwen3 Q8_0 model\n"
msg_in:         .asciz " tok in "
msg_ms_open:    .asciz " ms ("
msg_tps_end:    .asciz " tok/s)\n"
msg_tps_thr:    .asciz " tok/s, threads="
msg_ctx_lbl:    .asciz ") ctx="
msg_close_nl:   .asciz ")\n"
        .ifdef  TFB_PROF
msg_prof: .asciz "[prof] mm ph att emb pick freq: "
msg_sp:   .asciz " "
msg_nl1:  .asciz "\n"
        .endif
msg_chat_help:  .asciz "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)\n"
msg_chat_prompt: .asciz "\nasm-llm> "
msg_chat_cleared: .asciz "[chat] history cleared (ctx=0/"
msg_ctx_full:   .asciz "[chat] context full, resetting KV-cache\n"
msg_think_on:   .asciz "[mode] think=1\n"
msg_think_off:  .asciz "[mode] think=0\n"
msg_err_option: .asciz "error: unknown option: "
msg_err_operand: .asciz "error: unexpected argument: "
msg_err_missing_value: .asciz "error: missing value for "
msg_err_model:  .asciz "error: failed to load .asmbin model\n"
msg_err_prompt: .asciz "error: empty prompt\n"
msg_err_prompt_long: .asciz "error: prompt too long: its tokens do not fit in the prompt buffer (the larger of 8192 and -c)\n"
msg_kernel_lbl: .asciz ", kernel="
msg_q4kernel_lbl: .asciz ", q4="
msg_err_q4build: .asciz "error: --q4-kernel needs the default fast build (run-time kernel selection)\n"
msg_err_q4name: .asciz "error: unknown --q4-kernel name; one of:"
msg_space:      .asciz " "
msg_nl_z:       .asciz "\n"
msg_err_mode:   .asciz "error: this build has one mode (A64_EXACT=0 or 1): --exact, --fast, --fast-prompt and --fast-native need the default build\n"
msg_err_kbuild: .asciz "error: --kernel needs the default fast build (run-time kernel selection)\n"
msg_err_nbuild: .asciz "error: --numa-interleave needs the default fast build (run-time kernel selection)\n"
msg_err_kname:  .asciz "error: unknown --kernel name; one of: r1legacy r1none r2pf512 il16sdot il8mmla il4sdot (ARM), avx2 vnni (x86)\n"
msg_err_kcpu:   .asciz "error: --kernel il8mmla needs the i8mm extension (HWCAP2_I8MM), which this CPU lacks\n"
msg_err_cpu:    .asciz "error: this CPU lacks AArch64 dotprod (asimddp) and/or LSE atomics, required by asm-llm\n"
msg_usage:
        .ascii "asm-llm (pure AArch64 NEON Qwen3-0.6B Q8_0, zero libc)\n"
        .ascii "Usage: asm-llm -m <model.asmbin> [options]\n"
        .ascii "  -m <path>            Path to .asmbin model (required)\n"
        .ascii "  -p <prompt>          Prompt text (default: Hello!)\n"
        .ascii "  -n <max_tokens>      Max generated tokens (default: 128)\n"
        .ascii "  -t <threads>         Thread count (default: auto)\n"
        .ascii "  -c <ctx_len>         Max context / KV cache length (default: 2048; auto: the model's),\n"
        .ascii "                       lowered to what the memory available holds of the KV cache\n"
        .ascii "  --chat               Interactive multi-turn chat (preserves KV-cache)\n"
        .ascii "  --think              Enable Qwen3 <think> reasoning mode\n"
        .ascii "  --raw                Do not wrap prompt in Qwen3 chat template\n"
        .ascii "  --tokens <csv>       Pass exact comma-separated token IDs\n"
        .ascii "  --temp <float>       Temperature (0.0 = greedy, default: 0.0)\n"
        .ascii "  --topp <float>       Top-p threshold when temp > 0 (default: 0.95)\n"
        .ascii "  --seed <uint>        PRNG seed for sampling (default: 42)\n"
        .ascii "  --dump-logits <path> Dump float32 prefill logits to file\n"
        .ascii "  --print-tokens       Print prompt & generated token IDs to stderr\n"
        .ascii "  --exact              Exact arithmetic: the same bytes on every machine (default)\n"
        .ascii "  --fast               Faster Q4_K prompts (8-bit blocks of 256), not exact\n"
        .ascii "  --fast-prompt        The same as --fast\n"
        .ascii "  --fast-native        --fast-prompt, and generating reads Q6_K rows as the file has them\n"
        .ascii "  --kv f16|f32|q8      KV cache in 16- or 32-bit floats or 8-bit blocks (default: f16 with --fast, f32 with --exact)\n"
        .asciz "  -h, --help           Show this help\n"

        .bss
        .balign 8
opt_model:        .skip 8
opt_prompt:       .skip 8
opt_max_tok:      .skip 8
opt_threads:      .skip 8
opt_ctx_len:      .skip 8
opt_tokens_csv:   .skip 8
opt_dump_logits:  .skip 8
opt_embed:        .skip 8
opt_kernel:       .skip 8
opt_mode:         .skip 8
opt_kv:           .skip 8                 // 0 default, 1 --kv f32, 2 --kv f16, 3 --kv q8
opt_batch:        .skip 8
opt_nopfb:        .skip 8
opt_pfcount:      .skip 8
pf_chunked:       .skip 8
opt_slots:        .skip 8
opt_mem_share:    .skip 8
opt_q4_kernel:    .skip 8
opt_q4_id:        .skip 8
opt_dump_all:     .skip 8
dump_all_fd:      .skip 8
opt_midr:         .skip 8
opt_numa:         .skip 8
opt_numa_online:  .skip 8
opt_cpus:         .skip 8
opt_cg_root:      .skip 8
opt_proc_cg:      .skip 8
g_hwcap2:         .skip 8
g_hwcap:          .skip 8
opt_cpuinfo:      .skip 8
g_ksel_rule:      .skip 8               // 1: --slots chose il8mmla (q8_rt_init x5)
cl_buf:           .skip 256             // cpu_line
opt_rng:          .skip 8
g_chat_pos:       .skip 8
w_close_n:        .skip 8               // --chat: tokens that end an assistant turn (tok_tpl_close)
w_close_i:        .skip 8
w_close_toks:     .skip 64
opt_temp:         .skip 4
opt_topp:         .skip 4
        .balign 8
go_state:         .skip 8                       // go_emit
go_fin:           .skip 8
opt_think:        .skip 4
opt_raw:          .skip 4
opt_chat:         .skip 4
opt_has_prompt:   .skip 4
opt_print_toks:   .skip 4
opt_worker:       .skip 4
        .balign 8
tm_prefill_start: .skip 8
tm_prefill_end:   .skip 8
tm_decode_start:  .skip 8
tm_decode_end:    .skip 8
tm_tmp:           .skip 8
w_n_prompt:       .skip 8
w_n_gen:          .skip 8
w_next:           .skip 8                       // run_tokens: the token after the last one fed
spec_on:          .skip 8                       // SPEC: a target sequence is running
spec_pend:        .skip 8                       // its pending token (emitted, not fed)
spec_max:         .skip 8                       // its max_tokens
spec_ngen:        .skip 8                       // tokens it emitted
spec_nemit:       .skip 8                       // tokens this step emitted
spec_acc:         .skip 8                       // drafts this step accepted
spec_tok:         .skip W_SPEC_MAX * 4          // g, d1..dk
spec_ids:         .skip W_SPEC_MAX * 4          // the pick after each
spec_ring:        .skip 8                       // DeltaNet states (spec_ring_map)
spec_ringpos:     .skip W_SPEC_RING * 8         // the position each slot holds, -1: none
spec_snapv:       .skip W_SPEC_MAX * 8          // a verify pass: each token's slot, 0: none
w_pos:            .skip 8
w_stop:           .skip 4
w_flags:          .skip 4
w_exit:           .skip 4
w_mode:           .skip 4                       // 0 GENERATE, 1 SCORE, 2 POINT
w_nmarks:         .skip 4
w_nbias:          .skip 4
w_lp_on:          .skip 4                       // 0, or top_n + 1 of the running GENERATE
        .balign 8
w_gram:           .skip 8                       // the grammar pick_next_token follows, or 0
w_gram_new:       .skip 8                       // the grammar of the GENERATE being read
w_gram_arenas:    .skip 8 * WS_MAX              // each slot's grammar arena (jgram.s), made at its first
rs_gidx:          .skip 4
rs_cidx:          .skip 4
rs_lmax:          .skip 4
                  .balign 8
w_bias_ptr:       .skip 8
w_nslots:         .skip 4                       // --slots: slots in use (1: none)
w_active:         .skip 4                       // slots with a request
w_slot:           .skip 4                       // slot of the frame being handled
w_tag:            .skip 4                       // slot in the header of frames sent
ws_owner:         .skip WS_MAX * 8              // tfb slot -> worker slot, or -1
ws_order:         .skip WS_MAX * 8              // generating slots of a step
ws_pos:           .skip WS_MAX * 8
ws_tok:           .skip WS_MAX * 4
sl_tab:           .skip WS_MAX * SL_SZ
sl_bias:          .skip WS_MAX * WS_BIAS_SZ
sl_marks:         .skip WS_MAX * WS_MARKS_SZ    // a SCORE's or POINT's w_marks, per slot
sl_lps:           .skip WS_MAX * WS_MARKS_SZ    // its w_lps
w_lpb:            .skip 8192                    // LOGPROBS frame
w_snap:           .skip 8                       // 2 x CTX_DN_ZERO_BYTES, mapped at the first SCORE
rs_gpos:          .skip 8
rs_logz:          .skip 8
w_marks:          .skip W_MAX_MARKS * 8         // {u32 kind, u32 token offset}
w_lps:            .skip W_MAX_MARKS * 8         // f64 log-probability per CAND mark
        .balign 16
w_rx_hdr:         .skip 16
w_tx:             .skip 256
w_rx:             .skip W_MAX_REQUEST
w_text:           .skip W_MAX_REQUEST + 16
g_line_buf:       .skip 4096
