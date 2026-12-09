// ============================================================================
// mmdual.s -- one engine with both matmul builds: matmul.s assembled with
// A64_EXACT=1 (renamed mx_*) and with A64_EXACT=0 (mf_*). Both run the exact
// arithmetic (A5 / Q4-A5, docs/VERIFICATION.md "What exact means"), so every
// mode runs on the fast object (run-time kernel selection, interleaved
// copies, NUMA copy):
//
//   --exact        (the default) no q4kb: the bytes of the x86 recordings
//   --fast         q4kb for Q4_K prompt chunks (activations per 256 values)
//   --fast-prompt  the same as --fast (q4kb only ever reads prompts)
//
// Every symbol the rest of the engine takes from matmul.o goes through a stub
// here. The stubs clobber x16 only (AAPCS64 lets a call clobber x16 / x17).
//
// The data the engine reads from matmul.o directly lives here once, and both
// objects are assembled with A64_DUAL so that they leave it undefined.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .equ    Q8K_R2PF512, 2                  // q8sel.inc kernel ids
        .equ    Q8K_IL16SDOT, 3
        .equ    Q4K_R1, 0

        .global q8b_n
        .global q8b_out
        .global q8_prefer_mmla
        .global q4kb_off
        .global mm_mode_set
        .global mm_prompt
        .global mm_mode

        .bss
        .balign 64
q8b_n:          .skip   8
q8b_out:        .skip   TFB_PF_MAX * 8          // = Q8B_MAX of both builds
q8_prefer_mmla: .skip   8
q4kb_off:       .skip   8
mm_mode:        .skip   8                       // 0 --exact, 1 --fast, 2 --fast-prompt
mm_sel:         .skip   8                       // object of the current phase: 0 mx, 1 mf
        .text

// The object of the current phase.
        .macro  PHASE name
        .global \name
        .type   \name, %function
\name:
        b       mf_\name
        .size   \name, . - \name
        .endm

// The fast object in --fast and --fast-prompt (prompt-side questions and the
// kernel names), the exact one in --exact.
        .macro  FASTANY name
        .global \name
        .type   \name, %function
\name:
        b       mf_\name
        .size   \name, . - \name
        .endm

// The fast object in --fast only (layout, copies, NUMA, batched decode).
        .macro  FASTONLY name
        .global \name
        .type   \name, %function
\name:
        b       mf_\name
        .size   \name, . - \name
        .endm

// --exact: mx, --fast: mf, --fast-prompt: both (x0..x7 kept for the second
// call; returns what the fast object returns).
        .macro  BOTH name
        .global \name
        .type   \name, %function
\name:
        b       mf_\name
        .size   \name, . - \name
        .endm

        PHASE   matmul_q8_0_range
        PHASE   quantize_x_q8_0
        PHASE   q8b_quant
        PHASE   dequant_row_q8_0
        PHASE   dequant_row_q4_0
        PHASE   dot_f32_avx2
        PHASE   saxpy_f32_avx2
        PHASE   dot_f32h_avx2
        PHASE   saxpy_f32h_avx2
        PHASE   q8_emb_row
        PHASE   q8_quant_to
        PHASE   q8_xfn
        PHASE   q4kb_hold

        FASTANY q8b_pf_supported
        FASTANY q8b_pf_q4
        FASTANY q8b_pf_batched
        FASTANY q8_kernel_name
        FASTANY q4_kernel_name

// --kernel / --q4-kernel names are the fast kernels' in every mode (an exact
// run takes the flag and has no kernel to choose: q8_rt_init goes to mx).
        .macro  FASTALL name
        .global \name
        .type   \name, %function
\name:
        b       mf_\name
        .size   \name, . - \name
        .endm
        FASTALL q8_kernel_lookup
        FASTALL q8_kernel_name_of
        FASTALL q4_kernel_lookup
        FASTALL q4_kernel_name_of
        FASTALL q8_sel_why
        FASTALL q8_sel_hold

        FASTONLY q8b_supported
        FASTONLY q8_layout
        FASTONLY q8_layout_id
        FASTONLY q8_tab_add
        FASTONLY q8_load_policy
        FASTONLY q8_numa_init

        BOTH    matmul_set_fp16
        BOTH    matmul_set_wq4

// int64 q8_rt_init(x0 hwcap2, x1 threads, x2 forced Q8 kernel or -1, x3 MIDR
// override or 0, x4 forced Q4 kernel or -1, x5 flags): --exact: the exact object's (a
// stub); --fast: the fast object's; --fast-prompt: both, the fast object held
// to the file layout (an interleaved or automatic Q8 kernel -> r2pf512, any
// Q4 kernel -> q4r1).
        .global q8_rt_init
        .type   q8_rt_init, %function
q8_rt_init:
        b       mf_q8_rt_init
        .size   q8_rt_init, . - q8_rt_init

// int64 mm_mode_set(x0 mode: -1 default (exact), 0 --exact, 1 --fast,
// 2 --fast-prompt) -> x0 the mode in effect (0, 1 or 2), or -1 for an unknown
// mode. Before q8_rt_init and model_init. (--fast-native: main.s.)
        .type   mm_mode_set, %function
mm_mode_set:
        cmn     x0, #1
        csel    x0, xzr, x0, eq
        cmp     x0, #2
        b.hi    9f
        adrp    x9, mm_mode
        str     x0, [x9, :lo12:mm_mode]
        mov     x10, #1
        adrp    x9, mm_sel
        str     x10, [x9, :lo12:mm_sel]
        cbnz    x0, 1f
        adrp    x9, q4kb_off                    // --exact: no q4kb (per-256 activations)
        str     x10, [x9, :lo12:q4kb_off]
1:      ret
9:      mov     x0, #-1
        ret
        .size   mm_mode_set, . - mm_mode_set

// uint64 mm_prompt(x0 on): with --fast-prompt, on = 1 puts the matmuls on the
// fast object (a prompt is being read), 0 back on the exact one. Returns the
// previous state; does nothing (returns 0) in the other modes. The main
// thread calls it between pool jobs. Clobbers x9, x10.
        .type   mm_prompt, %function
mm_prompt:
        mov     x0, #0
        ret
        .size   mm_prompt, . - mm_prompt
// --fast-native's matmul state (q6k.inc): defined in transformer.s (g_q6pf
// is tfb_nolm there); common symbols for links without it
        .comm   g_q6w, 8, 8
        .comm   g_q6nq8, 8, 8
        .comm   g_q6pf, 8, 8
        .comm   g_q4mw, 8, 8
        .comm   g_q6split, 8, 8
