// Q6ROUTE: x9 = 1 when a matmul of weight type 3 or 4 (--fast-native: W the
// Q8_0 matrix, g_q6w its Q6_K copy) reads W as Q8_0 rows: while a prompt is
// read (g_q6pf, main.s mm_prompt_q6: the x86 engine's q8_prompt) and W has
// Q8_0 rows (not the LM head: g_q6nq8). Else 0. Clobbers x9, x17 only.
.macro  Q6ROUTE
        mov     x9, #0
        adrp    x17, g_q6pf
        ldr     x17, [x17, :lo12:g_q6pf]
        cbz     x17, 809f
        adrp    x17, g_q6nq8
        ldr     x17, [x17, :lo12:g_q6nq8]
        cbnz    x17, 809f
        mov     x9, #1
809:
.endm

// ============================================================================
// q8sel.inc -- run-time kernel selection (included by matmul.s in the
// Q8_RTSEL=1 build, the default fast build; see DESIGN.md "Run-time kernel
// selection"). One kernel is selected per weight format: a Q8 kernel for
// Q8_0 matrices and a Q4 kernel for Q4_0 / Q4_K matrices (a v3 file usually
// holds both: Q4 layers and a Q8_0 embedding / LM head).
//
// The kernels (all A5, so all give V19's bytes):
//   0 r1legacy  q8k_r1legacy      one row, x86-style prefetch (V2 walk)
//   1 r1none    q8k_r1none        one row, no software prefetch
//   2 r2pf512   q8k_r2pf512       two rows, 512 B prefetch per row stream (V15 walk)
//   3 il16sdot  q8i_range_il16    4-row interleaved copy made at load, sdot, IL 16
//   4 il8mmla   q8i_range_il8m    same with smmla, IL 8; needs HWCAP2_I8MM
//   5 il4sdot   q8i_range_il4     same with sdot by element, IL 4 (no
//               reduction per block); prompt chunks: q8b4_range
// The Q4 kernels (both Q4-A5, identical bytes; q4.inc, q4il.inc):
//   0 q4r1      matmul_q4_0_range / matmul_q4k_range   one row, file layout
//   1 q4il      q4i_range_0 / q4i_range_k   4-row interleaved copy made at
//               load, scales inline, sdot
//
// Startup (main.s, before model_init): q8_rt_init picks the kernel from the
// MIDR_EL1 table below and the thread count, or takes the one forced with
// --kernel. The loader (loader.s, through q8_layout) then writes the matrices
// of kernels 3 and 4 in their interleaved layout as it reads them. After
// that the state below is read-only; worker threads are created later, which
// orders these writes before their first read.
//
// NUMA (q8_numa_init, before model_init): with more than one NUMA node online
// and at least Q8_NUMA_MIN_THREADS threads (or --numa-interleave=1) the
// loader allocates and first writes the model under
// set_mempolicy(MPOL_INTERLEAVE, online nodes) (q8_load_policy), for every
// kernel.
// ============================================================================

        .equ    Q8K_R1LEGACY, 0
        .equ    Q8K_R1NONE, 1
        .equ    Q8K_R2PF512, 2
        .equ    Q8K_IL16SDOT, 3
        .equ    Q8K_IL8MMLA, 4
        .equ    Q8K_IL4SDOT, 5
        .equ    Q8K_N, 6
        .equ    Q8K_DEFAULT, Q8K_R2PF512        // unknown CPU, MIDR unreadable
        .equ    Q4K_R1, 0
        .equ    Q4K_IL, 1
        .equ    Q4K_N, 2
        .equ    Q4K_DEFAULT, Q4K_R1             // unknown CPU: no copy, as for Q8
        .equ    Q8_HWCAP2_I8MM_BIT, 13          // arch/arm64/include/uapi/asm/hwcap.h
        .equ    Q8_SEL_ANY, 0xFFFF
        .equ    Q8_SYS_SET_MEMPOLICY, 237       // include/uapi/asm-generic/unistd.h
        .equ    Q8_MPOL_DEFAULT, 0              // include/uapi/linux/mempolicy.h
        .equ    Q8_MPOL_INTERLEAVE, 3
        .equ    Q8_MAXNODE, 65                  // the kernel reads maxnode - 1 = 64 bits
        // Automatic NUMA copy: more than one node online AND at least this
        // many threads. Measured on 2-node Graviton5 (Qwen3-0.6B, tok/s,
        // copy off / on): 1T 49.7 / 46.1, 2T 88.5 / 83.0, 3T 104.2 / 119.6,
        // 4T 129.8 / 147.0, 8T 196.7 / 241.8, 16T 191.2 / 320.4. The copy
        // costs 6-7% at 1-2 threads and wins from 3 up.
        .equ    Q8_NUMA_MIN_THREADS, 3
        // Why the kernels are the ones they are (q8_sel_why; main.s cpu_line
        // prints it): a table row, an engine rule on CPU features (worker
        // slots: il8mmla with i8mm), forced (--kernel / --q4-kernel), or a
        // fallback: no row for the chip, MIDR_EL1 unreadable, or the row's
        // il8mmla on a CPU without i8mm. Q8_WHY_BUILD: no run-time selection
        // in this build (matmul.s stubs).
        .equ    Q8_WHY_TABLE, 0
        .equ    Q8_WHY_FEATURES, 1
        .equ    Q8_WHY_FORCED, 2
        .equ    Q8_WHY_NOROW, 3
        .equ    Q8_WHY_NOMIDR, 4
        .equ    Q8_WHY_NOI8MM, 5

        .global matmul_q8_0_range
        .global q8_kernel_lookup
        .global q8_kernel_name_of
        .global q8_kernel_name
        .global q8_kernel_set
        .global q8_kernel_test
        .global q8_rt_init
        .global q8_numa_init
        .global q4_kernel_lookup
        .global q4_kernel_name_of
        .global q4_kernel_name
        .global q4_kernel_set
        .global q4_kernel_test
        .global q8_sel_why
        .global q8_sel_hold

// ----------------------------------------------------------------------------
// Selection table: THE place where the kernel choice per CPU lives.
// Row: implementer (MIDR[31:24]), part number (MIDR[15:4], Q8_SEL_ANY = any
// part), T, Q8 kernel when threads <= T, Q8 kernel when threads > T, T4, Q4
// kernel when threads <= T4, Q4 kernel when threads > T4. First match wins; no
// match -> Q8K_DEFAULT, Q4K_DEFAULT. "threads" is the -t value clamped to
// [1, 64] (the pool size asked for). The Q8 columns come from measurement:
// native decode throughput (real Qwen3-0.6B, 1.7B and 4B weights) of these
// kernels forced with --kernel, at 1 to 64 threads on AWS Graviton2 (N1),
// Graviton3 (V1), Graviton4 (V2) and Graviton5 (V3) and at 1 to 12 threads in
// a Linux VM on an Apple M5. Summary in DESIGN.md "Run-time kernel selection".
// The Q4 columns: decode throughput of q4r1 and q4il forced with --q4-kernel
// at 1, 8 and 32 threads (real Qwen3-1.7B, Q4_0 and Q4_K) on Graviton2-5.
// q4il is faster at 1 and 8 threads on all four; at 32 threads the two are
// level on Graviton2-4 and q4r1 is faster on Graviton5 (two NUMA nodes).
// Nothing was measured between 8 and 32 threads, so the Graviton5 threshold
// is the last point where q4il is ahead (8) and the Graviton2 one stays at
// the Q8 threshold. Apple: q4il is the faster kernel on an M5 at 1-12 threads.
// Qualcomm Oryon (Snapdragon 8 Elite, MIDR 0x514F0014 / 0x513F0014): il8mmla
// with q4il, from a user report (issue #3): Qwen3-0.6B Q4_K_M, 4 threads,
// 600-token prompt, exact mode, prompt 245 -> 542 tok/s against r2pf512 +
// q4r1, decode level, same text. Not measured above 4 threads.
// If il8mmla is chosen on a CPU without HWCAP2_I8MM, il16sdot is used.
// Every row's chip also gets its name in cpu_names (main.s), for the startup
// line (docs/USAGE.md "The cpu line").
// Neoverse V3 (Graviton5): il8mmla at every thread count, from prompt and
// decode tok/s of the forced kernels on a c9g.16xlarge (two NUMA nodes) and
// a c9g.4xlarge, Qwen3-0.6B and 1.7B, 16 and 32 threads, 512- and
// 2000-token prompts, with the weights on 4 KiB pages where the NUMA
// placement is on (q8_layout): il8mmla reads prompts 1.6-5 times as fast as
// r1none and decodes as fast or faster (0.6B, 16 threads: 1936 / 284 against
// 372 / 264 tok/s with chunks off). Its earlier decode deficit on the
// two-node machine came from huge pages under the interleave policy (223
// against 284 tok/s), not from the kernel. DESIGN.md "Run-time kernel
// selection".
// ----------------------------------------------------------------------------
        .equ    Q8_SEL_ROW, 12
.macro  Q8SEL impl, part, t, k_le, k_gt, t4, q4_le, q4_gt
        .hword  \impl, \part
        .byte   \t, \k_le, \k_gt, \q4_le, \q4_gt, \t4, 0, 0
.endm
        .section .rodata
        .balign 8
q8_sel_tab:
        Q8SEL   0x41, 0xd0c, 16, Q8K_IL4SDOT, Q8K_R1LEGACY, 16, Q4K_IL, Q4K_R1   // Neoverse N1 (Graviton2, Ampere Altra): il4sdot, q4il <= 16 threads
        Q8SEL   0x41, 0xd40, 64, Q8K_IL16SDOT, Q8K_IL16SDOT, 64, Q4K_IL, Q4K_IL  // Neoverse V1 (Graviton3): il16sdot, q4il
        Q8SEL   0x41, 0xd4f,  8, Q8K_IL16SDOT, Q8K_IL8MMLA, 64, Q4K_IL, Q4K_IL   // Neoverse V2 (Graviton4): il16sdot <= 8 threads; q4il
        Q8SEL   0x41, 0xd84, 64, Q8K_IL8MMLA, Q8K_IL8MMLA,   8, Q4K_IL, Q4K_R1   // Neoverse V3 (Graviton5): il8mmla, q4il <= 8 threads
        Q8SEL   0x61, Q8_SEL_ANY, 64, Q8K_IL16SDOT, Q8K_IL16SDOT, 64, Q4K_IL, Q4K_IL // Apple: il16sdot, q4il
        Q8SEL   0x51, 0x001, 64, Q8K_IL8MMLA, Q8K_IL8MMLA, 64, Q4K_IL, Q4K_IL    // Qualcomm Oryon (Snapdragon 8 Elite): il8mmla, q4il
        .hword  0, 0                                         // end
        .byte   0, 0, 0, 0, 0, 0, 0, 0

// Kernel descriptors: name, function for registered (copied) W, function for
// any other W, repack function (0: no copy).
        .balign 8
q8_kdesc:
        .quad   q8_kn0, q8k_r1legacy, q8k_r1legacy, 0
        .quad   q8_kn1, q8k_r1none, q8k_r1none, 0
        .quad   q8_kn2, q8k_r2pf512, q8k_r2pf512, 0
        .quad   q8_kn3, q8i_range_il16, q8k_r2pf512, q8_repack_rows_il16
        .quad   q8_kn4, q8i_range_il8m, q8k_r2pf512, q8_repack_rows_il8m
        .quad   q8_kn5, q8i_range_il4, q8k_r2pf512, q8_repack_rows_il4
// Per kernel, for prompt chunks (q8b_plain): its entry taking the activation
// codes / scales in x7 / x8, for registered W and for any other W. 0: il8mmla,
// which has its own batched kernel (q8b_range) and pair layout (q8b_quant).
q8_kxdesc:
        .quad   q8k_r1legacy_x, q8k_r1legacy_x
        .quad   q8k_r1none_x, q8k_r1none_x
        .quad   q8k_r2pf512_x, q8k_r2pf512_x
        .quad   q8i_range_il16_x, q8k_r2pf512_x
        .quad   0, 0
        .quad   q8i_range_il4_x, q8k_r2pf512_x
// Per kernel, for prompt chunks on its copy: a kernel that takes all vectors
// of the chunk at once (q8b_quant_plain's layout), or 0 (q8b_plain / q8b_range).
q8_kbdesc:
        .quad   0, 0, 0, 0, 0, q8b4_range
q8_kn0: .asciz  "r1legacy"
q8_kn1: .asciz  "r1none"
q8_kn2: .asciz  "r2pf512"
q8_kn3: .asciz  "il16sdot"
q8_kn4: .asciz  "il8mmla"
q8_kn5: .asciz  "il4sdot"
// Q4 kernel descriptors: name, then for Q4_0 and for Q4_K: function for a
// registered (copied) W, function for any other W, repack function (0: none).
        .balign 8
q4_kdesc:
        .quad   q4_kn0, matmul_q4_0_range, matmul_q4_0_range, 0
        .quad           matmul_q4k_range, matmul_q4k_range, 0
        .quad   q4_kn1, q4i_range_0, matmul_q4_0_range, q4_repack_rows_0
        .quad           q4i_range_k, matmul_q4k_range, q4_repack_rows_k
        .equ    Q4_KDESC, 56
// Per Q4 kernel, for prompt chunks (q8b_plain): the _x entries (q4.inc) for
// Q4_0 (registered W, any other W), then for Q4_K.
q4_kxdesc:
        .quad   matmul_q4_0_range_x, matmul_q4_0_range_x, matmul_q4k_range_x, matmul_q4k_range_x
        .quad   q4i_range_0_x, matmul_q4_0_range_x, q4i_range_k_x, matmul_q4k_range_x
q4_kn0: .asciz  "q4r1"
q4_kn1: .asciz  "q4il"
q8_midr_path:
        .asciz  "/sys/devices/system/cpu/cpu0/regs/identification/midr_el1"
q8_node_path:
        .asciz  "/sys/devices/system/node/online"

        .data
        .balign 8
// Indexed by weight type (q8_wtype: 0 Q8_0, 1 Q4_0, 2 Q4_K)
q8_hit_fn:      .quad   q8k_r2pf512             // W found in q8_tab: x0 = the copy
                .quad   matmul_q4_0_range
                .quad   matmul_q4k_range
                .quad   q6v_range               // (3: Q6_K, never in the table)
                .quad   q6m_range               // (4: Q4_K | Q6_K, never in the table)
q8_miss_fn:     .quad   q8k_r2pf512             // any other W
                .quad   matmul_q4_0_range
                .quad   matmul_q4k_range
                .quad   q6v_range
                .quad   q6m_range
q8_rp_fn:       .quad   0, 0, 0, 0, 0           // repack for q8_register (0: none)
q8_hit_xfn:     .quad   q8k_r2pf512_x           // prompt chunks, by weight type
                .quad   matmul_q4_0_range_x     // (q8_kxdesc, q4_kxdesc)
                .quad   matmul_q4k_range_x
                .quad   q6v_range_x
                .quad   q6m_range_x
q8_miss_xfn:    .quad   q8k_r2pf512_x
                .quad   matmul_q4_0_range_x
                .quad   matmul_q4k_range_x
                .quad   q6v_range_x
                .quad   q6m_range_x
q8_hit_bfn:     .quad   0                       // prompt chunks, Q8_0 copies (q8_kbdesc)
q8_sel_id:      .quad   Q8K_DEFAULT
        .global q8_prefer_mmla
        .ifndef A64_DUAL
q8_prefer_mmla: .quad   0
        .endif
q4_sel_id:      .quad   Q4K_DEFAULT
q8_why:         .quad   Q8_WHY_TABLE            // q8_sel_why
q8_held:        .quad   0                       // q8_sel_hold: q8_why kept
q8_hwcap2:      .quad   0
q8_test_mode:   .quad   0                       // kernel-test drivers: repack misses on the fly
q8_numa_on:     .quad   0                       // copy weights under an interleave policy
q8_numa_mask:   .quad   0                       // online nodes 0..63
        .text

// ----------------------------------------------------------------------------
// matmul_q8_0_range (x0 W, x1 x, x2 out, x3 K, x4 r0, x5 r1): W in the copy
// table -> q8_hit_fn[q8_wtype] on the copy, otherwise q8_miss_fn[q8_wtype] on
// W. The table is sorted by W (q8_register), so this is a binary search.
// Prompt chunks (q8b_n not 0): q8b_plain with q8_hit_xfn / q8_miss_xfn
// [q8_wtype], or q8b_range for il8mmla (its entries 0).
// Clobbers x1 (the unused x argument), x6-x9, x16, x17 before the kernel runs.
// ----------------------------------------------------------------------------
        .type matmul_q8_0_range, %function
matmul_q8_0_range:
        subs    x6, x5, x4
        b.le    9f
        adrp    x16, q8_wtype
        ldr     w9, [x16, :lo12:q8_wtype]       // weight type
        cmp     w9, #5
        b.eq    mxf4_dispatch                     // MXFP4 rows (mx.inc)
        cmp     w9, #3                          // Q6_K rows (q6k.inc): their kernel,
        b.lo    80f                             // or, for a prompt chunk, this matmul
        Q6ROUTE                                 // as Q8_0 on W
        cbnz    x9, 81f
        ldr     w9, [x16, :lo12:q8_wtype]
        cmp     w9, #3
        b.eq    q6_dispatch
        b       q6m_dispatch                    // 4: q | k Q4_K + v Q6_K
81:
        mov     w9, #0
80:
        adrp    x16, q8_tab_n
        ldr     x7, [x16, :lo12:q8_tab_n]       // hi
        cbz     x7, 91f
        adrp    x16, q8_tab
        add     x16, x16, :lo12:q8_tab
        mov     x6, #0                          // lo
90:
        cmp     x6, x7
        b.hs    91f
        add     x17, x6, x7
        lsr     x17, x17, #1                    // mid
        add     x8, x16, x17, lsl #4
        ldr     x1, [x8]
        cmp     x1, x0
        b.eq    92f
        b.hi    93f
        add     x6, x17, #1
        b       90b
93:
        mov     x7, x17
        b       90b
91:
        adrp    x16, q8b_n                      // prompt chunks (q8b_quant inputs)
        ldr     x16, [x16, :lo12:q8b_n]
        cbz     x16, 95f
        cmp     w9, #2                          // Q4_K with per-256 inputs:
        b.ne    97f                             // q4kp on the file layout
        adrp    x16, q4kb_on
        ldr     x16, [x16, :lo12:q4kb_on]
        cbz     x16, 97f
        adrp    x16, q4kb_i8                    // smmla with i8mm, else sdot
        ldr     x16, [x16, :lo12:q4kb_i8]
        cbnz    x16, q4kpm_range
        b       q4kp_range
97:
        adrp    x16, q8_miss_xfn
        add     x16, x16, :lo12:q8_miss_xfn
        ldr     x1, [x16, x9, lsl #3]
        cbnz    x1, q8b_plain
95:
        adrp    x16, q8_miss_fn
        add     x16, x16, :lo12:q8_miss_fn
        ldr     x16, [x16, x9, lsl #3]
        br      x16
92:
        ldr     x0, [x8, #8]
        adrp    x16, q8b_n                      // batched decode (q8b_quant inputs)
        ldr     x16, [x16, :lo12:q8b_n]
        cbz     x16, 94f
        cbnz    w9, 95f                         // Q8_0 copies: a whole-chunk kernel?
        adrp    x16, q8_hit_bfn
        ldr     x16, [x16, :lo12:q8_hit_bfn]
        cbz     x16, 96f
        br      x16
95:     cmp     w9, #2                          // Q4_K, prompt chunks: per-256
        b.ne    96f                             // inputs (q4kb_on)
        adrp    x16, q4kb_on
        ldr     x16, [x16, :lo12:q4kb_on]
        cbz     x16, 96f
        adrp    x16, q4kb_mm                    // i8mm on the q4il copy
        ldr     x16, [x16, :lo12:q4kb_mm]
        cbnz    x16, q4kb_range
        adrp    x16, q8b_n                      // else sdot on the copy: 8 vectors
        ldr     x16, [x16, :lo12:q8b_n]         // at a time from 4 on (q4kq8)
        cmp     x16, #4
        b.hs    q4kq8_range
        b       q4kq_range
96:
        cbnz    w9, 99f                         // Q8_0 in a model with Q4 matrices:
        adrp    x16, q8b_q4p                    // the pair copy of the inputs
        ldr     x16, [x16, :lo12:q8b_q4p]       // (il8mmla)
        cbnz    x16, q8b_range_q4
99:
        adrp    x16, q8_hit_xfn
        add     x16, x16, :lo12:q8_hit_xfn
        ldr     x1, [x16, x9, lsl #3]
        cmp     w9, #2                          // Q4_K on the q4il copy, 4 or more
        b.ne    98f                             // vectors: 8 at a time (q4ck, or
        adr     x17, q4i_range_k_x              // q4cm with i8mm: the inputs'
        cmp     x1, x17                         // pair copy, q8b_q4p)
        b.ne    98f
        adrp    x16, q8b_n
        ldr     x16, [x16, :lo12:q8b_n]
        cmp     x16, #4
        b.lo    98f
        adrp    x16, q8b_q4p
        ldr     x16, [x16, :lo12:q8b_q4p]
        cbnz    x16, q4cm_range
        b       q4ck_range
98:
        cbnz    x1, q8b_plain                   // other kernels: one vector at a time
        b       q8b_range                       // il8mmla
94:
        adrp    x16, q8_hit_fn
        add     x16, x16, :lo12:q8_hit_fn
        ldr     x16, [x16, x9, lsl #3]
        br      x16
9:
        ret
        .size matmul_q8_0_range, . - matmul_q8_0_range

// ----------------------------------------------------------------------------
// q8b_supported() -> x0 = 1: batched decode runs with every Q8 kernel, as
// prompt chunks do (il8mmla: q8b_range, the others: q8b_plain, one vector at
// a time with each sequence's bytes). Leaf.
// ----------------------------------------------------------------------------
        .global q8b_supported
        .type q8b_supported, %function
q8b_supported:
        mov     x0, #1
        ret
        .size q8b_supported, . - q8b_supported

// q8b_pf_supported() -> x0 = 1: prompt chunks run with every Q8 kernel
// (il8mmla: q8b_range, the others: q8b_plain). Leaf.
        .global q8b_pf_supported
        .type q8b_pf_supported, %function
q8b_pf_supported:
        mov     x0, #1
        ret
        .size q8b_pf_supported, . - q8b_pf_supported

// q8b_pf_q4(w0 = CTX_Q4_TYPE) -> x0 = 1: prompt chunks of a model with Q4 matrices. The Q4
// kernels read each vector of a chunk on its own (q8b_plain), so the inputs
// are quantized one vector at a time (q8b_quant_plain) whatever the Q8
// kernel: il8mmla's Q8_0 matrices then take its one-vector entry through
// q8b_plain as well, instead of q8b_range. tfb_setup calls it only for prompt
// chunks (--batch and --slots refuse Q4 matrices). Leaf.
        .global q8b_pf_q4
        .type q8b_pf_q4, %function
q8b_pf_q4:
        adrp    x9, q8_hit_xfn
        ldr     x10, [x9, :lo12:q8_hit_xfn]
        cbnz    x10, 1f
        adr     x10, q8i_range_il8m_x
        str     x10, [x9, :lo12:q8_hit_xfn]
        adrp    x9, q8_miss_xfn
        adr     x10, q8k_r2pf512_x
        str     x10, [x9, :lo12:q8_miss_xfn]
1:
        // il8mmla: its Q8_0 copies take the chunk at once (q8b_range_q4 on
        // the pair copy of the inputs that q8b_quant_q4 writes).
        adrp    x9, q8_hit_xfn
        ldr     x10, [x9, :lo12:q8_hit_xfn]
        adr     x11, q8i_range_il8m_x
        cmp     x10, x11
        cset    x10, eq
        adrp    x9, q8b_q4p
        str     x10, [x9, :lo12:q8b_q4p]
        // Q4_K projections and no --no-q4k-batch: per-256 inputs (q4kb_on),
        // written next to the plain ones, for q4kb_range (i8mm and the q4il
        // copies: q4kb_mm), q4kq_range (sdot on the copy), q4kpm_range (i8mm
        // on the file layout: q4kb_i8) or q4kp_range (sdot on the file layout).
        mov     x10, #0
        mov     x11, #0
        mov     x12, #0
        adrp    x9, q4kb_off
        ldr     x9, [x9, :lo12:q4kb_off]
        cbnz    x9, 2f
        cmp     w0, #2                          // the model's Q4 type (tfb_setup)
        cset    x10, eq
        adrp    x9, q8_hwcap2
        ldr     x9, [x9, :lo12:q8_hwcap2]
        tbz     x9, #Q8_HWCAP2_I8MM_BIT, 2f
        mov     x12, x10
        adrp    x9, q4_sel_id
        ldr     x9, [x9, :lo12:q4_sel_id]
        cmp     x9, #Q4K_IL
        csel    x11, x10, xzr, eq
2:
        adrp    x9, q4kb_on
        str     x10, [x9, :lo12:q4kb_on]
        adrp    x9, q4kb_mm
        str     x11, [x9, :lo12:q4kb_mm]
        adrp    x9, q4kb_i8
        str     x12, [x9, :lo12:q4kb_i8]
        mov     x0, #1
        ret
        .size q8b_pf_q4, . - q8b_pf_q4

// q8b_pf_batched() -> x0 = 1 if prompt chunks run a kernel that takes several
// vectors at once: q8b_range (il8mmla and no Q4 matrices, q8b_pf_q4) or the
// kernel's own whole-chunk entry (il4sdot: q8b4_range). Leaf.
        .global q8b_pf_batched
        .type q8b_pf_batched, %function
q8b_pf_batched:
        adrp    x9, q8_sel_id
        ldr     x9, [x9, :lo12:q8_sel_id]
        cmp     x9, #Q8K_IL8MMLA
        cset    x0, eq
        adrp    x9, q8_hit_xfn
        ldr     x9, [x9, :lo12:q8_hit_xfn]
        cmp     x9, #0
        csel    x0, x0, xzr, eq
        adrp    x9, q8_hit_bfn
        ldr     x9, [x9, :lo12:q8_hit_bfn]
        cmp     x9, #0
        csinc   x0, x0, xzr, eq
        ret
        .size q8b_pf_batched, . - q8b_pf_batched

// q8_weights_thp() -> x0 = 1 if the loader asks for huge pages for the Q8_0
// matrices: an interleaved Q8 kernel (a repack function) and the NUMA
// placement off (q8_layout). Leaf.
        .global q8_weights_thp
        .type q8_weights_thp, %function
q8_weights_thp:
        adrp    x9, q8_rp_fn
        ldr     x10, [x9, :lo12:q8_rp_fn]
        cmp     x10, #0
        cset    x0, ne
        adrp    x9, q8_numa_on
        ldr     x9, [x9, :lo12:q8_numa_on]
        cmp     x9, #0
        csel    x0, x0, xzr, eq
        ret
        .size q8_weights_thp, . - q8_weights_thp

// ----------------------------------------------------------------------------
// const char *q8_kernel_name_of(x0 id): name, or 0 for id >= Q8K_N. Leaf.
// const char *q8_kernel_name(void): name of the selected kernel. Leaf.
// ----------------------------------------------------------------------------
        .type q8_kernel_name, %function
q8_kernel_name:
        adrp    x0, q8_sel_id
        ldr     x0, [x0, :lo12:q8_sel_id]
        .type q8_kernel_name_of, %function
q8_kernel_name_of:
        cmp     x0, #Q8K_N
        b.hs    1f
        adrp    x9, q8_kdesc
        add     x9, x9, :lo12:q8_kdesc
        lsl     x0, x0, #5
        ldr     x0, [x9, x0]
        ret
1:
        mov     x0, #0
        ret
        .size q8_kernel_name_of, . - q8_kernel_name_of
        .size q8_kernel_name, . - q8_kernel_name

// ----------------------------------------------------------------------------
// int64 q8_kernel_lookup(x0 name): kernel id, or -1 for an unknown name.
// ----------------------------------------------------------------------------
        .type q8_kernel_lookup, %function
q8_kernel_lookup:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, #0
1:
        mov     x0, x20
        bl      q8_kernel_name_of
        cbz     x0, 2f
        mov     x1, x19
        bl      str_eq
        cbnz    x0, 3f
        add     x20, x20, #1
        b       1b
2:
        mov     x20, #-1
3:
        mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size q8_kernel_lookup, . - q8_kernel_lookup

// ----------------------------------------------------------------------------
// Q4 kernels: q4_kernel_name_of(x0 id) -> name or 0; q4_kernel_name() -> name
// of the selected one; q4_kernel_lookup(x0 name) -> id or -1.
// ----------------------------------------------------------------------------
        .type q4_kernel_name, %function
q4_kernel_name:
        adrp    x0, q4_sel_id
        ldr     x0, [x0, :lo12:q4_sel_id]
        .type q4_kernel_name_of, %function
q4_kernel_name_of:
        cmp     x0, #Q4K_N
        b.hs    1f
        adrp    x9, q4_kdesc
        add     x9, x9, :lo12:q4_kdesc
        mov     x10, #Q4_KDESC
        mul     x0, x0, x10
        ldr     x0, [x9, x0]
        ret
1:
        mov     x0, #0
        ret
        .size q4_kernel_name_of, . - q4_kernel_name_of
        .size q4_kernel_name, . - q4_kernel_name

        .type q4_kernel_lookup, %function
q4_kernel_lookup:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, #0
1:
        mov     x0, x20
        bl      q4_kernel_name_of
        cbz     x0, 2f
        mov     x1, x19
        bl      str_eq
        cbnz    x0, 3f
        add     x20, x20, #1
        b       1b
2:
        mov     x20, #-1
3:
        mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size q4_kernel_lookup, . - q4_kernel_lookup

// ----------------------------------------------------------------------------
// int64 q4_kernel_set(x0 id): make Q4 kernel id the selected one for Q4_0 and
// Q4_K matrices. Returns 0, or -1 for an id out of range. Leaf. Must run
// before the model is loaded and before tp_init.
// ----------------------------------------------------------------------------
        .type q4_kernel_set, %function
q4_kernel_set:
        cmp     x0, #Q4K_N
        b.hs    8f
        adrp    x9, q4_kdesc
        add     x9, x9, :lo12:q4_kdesc
        mov     x10, #Q4_KDESC
        madd    x9, x0, x10, x9
        add     x9, x9, #8                      // {hit, miss, repack} x {Q4_0, Q4_K}
        adrp    x13, q8_test_mode
        ldr     x13, [x13, :lo12:q8_test_mode]
        adrp    x14, q8_hit_fn
        add     x14, x14, :lo12:q8_hit_fn
        adrp    x15, q8_miss_fn
        add     x15, x15, :lo12:q8_miss_fn
        adrp    x16, q8_rp_fn
        add     x16, x16, :lo12:q8_rp_fn
        mov     x17, #1                         // weight type 1, then 2
1:
        ldp     x10, x11, [x9], #16             // hit, miss
        ldr     x12, [x9], #8                   // repack
        cbz     x12, 2f
        cbz     x13, 2f
        adrp    x11, q8i_scratch                // test drivers: unregistered W
        add     x11, x11, :lo12:q8i_scratch     // repacked per call, same kernel
2:
        str     x10, [x14, x17, lsl #3]
        str     x11, [x15, x17, lsl #3]
        str     x12, [x16, x17, lsl #3]
        add     x17, x17, #1
        cmp     x17, #3
        b.lo    1b
        adrp    x9, q4_kxdesc                   // prompt chunks: the _x entries
        add     x9, x9, :lo12:q4_kxdesc
        add     x9, x9, x0, lsl #5
        ldp     x10, x11, [x9]                  // Q4_0: hit, miss
        ldp     x12, x13, [x9, #16]             // Q4_K: hit, miss
        adrp    x14, q8_hit_xfn
        add     x14, x14, :lo12:q8_hit_xfn
        stp     x10, x12, [x14, #8]
        adrp    x15, q8_miss_xfn
        add     x15, x15, :lo12:q8_miss_xfn
        stp     x11, x13, [x15, #8]
        adrp    x9, q4_sel_id
        str     x0, [x9, :lo12:q4_sel_id]
        mov     x0, #0
        ret
8:
        mov     x0, #-1
        ret
        .size q4_kernel_set, . - q4_kernel_set

// int64 q4_kernel_test(x0 id): as q8_kernel_test for the Q4 kernel (the
// interleaved kernel repacks unregistered matrices per call). Returns as
// q4_kernel_set.
        .type q4_kernel_test, %function
q4_kernel_test:
        mov     x9, #1
        adrp    x10, q8_test_mode
        str     x9, [x10, :lo12:q8_test_mode]
        b       q4_kernel_set
        .size q4_kernel_test, . - q4_kernel_test

// ----------------------------------------------------------------------------
// int64 q8_kernel_set(x0 id): make kernel id the selected one. Returns 0, or
// -1 (nothing changed) if id is out of range or is il8mmla and q8_hwcap2 has
// no HWCAP2_I8MM. Leaf. Must run before the model is loaded and tp_init.
// ----------------------------------------------------------------------------
        .type q8_kernel_set, %function
q8_kernel_set:
        cmp     x0, #Q8K_N
        b.hs    8f
        cmp     x0, #Q8K_IL8MMLA
        b.ne    1f
        adrp    x9, q8_hwcap2
        ldr     x9, [x9, :lo12:q8_hwcap2]
        tbz     x9, #Q8_HWCAP2_I8MM_BIT, 8f     // never execute smmla without it
1:
        adrp    x9, q8_kdesc
        add     x9, x9, :lo12:q8_kdesc
        add     x9, x9, x0, lsl #5
        ldp     x10, x11, [x9, #8]              // hit, miss
        ldr     x12, [x9, #24]                  // repack
        cbz     x12, 2f
        adrp    x13, q8_test_mode
        ldr     x13, [x13, :lo12:q8_test_mode]
        cbz     x13, 2f
        adrp    x11, q8i_scratch                // test drivers: unregistered W
        add     x11, x11, :lo12:q8i_scratch     // repacked per call, same kernel
2:
        adrp    x9, q8_kxdesc
        add     x9, x9, :lo12:q8_kxdesc
        add     x9, x9, x0, lsl #4
        ldp     x13, x14, [x9]
        adrp    x9, q8_hit_xfn
        str     x13, [x9, :lo12:q8_hit_xfn]
        adrp    x9, q8_miss_xfn
        str     x14, [x9, :lo12:q8_miss_xfn]
        adrp    x9, q8_kbdesc
        add     x9, x9, :lo12:q8_kbdesc
        ldr     x13, [x9, x0, lsl #3]
        adrp    x9, q8_hit_bfn
        str     x13, [x9, :lo12:q8_hit_bfn]
        adrp    x9, q8_hit_fn
        str     x10, [x9, :lo12:q8_hit_fn]
        adrp    x9, q8_miss_fn
        str     x11, [x9, :lo12:q8_miss_fn]
        adrp    x9, q8_rp_fn
        str     x12, [x9, :lo12:q8_rp_fn]
        adrp    x9, q8_sel_id
        str     x0, [x9, :lo12:q8_sel_id]
        mov     x0, #0
        ret
8:
        mov     x0, #-1
        ret
        .size q8_kernel_set, . - q8_kernel_set

// ----------------------------------------------------------------------------
// int64 q8_kernel_test(x0 hwcap2, x1 id): for single-threaded kernel-test
// drivers (tests/kt_sel.s): unregistered matrices go through the selected
// kernel too (il16sdot / il8mmla repack them per call). Returns as
// q8_kernel_set.
// ----------------------------------------------------------------------------
        .type q8_kernel_test, %function
q8_kernel_test:
        adrp    x9, q8_hwcap2
        str     x0, [x9, :lo12:q8_hwcap2]
        mov     x9, #1
        adrp    x10, q8_test_mode
        str     x9, [x10, :lo12:q8_test_mode]
        mov     x0, x1
        b       q8_kernel_set
        .size q8_kernel_test, . - q8_kernel_test

// ----------------------------------------------------------------------------
// uint64 q8_parse_hex(x0 str): optional blanks, optional 0x/0X, hex digits
// (stops at the first other byte). Leaf; clobbers x9-x11.
// ----------------------------------------------------------------------------
        .type q8_parse_hex, %function
q8_parse_hex:
        mov     x9, x0
        mov     x0, #0
1:
        ldrb    w10, [x9]
        cmp     w10, #' '
        b.eq    2f
        cmp     w10, #9
        b.ne    3f
2:
        add     x9, x9, #1
        b       1b
3:
        cmp     w10, #'0'
        b.ne    4f
        ldrb    w10, [x9, #1]
        orr     w10, w10, #0x20
        cmp     w10, #'x'
        b.ne    4f
        add     x9, x9, #2
4:
        ldrb    w10, [x9], #1
        sub     w11, w10, #'0'
        cmp     w11, #9
        b.ls    5f
        orr     w10, w10, #0x20
        sub     w11, w10, #'a'
        cmp     w11, #5
        b.hi    6f
        add     w11, w11, #10
5:
        lsl     x0, x0, #4
        add     x0, x0, x11
        b       4b
6:
        ret
        .size q8_parse_hex, . - q8_parse_hex

// ----------------------------------------------------------------------------
// int64 q8_rt_init(x0 hwcap2, x1 threads (clamped to [1, 64]), x2 forced
// Q8 kernel id or -1, x3 MIDR override string or 0, x4 forced Q4 kernel id
// or -1, x5 bit 0: x2 is the engine's own rule (worker slots), not a user's
// --kernel): select the Q8 and the Q4 kernel. Each one that is not forced
// comes from q8_sel_tab: MIDR_EL1 from x3 (test hook --midr) or from sysfs
// (unreadable -> 0, which matches no row). Records why (q8_sel_why) unless
// q8_sel_hold was called. Returns 0, or 1 when the forced Q8 kernel needs
// i8mm and the CPU lacks it (nothing selected).
// ----------------------------------------------------------------------------
        .type q8_rt_init, %function
q8_rt_init:
        stp     x29, x30, [sp, #-160]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]             // buffer at sp+80 .. sp+159
        adrp    x9, q8_hwcap2
        str     x0, [x9, :lo12:q8_hwcap2]
        mov     x19, x0                         // hwcap2
        mov     x20, x1                         // threads
        mov     x23, x2                         // forced Q8 kernel
        mov     x24, x4                         // forced Q4 kernel
        mov     x25, #Q8_WHY_TABLE              // why
        mov     x26, #0                         // 1: MIDR unreadable
        tbnz    x24, #63, 10f
        mov     x25, #Q8_WHY_FORCED             // --q4-kernel
        b       12f
10:     tbnz    x23, #63, 12f
        mov     x25, #Q8_WHY_FORCED             // --kernel, or the slots rule
        tbz     x5, #0, 12f
        mov     x25, #Q8_WHY_FEATURES
12:
        mov     x0, #0
        tbnz    x23, #63, 1f                    // both forced: no MIDR needed
        tbz     x24, #63, 4f
1:
        cbz     x3, 2f
        mov     x0, x3
        bl      q8_parse_hex
        b       4f
2:
        mov     x26, #1
        adrp    x0, q8_midr_path
        add     x0, x0, :lo12:q8_midr_path
        bl      sys_openat_ro
        mov     x21, x0
        mov     x0, #0
        tbnz    x21, #63, 4f                    // unreadable: MIDR 0, no row
        mov     x0, x21
        add     x1, sp, #80
        mov     x2, #79
        mov     x8, #SYS_read
        svc     #0
        mov     x22, x0
        mov     x0, x21
        bl      sys_close
        mov     x0, #0
        tbnz    x22, #63, 4f
        mov     x26, #0
        add     x9, sp, #80
        strb    wzr, [x9, x22]
        mov     x0, x9
        bl      q8_parse_hex
4:
        // table walk: x0 = MIDR -> x0 = Q8 kernel, x1 = Q4 kernel
        mov     x22, #0                         // 1: a row matched
        ubfx    x10, x0, #24, #8                // implementer
        ubfx    x11, x0, #4, #12                // part number
        adrp    x9, q8_sel_tab
        add     x9, x9, :lo12:q8_sel_tab
        mov     x0, #Q8K_DEFAULT
        mov     x1, #Q4K_DEFAULT
5:
        ldrh    w12, [x9]
        cbz     w12, 7f
        ldrh    w13, [x9, #2]
        cmp     x12, x10
        b.ne    6f
        mov     w14, #Q8_SEL_ANY
        cmp     w13, w14
        b.eq    51f
        cmp     x13, x11
        b.ne    6f
51:
        mov     x22, #1
        ldrb    w12, [x9, #4]                   // T
        ldrb    w13, [x9, #5]                   // Q8: threads <= T
        ldrb    w14, [x9, #6]                   // Q8: threads > T
        ldrb    w15, [x9, #7]                   // Q4: threads <= T4
        ldrb    w16, [x9, #8]                   // Q4: threads > T4
        ldrb    w17, [x9, #9]                   // T4
        cmp     x20, x12
        csel    x0, x13, x14, ls
        cmp     x20, x17
        csel    x1, x15, x16, ls
        b       7f
6:
        add     x9, x9, #Q8_SEL_ROW
        b       5b
7:
        cbnz    x22, 70f                        // no row: a fallback
        cmp     x25, #Q8_WHY_TABLE
        b.ne    70f
        mov     x25, #Q8_WHY_NOROW
        cbz     x26, 70f
        mov     x25, #Q8_WHY_NOMIDR
70:
        // il16sdot -> il8mmla where i8mm is there and prompts are read in
        // chunks (q8_prefer_mmla): the batched path works on il8mmla's layout
        cmp     x0, #Q8K_IL16SDOT
        b.ne    71f
        tbz     x19, #Q8_HWCAP2_I8MM_BIT, 71f
        adrp    x9, q8_prefer_mmla
        ldr     x9, [x9, :lo12:q8_prefer_mmla]
        cbz     x9, 71f
        mov     x0, #Q8K_IL8MMLA
71:
        cmp     x0, #Q8K_IL8MMLA
        b.ne    8f
        tbnz    x19, #Q8_HWCAP2_I8MM_BIT, 8f
        mov     x0, #Q8K_IL16SDOT               // no i8mm: same layout family, sdot
        cmp     x25, #Q8_WHY_TABLE
        b.ne    8f
        mov     x25, #Q8_WHY_NOI8MM
8:
        tbnz    x24, #63, 81f
        mov     x1, x24                         // forced Q4 kernel
81:
        mov     x21, x1
        tbnz    x23, #63, 82f
        mov     x0, x23                         // forced Q8 kernel
82:
        bl      q8_kernel_set
        cmp     x0, #0
        cset    x22, ne                         // only a forced il8mmla can fail
        mov     x0, x21
        bl      q4_kernel_set
        adrp    x9, q8_held
        ldr     x9, [x9, :lo12:q8_held]
        cbnz    x9, 83f
        adrp    x9, q8_why
        str     x25, [x9, :lo12:q8_why]
83:
        mov     x0, x22
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #160
        ret
        .size q8_rt_init, . - q8_rt_init

// ----------------------------------------------------------------------------
// q8_sel_why() -> x0 = Q8_WHY_* of the last q8_rt_init. q8_sel_hold(): later
// q8_rt_init calls keep it (the bare-metal engine selects before the engine's
// own startup, which then runs with the chosen names forced). Leaves.
// ----------------------------------------------------------------------------
        .type q8_sel_why, %function
q8_sel_why:
        adrp    x0, q8_why
        ldr     x0, [x0, :lo12:q8_why]
        ret
        .size q8_sel_why, . - q8_sel_why

        .type q8_sel_hold, %function
q8_sel_hold:
        mov     x9, #1
        adrp    x10, q8_held
        str     x9, [x10, :lo12:q8_held]
        ret
        .size q8_sel_hold, . - q8_sel_hold

// ----------------------------------------------------------------------------
// q8_parse_nodes(x0 str) -> x0 mask of nodes 0..63, x1 number of nodes, from
// a sysfs node list ("0", "0-1", "0,2-3", newline-terminated). Stops at the
// first malformed byte. Leaf; clobbers x9-x14.
// ----------------------------------------------------------------------------
        .type q8_parse_nodes, %function
q8_parse_nodes:
        mov     x9, x0
        mov     x0, #0
        mov     x1, #0
1:
        mov     x10, #0                         // a
        mov     x13, #0                         // digits
2:
        ldrb    w11, [x9]
        sub     w11, w11, #'0'
        cmp     w11, #9
        b.hi    3f
        mov     x12, #10
        madd    x10, x10, x12, x11
        add     x9, x9, #1
        add     x13, x13, #1
        b       2b
3:
        cbz     x13, 9f
        mov     x14, x10                        // b = a
        ldrb    w11, [x9]
        cmp     w11, #'-'
        b.ne    5f
        add     x9, x9, #1
        mov     x14, #0
        mov     x13, #0
4:
        ldrb    w11, [x9]
        sub     w11, w11, #'0'
        cmp     w11, #9
        b.hi    41f
        mov     x12, #10
        madd    x14, x14, x12, x11
        add     x9, x9, #1
        add     x13, x13, #1
        b       4b
41:
        cbz     x13, 9f
5:
        mov     x12, #4095                      // sanity bound on node ids
        cmp     x14, x12
        csel    x14, x12, x14, hi
6:
        cmp     x10, x14
        b.hi    7f
        add     x1, x1, #1
        cmp     x10, #64
        b.hs    61f
        mov     x12, #1
        lsl     x12, x12, x10
        orr     x0, x0, x12
61:
        add     x10, x10, #1
        b       6b
7:
        ldrb    w11, [x9]
        cmp     w11, #','
        b.ne    9f
        add     x9, x9, #1
        b       1b
9:
        ret
        .size q8_parse_nodes, . - q8_parse_nodes

// ----------------------------------------------------------------------------
// int64 q8_numa_init(x0 mode, x1 node list override or 0, x2 threads clamped
// to [1, 64]): mode -1 = auto (on when more than one node is online and
// threads >= Q8_NUMA_MIN_THREADS), 0 = off, 1 = on. The node list is
// /sys/devices/system/node/online (unreadable: no node, so auto is off) unless
// x1 gives one (test hook --numa-online). Returns 0. Must run before
// model_init (the loader applies the policy).
// ----------------------------------------------------------------------------
        .type q8_numa_init, %function
q8_numa_init:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]             // buffer at sp+48 .. sp+111
        mov     x19, x0
        mov     x20, x2                         // threads
        mov     x0, x1
        cbnz    x1, 2f
        add     x9, sp, #48
        strb    wzr, [x9]
        adrp    x0, q8_node_path
        add     x0, x0, :lo12:q8_node_path
        bl      sys_openat_ro
        mov     x21, x0
        add     x0, sp, #48
        tbnz    x21, #63, 2f                    // unreadable: empty list
        mov     x0, x21
        add     x1, sp, #48
        mov     x2, #63
        mov     x8, #SYS_read
        svc     #0
        mov     x22, x0
        mov     x0, x21
        bl      sys_close
        add     x0, sp, #48
        tbnz    x22, #63, 2f
        strb    wzr, [x0, x22]
2:
        bl      q8_parse_nodes
        adrp    x9, q8_numa_mask
        str     x0, [x9, :lo12:q8_numa_mask]
        cmp     x1, #1
        cset    x10, hi                         // auto: more than one node
        cmp     x20, #Q8_NUMA_MIN_THREADS
        csel    x10, x10, xzr, hs               // ... and enough threads
        cmp     x19, #0
        cset    x11, gt                         // forced on
        csel    x10, x10, x11, lt
        adrp    x9, q8_numa_on
        str     x10, [x9, :lo12:q8_numa_on]
        mov     x0, #0
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret
        .size q8_numa_init, . - q8_numa_init

// ----------------------------------------------------------------------------
// q8_load_policy(x0 on): around a streaming load (loader.s). With the NUMA
// copy on, the weights are allocated and first written under the interleave
// policy (on = 1) and the default policy is restored afterwards (on = 0).
// ----------------------------------------------------------------------------
        .global q8_load_policy
        .type q8_load_policy, %function
q8_load_policy:
        adrp    x9, q8_numa_on
        ldr     x9, [x9, :lo12:q8_numa_on]
        cbnz    x9, q8_mempolicy
        ret
        .size q8_load_policy, . - q8_load_policy

// ----------------------------------------------------------------------------
// q8_mempolicy(x0 on): on != 0 -> set_mempolicy(MPOL_INTERLEAVE, q8_numa_mask,
// 65), else set_mempolicy(MPOL_DEFAULT, NULL, 0). The result is ignored: when
// the call fails (ENOSYS / EPERM / EINVAL, e.g. under qemu-user or in a
// restricted container) the copies are still made, with the default policy.
// Leaf; clobbers x0-x2, x8, x9.
// ----------------------------------------------------------------------------
        .type q8_mempolicy, %function
q8_mempolicy:
        cbz     x0, 1f
        mov     x0, #Q8_MPOL_INTERLEAVE
        adrp    x1, q8_numa_mask
        add     x1, x1, :lo12:q8_numa_mask
        mov     x2, #Q8_MAXNODE
        b       2f
1:
        mov     x0, #Q8_MPOL_DEFAULT
        mov     x1, #0
        mov     x2, #0
2:
        mov     x8, #Q8_SYS_SET_MEMPOLICY
        svc     #0
        ret
        .size q8_mempolicy, . - q8_mempolicy
