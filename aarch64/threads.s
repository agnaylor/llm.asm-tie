// ============================================================================
// threads.s -- AArch64 port of shared/threads.asm: zero-libc clone() + futex()
// thread pool for matmul_q8_0_range / gqa_attn_range.
//
//   tp_init            (x0 = requested n_threads, 0 = tp_default_threads())
//                      -> x0 = threads in the pool (as x86)
//   tp_shutdown        ()                               -> void
//   tp_matmul_q8_0     (x0 W, x1 x (f32), x2 out (f32), x3 M, x4 K)
//                      quantize_x_q8_0(x, K) ONCE on the caller, then out[r] for
//                      r in [0, M) via matmul_q8_0_range(W, x, out, K, r0, r1)
//   tp_gqa_attn        (x0 layer_kv_base, x1 pos, x2 (gqa_ratio << 32) | scale_bits,
//                       x3 n_heads)
//                      heads [0, n_heads) via gqa_attn_range(x0, x1, x2, h0, h1)
//   tp_default_threads ()  -> x0 = min(64, tp_usable_cpus()); main.s's -t
//                      default
//   tp_usable_cpus     ()  -> x0 = min(affinity CPUs, cgroup CPU quota), >= 1
//   tp_set_cpus        (x0 = n)     test hook: n > 0 overrides tp_usable_cpus
//   tp_set_cgroup_root (x0 = dir)   test hook: quota files under dir
//   tp_set_proc_cgroup (x0 = path)  test hook: cgroup membership file
//   tp_get_spin_us     ()  -> x0, x1 = worker, join spin budget (us) of the
//                      last tp_init, for test drivers
//   tp_get_nthreads    ()  -> x0 = threads in the running pool (incl. main;
//                      1 if none / after tp_shutdown), for test drivers
//   tp_spin_limit      (.rodata u32) = A64_SPIN_LIMIT, for test drivers
//
// All entry points are AAPCS64 (clobber only x0-x17, v0-v7, v16-v31; never x18).
//
// Architecture (same as x86):
//   - n_threads - 1 workers via raw SYS_clone with CLONE_VM|CLONE_FS|
//     CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD and private mmap'd stacks.
//     The worker tid is inherited in callee-saved x21 (clone copies the
//     register file; only x0 and sp differ in the child), so nothing is popped
//     from the new stack; sp = stack top (page aligned, so 16-byte aligned).
//   - Job publish: plain stores of the job fields, then the generation word is
//     bumped with LDADDAL (release half orders the field stores before it).
//     Workers poll the generation with LDAR (acquire), then read the fields.
//   - Per-worker completion slots, one cache line each (128-byte stride: the
//     L2 line size of Apple cores; Neoverse lines are 64 B): the worker STLRs
//     the generation it finished, the main thread LDARs every slot.
//   - Spin-then-futex wait, on BOTH sides (x86 lets the main thread spin
//     forever in its join). Spins are bounded by a poll count and a timer
//     budget. Worker sleep/wake is a Dekker (store-buffering) pattern between
//     tp_waiters and the generation; join sleep/wake is a second one between
//     the done slots and tp_join's JOIN_WAIT flag. Each side writes its own
//     word, executes DMB ISH, then reads the other side's word.
//   - Per-thread ranges taken in chunks, then neighbours' leftovers, done
//     when the rows reported add up to M (A64_POOL, as x86 FAST_Q8); rows are
//     independent, so bytes are identical at every thread count.
//   - tp_shutdown sets stop, bumps the generation, wakes everyone and (unlike
//     x86, which returns at once) waits until every worker has acknowledged on
//     its done slot that it is leaving, then unmaps the worker stacks. After a
//     worker's ack it touches no stack and nothing tp_init resets (only the
//     join-wake check on static tp_join), so tp_init may be called again. See DESIGN.md "Ordering argument".
// ============================================================================

        .ifdef A64_PORTABLE
        .arch   armv8-a
        .else
        .arch   armv8.2-a+dotprod       // ARMv8.1+ includes LSE (ldaddal)
        .endif
        .include "constants.inc"

// Spin bounds before blocking on a futex. A spin ends at whichever comes
// first: A64_SPIN_LIMIT polls (ldar; + isb in the joins), or a time budget measured with the
// generic timer (cntvct_el0 / cntfrq_el0), so the default does not depend on
// how long `isb` takes on a given core.
//
// The time budgets are chosen by tp_init from the pool size n and the usable
// CPU count U (tp_usable_cpus: affinity mask and cgroup CPU quota):
//   n <= U  A64_SPIN_US_FIT  (500 us; Graviton2, 64 threads on 64 cores:
//                             192.3 tok/s, against 56.8 with 50 us)
//   n >  U  A64_SPIN_US_OVER (50 us; Graviton4 taskset to 8 cores: 16
//                             threads 152.7 tok/s, against 102.9 with 500 us)
// (all measurements: DESIGN.md "Spin budget and usable CPUs")
// for both the worker wait (next job) and the main-thread join.
// A64_SPIN_US / A64_JOIN_SPIN_US given explicitly (as --defsym NAME=N, or
// make ... NAME=N) force a fixed worker / join budget instead.
//   A64_SPIN_LIMIT    poll-count cap for both                (default 1000000;
//                     the tiny-spin test builds use 2 to force the futex paths;
//                     0 = straight to the futex path after one poll)
        .ifndef A64_SPIN_LIMIT
        .equ    A64_SPIN_LIMIT, 1000000
        .endif
        .ifndef A64_SPIN_US_FIT
        .equ    A64_SPIN_US_FIT, 500
        .endif
        .ifndef A64_SPIN_US_OVER
        .equ    A64_SPIN_US_OVER, 50
        .endif
        .ifdef  A64_SPIN_US
        .equ    A64_SPIN_FIXED, 1
        .else
        .equ    A64_SPIN_FIXED, 0
        .equ    A64_SPIN_US, 0
        .endif
        .ifdef  A64_JOIN_SPIN_US
        .equ    A64_JOIN_FIXED, 1
        .else
        .equ    A64_JOIN_FIXED, 0
        .equ    A64_JOIN_SPIN_US, 0
        .endif

// Work distribution with A64_POOL=0: dynamic chunk claiming -- every participant
// (main thread included) claims the next chunk of rows / heads from a shared
// generation-tagged counter until the job is exhausted, so a slow or
// descheduled thread holds at most one chunk. Rows (heads) are independent,
// so who computes which row never changes the output bytes.
//   A64_STATIC_PARTITION=1  x86's static ceiling partition per tid instead
//   A64_MM_CHUNK_MIN        min rows per matmul chunk            (default 16)
//   A64_CHUNKS_PER_THREAD   target chunks per thread per matmul  (default 4):
//                           chunk = max(MIN, ceil(M / (N * CHUNKS_PER_THREAD)))
//   A64_ATTN_CHUNK          heads per attention chunk            (default 1)
        .ifndef A64_STATIC_PARTITION
        .equ    A64_STATIC_PARTITION, 0
        .endif
        .ifndef A64_MM_CHUNK_MIN
        .equ    A64_MM_CHUNK_MIN, 16
        .endif
        .ifndef A64_CHUNKS_PER_THREAD
        .equ    A64_CHUNKS_PER_THREAD, 4
        .endif
        .ifndef A64_ATTN_CHUNK
        .equ    A64_ATTN_CHUNK, 1
        .endif
// A64_POOL=1 (default, with A64_STATIC_PARTITION=0): every thread owns a
// range of a job's rows / items, [ceil(t*M/N), ceil((t+1)*M/N)), the static
// slice of llama.cpp and of A64_STATIC_PARTITION, held in a word in its own
// cache line (tp_rng: generation << 32 | next). It takes its range in
// A64_NCH chunks (claims on that word: no other thread touches the line
// while the owner keeps up), then what is left of the ranges of the next
// A64_STEAL_WIN - 1 threads. The job is done when the rows the threads
// report (tp_done_arr: rows << 32 | generation) add up to M; a caller still
// waiting long after its own range (twice its time) takes what is left
// anywhere. A64_POOL=0: the shared claim word above.
//   A64_NCH           chunks per range                         (default 4)
//   A64_STEAL_WIN     ranges a thread takes leftovers from     (default 8)
        .ifndef A64_POOL
        .equ    A64_POOL, 1
        .endif
        .ifndef A64_NCH
        .equ    A64_NCH, 4
        .endif
        .ifndef A64_STEAL_WIN
        .equ    A64_STEAL_WIN, 8
        .endif
        .ifndef A64_MM_UNIT_SHIFT               // matmul rows per unit: 1 << this
        .equ    A64_MM_UNIT_SHIFT, 2
        .endif
        .ifndef A64_SPIN_ISB                    // isb in the workers' wait (see "Spin bounds")
        .equ    A64_SPIN_ISB, 0
        .endif
        .ifndef A64_TP_PROF                     // timing build: per-job times to stderr at tp_shutdown
        .equ    A64_TP_PROF, 0
        .endif
        .equ    RNG_SHIFT, 7                    // tp_rng: 128-byte lines
        .equ    DGEN_BUSY, 0x80000000           // CTL_DGEN = G + this: no job's descriptor

// Mechanism isolation (for bisecting on hardware; defaults = normal pool):
//   A64_WORKER_SLEEP=0  workers never futex-sleep (spin forever)
//   A64_JOIN_SLEEP=0    the main thread never futex-sleeps in a join
// A64_TP_DEBUG=1 (stress builds only): per-thread state words and a claim log,
// dumped by tp_dbg_dump / tp_dbg_claims. Adds one plain store per state
// change (not per spin iteration) and one ldadd + two stores per claim.
        .ifndef A64_WORKER_SLEEP
        .equ    A64_WORKER_SLEEP, 1
        .endif
        .ifndef A64_JOIN_SLEEP
        .equ    A64_JOIN_SLEEP, 1
        .endif
        .ifndef A64_TP_DEBUG
        .equ    A64_TP_DEBUG, 0
        .endif

        // debug thread states (tp_dbg[tid].state low byte)
        .equ    ST_W_SPIN,      1       // worker polling gen for the next job
        .equ    ST_W_SLEEP,     2       // worker in the gen futex sleep path
        .equ    ST_CLAIM,       3       // reading / CASing the claim word
        .equ    ST_COMPUTE,     4       // computing chunk [lo, hi)
        .equ    ST_LEFT,        5       // left the job (exhausted / superseded)
        .equ    ST_M_JSPIN,     6       // main: spinning in a join
        .equ    ST_M_JSLEEP,    7       // main: join futex sleep path
        .equ    ST_EXITED,      8       // worker acknowledged shutdown
        .equ    ST_M_IDLE,      9       // main: outside tp_* dispatch
        .equ    ST_M_PUBLISH,   10      // main: publishing a job
        .equ    ST_DONE_STATIC, 11      // static mode: worker stored done slot
        .equ    DBG_LOG_N,      4096    // claim log entries (16 bytes each)

        // tp_ctl layout (one 128-byte line, written by the main thread only)
        .equ    CTL_GEN,   0            // u32 generation / futex word
        .equ    CTL_DGEN,  4            // u32 generation whose descriptor is written (A64_POOL)
        .equ    CTL_N,     8            // u64 thread count (incl. main)
        .equ    CTL_W,     16
        .equ    CTL_X,     24
        .equ    CTL_OUT,   32
        .equ    CTL_M,     40
        .equ    CTL_K,     48           // 0 -> gqa_attn_range job (as x86)
        .equ    CTL_SPIN_TICKS, 56      // u64 worker spin budget (timer ticks)
        .equ    CTL_JOIN_TICKS, 64      // u64 join spin budget (timer ticks)
                                        // offset 72: unused
        .equ    CTL_STOP,  80           // u64 0, or (1 << 32) | shutdown generation
        // tp_claim line (dynamic mode): RMW'd by every participant during a job
        // CLAIM_WORD bits: [63:49] tag = gen & 0x7FFF, [48] 1 = attention,
        // [47:24] M, [23:0] next. Self-describing: a claimant never uses
        // M / chunk read from tp_ctl, and reads the job fields only after a
        // successful casal on a word of that job (DESIGN.md "Ordering argument").
        .equ    CLAIM_WORD, 0
        .equ    CW_TAG_SHIFT, 49
        .equ    CW_TAG_MASK,  0x7FFF
        .equ    CW_TYPE_BIT,  48
        .equ    CW_M_SHIFT,   24
        .equ    CW_MAX_M,     (1 << 23) // larger jobs run on the caller
        .equ    CLAIM_DONE, 8           // u64 rows completed in this job
        // tp_join line: written by workers only while main sleeps in a join
        .equ    JOIN_WORD,  0           // u32 futex word, incremented per wake
        .equ    JOIN_WAIT,  4           // u32 main thread is in the join sleep path
        .equ    DONE_SHIFT, 7           // 128-byte done slots
        .equ    CPUSET_BYTES, 1024      // sched_getaffinity buffer: 8192 CPUs
        .equ    CG_PATH_BYTES, 4096     // cgroup quota file path buffer
        .equ    CG_PROC_BYTES, 4096     // /proc/self/cgroup read buffer
        // x86 flags (CLONE_THREAD_FLAGS) | CLONE_SYSVSEM. CLONE_SYSVSEM only
        // shares SysV semaphore undo lists (unused here), but qemu-user's
        // do_fork() rejects a CLONE_VM clone with EINVAL unless the full glibc
        // thread set VM|FS|FILES|SIGHAND|THREAD|SYSVSEM is present.
        .equ    CLONE_SYSVSEM, 0x00040000
        .equ    A64_CLONE_FLAGS, CLONE_THREAD_FLAGS | CLONE_SYSVSEM

        .text
        .global tp_init
        .global tp_shutdown
        .global tp_matmul_q8_0
        .global tp_gqa_attn
        .global tp_default_threads
        .global tp_usable_cpus
        .global tp_set_cpus
        .global tp_set_cgroup_root
        .global tp_cg_read
        .global mem_avail
        .global tp_cg_buf
        .global tp_set_proc_cgroup
        .global tp_get_spin_us
        .global tp_affinity_cpus
        .global tp_cgroup_cpus
        .global tp_spin_limit
        .global tp_get_nthreads
        .global tp_get_gen
        .global tp_dbg_dump
        .global tp_dbg_claims
        .global tp_dbg_hex

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// Debug state: tp_dbg[tid].state = code (| lo << 8 | hi << 36). s1, s2 scratch.
.macro  DBG_ST tid, code, s1, s2
        .if A64_TP_DEBUG
        adrp    \s1, tp_dbg
        add     \s1, \s1, :lo12:tp_dbg
        add     \s1, \s1, \tid, lsl #6
        mov     \s2, #\code
        str     \s2, [\s1]
        .endif
.endm
.macro  DBG_RANGE tid, code, lo, hi, s1, s2
        .if A64_TP_DEBUG
        adrp    \s1, tp_dbg
        add     \s1, \s1, :lo12:tp_dbg
        add     \s1, \s1, \tid, lsl #6
        mov     \s2, #\code
        orr     \s2, \s2, \lo, lsl #8
        orr     \s2, \s2, \hi, lsl #36
        str     \s2, [\s1]
        .endif
.endm
// tp_dbg[tid].gen = wgen (32-bit register)
.macro  DBG_GEN tid, wgen, s1
        .if A64_TP_DEBUG
        adrp    \s1, tp_dbg
        add     \s1, \s1, :lo12:tp_dbg
        add     \s1, \s1, \tid, lsl #6
        str     \wgen, [\s1, #8]
        .endif
.endm

// reg = A64_SPIN_LIMIT (poll-count cap)
.macro  SPIN_CAP reg
        movz    \reg, #(A64_SPIN_LIMIT & 0xFFFF)
        movk    \reg, #((A64_SPIN_LIMIT >> 16) & 0xFFFF), lsl #16
.endm

// x0 = futex word; FUTEX_WAKE_PRIVATE, wake all
.macro  FUTEX_WAKE_ALL_X0
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     w2, #FUTEX_WAKE_ALL
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     x8, #SYS_futex
        svc     #0
.endm

// ----------------------------------------------------------------------------
// uint64 tp_init(uint64 n_threads)
// n = 0: tp_default_threads() (as x86's auto). Clamp to [1, MAX_THREADS] with
// signed compares (as x86), reset the shared words, spawn tids 1 .. n-1. On a
// failed mmap/clone at tid k, n becomes k. Returns n (as x86).
// Must not be called while a pool is running (call tp_shutdown first).
// ----------------------------------------------------------------------------
        .type tp_init, %function
tp_init:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]

        cbnz    x0, 0f
        bl      tp_default_threads
0:
        cmp     x0, #1
        b.ge    1f
        mov     x0, #1
1:
        cmp     x0, #MAX_THREADS
        b.le    2f
        mov     x0, #MAX_THREADS
2:
        mov     x20, x0                         // n
        ADDR    x19, tp_ctl
        str     x0, [x19, #CTL_N]
        // Spin budgets (us): A64_SPIN_US_FIT when n <= usable CPUs, else
        // A64_SPIN_US_OVER; explicit build-time values are used as given.
        .if !(A64_SPIN_FIXED && A64_JOIN_FIXED)
        bl      tp_usable_cpus
        mov     x9, #A64_SPIN_US_FIT
        mov     x10, #A64_SPIN_US_OVER
        cmp     x20, x0
        csel    x11, x9, x10, ls
        .endif
        .if A64_SPIN_FIXED
        mov     x21, #A64_SPIN_US
        .else
        mov     x21, x11
        .endif
        .if A64_JOIN_FIXED
        mov     x22, #A64_JOIN_SPIN_US
        .else
        mov     x22, x11
        .endif
        ADDR    x9, tp_spin_us
        stp     x21, x22, [x9]
        mrs     x9, cntfrq_el0                  // timer frequency (Hz)
        movz    x10, #0x4240
        movk    x10, #0xF, lsl #16              // 1e6
        mul     x11, x21, x9
        udiv    x11, x11, x10
        str     x11, [x19, #CTL_SPIN_TICKS]
        mul     x11, x22, x9
        udiv    x11, x11, x10
        str     x11, [x19, #CTL_JOIN_TICKS]
        mov     x0, x20
        ADDR    x9, tp_join
        str     wzr, [x9, #JOIN_WAIT]           // (JOIN_WORD is never reset)
        str     wzr, [x19, #CTL_GEN]
        mov     w9, #DGEN_BUSY
        str     w9, [x19, #CTL_DGEN]
        str     xzr, [x19, #CTL_STOP]
        ADDR    x9, tp_waiters
        str     wzr, [x9]

        // Clear the per-worker completion slots and the job ranges' words
        ADDR    x9, tp_done_arr
        ADDR    x12, tp_rng
        mov     x10, #0
3:
        lsl     x11, x10, #DONE_SHIFT
        str     xzr, [x9, x11]
        add     x13, x12, x10, lsl #RNG_SHIFT
        stp     xzr, xzr, [x13]
        add     x10, x10, #1
        cmp     x10, #MAX_THREADS
        b.lo    3b

        cmp     x0, #1
        b.le    .Lti_done

        // Everything above is published to each worker by clone() itself
        // (the child starts after the syscall; the kernel's task creation
        // orders the parent's earlier stores before the child's first access).
        mov     x20, x0                         // total threads
        mov     x21, #1                         // worker tid = 1 .. n-1
.Lti_spawn:
        cmp     x21, x20
        b.hs    .Lti_done

        mov     x0, #WORKER_STACK_SIZE
        bl      sys_mmap_anon
        tbnz    x0, #63, .Lti_fail
        ADDR    x9, tp_stacks
        str     x0, [x9, x21, lsl #3]
        add     x1, x0, #WORKER_STACK_SIZE      // child sp = stack top (16B aligned)

        movz    x0, #(A64_CLONE_FLAGS & 0xFFFF)
        movk    x0, #(A64_CLONE_FLAGS >> 16), lsl #16
        mov     x2, #0                          // parent_tid
        mov     x3, #0                          // tls
        mov     x4, #0                          // child_tid
        mov     x8, #SYS_clone
        svc     #0
        cbz     x0, .Lworker_entry              // child: x21 = its tid
        tbnz    x0, #63, .Lti_clone_fail

        add     x21, x21, #1
        b       .Lti_spawn

.Lti_clone_fail:
        // Give back the stack that no thread uses (x86 leaks it).
        ADDR    x9, tp_stacks
        ldr     x0, [x9, x21, lsl #3]
        str     xzr, [x9, x21, lsl #3]
        mov     x1, #WORKER_STACK_SIZE
        bl      sys_munmap
.Lti_fail:
        // tids 1 .. x21-1 exist; they read CTL_N only after a later LDADDAL
        // publish (acquire on their side), so this plain store is enough.
        str     x21, [x19, #CTL_N]
.Lti_done:
        ADDR    x9, tp_ctl
        ldr     x0, [x9, #CTL_N]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// ----------------------------------------------------------------------------
// Worker thread (own mmap'd stack, never returns).
// x19 = tid, x20 = &tp_ctl (generation at offset 0), w21 = my_gen,
// w22 = spin counter, x23 = r0, x24 = r1 (static mode), x25 = &done slot,
// x26 = &tp_waiters, x27 = spin deadline (cntvct)
// ----------------------------------------------------------------------------
.Lworker_entry:
        mov     x29, #0                         // no frame chain into the parent stack
        mov     x30, #0
        mov     x19, x21                        // tid (inherited register)
        ADDR    x20, tp_ctl
        ADDR    x26, tp_waiters
        ADDR    x25, tp_done_arr
        add     x25, x25, x19, lsl #DONE_SHIFT
        mov     w21, #0                         // my_gen = 0 (tp_init reset gen to 0)

.Lw_wait:
        DBG_ST  x19, ST_W_SPIN, x16, x17
        SPIN_CAP w22
        mrs     x27, cntvct_el0
        ldr     x9, [x20, #CTL_SPIN_TICKS]
        add     x27, x27, x9                    // spin deadline
.Lw_spin:
        ldar    w0, [x20]                       // acquire: generation
        cmp     w0, w21
        b.ne    .Lw_got
        cbz     w22, .Lw_sleep
        .if A64_SPIN_ISB
        isb                                     // spin hint (x86 pause)
        .endif
        sub     w22, w22, #1
        mrs     x9, cntvct_el0
        cmp     x9, x27
        b.lo    .Lw_spin

.Lw_sleep:
        .if A64_WORKER_SLEEP == 0
        b       .Lw_wait                        // isolation build: spin forever
        .endif
        DBG_ST  x19, ST_W_SLEEP, x16, x17
        // Dekker side A: waiters++ ; full barrier ; re-read generation.
        mov     w9, #1
        .ifdef A64_PORTABLE
.Lport_waiters_inc:
        ldaxr   w10, [x26]
        add     w11, w10, w9
        stlxr   w12, w11, [x26]
        cbnz    w12, .Lport_waiters_inc
        .else
        ldaddal w9, w10, [x26]
        .endif
        dmb     ish
        ldar    w0, [x20]
        cmp     w0, w21
        b.ne    .Lw_unwait                      // a job was published meanwhile

        mov     x0, x20                         // futex(&gen, WAIT_PRIVATE, my_gen, NULL)
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w21
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     x8, #SYS_futex
        svc     #0                              // 0, -EAGAIN (gen moved) or -EINTR

.Lw_unwait:
        mov     w9, #-1
        .ifdef A64_PORTABLE
.Lport_waiters_dec:
        ldaxr   w10, [x26]
        add     w11, w10, w9
        stlxr   w12, w11, [x26]
        cbnz    w12, .Lport_waiters_dec
        .else
        ldaddal w9, w10, [x26]                  // waiters--
        .endif
        b       .Lw_wait                        // re-poll with LDAR (never trust the futex)

.Lw_got:
        // w0 = new generation, read by the LDAR above; every job field read
        // below is ordered after it.
        ldr     x9, [x20, #CTL_STOP]
        cbnz    x9, .Lw_exit
        mov     w21, w0                         // latch the generation we run
        DBG_GEN x19, w21, x16

        .if A64_STATIC_PARTITION == 0
        .if A64_POOL
        .if A64_TP_PROF
        mrs     x9, cntvct_el0
        ADDR    x10, tp_prof
        add     x10, x10, x19, lsl #7
        str     x9, [x10, #24]
        .endif
        mov     x0, x19
        mov     w1, w21
        mov     x2, #0
        bl      tp_work                         // x0 = rows it ran
        .if A64_TP_PROF
        mrs     x9, cntvct_el0
        ADDR    x10, tp_prof
        add     x10, x10, x19, lsl #7
        ldr     x11, [x10, #24]
        sub     x12, x9, x11
        ldr     x13, [x10, #8]
        add     x13, x13, x12
        str     x13, [x10, #8]                  // work
        ADDR    x14, tp_prof_pub
        ldr     x14, [x14]
        subs    x12, x11, x14
        b.lo    0f
        ldr     x13, [x10]
        add     x13, x13, x12
        str     x13, [x10]                      // start latency
        ldr     x13, [x10, #16]
        add     x13, x13, #1
        str     x13, [x10, #16]
0:
        .endif
        orr     x0, x21, x0, lsl #32            // rows << 32 | G
        stlr    x0, [x25]                       // release: its rows are written
        bl      .Lw_signal_join
        b       .Lw_wait
        .else
        mov     x1, x19
        bl      tp_run_claims                   // w0 = G, x1 = tid
        b       .Lw_wait
        .endif
        .else
        // Ceiling partition: r0 = (t*M + N-1) / N, r1 = ((t+1)*M + N-1) / N,
        // last tid r1 = M (x86 FAST_Q8).
        ldr     x10, [x20, #CTL_M]
        ldr     x11, [x20, #CTL_N]
        sub     x12, x11, #1
        mul     x9, x10, x19
        add     x9, x9, x12
        udiv    x23, x9, x11                    // r0
        add     x9, x19, #1
        cmp     x9, x11
        b.eq    1f
        mul     x9, x9, x10
        add     x9, x9, x12
        udiv    x24, x9, x11                    // r1
        b       2f
1:
        mov     x24, x10                        // last slice: r1 = M
2:
        cmp     x24, x23
        b.le    .Lw_done                        // empty range (signed, as x86 jle)
        DBG_RANGE x19, ST_COMPUTE, x23, x24, x16, x17

        ldr     x0, [x20, #CTL_W]
        ldr     x1, [x20, #CTL_X]
        ldr     x2, [x20, #CTL_OUT]
        ldr     x3, [x20, #CTL_K]
        cbz     x3, 3f
        mov     x4, x23
        mov     x5, x24
        bl      matmul_q8_0_range
        b       .Lw_done
3:
        mov     x3, x23                         // h0
        mov     x4, x24                         // h1
        bl      gqa_attn_range

.Lw_done:
        DBG_ST  x19, ST_DONE_STATIC, x16, x17
        stlr    w21, [x25]                      // release: my slice + my reads are done
        bl      .Lw_signal_join
        b       .Lw_wait
        .endif

.Lw_exit:
        // x9 = stop word = (1 << 32) | G_s. Acknowledge with G_s taken from
        // the stop word, NOT with the generation just read: a worker late for
        // job G (possible with dynamic claiming) can read gen = G and then the
        // stop store, which tp_shutdown makes just before bumping gen to G_s.
        mov     w0, w9
        DBG_ST  x19, ST_EXITED, x16, x17
        // Exit acknowledgement for tp_shutdown: the shutdown generation. After
        // it the worker touches no stack and nothing tp_init resets: only the
        // join-wake check (tp_join, static .bss, never freed), then SYS_exit.
        stlr    w0, [x25]
        bl      .Lw_signal_join                 // leaf, uses no stack
        mov     x0, #0
        mov     x8, #SYS_exit
        svc     #0
        brk     #0

// Join wake (Dekker side W2, after the completion store/RMW the main thread
// waits on): full barrier, then read the main thread's sleep flag; if set,
// bump the join futex word and wake it. Leaf: no stack; clobbers x0-x5,
// x8-x11. Also called from tp_run_claims (main thread or worker).
.Lw_signal_join:
        dmb     ish
        ADDR    x11, tp_join
        ldr     w9, [x11, #JOIN_WAIT]
        cbz     w9, 1f
        mov     w9, #1
        .ifdef A64_PORTABLE
.Lport_joinword_inc:
        ldaxr   w10, [x11]
        add     w0, w10, w9
        stlxr   w1, w0, [x11]
        cbnz    w1, .Lport_joinword_inc
        .else
        ldaddal w9, w10, [x11]                  // JOIN_WORD++ (offset 0)
        .endif
        mov     x0, x11
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     w2, #1                          // only the main thread waits here
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     x8, #SYS_futex
        svc     #0
1:      ret
        .size tp_init, . - tp_init

// ----------------------------------------------------------------------------
// tp_join_all(w0 = generation G, x1 = n_threads): return when every
// tp_done_arr[1 .. n-1] holds G (each read with ldar). Per slot: bounded spin
// (A64_JOIN_SPIN_US / A64_SPIN_LIMIT), then the futex sleep path:
//   v = ldar JOIN_WORD ; swpal JOIN_WAIT = 1 ; dmb ish ; ldar done[t]
//   if still != G: futex_wait(&JOIN_WORD, v) ; stlr JOIN_WAIT = 0 ; re-check
// Leaf (no stack). Clobbers x0-x17.
// ----------------------------------------------------------------------------
        .type tp_join_all, %function
tp_join_all:
        mov     w6, w0
        mov     x7, x1
        ADDR    x16, tp_join
        ADDR    x9, tp_ctl
        ldr     x17, [x9, #CTL_JOIN_TICKS]
        ADDR    x9, tp_done_arr
        mov     x10, #1
1:
        cmp     x10, x7
        b.hs    9f
        add     x11, x9, x10, lsl #DONE_SHIFT
2:
        DBG_ST  xzr, ST_M_JSPIN, x3, x4
        mrs     x13, cntvct_el0
        add     x13, x13, x17                   // spin deadline
        SPIN_CAP w14
3:
        ldar    w12, [x11]
        cmp     w12, w6
        b.eq    8f
        cbz     w14, 4f
        isb
        sub     w14, w14, #1
        mrs     x15, cntvct_el0
        cmp     x15, x13
        b.lo    3b
4:
        .if A64_JOIN_SLEEP == 0
        b       2b                              // isolation build: spin forever
        .endif
        DBG_ST  xzr, ST_M_JSLEEP, x3, x4
        // Dekker side M2: JOIN_WAIT = 1 ; full barrier ; re-read the done slot.
        ldar    w5, [x16]                       // v = JOIN_WORD (before the flag)
        add     x15, x16, #JOIN_WAIT
        mov     w12, #1
        .ifdef A64_PORTABLE
        stlr    w12, [x15]                      // JOIN_WAIT = 1 (release)
        .else
        swpal   w12, w12, [x15]
        .endif
        dmb     ish
        ldar    w12, [x11]
        cmp     w12, w6
        b.eq    5f
        mov     x0, x16                         // futex(&JOIN_WORD, WAIT_PRIVATE, v)
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w5
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     x8, #SYS_futex
        svc     #0                              // 0, -EAGAIN or -EINTR: re-check anyway
5:
        stlr    wzr, [x15]                      // JOIN_WAIT = 0
        b       2b
8:
        add     x10, x10, #1
        b       1b
9:
        ret
        .size tp_join_all, . - tp_join_all

// ----------------------------------------------------------------------------
// tp_run_claims(w0 = G latched from gen, x1 = tid)  (dynamic mode; all threads)
// Loop: ldar CLAIM_WORD; leave if its tag != G & 0x7FFF or next >= M (both
// taken FROM THE WORD); chunk from the word's M and type; casal word ->
// word + chunk; on success read the job fields (ordered after the casal's
// acquire, which reads a value in the release chain headed by main's stlr
// publish of this job), run [next, min(next + chunk, M)), and add the row
// count to CLAIM_DONE with ldaddal (release). The thread whose addition
// completes the job runs the join-wake check. AAPCS64.
// x19 = &tp_ctl, w20 = tag, x21 = M (word), x22 = chunk, x23/x24 = lo/hi,
// x25 = tid, x26 = N
// ----------------------------------------------------------------------------
        .ifdef  A64_TRACE
        .equ    RC_FRAME, 96                    // + chunk start time at sp+80
        .else
        .equ    RC_FRAME, 80
        .endif
        .type tp_run_claims, %function
tp_run_claims:
        stp     x29, x30, [sp, #-RC_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        and     w20, w0, #CW_TAG_MASK           // tag of the job we latched
        mov     x25, x1
        ADDR    x19, tp_ctl
        ldr     x26, [x19, #CTL_N]              // constant while the pool runs
        DBG_GEN x25, w0, x16
1:
        DBG_ST  x25, ST_CLAIM, x16, x17
        ADDR    x9, tp_claim
        ldar    x10, [x9]                       // CLAIM_WORD
2:
        lsr     x11, x10, #CW_TAG_SHIFT
        cmp     w11, w20
        b.ne    9f                              // another job: ours is over
        ubfx    x21, x10, #CW_M_SHIFT, #24      // M of this job
        and     x12, x10, #0xFFFFFF             // next
        cmp     x12, x21
        b.hs    9f                              // exhausted
        mov     x22, #A64_ATTN_CHUNK
        tbnz    x10, #CW_TYPE_BIT, 3f
        mov     x13, #A64_CHUNKS_PER_THREAD
        mul     x13, x13, x26                   // N * chunks per thread
        add     x14, x21, x13
        sub     x14, x14, #1
        udiv    x14, x14, x13                   // ceil(M / (N * CPT))
        mov     x13, #A64_MM_CHUNK_MIN
        cmp     x14, x13
        csel    x22, x14, x13, hi               // chunk (any value >= 1 is correct)
3:
        add     x13, x10, x22                   // next + chunk < 2^24 (M < 2^23)
        mov     x14, x10
        .ifdef A64_PORTABLE
.Lport_cas_retry:
        ldaxr   x15, [x9]
        cmp     x15, x14
        b.ne    .Lport_cas_fail
        stlxr   w16, x13, [x9]
        cbnz    w16, .Lport_cas_retry
        b       .Lport_cas_done
.Lport_cas_fail:
        mov     x14, x15
.Lport_cas_done:
        .else
        casal   x14, x13, [x9]
        .endif
        cmp     x14, x10
        mov     x10, x14
        b.ne    2b                              // lost the race: retry with the new value
        mov     x23, x12                        // lo
        add     x24, x12, x22
        cmp     x24, x21
        csel    x24, x21, x24, hi               // hi = min(next + chunk, M)
        .if A64_TP_DEBUG
        DBG_RANGE x25, ST_COMPUTE, x23, x24, x16, x17
        ADDR    x16, tp_dbg_logidx              // claim log: {G, tid | tag << 16, lo, hi}
        mov     x17, #1
        .ifdef A64_PORTABLE
.Lport_dbg_add:
        ldaxr   x17, [x16]
        add     x15, x17, #1
        stlxr   w14, x15, [x16]
        cbnz    w14, .Lport_dbg_add
        .else
        ldadd   x17, x17, [x16]
        .endif
        and     x17, x17, #(DBG_LOG_N - 1)
        ADDR    x16, tp_dbg_log
        add     x16, x16, x17, lsl #4
        orr     x17, x25, x20, lsl #16
        lsl     x17, x17, #32
        ldr     w15, [x19, #CTL_GEN]            // (racy read, debug only)
        orr     x17, x17, x15
        str     x17, [x16]
        orr     x17, x23, x24, lsl #32
        str     x17, [x16, #8]
        .endif
        ldr     x0, [x19, #CTL_W]               // job fields: AFTER the casal
        ldr     x1, [x19, #CTL_X]
        ldr     x2, [x19, #CTL_OUT]
        ldr     x3, [x19, #CTL_K]
        .ifdef  A64_TRACE
        mrs     x9, cntvct_el0
        str     x9, [sp, #80]
        .endif
        cbz     x3, 4f
        mov     x4, x23
        mov     x5, x24
        bl      matmul_q8_0_range
        b       5f
4:
        mov     x3, x23                         // h0
        mov     x4, x24                         // h1
        bl      gqa_attn_range
5:
        .ifdef  A64_TRACE
        // trace build: this chunk's ticks and rows into trc_thr[tid][kind],
        // before the release below (the main thread reads them after its join)
        mrs     x9, cntvct_el0
        ldr     x10, [sp, #80]
        sub     x9, x9, x10
        ADDR    x11, trc_kind
        ldr     x11, [x11]                      // set by main before the publish
        ADDR    x12, trc_thr
        add     x12, x12, x25, lsl #TRC_THR_SHIFT
        add     x12, x12, x11, lsl #3
        ldr     x13, [x12]
        add     x13, x13, x9
        str     x13, [x12]
        ldr     x13, [x12, #TRC_ROWS]
        sub     x14, x24, x23
        add     x13, x13, x14
        str     x13, [x12, #TRC_ROWS]
        .endif
        ADDR    x9, tp_claim
        add     x9, x9, #CLAIM_DONE
        sub     x10, x24, x23
        .ifdef A64_PORTABLE
.Lport_done_add:
        ldaxr   x11, [x9]
        add     x15, x11, x10
        stlxr   w16, x15, [x9]
        cbnz    w16, .Lport_done_add
        .else
        ldaddal x10, x11, [x9]                  // release: this chunk is written
        .endif
        add     x11, x11, x10
        cmp     x11, x21
        b.ne    1b
        bl      .Lw_signal_join                 // last rows of the job: wake a sleeping main
        b       1b
9:
        DBG_ST  x25, ST_LEFT, x16, x17
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #RC_FRAME
        ret
        .size tp_run_claims, . - tp_run_claims

// ----------------------------------------------------------------------------
// tp_wait_rows(x0 = M)   (dynamic mode; main thread)
// Return when ldar CLAIM_DONE == M. Bounded spin, then the futex sleep path:
//   v = ldar JOIN_WORD ; swpal JOIN_WAIT = 1 ; dmb ish ; ldar CLAIM_DONE
//   if still != M: futex_wait(&JOIN_WORD, v) ; stlr JOIN_WAIT = 0 ; re-check
// Leaf (no stack). Clobbers x0-x17.
// ----------------------------------------------------------------------------
        .type tp_wait_rows, %function
tp_wait_rows:
        mov     x6, x0
        ADDR    x16, tp_join
        ADDR    x9, tp_ctl
        ldr     x17, [x9, #CTL_JOIN_TICKS]
        ADDR    x11, tp_claim
        add     x11, x11, #CLAIM_DONE
2:
        DBG_ST  xzr, ST_M_JSPIN, x9, x10
        mrs     x13, cntvct_el0
        add     x13, x13, x17                   // spin deadline
        SPIN_CAP w14
3:
        ldar    x12, [x11]
        cmp     x12, x6
        b.eq    9f
        cbz     w14, 4f
        isb
        sub     w14, w14, #1
        mrs     x15, cntvct_el0
        cmp     x15, x13
        b.lo    3b
4:
        .if A64_JOIN_SLEEP == 0
        b       2b                              // isolation build: spin forever
        .endif
        DBG_ST  xzr, ST_M_JSLEEP, x9, x10
        ldar    w5, [x16]                       // v = JOIN_WORD (before the flag)
        add     x15, x16, #JOIN_WAIT
        mov     w12, #1
        .ifdef A64_PORTABLE
        stlr    w12, [x15]                      // JOIN_WAIT = 1 (release)
        .else
        swpal   w12, w12, [x15]
        .endif
        dmb     ish
        ldar    x12, [x11]
        cmp     x12, x6
        b.eq    5f
        mov     x0, x16
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w5
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     x8, #SYS_futex
        svc     #0
5:
        stlr    wzr, [x15]                      // JOIN_WAIT = 0
        b       2b
9:
        ret
        .size tp_wait_rows, . - tp_wait_rows

// CASAL64 old, new, addr, tmp, wtmp: compare-and-swap [addr] old -> new
// (acquire + release); afterwards old = the value that was there (= old on
// success).
.macro  CASAL64 old, new, addr, tmp, wtmp
        .ifdef A64_PORTABLE
.Lcas_r\@:
        ldaxr   \tmp, [\addr]
        cmp     \tmp, \old
        b.ne    .Lcas_f\@
        stlxr   \wtmp, \new, [\addr]
        cbnz    \wtmp, .Lcas_r\@
.Lcas_f\@:
        mov     \old, \tmp
        .else
        casal   \old, \new, [\addr]
        .endif
.endm

        .if A64_POOL
// ----------------------------------------------------------------------------
// uint64 tp_work(x0 = tid, w1 = generation G, x2 = mode)   (A64_POOL)
// Thread tid's part of job G. Mode 0: its own range in A64_NCH chunks, then
// what is left in the ranges of the next A64_STEAL_WIN - 1 threads; mode 1
// (the caller, waiting long): what is left in every other range. Returns
// the rows (items) it ran. A range's word (tp_rng[r]: G << 32 | next, +8
// G << 32 | end, +16 chunk) is set up for G by whoever looks at it first
// (its owner at the start of its part, even when empty, so that the others
// skip it with one look). AAPCS64.
// x19 = &tp_ctl, w20 = G, x21 = tid, x22 = N, x23 = M, x24 = rows run,
// x25 = mode, x26 = range looked at, x27 = ranges left to look at,
// x28 = smallest chunk; [sp + 96 / 104 / 112] the range's start, end, chunk;
// [sp + 128] M in rows, [sp + 136] log2 rows per unit. Ranges and chunks
// are in units: a matmul's unit is 4 rows, the row group of the interleaved
// copies (q8il.inc, q4il.inc), whose kernels read a group whole for any of
// its rows: with ranges and chunks cut inside groups, two threads read the
// groups at their edges (Qwen3-0.6B on 48 threads: chunks of 5 rows read
// most groups twice). Attention items are their own unit.
// ----------------------------------------------------------------------------
        .equ    WK_FRAME, 144
        .type tp_work, %function
tp_work:
        stp     x29, x30, [sp, #-WK_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x19, tp_ctl
        mov     w20, w1
        mov     x21, x0
        mov     x25, x2
        mov     x24, #0
        add     x9, x19, #CTL_DGEN
        ldar    w9, [x9]                        // still job G's descriptor?
        cmp     w9, w20
        b.ne    .Lwk_out
        ldr     x22, [x19, #CTL_N]
        ldr     x23, [x19, #CTL_M]
        str     x23, [sp, #128]                 // M rows
        mov     x28, #1                         // chunk floor: 1 unit, or
        mov     x10, #0                         // A64_MM_CHUNK_MIN rows of a
        ldr     x9, [x19, #CTL_K]               // batched matmul (prompt chunk:
        cbz     x9, 1f                          // its kernel tiles rows)
        mov     x10, #A64_MM_UNIT_SHIFT
        add     x23, x23, #((1 << A64_MM_UNIT_SHIFT) - 1)
        lsr     x23, x23, #A64_MM_UNIT_SHIFT    // M in units
        adrp    x9, q8b_n
        ldr     x9, [x9, :lo12:q8b_n]
        cbz     x9, 1f
        mov     x28, #((A64_MM_CHUNK_MIN + (1 << A64_MM_UNIT_SHIFT) - 1) >> A64_MM_UNIT_SHIFT)
1:
        str     x10, [sp, #136]
        mov     x26, x21                        // cursor: own range
        sub     x27, x22, #1                    // mode 1: every other range
        cbnz    x25, .Lwk_steal
        mov     x9, #(A64_STEAL_WIN - 1)
        cmp     x27, x9
        csel    x27, x9, x27, hi
        mov     x0, x21
        bl      .Lwk_bounds
        stp     x1, x2, [sp, #96]
        str     x3, [sp, #112]
        mov     x0, x21
        bl      tpc_init
        cmp     x0, #2
        b.eq    .Lwk_out
.Lwk_own:
        mov     x0, x21
        ldp     x1, x2, [sp, #96]
        ldr     x3, [sp, #112]
        bl      tpc_claim
        cbnz    x0, .Lwk_own_end
        bl      .Lwk_run
        b       .Lwk_own
.Lwk_own_end:
        cmp     x0, #2
        b.eq    .Lwk_out
.Lwk_steal:
        subs    x27, x27, #1
        b.lt    .Lwk_out
        add     x26, x26, #1
        cmp     x26, x22
        csel    x26, xzr, x26, hs
        // one look: a range set up for G and used up is skipped
        ADDR    x9, tp_rng
        add     x9, x9, x26, lsl #RNG_SHIFT
        ldr     x10, [x9]
        lsr     x11, x10, #32
        sub     w11, w11, w20
        cmp     w11, #0
        b.gt    .Lwk_out                        // a later job's: G is over
        b.lt    .Lwk_sb                         // not set up yet: its bounds
        add     x12, x9, #8
        ldar    x11, [x12]                      // G << 32 | end (stored last)
        lsr     x12, x11, #32
        cmp     w12, w20
        b.ne    .Lwk_sb
        mov     w2, w11                         // end
        cmp     w10, w2
        b.hs    .Lwk_steal                      // used up
        mov     x1, #0
        ldr     x3, [x9, #16]
        cmp     x3, #1
        csinc   x3, x3, xzr, hs                 // chunk >= 1
        b       .Lwk_sc
.Lwk_sb:
        mov     x0, x26
        bl      .Lwk_bounds
.Lwk_sc:
        stp     x1, x2, [sp, #96]
        str     x3, [sp, #112]
.Lwk_sl:
        mov     x0, x26
        ldp     x1, x2, [sp, #96]
        ldr     x3, [sp, #112]
        bl      tpc_claim
        cmp     x0, #1
        b.eq    .Lwk_steal
        b.hi    .Lwk_out
        bl      .Lwk_run
        b       .Lwk_sl
.Lwk_out:
        mov     x0, x24
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #WK_FRAME
        ret

// units [x1, x2) of the job: rows [x1 << s, min(x2 << s, M)) or items; x24
// += them (called with bl from tp_work, on its frame: the return address is
// kept at [sp + 120])
.Lwk_run:
        str     x30, [sp, #120]
        ldr     x9, [sp, #136]
        lsl     x1, x1, x9
        lsl     x2, x2, x9
        ldr     x9, [sp, #128]
        cmp     x2, x9
        csel    x2, x9, x2, hi
        sub     x9, x2, x1
        add     x24, x24, x9
        mov     x4, x1
        mov     x5, x2
        ldr     x0, [x19, #CTL_W]               // after tpc_claim's check
        ldr     x1, [x19, #CTL_X]
        ldr     x2, [x19, #CTL_OUT]
        ldr     x3, [x19, #CTL_K]
        cbz     x3, 1f
        bl      matmul_q8_0_range
        b       2f
1:
        mov     x3, x4                          // h0
        mov     x4, x5                          // h1
        bl      gqa_attn_range
2:
        ldr     x30, [sp, #120]
        ret

// x0 = range r -> x1 = ceil(r*M / N), x2 = ceil((r+1)*M / N), x3 = its
// chunk, max(x28, ceil(len / A64_NCH)). Leaf: x9, x10.
.Lwk_bounds:
        sub     x9, x22, #1
        mul     x10, x0, x23
        add     x10, x10, x9
        udiv    x1, x10, x22
        add     x10, x0, #1
        mul     x10, x10, x23
        add     x10, x10, x9
        udiv    x2, x10, x22
        sub     x3, x2, x1
        add     x3, x3, #(A64_NCH - 1)
        mov     x10, #A64_NCH
        udiv    x3, x3, x10
        cmp     x3, x28
        csel    x3, x28, x3, lo
        ret
        .size tp_work, . - tp_work

// tpc_init(x0 = range, x1 / x2 / x3 = start, end, chunk; w20 = G): the
// range's word for G unless it is set up already. x0 = 0, or 2 when the
// word is a later job's. Leaf: x9-x17.
        .type tpc_init, %function
tpc_init:
        ADDR    x9, tp_rng
        add     x9, x9, x0, lsl #RNG_SHIFT
        ldr     x10, [x9]
1:
        lsr     x11, x10, #32
        sub     w11, w11, w20
        cmp     w11, #0
        b.gt    8f
        b.eq    7f
        orr     x14, x1, x20, lsl #32
        mov     x15, x10
        CASAL64 x15, x14, x9, x16, w17
        cmp     x15, x10
        mov     x10, x15
        b.ne    1b
        str     x3, [x9, #16]
        orr     x11, x2, x20, lsl #32
        add     x12, x9, #8
        stlr    x11, [x12]                      // end last: the one look reads it with ldar
7:
        mov     x0, #0
        ret
8:
        mov     x0, #2
        ret
        .size tpc_init, . - tpc_init

// tpc_claim(x0 = range, x1 / x2 / x3 = start, end, chunk; w20 = G, x19 =
// &tp_ctl): the range's next chunk, setting the range up for G if nobody
// has. x0 = 0: rows [x1, x2); 1: nothing left; 2: a later job's word, or
// the descriptor is no longer G's (G is over). Leaf: x9-x17.
        .type tpc_claim, %function
tpc_claim:
        cmp     x1, x2
        b.hs    6f
        ADDR    x9, tp_rng
        add     x9, x9, x0, lsl #RNG_SHIFT
        ldr     x10, [x9]
1:
        lsr     x11, x10, #32
        sub     w11, w11, w20
        cmp     w11, #0
        b.gt    8f
        b.lt    5f
        mov     w12, w10                        // next
        cmp     x12, x2
        b.hs    6f
        add     x13, x12, x3
        cmp     x13, x2
        csel    x13, x2, x13, hi
        orr     x14, x13, x20, lsl #32
        mov     x15, x10
        CASAL64 x15, x14, x9, x16, w17
        cmp     x15, x10
        mov     x10, x15
        b.ne    1b
        // the bounds came from fields read before the claim: G's only if the
        // descriptor is still G's after it (the caller writes G + DGEN_BUSY
        // before it changes a field); ldar: the fields read after this are G's
        dmb     ishld
        add     x11, x19, #CTL_DGEN
        ldar    w11, [x11]
        cmp     w11, w20
        b.ne    8f
        mov     x1, x12
        mov     x2, x13
        mov     x0, #0
        ret
5:
        orr     x14, x1, x20, lsl #32           // set it up for G
        mov     x15, x10
        CASAL64 x15, x14, x9, x16, w17
        cmp     x15, x10
        mov     x10, x15
        b.ne    1b
        str     x3, [x9, #16]
        orr     x11, x2, x20, lsl #32
        add     x12, x9, #8
        stlr    x11, [x12]
        mov     x10, x14
        b       1b
6:
        mov     x0, #1
        ret
8:
        mov     x0, #2
        ret
        .size tpc_claim, . - tpc_claim

// ----------------------------------------------------------------------------
// tp_wait_pool(w0 = G, x1 = N, x2 = M, x3 = rows the caller ran, x4 = time
// (cntvct) after which the caller takes leftovers)   (A64_POOL; main thread)
// Return when the rows reported for G in tp_done_arr[1 .. N-1] (rows << 32 |
// G, a slot counted once) and the caller's add up to M. Plain loads, so the
// slots' misses overlap; dmb ishld once they add up (acquire). Bounded spin,
// then the futex sleep path of tp_wait_rows. AAPCS64.
// w19 = G, x20 = N, x21 = M, x22 = rows, x23 = slots counted (a bit per
// tid), x24 = leftover time (0: taken), x25 = &tp_done_arr, x26 = spin
// deadline, w27 = spin cap, x28 = &tp_join
// ----------------------------------------------------------------------------
        .type tp_wait_pool, %function
tp_wait_pool:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     w19, w0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, #0
        mov     x24, x4
        ADDR    x25, tp_done_arr
        ADDR    x28, tp_join
.Lwp_start:
        DBG_ST  xzr, ST_M_JSPIN, x9, x10
        ADDR    x9, tp_ctl
        ldr     x9, [x9, #CTL_JOIN_TICKS]
        mrs     x26, cntvct_el0
        add     x26, x26, x9                    // spin deadline
        SPIN_CAP w27
.Lwp_scan:
        bl      .Lwp_sum
        cmp     x22, x21
        b.hs    .Lwp_done
        cbz     x24, 2f
        mrs     x9, cntvct_el0
        cmp     x9, x24
        b.lo    2f
        mov     x24, #0                         // leftovers, once
        mov     x0, #0
        mov     w1, w19
        mov     x2, #1
        bl      tp_work
        add     x22, x22, x0
        b       .Lwp_scan
2:
        cbz     w27, 4f
        isb
        sub     w27, w27, #1
        mrs     x9, cntvct_el0
        cmp     x9, x26
        b.lo    .Lwp_scan
4:
        .if A64_JOIN_SLEEP == 0
        b       .Lwp_start
        .endif
        DBG_ST  xzr, ST_M_JSLEEP, x9, x10
        ldar    w5, [x28]                       // v = JOIN_WORD (before the flag)
        add     x15, x28, #JOIN_WAIT
        mov     w12, #1
        .ifdef A64_PORTABLE
        stlr    w12, [x15]
        .else
        swpal   w12, w12, [x15]
        .endif
        dmb     ish
        str     x5, [sp, #-16]!
        bl      .Lwp_sum
        ldr     x5, [sp], #16
        cmp     x22, x21
        b.hs    5f
        mov     x0, x28
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w5
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     x8, #SYS_futex
        svc     #0
5:
        add     x15, x28, #JOIN_WAIT
        stlr    wzr, [x15]                      // JOIN_WAIT = 0
        b       .Lwp_start
.Lwp_done:
        dmb     ishld                           // acquire: the slots' rows
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret

// one pass over the slots not counted yet: x22 += rows of those that hold
// G, their bits into x23. Leaf: x9-x13.
.Lwp_sum:
        mov     x9, #1
1:
        cmp     x9, x20
        b.hs    3f
        lsr     x10, x23, x9
        tbnz    x10, #0, 2f
        lsl     x11, x9, #DONE_SHIFT
        ldr     x12, [x25, x11]
        cmp     w12, w19
        b.ne    2f
        add     x22, x22, x12, lsr #32
        mov     x13, #1
        lsl     x13, x13, x9
        orr     x23, x23, x13
2:
        add     x9, x9, #1
        b       1b
3:
        ret
        .size tp_wait_pool, . - tp_wait_pool
        .endif

        .if A64_TP_PROF
// tp_prof_print: "prof hz H" then per kind (0 matmul, 1 attention, 2
// batched) "prof kind k jobs J rows R main T1 wait T2" (ticks summed) and
// per worker "prof tid t jobs J lat L work W".
        .type tp_prof_print, %function
tp_prof_print:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x0, #2
        ADDR    x1, s_pf_hz
        bl      write_cstr
        mov     x0, #2
        mrs     x1, cntfrq_el0
        bl      write_u64
        mov     x19, #0
1:
        cmp     x19, #3
        b.hs    2f
        ADDR    x20, tp_profm
        add     x20, x20, x19, lsl #6
        mov     x0, #2
        ADDR    x1, s_pf_kind
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_u64
        mov     x0, #2
        ADDR    x1, s_pf_jobs
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20]
        bl      write_u64
        mov     x0, #2
        ADDR    x1, s_pf_rows
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #24]
        bl      write_u64
        mov     x0, #2
        ADDR    x1, s_pf_main
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #8]
        bl      write_u64
        mov     x0, #2
        ADDR    x1, s_pf_wait
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #16]
        bl      write_u64
        add     x19, x19, #1
        b       1b
2:
        ADDR    x9, tp_ctl
        ldr     x21, [x9, #CTL_N]
        mov     x19, #1
3:
        cmp     x19, x21
        b.hs    4f
        ADDR    x20, tp_prof
        add     x20, x20, x19, lsl #7
        mov     x0, #2
        ADDR    x1, s_pf_tid
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_u64
        mov     x0, #2
        ADDR    x1, s_pf_jobs
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #16]
        bl      write_u64
        mov     x0, #2
        ADDR    x1, s_pf_lat
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20]
        bl      write_u64
        mov     x0, #2
        ADDR    x1, s_pf_work
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #8]
        bl      write_u64
        add     x19, x19, #1
        b       3b
4:
        mov     x0, #2
        ADDR    x1, s_pf_nl
        bl      write_cstr
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size tp_prof_print, . - tp_prof_print
        .section .rodata
s_pf_hz:   .asciz "prof hz "
s_pf_kind: .asciz "\nprof kind "
s_pf_jobs: .asciz " jobs "
s_pf_rows: .asciz " rows "
s_pf_main: .asciz " main "
s_pf_wait: .asciz " wait "
s_pf_tid:  .asciz "\nprof tid "
s_pf_lat:  .asciz " lat "
s_pf_work: .asciz " work "
s_pf_nl:   .asciz "\n"
        .text
        .endif


// ----------------------------------------------------------------------------
// void tp_shutdown(void)
// ----------------------------------------------------------------------------
        .type tp_shutdown, %function
tp_shutdown:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]

        .if A64_TP_PROF
        bl      tp_prof_print
        .endif
        ADDR    x19, tp_ctl
        ldr     x20, [x19, #CTL_N]
        cmp     x20, #1
        b.le    .Lts_ret

        ldr     w10, [x19, #CTL_GEN]            // main is the only writer of gen
        add     w21, w10, #1                    // shutdown generation G_s
        mov     x9, #1
        orr     x9, x21, x9, lsl #32            // (1 << 32) | G_s (x21 zero-extended)
        str     x9, [x19, #CTL_STOP]            // plain; published by the LDADDAL
        mov     w9, #1
        .ifdef A64_PORTABLE
.Lport_shutdown_gen:
        ldaxr   w10, [x19]
        add     w11, w10, w9
        stlxr   w12, w11, [x19]
        cbnz    w12, .Lport_shutdown_gen
        .else
        ldaddal w9, w10, [x19]                  // generation++ -> G_s (release + acquire)
        .endif
        dmb     ish                             // (wake is unconditional; kept for symmetry)
        mov     x0, x19
        FUTEX_WAKE_ALL_X0

        // Join: every worker stores the shutdown generation to its slot just
        // before SYS_exit (A64 addition: x86 does not wait).
        mov     w0, w21
        mov     x1, x20
        bl      tp_join_all

        // No worker touches its stack any more: unmap them.
        mov     x22, #1
5:
        cmp     x22, x20
        b.hs    6f
        ADDR    x9, tp_stacks
        ldr     x0, [x9, x22, lsl #3]
        str     xzr, [x9, x22, lsl #3]
        cbz     x0, 7f
        mov     x1, #WORKER_STACK_SIZE
        bl      sys_munmap
7:
        add     x22, x22, #1
        b       5b
6:
        mov     x9, #1                          // later tp_* calls run single-threaded
        str     x9, [x19, #CTL_N]
.Lts_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size tp_shutdown, . - tp_shutdown

// ----------------------------------------------------------------------------
// void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M, uint64 K)
// ----------------------------------------------------------------------------
        .equ    DF_FRAME, 80

        .type tp_matmul_q8_0, %function
tp_matmul_q8_0:
        stp     x29, x30, [sp, #-DF_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0                         // W
        mov     x20, x1                         // x
        mov     x21, x2                         // out
        mov     x22, x3                         // M
        mov     x23, x4                         // K

        // Quantize x[0..K) to Q8_0 ONCE, on the caller, before any range runs
        // (x = 0: already done, by q8b_quant for a batched matmul)
        cbz     x1, 1f
        mov     x0, x1
        mov     x1, x4
        bl      quantize_x_q8_0
1:

        ADDR    x9, tp_ctl
        ldr     x24, [x9, #CTL_N]
        cmp     x24, #1
        b.gt    .Ldispatch

        // single thread: matmul_q8_0_range(W, x, out, K, 0, M)
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, x23
        mov     x4, #0
        mov     x5, x22
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #DF_FRAME
        b       matmul_q8_0_range               // tail call

// Common dispatch (frame DF_FRAME pushed by tp_matmul_q8_0 / tp_gqa_attn).
// x9 = &tp_ctl, x19 = W, x20 = x, x21 = out, x22 = M, x23 = K (0: attention),
// x24 = n_threads (> 1). Uses x25 = new generation.
.Ldispatch:
        .if A64_STATIC_PARTITION == 0
        // Dynamic: job G = gen + 1 (main is the only writer of gen).
        mov     x10, #CW_MAX_M
        cmp     x22, x10
        b.hs    .Ldisp_single                   // M too large for the claim word
        .if A64_POOL
        // Job G = gen + 1 (main is the only writer of gen and the descriptor).
        // CTL_DGEN: no job's (G + DGEN_BUSY) before the fields change, G once
        // they are G's: a thread that claimed a chunk checks it (tpc_claim),
        // so a thread late for an earlier job runs nothing of this one.
        DBG_ST  xzr, ST_M_PUBLISH, x10, x11
        ldr     w10, [x9, #CTL_GEN]
        add     w25, w10, #1                    // G (x25 zero-extended)
        mov     w11, #DGEN_BUSY
        add     w11, w11, w25
        str     w11, [x9, #CTL_DGEN]
        dmb     ishst                           // no job's, before any field changes
        str     x19, [x9, #CTL_W]
        str     x20, [x9, #CTL_X]
        str     x21, [x9, #CTL_OUT]
        str     x22, [x9, #CTL_M]
        str     x23, [x9, #CTL_K]
        str     w25, [x9, #CTL_DGEN]
        .if A64_TP_PROF
        mrs     x12, cntvct_el0
        ADDR    x13, tp_prof_pub
        str     x12, [x13]
        .endif
        mov     w10, #1
        .ifdef A64_PORTABLE
.Lport_publish_pool:
        ldaxr   w11, [x9]
        add     w12, w11, w10
        stlxr   w13, w12, [x9]
        cbnz    w13, .Lport_publish_pool
        .else
        ldaddal w10, w11, [x9]                  // publish G (release: fields, inputs)
        .endif
        dmb     ish                             // Dekker side B (worker sleep)
        ADDR    x10, tp_waiters
        ldr     w10, [x10]
        cbz     w10, 1f
        mov     x0, x9
        FUTEX_WAKE_ALL_X0
1:
        mrs     x26, cntvct_el0                 // the caller's own part, timed
        mov     x0, #0
        mov     w1, w25
        mov     x2, #0
        bl      tp_work
        mrs     x9, cntvct_el0
        sub     x10, x9, x26
        add     x4, x9, x10                     // leftovers after twice its time
        mrs     x10, cntfrq_el0
        add     x4, x4, x10, lsr #19            // + ~2 us
        mov     x3, x0                          // its rows
        .if A64_TP_PROF
        str     x9, [sp, #-16]!                 // its part done
        .endif
        mov     w0, w25
        mov     x1, x24
        mov     x2, x22
        bl      tp_wait_pool
        .if A64_TP_PROF
        ldr     x9, [sp], #16
        mrs     x10, cntvct_el0
        mov     x11, #0                         // kind: 0 matmul, 1 attention, 2 batched
        cbnz    x23, 0f
        mov     x11, #1
        b       1f
0:
        adrp    x12, q8b_n
        ldr     x12, [x12, :lo12:q8b_n]
        cbz     x12, 1f
        mov     x11, #2
1:
        ADDR    x12, tp_profm
        add     x12, x12, x11, lsl #6
        ldr     x13, [x12]
        add     x13, x13, #1
        str     x13, [x12]                      // jobs
        ADDR    x14, tp_prof_pub
        ldr     x14, [x14]
        sub     x15, x9, x14
        ldr     x13, [x12, #8]
        add     x13, x13, x15
        str     x13, [x12, #8]                  // publish to the caller's part done
        sub     x15, x10, x9
        ldr     x13, [x12, #16]
        add     x13, x13, x15
        str     x13, [x12, #16]                 // then to the job done
        ldr     x13, [x12, #24]
        add     x13, x13, x22
        str     x13, [x12, #24]                 // rows
        .endif
        DBG_ST  xzr, ST_M_IDLE, x9, x10
        b       .Ldisp_ret
        .endif
        DBG_ST  xzr, ST_M_PUBLISH, x10, x11
        ldr     w10, [x9, #CTL_GEN]
        add     w25, w10, #1                    // G (x25 zero-extended)
        str     x19, [x9, #CTL_W]
        str     x20, [x9, #CTL_X]
        str     x21, [x9, #CTL_OUT]
        str     x22, [x9, #CTL_M]
        str     x23, [x9, #CTL_K]
        ADDR    x11, tp_claim
        str     xzr, [x11, #CLAIM_DONE]
        and     x12, x25, #CW_TAG_MASK
        lsl     x12, x12, #CW_TAG_SHIFT
        orr     x12, x12, x22, lsl #CW_M_SHIFT  // next = 0
        cbnz    x23, 1f
        orr     x12, x12, #(1 << CW_TYPE_BIT)   // attention job
1:
        // Release: fields, CLAIM_DONE = 0 and every input write (q8_xq/q8_xs,
        // KV rows, buf_q) are ordered before the new claim word.
        stlr    x12, [x11]                      // CLAIM_WORD (offset 0)
        mov     w10, #1
        .ifdef A64_PORTABLE
.Lport_publish_workers:
        ldaxr   w11, [x9]
        add     w12, w11, w10
        stlxr   w13, w12, [x9]
        cbnz    w13, .Lport_publish_workers
        .else
        ldaddal w10, w11, [x9]                  // publish G to the workers (release)
        .endif
        dmb     ish                             // Dekker side B (worker sleep)
        ADDR    x10, tp_waiters
        ldr     w10, [x10]
        cbz     w10, 2f
        mov     x0, x9
        FUTEX_WAKE_ALL_X0
2:
        mov     w0, w25
        mov     x1, #0                          // tid 0
        bl      tp_run_claims                   // main thread claims chunks too
        mov     x0, x22
        bl      tp_wait_rows                    // every claimed chunk completed
        DBG_ST  xzr, ST_M_IDLE, x9, x10
        b       .Ldisp_ret
.Ldisp_single:
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        cbz     x23, 3f
        mov     x3, x23
        mov     x4, #0
        mov     x5, x22
        bl      matmul_q8_0_range
        b       .Ldisp_ret
3:
        mov     x3, #0
        mov     x4, x22
        bl      gqa_attn_range
        b       .Ldisp_ret
        .else
        str     x19, [x9, #CTL_W]
        str     x20, [x9, #CTL_X]
        str     x21, [x9, #CTL_OUT]
        str     x22, [x9, #CTL_M]
        str     x23, [x9, #CTL_K]

        // Publish: generation++ with release (orders the field stores and all
        // earlier input writes -- q8_xq/q8_xs, KV rows, buf_q -- before it).
        mov     w10, #1
        .ifdef A64_PORTABLE
.Lport_publish_single:
        ldaxr   w11, [x9]
        add     w12, w11, w10
        stlxr   w13, w12, [x9]
        cbnz    w13, .Lport_publish_single
        .else
        ldaddal w10, w11, [x9]
        .endif
        add     w25, w11, #1                    // new generation

        // Dekker side B: generation RMW ; full barrier ; read waiters.
        dmb     ish
        ADDR    x10, tp_waiters
        ldr     w10, [x10]
        cbz     w10, 1f
        mov     x0, x9
        FUTEX_WAKE_ALL_X0
1:
        // Main thread = tid 0: rows/heads [0, ceil(M / N))
        add     x9, x22, x24
        sub     x9, x9, #1
        udiv    x9, x9, x24
        cbz     x9, .Ljoin
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        cbz     x23, 2f
        mov     x3, x23
        mov     x4, #0
        mov     x5, x9
        bl      matmul_q8_0_range
        b       .Ljoin
2:
        mov     x3, #0                          // h0
        mov     x4, x9                          // h1
        bl      gqa_attn_range

.Ljoin:
        // Wait for tid 1 .. n-1 to store the new generation (acquire each).
        mov     w0, w25
        mov     x1, x24
        bl      tp_join_all
        .endif
.Ldisp_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #DF_FRAME
        ret
        .size tp_matmul_q8_0, . - tp_matmul_q8_0

// ----------------------------------------------------------------------------
// void tp_gqa_attn(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                  uint64 n_heads)                 (K = 0 marks an attention job)
// ----------------------------------------------------------------------------
        .type tp_gqa_attn, %function
tp_gqa_attn:
        ADDR    x9, tp_ctl
        ldr     x10, [x9, #CTL_N]
        cmp     x10, #1
        b.le    1f
        stp     x29, x30, [sp, #-DF_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3                         // M = n_heads
        mov     x23, #0                         // K = 0 -> attention
        mov     x24, x10
        b       .Ldispatch
1:
        mov     x4, x3                          // h1 = n_heads
        mov     x3, #0                          // h0 = 0
        b       gqa_attn_range                  // tail call
        .size tp_gqa_attn, . - tp_gqa_attn

// ----------------------------------------------------------------------------
// uint64 tp_default_threads(void)
// The -t default (no -t, or -t 0) of main.s: one thread per usable CPU,
// min(DEFAULT_MAX_THREADS, tp_usable_cpus()), a cgroup CPU quota included.
// As x86 tp_auto_threads.
// ----------------------------------------------------------------------------
        .type tp_default_threads, %function
tp_default_threads:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      tp_usable_cpus
        cmp     x0, #DEFAULT_MAX_THREADS
        b.ls    1f
        mov     x0, #DEFAULT_MAX_THREADS
1:
        ldp     x29, x30, [sp], #16
        ret
        .size tp_default_threads, . - tp_default_threads

// ----------------------------------------------------------------------------
// uint64 tp_usable_cpus(void)    (main thread only; AAPCS64)
// min(CPUs in the affinity mask, cgroup CPU quota), >= 1, not clamped to
// MAX_THREADS. Quota files (tp_cgroup_cpus): cpu.max (cgroup v2: "max
// <period>" = no limit, "<quota> <period>" -> ceil(quota / period)) and
// cpu.cfs_quota_us with cpu.cfs_period_us (cgroup v1: -1 = no limit), at the
// mount root and in the process's own cgroup directory and each parent named
// by /proc/self/cgroup; the smallest limit of the readable ones, an
// unreadable or malformed file = no limit. The mount root is /sys/fs/cgroup
// unless tp_set_cgroup_root changed it. Affinity unreadable: 1 (as x86's
// sys_detect_cpus). tp_set_cpus(n > 0) replaces the whole result. Computed
// once, then cached.
// ----------------------------------------------------------------------------
        .type tp_usable_cpus, %function
tp_usable_cpus:
        ADDR    x9, tp_cpus_ovr
        ldr     x0, [x9]
        cbnz    x0, 9f
        ADDR    x9, tp_cpus_cache
        ldr     x0, [x9]
        cbnz    x0, 9f
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        bl      tp_affinity_cpus
        mov     x19, x0                         // 0 = unknown
        cbnz    x19, 2f
        mov     x19, #1                         // as x86 sys_detect_cpus
2:
        bl      tp_cgroup_cpus                  // 0 = no limit
        cbz     x0, 3f
        cmp     x0, x19
        csel    x19, x0, x19, lo
3:
        ADDR    x9, tp_cpus_cache
        str     x19, [x9]
        mov     x0, x19
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
9:
        ret
        .size tp_usable_cpus, . - tp_usable_cpus

// void tp_set_cpus(uint64 n)          test hook (--cpus): n > 0 replaces
// tp_usable_cpus(), 0 = computed. Call before tp_init.
        .type tp_set_cpus, %function
tp_set_cpus:
        ADDR    x9, tp_cpus_ovr
        str     x0, [x9]
        ret
        .size tp_set_cpus, . - tp_set_cpus

// void tp_set_cgroup_root(const char *dir)   test hook (--cgroup-root):
// read the quota files under dir instead of /sys/fs/cgroup (0 = default).
        .type tp_set_cgroup_root, %function
tp_set_cgroup_root:
        ADDR    x9, tp_cg_root
        str     x0, [x9]
        ADDR    x9, tp_cpus_cache
        str     xzr, [x9]
        ret
        .size tp_set_cgroup_root, . - tp_set_cgroup_root

// void tp_set_proc_cgroup(const char *path)  test hook (--proc-cgroup):
// read the cgroup membership from path instead of /proc/self/cgroup (0 =
// default).
        .type tp_set_proc_cgroup, %function
tp_set_proc_cgroup:
        ADDR    x9, tp_proc_cg
        str     x0, [x9]
        ADDR    x9, tp_cpus_cache
        str     xzr, [x9]
        ret
        .size tp_set_proc_cgroup, . - tp_set_proc_cgroup

// (x0, x1) tp_get_spin_us(void)       worker / join spin budgets (us) chosen
// by the last tp_init, for test drivers
        .type tp_get_spin_us, %function
tp_get_spin_us:
        ADDR    x9, tp_spin_us
        ldp     x0, x1, [x9]
        ret
        .size tp_get_spin_us, . - tp_get_spin_us

// uint64 tp_affinity_cpus(void): popcount of sched_getaffinity, 0 on failure.
// Clobbers x0-x5, x8, v0.
        .type tp_affinity_cpus, %function
tp_affinity_cpus:
        mov     x0, #0                          // pid 0 = calling thread
        mov     x1, #CPUSET_BYTES
        ADDR    x2, tp_cpuset
        mov     x8, #SYS_sched_getaffinity
        svc     #0                              // -> bytes written, or -errno
        mov     x3, #0                          // count
        cmp     x0, #0
        b.le    2f
        mov     x4, #0                          // byte index
1:
        cmp     x4, x0
        b.hs    2f
        ldr     b0, [x2, x4]
        cnt     v0.8b, v0.8b
        umov    w5, v0.b[0]
        add     x3, x3, x5
        add     x4, x4, #1
        b       1b
2:
        mov     x0, x3
        ret
        .size tp_affinity_cpus, . - tp_affinity_cpus

// uint64 tp_cgroup_cpus(void): CPU limit from the cgroup quota files
// (see tp_usable_cpus), 0 = no limit.
//   1. the mount root: <root>/cpu.max, <root>/cpu/... and <root>/cpu,cpuacct/...
//      (a container with its own cgroup namespace sees its limit here);
//   2. /proc/self/cgroup: the v2 line "0::<path>" -> <root><dir>/cpu.max and
//      the v1 line whose controller list holds "cpu" ->
//      <root>/cpu<dir>/cpu.cfs_*_us and <root>/cpu,cpuacct<dir>/cpu.cfs_*_us,
//      for <dir> = <path> and each parent up to (not including) "/".
// The smallest limit found wins.
        .type tp_cgroup_cpus, %function
tp_cgroup_cpus:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x21, #0                         // limit so far (0 = none)
        // 1. mount root
        mov     x1, #0
        mov     x2, #0
        bl      tp_cg_v2
        mov     x1, #0
        mov     x2, #0
        bl      tp_cg_v1_both
        // 2. /proc/self/cgroup, at most CG_PROC_BYTES - 1 bytes
        ADDR    x9, tp_proc_cg
        ldr     x0, [x9]
        cbnz    x0, 1f
        ADDR    x0, s_proc_cg
1:
        bl      sys_openat_ro
        tbnz    x0, #63, .Lcg_done
        mov     x19, x0                         // fd
        mov     x20, #0                         // bytes so far
2:
        mov     x0, x19
        ADDR    x1, tp_cg_proc
        add     x1, x1, x20
        mov     x2, #CG_PROC_BYTES - 1
        sub     x2, x2, x20
        cbz     x2, 3f
        mov     x8, #SYS_read
        svc     #0
        cmp     x0, #0
        b.le    3f
        add     x20, x20, x0
        b       2b
3:
        mov     x0, x19
        bl      sys_close
        ADDR    x0, tp_cg_proc
        strb    wzr, [x0, x20]
        bl      tp_cg_parse                     // x0, x1 = v2 path; x2, x3 = v1
        mov     x22, x2
        mov     x23, x3
        cbz     x0, 4f
        mov     x2, x1
        mov     x1, x0
        mov     x0, #0
        bl      tp_cg_walk
4:
        cbz     x22, .Lcg_done
        mov     x0, #1
        mov     x1, x22
        mov     x2, x23
        bl      tp_cg_walk
.Lcg_done:
        mov     x0, x21
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size tp_cgroup_cpus, . - tp_cgroup_cpus

// tp_cg_parse(x0 = NUL-terminated /proc/self/cgroup text) -> x0 = v2 path
// (0 = none), x1 = its length, x2 = v1 "cpu" path (0 = none), x3 = its
// length. Lines are "<id>:<controllers>:<path>"; an empty controller list is
// the v2 line, a comma-separated list holding "cpu" the v1 cpu line. Paths
// must start with '/'; the first match of each kind is kept. A line cut off
// by the read limit still names an ancestor (or a missing directory).
// Leaf, x4-x15 scratch.
tp_cg_parse:
        mov     x10, x0
        mov     x0, #0
        mov     x1, #0
        mov     x2, #0
        mov     x3, #0
.Lcgp_line:
        ldrb    w4, [x10]
        cbz     w4, .Lcgp_done
        mov     x11, x10
1:                                              // hierarchy id, up to ':'
        ldrb    w4, [x11]
        cbz     w4, .Lcgp_done
        cmp     w4, #'\n'
        b.eq    .Lcgp_next
        cmp     w4, #':'
        b.eq    2f
        add     x11, x11, #1
        b       1b
2:
        add     x11, x11, #1
        mov     x12, x11                        // controllers start
3:
        ldrb    w4, [x11]
        cbz     w4, .Lcgp_done
        cmp     w4, #'\n'
        b.eq    .Lcgp_next
        cmp     w4, #':'
        b.eq    4f
        add     x11, x11, #1
        b       3b
4:
        mov     x13, x11                        // controllers end
        add     x11, x11, #1
        mov     x14, x11                        // path start
5:
        ldrb    w4, [x11]
        cbz     w4, 6f
        cmp     w4, #'\n'
        b.eq    6f
        add     x11, x11, #1
        b       5b
6:
        sub     x15, x11, x14                   // path length
        cbz     x15, .Lcgp_next
        ldrb    w4, [x14]
        cmp     w4, #'/'
        b.ne    .Lcgp_next
        cmp     x12, x13
        b.ne    7f
        cbnz    x0, .Lcgp_next                  // v2 line
        mov     x0, x14
        mov     x1, x15
        b       .Lcgp_next
7:
        cbnz    x2, .Lcgp_next
        mov     x5, x12                         // token start
8:
        mov     x6, x5
9:
        cmp     x6, x13
        b.hs    10f
        ldrb    w4, [x6]
        cmp     w4, #','
        b.eq    10f
        add     x6, x6, #1
        b       9b
10:
        sub     x7, x6, x5
        cmp     x7, #3
        b.ne    11f
        ldrb    w4, [x5]
        cmp     w4, #'c'
        b.ne    11f
        ldrb    w4, [x5, #1]
        cmp     w4, #'p'
        b.ne    11f
        ldrb    w4, [x5, #2]
        cmp     w4, #'u'
        b.ne    11f
        mov     x2, x14
        mov     x3, x15
        b       .Lcgp_next
11:
        cmp     x6, x13
        b.hs    .Lcgp_next
        add     x5, x6, #1
        b       8b
.Lcgp_next:                                     // x11 at '\n' or NUL
        ldrb    w4, [x11]
        cbz     w4, .Lcgp_done
        add     x10, x11, #1
        b       .Lcgp_line
.Lcgp_done:
        ret

// tp_cg_walk(x0 = 0: v2 / 1: v1, x1 = path, x2 = length): quota files of
// <path> and each parent directory, stopping before "/" (the mount root is
// read separately).
tp_cg_walk:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x22, x2
1:
        cmp     x22, #1
        b.ls    9f
        mov     x1, x20
        mov     x2, x22
        cbnz    x19, 2f
        bl      tp_cg_v2
        b       3f
2:
        bl      tp_cg_v1_both
3:
        sub     x22, x22, #1                    // parent: up to the last '/'
4:
        ldrb    w0, [x20, x22]
        cmp     w0, #'/'
        b.eq    1b
        cbz     x22, 9f
        sub     x22, x22, #1
        b       4b
9:
        ldr     x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// tp_cg_v2(x1 = dir, x2 = length): <root><dir>/cpu.max, "<quota|max>
// <period>", into x21 (tp_cg_min).
tp_cg_v2:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x0, s_cg_none
        ADDR    x3, s_cg_v2
        bl      tp_cg_read
        cmp     x0, #0
        b.le    9f
        ADDR    x0, tp_cg_buf
        ldrb    w1, [x0]
        cmp     w1, #'m'                        // "max": no limit
        b.eq    9f
        bl      tp_cg_num
        cbz     x2, 9f
        mov     x19, x0                         // quota
        ldrb    w3, [x1]
        cmp     w3, #' '
        b.ne    9f
        add     x0, x1, #1
        bl      tp_cg_num
        cbz     x2, 9f
        mov     x1, x0                          // period
        mov     x0, x19
        bl      tp_cg_ceil
        bl      tp_cg_min
9:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// tp_cg_v1_both(x1 = dir, x2 = length): tp_cg_v1 under <root>/cpu and
// <root>/cpu,cpuacct.
tp_cg_v1_both:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x1
        mov     x20, x2
        ADDR    x0, s_cg_v1a
        bl      tp_cg_v1
        ADDR    x0, s_cg_v1b
        mov     x1, x19
        mov     x2, x20
        bl      tp_cg_v1
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// tp_cg_v1(x0 = controller dir, x1 = dir, x2 = length): cpu.cfs_quota_us
// (-1 = no limit) and cpu.cfs_period_us under <root><controller><dir>, into
// x21 (tp_cg_min).
tp_cg_v1:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x22, x23, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x22, x2
        ADDR    x3, s_cg_v1q
        bl      tp_cg_read
        cmp     x0, #0
        b.le    9f
        ADDR    x0, tp_cg_buf
        bl      tp_cg_num                       // "-1": no digits first
        cbz     x2, 9f
        mov     x23, x0
        mov     x0, x19
        mov     x1, x20
        mov     x2, x22
        ADDR    x3, s_cg_v1p
        bl      tp_cg_read
        cmp     x0, #0
        b.le    9f
        ADDR    x0, tp_cg_buf
        bl      tp_cg_num
        cbz     x2, 9f
        mov     x1, x0
        mov     x0, x23
        bl      tp_cg_ceil
        bl      tp_cg_min
9:
        ldp     x22, x23, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// x0 = ceil(x0 / x1), 0 if either is 0. Leaf.
tp_cg_ceil:
        cbz     x0, 1f
        cbz     x1, 2f
        add     x0, x0, x1
        sub     x0, x0, #1
        udiv    x0, x0, x1
1:
        ret
2:
        mov     x0, #0
        ret

// x21 = smaller non-zero of x21 and x0 (tp_cgroup_cpus only). Leaf.
tp_cg_min:
        cbz     x0, 1f
        cbz     x21, 2f
        cmp     x0, x21
        b.hs    1f
2:
        mov     x21, x0
1:
        ret

// tp_cg_num(x0 = s) -> x0 = value of the leading decimal digits, x1 = first
// non-digit, x2 = number of digits (0: not a number). Leaf, x3-x4 scratch.
tp_cg_num:
        mov     x1, x0
        mov     x0, #0
        mov     x2, #0
1:
        ldrb    w3, [x1]
        sub     w3, w3, #'0'
        cmp     w3, #9
        b.hi    2f
        mov     x4, #10
        madd    x0, x0, x4, x3
        add     x1, x1, #1
        add     x2, x2, #1
        cmp     x2, #19                         // beyond u64: not a number
        b.ls    1b
        mov     x2, #0
2:
        ret

// tp_cg_cat: append the C string x6 to tp_cg_path (x4) at index x5; x5 =
// CG_PATH_BYTES if it does not fit (the path is then dropped). Leaf, x7.
tp_cg_cat:
        ldrb    w7, [x6], #1
        cbz     w7, 2f
        cmp     x5, #CG_PATH_BYTES - 1          // room for the NUL
        b.hs    1f
        strb    w7, [x4, x5]
        add     x5, x5, #1
        b       tp_cg_cat
1:
        mov     x5, #CG_PATH_BYTES
2:
        ret

// ----------------------------------------------------------------------------
// uint64 mem_avail(void): bytes of memory this process can still use:
// MemAvailable of /proc/meminfo, and where the cgroup mount root (or
// --cgroup-root) has a limit, at most it less the usage (v2 memory.max and
// memory.current; v1 memory/memory.limit_in_bytes and usage_in_bytes, a
// limit of 2^62 or more being none; the usage less the inactive file pages
// of memory.stat, which the kernel can drop, as MemAvailable counts them).
// 0 = /proc/meminfo unreadable.
// ----------------------------------------------------------------------------
        .type mem_avail, %function
mem_avail:
        stp     x29, x30, [sp, #-320]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, #0
        ADDR    x0, s_meminfo
        bl      sys_openat_ro
        tbnz    x0, #63, 9f
        mov     x20, x0
        add     x1, sp, #48
        mov     x2, #255
        mov     x8, #SYS_read
        svc     #0
        mov     x21, x0
        mov     x0, x20
        bl      sys_close
        cmp     x21, #0
        b.le    9f
        add     x9, sp, #48
        strb    wzr, [x9, x21]
        // find "MemAvailable:"
        ADDR    x10, s_memavail
1:
        ldrb    w11, [x9]
        cbz     w11, 9f
        mov     x12, #0
2:
        ldrb    w13, [x10, x12]
        cbz     w13, 3f
        ldrb    w14, [x9, x12]
        cmp     w13, w14
        b.ne    4f
        add     x12, x12, #1
        b       2b
4:
        add     x9, x9, #1
        b       1b
3:
        add     x0, x9, x12
5:
        ldrb    w11, [x0]
        cmp     w11, #' '
        b.ne    6f
        add     x0, x0, #1
        b       5b
6:
        bl      parse_u64
        lsl     x19, x0, #10                    // kB -> bytes
        // cgroup v2, then v1
        ADDR    x0, s_cg_mmax
        ADDR    x1, s_cg_mcur
        ADDR    x2, s_cg_mstat
        ADDR    x3, s_cg_inact
        bl      .Lma_cg
        ADDR    x0, s_cg1_lim
        ADDR    x1, s_cg1_use
        ADDR    x2, s_cg1_stat
        ADDR    x3, s_cg1_inact
        bl      .Lma_cg
9:
        mov     x0, x19
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #320
        ret
        // x19 = min(x19, limit file x0 - (usage file x1 - inactive file pages: the
        // line x3 of stat file x2)) when the limit is a number below 2^62
.Lma_cg:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x1, x2, [sp, #16]
        str     x3, [sp, #32]
        mov     x1, #0
        mov     x2, #0
        ADDR    x3, s_mempty
        bl      tp_cg_read
        cmp     x0, #0
        b.le    8f
        ADDR    x0, tp_cg_buf
        ldrb    w9, [x0]
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    8f
        bl      parse_u64
        lsr     x9, x0, #62
        cbnz    x9, 8f
        str     x0, [sp, #40]                   // limit
        ldr     x0, [sp, #16]
        mov     x1, #0
        mov     x2, #0
        ADDR    x3, s_mempty
        bl      tp_cg_read
        mov     x9, #0
        cmp     x0, #0
        b.le    7f
        ADDR    x0, tp_cg_buf
        bl      parse_u64
        mov     x9, x0
7:
        str     x9, [sp, #48]                   // usage
        ldp     x0, x1, [sp, #24]               // stat file, key
        bl      .Lma_stat
        ldr     x9, [sp, #48]
        subs    x9, x9, x0
        csel    x9, xzr, x9, lo                 // usage less the inactive file pages
        ldr     x10, [sp, #40]
        subs    x10, x10, x9
        csel    x10, xzr, x10, lo
        cmp     x10, x19
        csel    x19, x10, x19, lo
8:
        ldp     x29, x30, [sp], #64
        ret
        // x0 = the number after the line x1 (a C string: "\n" name " ") of the
        // file x0 under the cgroup root, 0 if none; reads up to 4095 bytes
.Lma_stat:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        mov     x21, x1
        ADDR    x4, tp_cg_path
        mov     x5, #0
        mov     x20, x0
        ADDR    x9, tp_cg_root
        ldr     x6, [x9]
        cbnz    x6, 1f
        ADDR    x6, s_cg_root
1:
        bl      tp_cg_cat
        mov     x6, x20
        bl      tp_cg_cat
        mov     x20, #0
        cmp     x5, #CG_PATH_BYTES
        b.hs    9f
        strb    wzr, [x4, x5]
        mov     x0, x4
        bl      sys_openat_ro
        tbnz    x0, #63, 9f
        mov     x20, x0
        ADDR    x1, mem_stat_buf
        mov     x2, #4095
        mov     x8, #SYS_read
        svc     #0
        mov     x9, x0
        mov     x0, x20
        mov     x20, #0
        stp     x9, xzr, [sp, #-16]!
        bl      sys_close
        ldp     x9, xzr, [sp], #16
        cmp     x9, #0
        b.le    9f
        ADDR    x10, mem_stat_buf
        strb    wzr, [x10, x9]
2:
        ldrb    w11, [x10]
        cbz     w11, 9f
        mov     x12, #0
3:
        ldrb    w13, [x21, x12]
        cbz     w13, 4f
        ldrb    w14, [x10, x12]
        cmp     w13, w14
        b.ne    5f
        add     x12, x12, #1
        b       3b
5:
        add     x10, x10, #1
        b       2b
4:
        add     x0, x10, x12
        bl      parse_u64
        mov     x20, x0
9:
        mov     x0, x20
        ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size mem_avail, . - mem_avail

// int64 tp_cg_read(x0 = C string, x1 = dir, x2 = dir length, x3 = C string):
// read <root><x0><dir><x3> into tp_cg_buf (at most 63 bytes, NUL-terminated)
// -> bytes read, <= 0 if unreadable / empty / the path is too long.
tp_cg_read:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADDR    x4, tp_cg_path
        mov     x5, #0
        ADDR    x9, tp_cg_root
        ldr     x6, [x9]
        cbnz    x6, 1f
        ADDR    x6, s_cg_root
1:
        bl      tp_cg_cat
        mov     x6, x0
        bl      tp_cg_cat
        mov     x7, #0
2:
        cmp     x7, x2
        b.hs    4f
        cmp     x5, #CG_PATH_BYTES - 1
        b.hs    3f
        ldrb    w6, [x1, x7]
        strb    w6, [x4, x5]
        add     x5, x5, #1
        add     x7, x7, #1
        b       2b
3:
        mov     x5, #CG_PATH_BYTES
4:
        mov     x6, x3
        bl      tp_cg_cat
        cmp     x5, #CG_PATH_BYTES
        b.hs    8f
        strb    wzr, [x4, x5]
        mov     x0, x4
        bl      sys_openat_ro
        tbnz    x0, #63, 8f
        mov     x19, x0
        ADDR    x1, tp_cg_buf
        mov     x2, #63
        mov     x8, #SYS_read
        svc     #0
        mov     x20, x0
        mov     x0, x19
        bl      sys_close
        mov     x0, x20
        cmp     x0, #0
        b.le    9f
        ADDR    x9, tp_cg_buf
        strb    wzr, [x9, x0]
        b       9f
8:
        mov     x0, #-1
9:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .section .rodata
s_cg_root:  .asciz "/sys/fs/cgroup"
s_meminfo:      .asciz "/proc/meminfo"
s_memavail:     .asciz "MemAvailable:"
s_cg_mmax:      .asciz "/memory.max"
s_cg_mcur:      .asciz "/memory.current"
s_cg1_lim:      .asciz "/memory/memory.limit_in_bytes"
s_cg1_use:      .asciz "/memory/memory.usage_in_bytes"
s_mempty:       .asciz ""
s_cg_mstat:     .asciz "/memory.stat"
s_cg_inact:     .asciz "\ninactive_file "
s_cg1_stat:     .asciz "/memory/memory.stat"
s_cg1_inact:    .asciz "\ntotal_inactive_file "

s_proc_cg:  .asciz "/proc/self/cgroup"
s_cg_none:  .asciz ""
s_cg_v2:    .asciz "/cpu.max"
s_cg_v1a:   .asciz "/cpu"
s_cg_v1b:   .asciz "/cpu,cpuacct"
s_cg_v1q:   .asciz "/cpu.cfs_quota_us"
s_cg_v1p:   .asciz "/cpu.cfs_period_us"
        .text

// ----------------------------------------------------------------------------
// uint64 tp_get_nthreads(void)        (test drivers; main thread only)
// ----------------------------------------------------------------------------
        .type tp_get_nthreads, %function
tp_get_nthreads:
        ADDR    x9, tp_ctl
        ldr     x0, [x9, #CTL_N]
        ret
        .size tp_get_nthreads, . - tp_get_nthreads

// ----------------------------------------------------------------------------
// uint32 tp_get_gen(void)    generation of the last published job (main only)
// ----------------------------------------------------------------------------
        .type tp_get_gen, %function
tp_get_gen:
        ADDR    x9, tp_ctl
        ldr     w0, [x9, #CTL_GEN]
        ret
        .size tp_get_gen, . - tp_get_gen

// ============================================================================
// Diagnostics (own section: --gc-sections drops it from asm-llm). Callable
// from any thread (the stress driver's watchdog thread). Reads shared words
// with plain loads: a snapshot, not a consistent cut.
// ============================================================================
        .section .text.tpdbg, "ax", %progbits

// void tp_dbg_hex(int fd, uint64 v)      "0x" + 16 hex digits
        .type tp_dbg_hex, %function
tp_dbg_hex:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        mov     w9, #'0'
        strb    w9, [sp, #16]
        mov     w9, #'x'
        strb    w9, [sp, #17]
        mov     x10, #0
1:      lsr     x11, x1, #60
        cmp     x11, #10
        add     x12, x11, #'0'
        add     x13, x11, #('a' - 10)
        csel    x11, x12, x13, lo
        add     x12, sp, #18
        strb    w11, [x12, x10]
        lsl     x1, x1, #4
        add     x10, x10, #1
        cmp     x10, #16
        b.lo    1b
        add     x1, sp, #16
        mov     x2, #18
        bl      sys_write_all                   // w0 = fd
        ldp     x29, x30, [sp], #48
        ret
        .size tp_dbg_hex, . - tp_dbg_hex

.macro  DPUT sym
        mov     w0, w19
        ADDR    x1, \sym
        bl      write_cstr
.endm
.macro  DU64 reg
        mov     w0, w19
        mov     x1, \reg
        bl      write_u64
.endm
.macro  DHEX reg
        mov     w0, w19
        mov     x1, \reg
        bl      tp_dbg_hex
.endm

// void tp_dbg_dump(int fd)   whole pool state, several lines prefixed "[pool]"
        .type tp_dbg_dump, %function
tp_dbg_dump:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     w19, w0
        ADDR    x20, tp_ctl
        DPUT    d_gen
        ldr     w9, [x20, #CTL_GEN]
        DU64    x9
        DPUT    d_stop
        ldr     x9, [x20, #CTL_STOP]
        DHEX    x9
        DPUT    d_n
        ldr     x9, [x20, #CTL_N]
        DU64    x9
        DPUT    d_M
        ldr     x9, [x20, #CTL_M]
        DU64    x9
        DPUT    d_K
        ldr     x9, [x20, #CTL_K]
        DU64    x9
        DPUT    d_W
        ldr     x9, [x20, #CTL_W]
        DHEX    x9
        DPUT    d_out
        ldr     x9, [x20, #CTL_OUT]
        DHEX    x9
        DPUT    d_cw
        ADDR    x21, tp_claim
        ldr     x22, [x21, #CLAIM_WORD]
        DHEX    x22
        DPUT    d_tag
        lsr     x9, x22, #CW_TAG_SHIFT
        DU64    x9
        DPUT    d_type
        ubfx    x9, x22, #CW_TYPE_BIT, #1
        DU64    x9
        DPUT    d_cwM
        ubfx    x9, x22, #CW_M_SHIFT, #24
        DU64    x9
        DPUT    d_next
        and     x9, x22, #0xFFFFFF
        DU64    x9
        DPUT    d_done
        ldr     x9, [x21, #CLAIM_DONE]
        DU64    x9
        DPUT    d_waiters
        ADDR    x9, tp_waiters
        ldr     w9, [x9]
        DU64    x9
        DPUT    d_jword
        ADDR    x21, tp_join
        ldr     w9, [x21, #JOIN_WORD]
        DU64    x9
        DPUT    d_jwait
        ldr     w9, [x21, #JOIN_WAIT]
        DU64    x9
        DPUT    d_dbg
        mov     x9, #A64_TP_DEBUG
        DU64    x9
        DPUT    d_static
        mov     x9, #A64_STATIC_PARTITION
        DU64    x9
        DPUT    d_sleep
        mov     x9, #A64_WORKER_SLEEP
        DU64    x9
        DPUT    d_slash
        mov     x9, #A64_JOIN_SLEEP
        DU64    x9
        DPUT    d_nl
        // per thread
        ldr     x22, [x20, #CTL_N]
        cmp     x22, #MAX_THREADS
        b.ls    1f
        mov     x22, #MAX_THREADS
1:      mov     x23, #0
2:      cmp     x23, x22
        b.hs    9f
        DPUT    d_t
        DU64    x23
        .if A64_TP_DEBUG
        ADDR    x24, tp_dbg
        add     x24, x24, x23, lsl #6
        ldr     x21, [x24]                      // state word
        DPUT    d_state
        and     x9, x21, #0xFF
        cmp     x9, #ST_DONE_STATIC
        b.ls    3f
        mov     x9, #0
3:      ADDR    x10, d_names
        ldr     x1, [x10, x9, lsl #3]
        mov     w0, w19
        bl      write_cstr
        DPUT    d_lo
        ubfx    x9, x21, #8, #28
        DU64    x9
        DPUT    d_hi
        lsr     x9, x21, #36
        DU64    x9
        DPUT    d_lgen
        ldr     w9, [x24, #8]
        DU64    x9
        .endif
        DPUT    d_slot
        ADDR    x9, tp_done_arr
        lsl     x10, x23, #DONE_SHIFT
        ldr     w9, [x9, x10]
        DU64    x9
        DPUT    d_nl
        add     x23, x23, #1
        b       2b
9:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
        .size tp_dbg_dump, . - tp_dbg_dump

// uint64 tp_dbg_claims(int fd, uint32 gen, uint64 row)
// Print every claim-log entry whose tag == gen & 0x7FFF and lo <= row < hi as
// " claim{tid=T lo=L hi=H gen_at_claim=G}"; returns the number printed.
        .type tp_dbg_claims, %function
tp_dbg_claims:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     w19, w0
        mov     x24, #0                         // count
        .if A64_TP_DEBUG
        and     w20, w1, #CW_TAG_MASK
        mov     x21, x2
        ADDR    x22, tp_dbg_log
        mov     x23, #0
1:      cmp     x23, #DBG_LOG_N
        b.hs    9f
        add     x9, x22, x23, lsl #4
        ldr     w10, [x9, #4]                   // tid | tag << 16
        lsr     w11, w10, #16
        cmp     w11, w20
        b.ne    2f
        ldp     w11, w12, [x9, #8]              // lo, hi
        cmp     x21, x11
        b.lo    2f
        cmp     x21, x12
        b.hs    2f
        add     x24, x24, #1
        DPUT    c_tid
        add     x9, x22, x23, lsl #4
        ldrh    w9, [x9, #4]
        DU64    x9
        DPUT    c_lo
        add     x9, x22, x23, lsl #4
        ldr     w9, [x9, #8]
        DU64    x9
        DPUT    c_hi
        add     x9, x22, x23, lsl #4
        ldr     w9, [x9, #12]
        DU64    x9
        DPUT    c_gen
        add     x9, x22, x23, lsl #4
        ldr     w9, [x9]
        DU64    x9
        DPUT    c_end
2:      add     x23, x23, #1
        b       1b
        .else
        DPUT    c_nodbg
        .endif
9:      mov     x0, x24
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
        .size tp_dbg_claims, . - tp_dbg_claims

        .section .rodata
d_gen:    .asciz "[pool] gen="
d_stop:   .asciz " stop="
d_n:      .asciz " n="
d_M:      .asciz " ctl.M="
d_K:      .asciz " ctl.K="
d_W:      .asciz " ctl.W="
d_out:    .asciz " ctl.out="
d_cw:     .asciz "\n[pool] claim_word="
d_tag:    .asciz " tag="
d_type:   .asciz " attn="
d_cwM:    .asciz " M="
d_next:   .asciz " next="
d_done:   .asciz " done_rows="
d_waiters: .asciz "\n[pool] waiters="
d_jword:  .asciz " join_word="
d_jwait:  .asciz " join_wait="
d_dbg:    .asciz " debug="
d_static: .asciz " static="
d_sleep:  .asciz " worker_sleep/join_sleep="
d_slash:  .asciz "/"
d_nl:     .asciz "\n"
d_t:      .asciz "[pool] t"
d_state:  .asciz " state="
d_lo:     .asciz " lo="
d_hi:     .asciz " hi="
d_lgen:   .asciz " last_gen="
d_slot:   .asciz " done_slot="
c_tid:    .asciz " claim{tid="
c_lo:     .asciz " lo="
c_hi:     .asciz " hi="
c_gen:    .asciz " gen_at_claim="
c_end:    .asciz "}"
c_nodbg:  .asciz " (claim log needs A64_TP_DEBUG=1)"
n0:  .asciz "none"
n1:  .asciz "worker-spinning-for-job"
n2:  .asciz "worker-sleeping-on-gen-futex"
n3:  .asciz "claiming"
n4:  .asciz "computing"
n5:  .asciz "left-job"
n6:  .asciz "main-spinning-in-join"
n7:  .asciz "main-sleeping-in-join"
n8:  .asciz "exited"
n9:  .asciz "main-idle"
n10: .asciz "main-publishing"
n11: .asciz "static-done-slot-stored"
        .balign 8
d_names:
        .quad   n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11

        .section .rodata
        .balign 4
tp_spin_limit:
        .word   A64_SPIN_LIMIT

        .bss
        .balign 128
tp_ctl:
        .skip   128                     // gen, stop, n, W, x, out, M, K (one line)
tp_waiters:
        .skip   128                     // u32 sleeping-or-about-to-sleep workers (own line)
tp_join:
        .skip   128                     // u32 JOIN_WORD (futex), u32 JOIN_WAIT (own line)
tp_claim:
        .skip   128                     // u64 CLAIM_WORD, u64 CLAIM_DONE (own line)
tp_done_arr:
        .skip   MAX_THREADS * 128       // per worker, 128-byte stride: u32 generation
                                        // (A64_POOL: u64 rows << 32 | generation)
tp_rng:
        .skip   MAX_THREADS * 128       // A64_POOL: per range, G << 32 | next, G << 32 | end, chunk
        .if A64_TP_PROF
        .balign 128
tp_prof:
        .skip   MAX_THREADS * 128       // per worker: lat, work, jobs, start (ticks)
tp_profm:
        .skip   3 * 64                  // per kind: jobs, caller's part, wait, rows
tp_prof_pub:
        .skip   128                     // publish time of the last job
        .endif
tp_stacks:
        .skip   MAX_THREADS * 8         // mmap'd worker stack bases (0 = none)
tp_cpuset:
        .skip   CPUSET_BYTES
        .balign 8
tp_cpus_ovr:
        .skip   8                       // tp_set_cpus value (0 = none)
tp_cpus_cache:
        .skip   8                       // tp_usable_cpus result (0 = not yet)
tp_cg_root:
        .skip   8                       // tp_set_cgroup_root value (0 = default)
tp_proc_cg:
        .skip   8                       // tp_set_proc_cgroup value (0 = default)
tp_spin_us:
        .skip   16                      // u64 worker, u64 join spin budget (us)
tp_cg_path:
        .skip   CG_PATH_BYTES
tp_cg_buf:
        .skip   64
mem_stat_buf:                           // mem_avail: a cgroup memory.stat
        .skip   4096
tp_cg_proc:
        .skip   CG_PROC_BYTES
        .if A64_TP_DEBUG
        .balign 128
tp_dbg:
        .skip   MAX_THREADS * 64        // per tid: u64 state, u32 last gen
tp_dbg_logidx:
        .skip   128
tp_dbg_log:
        .skip   DBG_LOG_N * 16
        .endif
