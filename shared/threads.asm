; ============================================================================
; threads.asm — Zero-libc Linux clone() + futex() thread pool for matmul_q8_0
;
; Architecture:
;   - Spawns (n_threads - 1) workers via raw SYS_clone (CLONE_VM|CLONE_FS|
;     CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD) with private mmap stacks.
;   - Lock-free cache-line-isolated completion array (tp_done_arr[tid * 64]):
;     each worker signals completion with a plain TSO release store to its own
;     64-byte cache line — eliminating cross-CCX atomic contention on EPYC!
;     The dword after it is the generation the worker started (contention
;     latch, .yield_tid).
;   - Hybrid spin-then-futex wakeup with Dekker fence: zero kernel syscalls
;     during active generation, zero idle CPU burn when paused.
;   - FAST_Q8=1: rows / items claimed in chunks from a shared counter
;     (TP_SET_CHUNK); a 1-token matmul gives each thread a static share of
;     most of its rows first and hands out only the rest in claims;
;     FAST_Q8=0: deterministic 4-row-aligned static slices.
;     Rows are independent, so outputs are BIT-FOR-BIT identical across
;     1T..64T either way.
; ============================================================================

bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%define SPIN_LIMIT_FAST     200000
%define SPIN_LIMIT_CONTEND  128
%define WAIT_SPIN_FAST      8000
%define WAIT_SPIN_CONTEND   64
%define WAIT_SPIN_RETRY     32
%ifndef CONTEND_LATCH_YIELDS
%define CONTEND_LATCH_YIELDS 8      ; misses within CONTEND_WINDOW jobs that latch
%endif
%ifndef CONTEND_WINDOW
%define CONTEND_WINDOW      64
%endif
%ifndef CONTEND_RETRY_JOBS
%define CONTEND_RETRY_JOBS  16384   ; jobs after a latch before spinning is tried again
%endif
%define DEFAULT_MAX_THREADS MAX_THREADS ; the automatic -t: every usable CPU
%define PL_MAX_CPUS 1024          ; the 128-byte CPU mask of tp_plan
%define CG_PATH_BYTES       4096
%define CG_PROC_BYTES       4096

; Base paths of the cgroup CPU quota lookup (override with -D to test)
%ifndef CGROUP_ROOT
%define CGROUP_ROOT         "/sys/fs/cgroup"
%endif
%ifndef PROC_CGROUP
%define PROC_CGROUP         "/proc/self/cgroup"
%endif

extern sys_mmap_anon
extern g_q8v1_paired
extern sys_detect_cpus
extern sys_openat_ro
extern sys_close
extern parse_u64
extern write_cstr
extern write_u64
extern matmul_q8_0_range_any
extern matmul_q8_0_range_any_lone
extern q8b_n
%define TP_W_ALONE          5           ; share weights (tp_plan)
%define TP_W_PAIRED         3
%define TP_W_DOM            720720      ; divisible by 1 .. 16: per L3 domain
%if FAST_Q8
extern quantize_x_q8_0
extern g_wq4
%ifdef QWEN35
%ifndef BARE_METAL
extern q35_kf_prep
%endif
%endif
extern gqa_attn_range
%endif

section .text

global tp_init
global tp_shutdown
global tp_matmul_q8_0
global tp_n_threads                     ; read-only outside: threads in the pool (main --worker READY)
global tp_set_cpus
global tp_set_cgroup_root
global tp_set_proc_cgroup
global tp_set_sysfs_cpu                 ; test hooks of the thread placement
global tp_place_report
%if FAST_Q8
global tp_gqa_attn
%if FAST_Q8
global tp_chunk_align                   ; transformer_prefill: claims in whole token groups
%endif
global tp_run
%endif

%define TP_JOB_FN           1           ; tp_K of a tp_run job (a matmul has K >= 32)
%ifdef TP_PROF
; TP_PROF builds: per job, the time each thread spends from the publish to
; its done store, which thread is last, and the caller's wait (tp_prof_report)
%macro PROF_TSC 1                       ; %1 (64-bit, not rax/rdx) = rdtsc
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     %1, rax
%endmacro
%endif

%if FAST_Q8
; TP_SET_CHUNK (rbx = threads; tp_M, tp_K set): before a job is published,
; how the rows / items [0, M) are handed out (tp_static):
;   1  1-token matmuls, and 1-token attention on a pool whose threads do not
;      share cores: static shares by weight (tp_S = M). Thread t takes
;      [ceil(P[t]*S/W), ceil(P[t+1]*S/W)), P the prefix sums of the threads'
;      weights and W their total (tp_wpre, set by tp_plan). Decode is
;      memory-bound: a thread that shares its core with another of the
;      pool's threads gets 3 parts to a lone thread's 5 (it runs at about
;      0.6 of its speed), and each L3 domain (an AMD CCD, with its own link
;      to memory) gets an equal part of the rows whatever number of the
;      pool's threads it holds. Equal shares made every thread wait on the
;      slowest: 9 threads on 8 cores ran at 0.7 of 8.
;   2  1-token attention on a pool whose threads share cores (tp_shared): the
;      same shares of the first tp_S = M - M / 2^TP_ATAIL items, then claims
;      of ceil(T / N) of the rest (T = M - S), which the threads that finish
;      first take: an item's cost is not the weights' guess on a shared core.
;      (TP_TAIL > 0 builds: 1-token matmuls the same, with M / 2^TP_TAIL.)
;   0  claims: every thread (the caller too) claims [r0, r0 + tp_chunk) from
;      tp_next until it passes M, so a thread slowed down by an SMT sibling,
;      another process or an interrupt takes fewer chunks instead of holding
;      up the job. tp_run items: ceil(M / 4N), rounded up to a multiple of
;      tp_chunk_align when that is set (transformer_prefill's jobs that
;      quantize tokens, while 16-token tables are written); batched matmuls:
;      ceil(M / 4N), at most TP_CHUNK_BYTES / K rows (L2).
; Rows and items are independent and an attention head's chunks are merged
; in a fixed order (ga_combine), so the output does not depend on who runs
; what. Clobbers rax, rcx, rdx.
%define TP_CHUNK_BYTES      262144
%ifndef TP_TAIL
%define TP_TAIL             0
%endif
%ifndef TP_ATAIL
%define TP_ATAIL            2
%endif
; Adaptive shares, on pools whose threads share cores: tp_plan's weights are
; the start, and every TP_ADAPT_JOBS 1-token matmuls each thread's measured
; rows per cycle of its share sets its weight (moving 1/2^TP_ADAPT_SHIFT of
; the way, within [TP_WS / 8, TP_WS * 8]), so the threads finish together
; however much an SMT sibling slows a thread: 3:5 is a guess, and 9 threads on
; 8 cores ran below 8. Attention keeps tp_plan's weights (few items, so a
; share is a coarse step and its rate noisy); without SMT the plan's weights
; stand (c7a: adapting gained nothing, decode there is bandwidth-bound).
%define TP_WS_BITS          20
%define TP_WS               (1 << TP_WS_BITS)
%ifndef TP_ADAPT_JOBS
%define TP_ADAPT_JOBS       16
%endif
%ifndef TP_ADAPT_SHIFT
%define TP_ADAPT_SHIFT      2
%endif
; TP_SHARE_START tid / TP_SHARE_END tid: a thread's share [r14, r15) rows and
; its cycles, in its done slot (+16 rows, +8 cycles, +24 start). Clobber rax,
; rcx, rdx, r8.
%macro TP_SHARE_START 1
    mov     rcx, %1
    shl     rcx, 6
    lea     r8, [rel tp_done_arr]
    add     r8, rcx
    mov     rcx, r15
    sub     rcx, r14
    mov     [r8 + 16], rcx
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [r8 + 24], rax
%endmacro
%macro TP_SHARE_END 1
    mov     rcx, %1
    shl     rcx, 6
    lea     r8, [rel tp_done_arr]
    add     r8, rcx
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, [r8 + 24]
    mov     [r8 + 8], rax
%endmacro
; TP_SHARE_BASE: r10 = the job kind's prefix sums, r8 = their total (rax).
; Kinds: 0 1-token matmuls, 1 attention, 2 1-token matmuls of Q8_0 rows on a
; pool that caps them (tp_q8cap)
%macro TP_SHARE_BASE 0
    xor     eax, eax
    cmp     qword [rel tp_K], 0
    sete    al
    jz      %%kind
    cmp     dword [rel tp_q8cap], 0
    je      %%kind
    cmp     dword [rel g_wq4], 0
    jne     %%kind
    mov     eax, 2
%%kind:
    lea     r10, [rel tp_wsum2]
    mov     r8, [r10 + rax * 8]
    imul    rax, rax, (MAX_THREADS + 1) * 8
    lea     r10, [rel tp_wpre2]
    add     r10, rax
%endmacro
%macro TP_SET_CHUNK 0
    mov     rax, [rel tp_M]
    mov     [rel tp_S], rax
    mov     qword [rel tp_next], 0
    mov     rcx, [rel tp_K]
    test    rcx, rcx
    jz      %%attn
    cmp     rcx, TP_JOB_FN
    jbe     %%items                     ; tp_run (1)
    cmp     qword [rel q8b_n], 0
    jne     %%items
%if TP_TAIL
    mov     rdx, rax
    shr     rdx, TP_TAIL
    jmp     %%share
%else
    mov     dword [rel tp_static], 1
    jmp     %%done
%endif
%%attn:
    cmp     dword [rel tp_shared], 0
    jne     %%atail
    mov     dword [rel tp_static], 1
    jmp     %%done
%%atail:
    mov     rdx, rax
    shr     rdx, TP_ATAIL               ; T
%%share:
    sub     rax, rdx
    mov     [rel tp_S], rax
    mov     [rel tp_next], rax
    lea     rax, [rdx + rbx - 1]
    xor     edx, edx
    div     rbx                         ; ceil(T / N)
    test    rax, rax
    jnz     %%tail
    mov     eax, 1
%%tail:
    mov     [rel tp_chunk], rax
    mov     dword [rel tp_static], 2
    jmp     %%done
%%items:
    lea     rcx, [rbx * 4]
    lea     rax, [rax + rcx - 1]
    xor     edx, edx
    div     rcx                         ; ceil(M / 4N)
    test    rax, rax
    jnz     %%cap
    mov     eax, 1
%%cap:
    mov     rcx, [rel tp_K]
    cmp     rcx, TP_JOB_FN
    jbe     %%set
    push    rax
    mov     eax, TP_CHUNK_BYTES
    xor     edx, edx
    div     rcx                         ; rows of about TP_CHUNK_BYTES
    mov     rcx, rax
    pop     rax
    test    rcx, rcx
    jz      %%set
    cmp     rax, rcx
    cmova   rax, rcx
%%set:
    cmp     qword [rel tp_K], TP_JOB_FN
    jne     %%store
    mov     rcx, [rel tp_chunk_align]   ; tp_run items in whole groups of this
    test    rcx, rcx                    ; many (a power of 2), when set
    jz      %%store
    lea     rax, [rax + rcx - 1]
    neg     rcx
    and     rax, rcx
%%store:
    mov     [rel tp_chunk], rax
    mov     dword [rel tp_static], 0
%%done:
%endmacro
%endif

; ----------------------------------------------------------------------------
; uint64 tp_init(uint64 n_threads)
; rdi = requested total thread count (0 = auto; clamped to [1, MAX_THREADS])
; Returns actual thread count in rax.
; avail_cpus = min(sys_detect_cpus(), cgroup CPU quota (tp_cgroup_cpus)), or
; the tp_set_cpus value if one was given (test hook --cpus). The automatic
; count is tp_auto_threads(avail_cpus).
; ----------------------------------------------------------------------------
tp_init:
    push    rbx
    push    r12
    push    r13

    mov     r12, rdi                    ; save requested n_threads (0 = auto)
    mov     r13, [rel tp_cpus_ovr]
    test    r13, r13
    jnz     .have_avail
    call    sys_detect_cpus
    mov     r13, rax                    ; avail_cpus
    ; Cap avail_cpus by the cgroup CPU quota (docker --cpus, k8s limits), for
    ; the automatic count and for the spin budgets of an explicit -t
    call    tp_cgroup_cpus              ; 0 = no limit
    test    rax, rax
    jz      .have_avail
    cmp     rax, r13
    jae     .have_avail
    mov     r13, rax
.have_avail:

    test    r12, r12
    jnz     .chk_min
    ; Auto default: one thread per usable CPU, at most 32
    mov     rdi, r13
    call    tp_auto_threads
    mov     rdi, rax
    jmp     .chk_max

.chk_min:
    mov     rdi, r12
    cmp     rdi, 1
    jge     .chk_max
    mov     rdi, 1
.chk_max:
    cmp     rdi, MAX_THREADS
    jle     .store_n
    mov     rdi, MAX_THREADS
.store_n:
    call    tp_plan
    mov     rdi, rax                    ; the pool's threads (tp_plan)
    mov     [rel tp_n_threads], rdi
    mov     eax, [rel tp_shared]
    mov     [rel g_q8v1_paired], eax    ; matmul_q8_0_range: AVX2 rows on SMT pairs
    mov     dword [rel tp_gen], 0
    mov     dword [rel tp_stop], 0
    mov     dword [rel tp_waiters], 0
    mov     dword [rel tp_yields], 0
    mov     dword [rel tp_ywin], 0
    mov     dword [rel tp_latched], 0

    ; Clear per-worker completion slots
    lea     rax, [rel tp_done_arr]
    xor     ecx, ecx
.clr_lp:
    cmp     rcx, MAX_THREADS
    jae     .clr_done
    mov     rdx, rcx
    shl     rdx, 6                      ; tid * 64 bytes
    mov     qword [rax + rdx], 0        ; done and started generations
    inc     rcx
    jmp     .clr_lp
.clr_done:

    cmp     rdi, 1
    jle     .set_spin

    mov     r12, rdi                    ; total threads
    mov     rbx, 1                      ; worker tid = 1 .. n_threads - 1
.spawn_lp:
    cmp     rbx, r12
    jae     .set_spin

    mov     rdi, WORKER_STACK_SIZE
    call    sys_mmap_anon
    test    rax, rax
    js      .spawn_fail

    lea     rsi, [rax + WORKER_STACK_SIZE - 16]
    mov     [rsi], rbx                  ; pass tid on worker's own stack

    mov     edi, CLONE_THREAD_FLAGS
    xor     edx, edx
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_clone
    syscall

    test    rax, rax
    jz      .worker_entry
    js      .spawn_fail

    inc     rbx
    jmp     .spawn_lp

.spawn_fail:
    mov     [rel tp_n_threads], rbx
.set_spin:
    xor     edi, edi
    call    tp_pin_self                 ; the calling thread is tid 0
    ; One thread per usable CPU (the default) still spins: the pool is not
    ; oversubscribed, and a worker woken by futex for every job costs about
    ; a microsecond per job each way. More threads than CPUs start in the
    ; contended mode; the latch in .yield_tid moves a fast pool there when
    ; workers keep missing their spin (another process on the CPUs).
    mov     rax, [rel tp_n_threads]
    cmp     rax, r13
    jbe     .spin_fast
    mov     dword [rel tp_worker_spin], SPIN_LIMIT_CONTEND
    mov     dword [rel tp_wait_spin], WAIT_SPIN_CONTEND
    jmp     .done
.spin_fast:
    mov     dword [rel tp_worker_spin], SPIN_LIMIT_FAST
    mov     dword [rel tp_wait_spin], WAIT_SPIN_FAST
.done:
    mov     rax, [rel tp_n_threads]
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Worker thread entrypoint (runs on its own private mmap stack!)
; ----------------------------------------------------------------------------
.worker_entry:
    pop     r12                         ; r12 = worker tid (1 .. n_threads-1)
    and     rsp, -16
    mov     rdi, r12
    call    tp_pin_self
    xor     r13d, r13d                  ; r13d = my_gen = 0

.worker_wait:
    mov     ecx, [rel tp_worker_spin]
    test    ecx, ecx
    jz      .enter_futex
.spin_lp:
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .got_job
    pause
    dec     ecx
    jnz     .spin_lp

.enter_futex:
    lock inc dword [rel tp_waiters]
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .unwait

    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAIT_PRIVATE
    mov     edx, r13d
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

.unwait:
    lock dec dword [rel tp_waiters]
    jmp     .worker_wait

.got_job:
    cmp     dword [rel tp_stop], 0
    jne     .worker_exit
    mov     r13d, eax                   ; latch new generation
%ifdef TP_PROF
    PROF_TSC rcx
    mov     rdx, r12
    shl     rdx, 6
    lea     rax, [rel tp_prof_st]
    mov     [rax + rdx], rcx
    mov     eax, r13d
%endif
    lea     rcx, [rel tp_done_arr]      ; started: next to its done slot
    mov     rdx, r12
    shl     rdx, 6
    mov     [rcx + rdx + 4], eax

%if FAST_Q8
    xor     ebx, ebx                    ; 0 share not taken, 1 running, 2 done
.claim:
    mov     eax, [rel tp_static]
    test    eax, eax
    jz      .dyn
    cmp     ebx, 1
    jb      .share
    ja      .after_share
    TP_SHARE_END r12
    mov     ebx, 2
    mov     eax, [rel tp_static]
.after_share:
    cmp     eax, 2                      ; share done: the tail, or nothing
    je      .dyn
    jmp     .job_done
.share:
    mov     ebx, 1
    ; this thread's static share of [0, S), by weight:
    ; r0 = ceil(P[tid] * S / W), r1 = ceil(P[tid + 1] * S / W)
    TP_SHARE_BASE
    mov     rcx, [rel tp_S]
    lea     r9, [r8 - 1]
    mov     rax, [r10 + r12 * 8]
    imul    rax, rcx
    add     rax, r9
    xor     edx, edx
    div     r8
    mov     r14, rax                    ; r0
    mov     rax, [r10 + r12 * 8 + 8]
    imul    rax, rcx
    add     rax, r9
    xor     edx, edx
    div     r8
    mov     r15, rax                    ; r1
    TP_SHARE_START r12
    cmp     r15, r14
    jbe     .claim                      ; empty share
    jmp     .run_slice
.dyn:
    mov     rax, [rel tp_chunk]
    mov     r14, rax
    lock xadd [rel tp_next], r14        ; r0
    mov     rcx, [rel tp_M]
    cmp     r14, rcx
    jae     .job_done
    lea     r15, [r14 + rax]            ; r1
    cmp     r15, rcx
    cmova   r15, rcx
    jmp     .run_slice
%else
    ; Deterministic balanced row slice [r0, r1) for tid = r12 (4-row blocks)
    mov     rcx, [rel tp_M]
    mov     r8, [rel tp_n_threads]
    mov     r9, rcx
    shr     r9, 2                       ; blocks4 = M / 4

    mov     rax, r9
    imul    rax, r12
    xor     edx, edx
    div     r8
    shl     rax, 2
    mov     r14, rax                    ; r0

    lea     rax, [r12 + 1]
    cmp     rax, r8
    je      .last_slice
    imul    rax, r9
    xor     edx, edx
    div     r8
    shl     rax, 2
    mov     r15, rax                    ; r1
    jmp     .run_slice
%endif
.last_slice:
    mov     r15, rcx                    ; r1 = M

.run_slice:
    cmp     r15, r14
    jle     .job_done

    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
%if FAST_Q8
    test    rcx, rcx
    jz      .run_attn
    cmp     rcx, TP_JOB_FN
    je      .run_fn
%endif
    mov     r8,  r14                    ; r0
    mov     r9,  r15                    ; r1
%if FAST_Q8
    lea     rax, [rel tp_alone]
    cmp     dword [rax + r12 * 4], 0
    jne     .wmm_lone
    call    matmul_q8_0_range_any
    jmp     .claim
.wmm_lone:
    call    matmul_q8_0_range_any_lone
%else
    call    matmul_q8_0_range_any
%endif
%if FAST_Q8
    jmp     .claim
.run_attn:
    mov     rcx, r14                    ; h0
    mov     r8,  r15                    ; h1
    call    gqa_attn_range
    jmp     .claim
.run_fn:
    mov     rdi, r14                    ; i0
    mov     rsi, r15                    ; i1
    call    [rel tp_W]
    jmp     .claim
%else
    jmp     .job_done
%endif

.job_done:
%ifdef TP_PROF
    PROF_TSC rcx
    mov     rdx, r12
    shl     rdx, 6
    lea     rax, [rel tp_prof_fin]
    mov     [rax + rdx], rcx
%endif
    ; Lock-free TSO release store to worker's private 64B cache line!
    lea     rax, [rel tp_done_arr]
    mov     rcx, r12
    shl     rcx, 6                      ; tid * 64
    mov     [rax + rcx], r13d
    jmp     .worker_wait

.worker_exit:
    xor     edi, edi
    mov     eax, SYS_exit
    syscall
    hlt

%ifdef TP_PROF
; tp_prof_job: after a job (caller, rbx = threads): per kind (0 attention,
; 1 tp_run, 2 matmul) count, wall (publish -> last done), caller's own work,
; sum over threads of (last done - own done) = time threads wait on the last
; one; per thread its work and how often it was last.
tp_prof_job:
    push    rbx
    push    r12
    push    r13
    push    r14
    PROF_TSC r14                        ; all done
    mov     rax, [rel tp_K]
    mov     r12d, 2
    cmp     rax, TP_JOB_FN
    ja      .k
    mov     r12d, eax                   ; 0 attention, 1 tp_run
.k:
    shl     r12, 6                      ; kind * 64
    lea     r13, [rel tp_prof_kind]
    add     r13, r12
    inc     qword [r13]
    mov     rax, r14
    sub     rax, [rel tp_prof_pub]
    add     [r13 + 8], rax              ; wall
    mov     rax, [rel tp_prof_fin]
    sub     rax, [rel tp_prof_pub]
    add     [r13 + 16], rax             ; caller's work
    ; last finisher
    xor     ecx, ecx
    xor     r8d, r8d                    ; max fin
    xor     r9d, r9d                    ; its tid
    lea     r10, [rel tp_prof_fin]
.mx:
    cmp     rcx, rbx
    jae     .mx_done
    mov     rdx, rcx
    shl     rdx, 6
    mov     rax, [r10 + rdx]
    cmp     rax, r8
    jbe     .mx_n
    mov     r8, rax
    mov     r9, rcx
.mx_n:
    inc     rcx
    jmp     .mx
.mx_done:
    lea     r11, [rel tp_prof_thr]
    mov     rdx, r9
    shl     rdx, 6
    inc     qword [r11 + rdx + 8]       ; times last
    xor     ecx, ecx
.th:
    cmp     rcx, rbx
    jae     .th_done
    mov     rdx, rcx
    shl     rdx, 6
    mov     rax, r8
    sub     rax, [r10 + rdx]
    add     [r13 + 24], rax             ; waiting on the last
    mov     rax, [r10 + rdx]
    sub     rax, [rel tp_prof_pub]
    add     [r11 + rdx], rax            ; thread's publish -> done
    test    rcx, rcx
    jz      .th_n
    lea     rax, [rel tp_prof_st]
    mov     rax, [rax + rdx]
    sub     rax, [rel tp_prof_pub]
    add     [r11 + rdx + 16], rax       ; start latency
.th_n:
    inc     rcx
    jmp     .th
.th_done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%macro PROF_PUT 2                       ; label string, value
    mov     edi, 2
    lea     rsi, [rel %1]
    call    write_cstr
    mov     edi, 2
    mov     rsi, %2
    call    write_u64
%endmacro
tp_prof_report:
    push    rbx
    push    r12
    push    r13
    PROF_TSC rax
    mov     r13d, [rel tp_nlatch]
    PROF_PUT pr_latch, r13
    mov     r13d, [rel tp_latched]
    PROF_PUT pr_latched, r13
    mov     edi, 2
    lea     rsi, [rel pr_nl]
    call    write_cstr
    xor     r12d, r12d
.kind:
    cmp     r12d, 3
    jae     .thr
    mov     r13, r12
    shl     r13, 6
    lea     rax, [rel tp_prof_kind]
    add     r13, rax
    PROF_PUT pr_kind, r12
    PROF_PUT pr_n, [r13]
    PROF_PUT pr_wall, [r13 + 8]
    PROF_PUT pr_main, [r13 + 16]
    PROF_PUT pr_wait, [r13 + 24]
    mov     edi, 2
    lea     rsi, [rel pr_nl]
    call    write_cstr
    inc     r12d
    jmp     .kind
.thr:
    xor     r12d, r12d
.t:
    cmp     r12, [rel tp_n_threads]
    jae     .done
    mov     r13, r12
    shl     r13, 6
    lea     rax, [rel tp_prof_thr]
    add     r13, rax
    PROF_PUT pr_tid, r12
    PROF_PUT pr_busy, [r13]
    PROF_PUT pr_last, [r13 + 8]
    PROF_PUT pr_lat, [r13 + 16]
    mov     edi, 2
    lea     rsi, [rel pr_nl]
    call    write_cstr
    inc     r12
    jmp     .t
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; void tp_shutdown(void)
; ----------------------------------------------------------------------------
tp_shutdown:
%ifdef TP_PROF
    call    tp_prof_report
%endif
    cmp     qword [rel tp_n_threads], 1
    jle     .ret
    mov     dword [rel tp_stop], 1
    lock inc dword [rel tp_gen]
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
.ret:
    ret

; ----------------------------------------------------------------------------
; void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M, uint64 K)
; rdi = W, rsi = x (f32), rdx = out (f32), rcx = M, r8 = K
; ----------------------------------------------------------------------------
tp_matmul_q8_0:
%if FAST_Q8
    cmp     qword [rel q8b_n], 0     ; batched: activations already quantized
    jne     .quant_done
    ; Quantize input vector x[0..K-1] to Q8_0 ONCE for all worker threads
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    r8
    mov     rdi, rsi                    ; x
    mov     rsi, r8                     ; K
    call    quantize_x_q8_0
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
.quant_done:
%ifdef QWEN35
%ifndef BARE_METAL
    push    rdi                         ; a prompt-chunk token: q4kf (matmul.asm)
    push    rsi
    push    rdx
    push    rcx
    push    r8
    mov     rdi, rsi
    mov     rsi, r8
    call    q35_kf_prep
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
%endif
%endif
%endif
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .single_thread

    push    rbx
    push    r12
    sub     rsp, 8                      ; 16B aligned
    mov     rbx, rax                    ; n_threads

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     [rel tp_K], r8

    ; Release barrier: atomically increment generation and capture new gen in r12d
%if FAST_Q8
    TP_SET_CHUNK
%endif
%ifdef TP_PROF
    PROF_TSC [rel tp_prof_pub]
%endif
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d                        ; r12d = new_gen

    cmp     dword [rel tp_waiters], 0
    je      .run_main_slice
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

.run_main_slice:
%if FAST_Q8
    ; claim chunks as the workers do, or take slice 0 [0, ceil(M / N)) when
    ; tp_static (r12, rbx hold the job; r13..r15 free after saving them;
    ; r13d = slice taken)
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    xor     r13d, r13d
.main_claim:
    mov     eax, [rel tp_static]
    test    eax, eax
    jz      .main_dyn
    cmp     r13d, 1
    jb      .main_share
    ja      .main_after
    TP_SHARE_END 0
    mov     r13d, 2
    mov     eax, [rel tp_static]
.main_after:
    cmp     eax, 2                      ; share done: the tail, or nothing
    je      .main_dyn
    jmp     .main_done
.main_share:
    mov     r13d, 1
    xor     r14d, r14d
    TP_SHARE_BASE
    mov     rax, [rel tp_S]
    imul    rax, [r10 + 8]
    lea     rax, [rax + r8 - 1]
    xor     edx, edx
    div     r8                          ; ceil(P[1] * S / W)
    mov     r15, rax
    TP_SHARE_START 0
    test    r15, r15
    jz      .main_claim
    jmp     .main_run
.main_dyn:
    mov     rax, [rel tp_chunk]
    mov     r14, rax
    lock xadd [rel tp_next], r14        ; r0
    mov     rcx, [rel tp_M]
    cmp     r14, rcx
    jae     .main_done
    lea     r15, [r14 + rax]            ; r1
    cmp     r15, rcx
    cmova   r15, rcx
.main_run:
    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
    test    rcx, rcx
    jz      .main_attn
    cmp     rcx, TP_JOB_FN
    je      .main_fn
    mov     r8,  r14
    mov     r9,  r15
    cmp     dword [rel tp_alone], 0
    jne     .mmm_lone
    call    matmul_q8_0_range_any
    jmp     .main_claim
.mmm_lone:
    call    matmul_q8_0_range_any_lone
    jmp     .main_claim
.main_attn:
    mov     rcx, r14                    ; h0
    mov     r8,  r15                    ; h1
    call    gqa_attn_range
    jmp     .main_claim
.main_fn:
    mov     rdi, r14                    ; i0
    mov     rsi, r15                    ; i1
    call    [rel tp_W]
    jmp     .main_claim
.main_done:
%ifdef TP_PROF
    PROF_TSC [rel tp_prof_fin]          ; tid 0
%endif
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
%else
    mov     rax, [rel tp_M]
    shr     rax, 2                      ; blocks4
    xor     edx, edx
    div     rbx
    shl     rax, 2                      ; r1 for tid = 0
    test    rax, rax
    jz      .wait_workers

    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
    xor     r8d, r8d                    ; r0 = 0
    mov     r9,  rax                    ; r1
    call    matmul_q8_0_range_any
%endif

.wait_workers:
    ; A pool latched into the contended mode (below) tries spinning again
    ; CONTEND_RETRY_JOBS jobs later: the other process may have gone; if
    ; not, the misses latch it again within CONTEND_WINDOW jobs
    cmp     dword [rel tp_latched], 0
    je      .wait_start
    mov     eax, r12d
    sub     eax, [rel tp_ywin]
    cmp     eax, CONTEND_RETRY_JOBS
    jb      .wait_start
    mov     dword [rel tp_latched], 0
    mov     dword [rel tp_yields], 0
    mov     [rel tp_ywin], r12d
    mov     dword [rel tp_worker_spin], SPIN_LIMIT_FAST
    mov     dword [rel tp_wait_spin], WAIT_SPIN_FAST
.wait_start:
    ; Wait for each worker tid = 1 .. n_threads-1 to store new_gen in its cache line
    lea     rdi, [rel tp_done_arr]
    mov     r8, 1
    mov     r9d, [rel tp_wait_spin]
    xor     r10d, r10d                  ; this job counted toward the latch
.wait_tid:
    cmp     r8, rbx
    jae     .all_done
    mov     rdx, r8
    shl     rdx, 6                      ; tid * 64
.spin_tid:
    cmp     dword [rdi + rdx], r12d
    je      .next_tid
    test    r9d, r9d
    jz      .yield_tid
    pause
    dec     r9d
    jmp     .spin_tid
.yield_tid:
    ; Contended mode latches after CONTEND_LATCH_YIELDS jobs within
    ; CONTEND_WINDOW in which a worker had not even started when the spin
    ; ran out (it was not scheduled: more busy threads than CPUs). A worker
    ; that is running and only slower than this thread (long batched
    ; matmuls, an SMT sibling) does not count: latching then would put every
    ; worker to sleep on the futex between all later jobs. Nor do misses far
    ; apart: now and then a worker misses a job on an idle machine too (a
    ; daemon on its CPU, a slow wake-up), and counted over the whole run
    ; those latched decodes after a long prompt on the c7i.16xlarge at 0.2
    ; to 0.6 of their speed. A latched pool tries spinning again later.
    cmp     dword [rel tp_worker_spin], SPIN_LIMIT_CONTEND
    je      .do_yield
    test    r10d, r10d
    jnz     .do_yield
    cmp     dword [rdi + rdx + 4], r12d
    je      .do_yield
    mov     r10d, 1
    mov     eax, r12d
    sub     eax, [rel tp_ywin]
    cmp     eax, CONTEND_WINDOW
    jb      .in_window
    mov     [rel tp_ywin], r12d         ; a new window from this job
    mov     dword [rel tp_yields], 0
.in_window:
    inc     dword [rel tp_yields]
    cmp     dword [rel tp_yields], CONTEND_LATCH_YIELDS
    jb      .do_yield
    mov     dword [rel tp_worker_spin], SPIN_LIMIT_CONTEND
    mov     dword [rel tp_wait_spin], WAIT_SPIN_CONTEND
    mov     dword [rel tp_latched], 1
    mov     [rel tp_ywin], r12d         ; when (CONTEND_RETRY_JOBS)
%ifdef TP_PROF
    inc     dword [rel tp_nlatch]
%endif
.do_yield:
    mov     eax, SYS_sched_yield
    syscall
    mov     r9d, WAIT_SPIN_RETRY
    jmp     .spin_tid
.next_tid:
    inc     r8
    jmp     .wait_tid

.all_done:
    lfence
%ifdef TP_PROF
    call    tp_prof_job
%endif
%if FAST_Q8
    cmp     dword [rel tp_shared], 0      ; pools with SMT pairs only: where
    je      .no_adapt                     ; the plan's 3:5 guess is off
    cmp     dword [rel tp_static], 0      ; 1-token matmuls only: attention
    je      .no_adapt                     ; items are few, so a share is a
    cmp     qword [rel tp_K], 0           ; coarse step and its rate noisy
    je      .no_adapt
    mov     rdi, rbx
    call    tp_adapt
.no_adapt:
%endif
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

.single_thread:
    mov     r9,  rcx                    ; r1 = M
    mov     rcx, r8                     ; K
    xor     r8d, r8d                    ; r0 = 0
    jmp     matmul_q8_0_range_any

%if FAST_Q8
; ----------------------------------------------------------------------------
; void tp_gqa_attn(uint64 layer_off, uint64 pos, uint64 scale_gqa_packed,
;                  uint64 n_heads)
; Dispatches GQA attention across the thread pool (tp_K = 0 signals attn job).
; ----------------------------------------------------------------------------
tp_gqa_attn:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .attn_single

    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     qword [rel tp_K], 0         ; K == 0 -> gqa_attn_range job

%if FAST_Q8
    TP_SET_CHUNK
%endif
%ifdef TP_PROF
    PROF_TSC [rel tp_prof_pub]
%endif
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d

    cmp     dword [rel tp_waiters], 0
    je      tp_matmul_q8_0.run_main_slice
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
    jmp     tp_matmul_q8_0.run_main_slice

.attn_single:
    mov     r8, rcx                     ; h1 = n_heads
    xor     ecx, ecx                    ; h0 = 0
    jmp     gqa_attn_range

; ----------------------------------------------------------------------------
; void tp_run(void (*fn)(uint64 i0, uint64 i1), uint64 n)
; Items [0, n) across the pool, sliced as the other jobs: every thread calls
; fn(i0, i1) on its slice (none when empty). fn must not use the pool.
; ----------------------------------------------------------------------------
tp_run:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .run_single

    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax

    mov     [rel tp_W], rdi
    mov     [rel tp_M], rsi
    mov     qword [rel tp_K], TP_JOB_FN

%if FAST_Q8
    TP_SET_CHUNK
%endif
%ifdef TP_PROF
    PROF_TSC [rel tp_prof_pub]
%endif
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d

    cmp     dword [rel tp_waiters], 0
    je      tp_matmul_q8_0.run_main_slice
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
    jmp     tp_matmul_q8_0.run_main_slice

.run_single:
    test    rsi, rsi
    jz      .run_none
    mov     rax, rdi
    xor     edi, edi                    ; i0 = 0, i1 = n
    jmp     rax
.run_none:
    ret
%endif

%if FAST_Q8
; ----------------------------------------------------------------------------
; tp_adapt(rdi = threads): after a static job, add each thread's share rows and
; cycles to its kind's totals; every TP_ADAPT_JOBS jobs of the kind, move each
; weight toward the thread's measured rate (rows per cycle), scaled so the
; weights keep their total, and redo the prefix sums. Only the split moves:
; rows and attention items are independent, so the output bytes do not.
; ----------------------------------------------------------------------------
tp_adapt:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; threads
    xor     eax, eax
    cmp     qword [rel tp_K], 0
    sete    al
    mov     r13, rax                    ; kind: 0 matmul, 1 attention
    imul    rax, rax, MAX_THREADS * 16
    lea     rbx, [rel tp_acc]
    add     rbx, rax                    ; per thread: cycles, rows
    lea     r8, [rel tp_done_arr]
    xor     ecx, ecx
.acc:
    cmp     rcx, r12
    jae     .acc_done
    mov     rdx, rcx
    shl     rdx, 6
    mov     rax, [r8 + rdx + 16]        ; rows
    test    rax, rax
    jz      .acc_n
    mov     r9, rcx
    shl     r9, 4
    add     [rbx + r9 + 8], rax
    mov     rax, [r8 + rdx + 8]         ; cycles
    add     [rbx + r9], rax
.acc_n:
    inc     rcx
    jmp     .acc
.acc_done:
    lea     rax, [rel tp_acnt]
    inc     dword [rax + r13 * 4]
    cmp     dword [rax + r13 * 4], TP_ADAPT_JOBS
    jb      .ret
    mov     dword [rax + r13 * 4], 0
    mov     rax, r13
    imul    rax, rax, MAX_THREADS * 8
    lea     r14, [rel tp_wt]
    add     r14, rax                    ; weights of the kind
    lea     r15, [rel tp_rate]
    xor     r9d, r9d                    ; sum of rates
    xor     r10d, r10d                  ; sum of their threads' weights
    xor     ecx, ecx
.rate:
    cmp     rcx, r12
    jae     .rate_done
    mov     qword [r15 + rcx * 8], 0
    mov     rdx, rcx
    shl     rdx, 4
    mov     r11, [rbx + rdx]            ; cycles
    mov     rax, [rbx + rdx + 8]        ; rows
    mov     qword [rbx + rdx], 0
    mov     qword [rbx + rdx + 8], 0
    test    r11, r11
    jz      .rate_n
    test    rax, rax
    jz      .rate_n
    shl     rax, 24
    xor     edx, edx
    div     r11
    test    rax, rax
    jz      .rate_n
    mov     [r15 + rcx * 8], rax
    add     r9, rax
    add     r10, [r14 + rcx * 8]
.rate_n:
    inc     rcx
    jmp     .rate
.rate_done:
    test    r9, r9
    jz      .ret
    xor     ecx, ecx
.upd:
    cmp     rcx, r12
    jae     .upd_done
    mov     rax, [r15 + rcx * 8]
    test    rax, rax
    jz      .upd_n
    mul     r10                         ; rate * weights' sum
    div     r9                          ; / rates' sum: the target weight
    mov     r11, [r14 + rcx * 8]
    sub     rax, r11
    sar     rax, TP_ADAPT_SHIFT
    add     rax, r11
    cmp     rax, TP_WS / 8
    jge     .lo_ok
    mov     rax, TP_WS / 8
.lo_ok:
    cmp     rax, TP_WS * 8
    jle     .hi_ok
    mov     rax, TP_WS * 8
.hi_ok:
    mov     [r14 + rcx * 8], rax
.upd_n:
    inc     rcx
    jmp     .upd
.upd_done:
    mov     rdi, r13
    mov     rsi, r12
    call    tp_wt_prefix
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tp_wt_prefix(rdi = kind, rsi = threads): tp_wpre2[kind], tp_wsum2[kind]
tp_wt_prefix:
    imul    rax, rdi, MAX_THREADS * 8
    lea     r8, [rel tp_wt]
    add     r8, rax
    imul    rax, rdi, (MAX_THREADS + 1) * 8
    lea     r9, [rel tp_wpre2]
    add     r9, rax
    xor     ecx, ecx
    xor     edx, edx
.l:
    mov     [r9 + rcx * 8], rdx
    cmp     rcx, rsi
    jae     .d
    add     rdx, [r8 + rcx * 8]
    inc     rcx
    jmp     .l
.d:
    lea     rax, [rel tp_wsum2]
    mov     [rax + rdi * 8], rdx
    ret

; tp_wt_init(rdi = threads): the kinds' weights from tp_plan's (tp_wpre),
; scaled to an average of TP_WS; totals cleared
tp_wt_init:
    push    rbx
    mov     rbx, rdi
    lea     r8, [rel tp_wpre]
    mov     r9, [rel tp_wsum]
    lea     r10, [rel tp_wt]
    xor     ecx, ecx
.l:
    cmp     rcx, rbx
    jae     .d
    mov     rax, [r8 + rcx * 8 + 8]
    sub     rax, [r8 + rcx * 8]
    imul    rax, rbx
    shl     rax, TP_WS_BITS
    xor     edx, edx
    div     r9
    test    rax, rax
    jnz     .s
    mov     eax, 1
.s:
    mov     [r10 + rcx * 8], rax
    mov     [r10 + rcx * 8 + MAX_THREADS * 8], rax
    mov     edx, [rel tp_q8cap]
    cmp     rcx, rdx
    jb      .c
    xor     eax, eax                    ; past the cap: no Q8_0 rows
.c:
    mov     [r10 + rcx * 8 + 2 * MAX_THREADS * 8], rax
    inc     rcx
    jmp     .l
.d:
    lea     rdi, [rel tp_acc]
    xor     eax, eax
    mov     ecx, 2 * MAX_THREADS * 2
    rep stosq
    mov     qword [rel tp_acnt], 0
    xor     edi, edi
    mov     rsi, rbx
    call    tp_wt_prefix
    mov     edi, 1
    mov     rsi, rbx
    call    tp_wt_prefix
    mov     edi, 2
    mov     rsi, rbx
    call    tp_wt_prefix
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; Thread placement. When the pool has fewer threads than the CPUs it may run
; on, the threads are pinned to CPUs chosen round-robin over the L3 cache
; domains, one per physical core before any second hardware thread of a core:
; on chips with several L3 domains (AMD CCDs) or SMT, the scheduler can
; otherwise stack the threads on one domain or one core. Topology comes from
; /sys/devices/system/cpu/cpuN/{cache/index3/id, topology/core_id,
; topology/physical_package_id}; without it, or with one L3 domain and no SMT,
; or with --cpus, nothing is pinned. A pool of one thread per CPU on several
; L3 domains without SMT gets one thread less per domain, pinned, so that
; each domain keeps a core for the rest of the system.
; ----------------------------------------------------------------------------
; uint64 tp_plan(uint64 n_threads): tp_place[0..n) and tp_pin = 1, or tp_pin
; = 0; returns the pool's threads n (n_threads, or fewer: one core per L3
; domain left free when n_threads is every CPU of several domains, no SMT)
tp_plan:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     dword [rel tp_pin], 0
    mov     dword [rel tp_q8cap], 0
    ; share weights: all equal (tp_wpre[i] = i) unless the plan pins threads
    ; on SMT or on several L3 domains (.placed)
    xor     eax, eax
    lea     rbx, [rel tp_wpre]
.w_eq:
    mov     [rbx + rax * 8], rax
    cmp     rax, r12
    jae     .w_eq_done
    inc     rax
    jmp     .w_eq
.w_eq_done:
    mov     [rel tp_wsum], r12
    mov     dword [rel tp_shared], 0
    mov     qword [rsp], 0              ; 1: as many threads as CPUs (no pinning)
    cmp     qword [rel tp_place_test], 0
    jne     .list
    cmp     qword [rel tp_cpus_ovr], 0
    jne     .out
.list:
    call    pl_list                     ; allowed CPUs -> pl_cpu[0..r13)
    test    rax, rax
    jz      .out
    mov     r13, rax
    cmp     r13, r12
    ja      .topo                       ; no fewer threads than CPUs: nothing to
    mov     qword [rsp], 1              ; choose, only whether they share cores
.topo:
    ; per CPU: L3 id and core key (package << 20 | core)
    xor     r15d, r15d
.topo_lp:
    cmp     r15, r13
    jae     .topo_done
    lea     rbx, [rel pl_cpu]
    mov     edi, [rbx + r15 * 4]
    lea     rsi, [rel s_pl_l3]
    call    pl_readnum
    test    rax, rax
    js      .out
    lea     rbx, [rel pl_l3]
    mov     [rbx + r15 * 4], eax
    lea     rbx, [rel pl_cpu]
    mov     edi, [rbx + r15 * 4]
    lea     rsi, [rel s_pl_pkg]
    call    pl_readnum
    test    rax, rax
    js      .out
    shl     rax, 20
    mov     rbp, rax
    lea     rbx, [rel pl_cpu]
    mov     edi, [rbx + r15 * 4]
    lea     rsi, [rel s_pl_core]
    call    pl_readnum
    test    rax, rax
    js      .out
    or      rax, rbp
    lea     rbx, [rel pl_core]
    mov     [rbx + r15 * 4], eax
    inc     r15
    jmp     .topo_lp
.topo_done:
    ; pl_prim[i] = 1 if no earlier CPU has the same core; r14 = any SMT;
    ; pl_dom[0..rbp) = distinct L3 ids in first-seen order; pl_used = 0
    xor     r14d, r14d
    xor     ebp, ebp
    xor     r15d, r15d
.prim_lp:
    cmp     r15, r13
    jae     .prim_done
    lea     rbx, [rel pl_used]
    mov     byte [rbx + r15], 0
    lea     rbx, [rel pl_core]
    mov     eax, [rbx + r15 * 4]
    mov     edx, 1
    xor     ecx, ecx
.prim_scan:
    cmp     rcx, r15
    jae     .prim_set
    cmp     [rbx + rcx * 4], eax
    jne     .prim_scan_next
    xor     edx, edx
    mov     r14d, 1
    jmp     .prim_set
.prim_scan_next:
    inc     rcx
    jmp     .prim_scan
.prim_set:
    lea     rbx, [rel pl_prim]
    mov     [rbx + r15], dl
    lea     rbx, [rel pl_l3]
    mov     eax, [rbx + r15 * 4]
    lea     rbx, [rel pl_dom]
    xor     ecx, ecx
.dom_scan:
    cmp     rcx, rbp
    jae     .dom_new
    cmp     [rbx + rcx * 4], eax
    je      .prim_next
    inc     rcx
    jmp     .dom_scan
.dom_new:
    mov     [rbx + rbp * 4], eax
    inc     rbp
.prim_next:
    inc     r15
    jmp     .prim_lp
.prim_done:
    mov     [rel tp_ndom], ebp
    cmp     qword [rsp], 0
    je      .choose
    mov     [rel tp_shared], r14d       ; every CPU: threads share cores on SMT
    cmp     r13, r12                    ; one thread per CPU of several L3
    jne     .out                        ; domains, no SMT: one core of each
    cmp     rbp, 1                      ; domain is left to the system and
    jbe     .out                        ; the rest pinned (tp_q8cap)
    test    r14d, r14d
    jnz     .out
%ifndef TP_ALL_CORES
    ; With every core of a domain busy, the scheduler (which looks for an
    ; idle CPU in the waker's L3 domain) runs the system's periodic tasks on
    ; the pool's cores, and the preempted thread holds up the job: on the
    ; c7a.16xlarge 64 threads decoded after 2,000 tokens at 0.8 of 56
    cmp     r12, rbp
    jbe     .order
    sub     r12, rbp
%endif
    jmp     .order
.choose:
    cmp     rbp, 1
    ja      .order
    test    r14d, r14d
    jz      .out                        ; one L3 domain, no SMT: leave it to the scheduler
.order:
    ; pass 0: first hardware thread of each core; pass 1: the rest.
    ; Each round takes the next free CPU of every domain in turn.
    xor     r15d, r15d                  ; placed
    xor     r14d, r14d                  ; pass
.round:
    xor     r9d, r9d                    ; progress
    xor     r8d, r8d                    ; domain index
.dom_lp:
    cmp     r8, rbp
    jae     .round_end
    lea     rbx, [rel pl_dom]
    mov     eax, [rbx + r8 * 4]
    xor     ecx, ecx
.find:
    cmp     rcx, r13
    jae     .dom_next
    lea     rbx, [rel pl_used]
    cmp     byte [rbx + rcx], 0
    jne     .find_next
    lea     rbx, [rel pl_l3]
    cmp     [rbx + rcx * 4], eax
    jne     .find_next
    test    r14d, r14d
    jnz     .take
    lea     rbx, [rel pl_prim]
    cmp     byte [rbx + rcx], 0
    je      .find_next
.take:
    lea     rbx, [rel pl_used]
    mov     byte [rbx + rcx], 1
    lea     rbx, [rel pl_cpu]
    mov     edx, [rbx + rcx * 4]
    lea     rbx, [rel tp_place]
    mov     [rbx + r15 * 4], edx
    lea     rbx, [rel pl_core]
    mov     edx, [rbx + rcx * 4]
    lea     rbx, [rel pl_tcore]
    mov     [rbx + r15 * 4], edx        ; core key of thread r15
    lea     rbx, [rel pl_tdom]
    mov     [rbx + r15 * 4], eax        ; and its L3 domain
    inc     r15
    mov     r9d, 1
    cmp     r15, r12
    jae     .placed
    jmp     .dom_next
.find_next:
    inc     rcx
    jmp     .find
.dom_next:
    inc     r8
    jmp     .dom_lp
.round_end:
    test    r9d, r9d
    jnz     .round
    inc     r14d
    cmp     r14d, 2
    jb      .round
    jmp     .out                        ; (not reached: fewer threads than CPUs)
.placed:
    mov     dword [rel tp_pin], 1
    ; weights: TP_W_PAIRED for a thread whose core has another of the
    ; pool's threads, TP_W_ALONE for one alone, times TP_W_DOM / the pool's
    ; threads in its L3 domain; tp_wpre = prefix sums, tp_shared = any pair
    xor     ecx, ecx                    ; tid
    xor     r8d, r8d                    ; prefix
    lea     r9, [rel pl_tcore]
    lea     r10, [rel tp_wpre]
    lea     rbp, [rel pl_tdom]
.w_lp:
    mov     [r10 + rcx * 8], r8
    cmp     rcx, r12
    jae     .w_done
    mov     eax, [r9 + rcx * 4]
    mov     esi, [rbp + rcx * 4]
    mov     edi, TP_W_ALONE
    xor     r13d, r13d                  ; threads in its domain
    xor     r11d, r11d
.w_scan:
    cmp     r11, r12
    jae     .w_add
    cmp     [rbp + r11 * 4], esi
    jne     .w_core
    inc     r13d
.w_core:
    cmp     r11, rcx
    je      .w_scan_next
    cmp     [r9 + r11 * 4], eax
    jne     .w_scan_next
    mov     edi, TP_W_PAIRED
    mov     dword [rel tp_shared], 1
.w_scan_next:
    inc     r11
    jmp     .w_scan
.w_add:
    lea     rax, [rel tp_alone]
    xor     edx, edx
    cmp     edi, TP_W_ALONE
    sete    dl
    mov     [rax + rcx * 4], edx        ; 1: alone on its core
    mov     eax, TP_W_DOM
    xor     edx, edx
    div     r13                         ; TP_W_DOM / threads in the domain
    imul    rax, rdi
    add     r8, rax
    inc     rcx
    jmp     .w_lp
.w_done:
    mov     [rel tp_wsum], r8
    ; Q8_0 rows reach the memory ceiling of an AMD CCD with about 4 cores
    ; (c7a: 4 threads per CCD 113 tok/s, 8 per CCD 107 on Qwen3-0.6B Q8_0);
    ; more only add streams and wakeups. Without SMT, on several L3 domains,
    ; a pool of more than 4 threads per domain runs those matmuls on its
    ; first 4 per domain (the placement takes the domains in turn, so these
    ; are tids 0 .. 4 * domains - 1); Q4_K rows, with more work per byte,
    ; keep every thread.
    cmp     dword [rel tp_shared], 0
    jne     .out
    mov     eax, [rel tp_ndom]
    cmp     eax, 1
    jbe     .out
    shl     eax, 2
    cmp     r12, rax
    jbe     .out
    mov     [rel tp_q8cap], eax
.out:
%if FAST_Q8
    mov     rdi, r12
    call    tp_wt_init
%endif
    mov     rax, r12                    ; the pool's threads
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; uint64 pl_list(void): pl_cpu[0..n) = the CPUs the pool may run on (the
; affinity mask; CPUs 0 .. n - 1 under --placement-test), n returned, at most
; PL_MAX_CPUS; 0 = unknown (sched_getaffinity failed)
pl_list:
    push    rbx
    sub     rsp, 128                    ; 128-byte CPU mask
    lea     rbx, [rel pl_cpu]
    mov     rcx, [rel tp_place_test]
    test    rcx, rcx
    jz      .real
    cmp     rcx, PL_MAX_CPUS
    jbe     .fake0
    mov     ecx, PL_MAX_CPUS
.fake0:
    xor     eax, eax
.fake:
    mov     [rbx + rax * 4], eax
    inc     rax
    cmp     rax, rcx
    jb      .fake
    jmp     .ret
.real:
    xor     edi, edi
    mov     esi, 128
    mov     rdx, rsp
    mov     eax, SYS_sched_getaffinity
    syscall
    test    rax, rax
    jle     .zero
    shl     rax, 3                      ; bits returned
    mov     r8, rax
    xor     eax, eax
    xor     ecx, ecx
.lp:
    cmp     rcx, r8
    jae     .ret
    cmp     rax, PL_MAX_CPUS
    jae     .ret
    bt      [rsp], rcx
    jnc     .next
    mov     [rbx + rax * 4], ecx
    inc     rax
.next:
    inc     rcx
    jmp     .lp
.zero:
    xor     eax, eax
.ret:
    add     rsp, 128
    pop     rbx
    ret

; uint64 tp_auto_threads(uint64 avail): the automatic -t: one thread per
; usable CPU (a cgroup CPU quota included), min(MAX_THREADS, avail), at least 1.
; Measured (docs/BENCHMARKS.md, "Automatic thread count"): every CPU is
; fastest on a 16-vCPU Graviton and Zen 4, on a Sapphire Rapids c7i.4xlarge
; with SMT in all but one case (Qwen3-0.6B decode with 2,000 tokens in the
; cache, -3%), and under docker --cpus=N.
tp_auto_threads:
    mov     rax, rdi
    test    rax, rax
    jnz     .max
    mov     eax, 1
.max:
    cmp     rax, DEFAULT_MAX_THREADS
    jbe     .done
    mov     eax, DEFAULT_MAX_THREADS
.done:
    ret

; void tp_pin_self(uint64 tid): pin the calling thread to tp_place[tid] when tp_pin
tp_pin_self:
    cmp     dword [rel tp_pin], 0
    je      .ret
    cmp     qword [rel tp_place_test], 0
    jne     .ret
    sub     rsp, 136
    xor     eax, eax
    mov     ecx, 16
.clr:
    mov     [rsp + rcx * 8 - 8], rax
    loop    .clr
    lea     rax, [rel tp_place]
    mov     eax, [rax + rdi * 4]
    bts     [rsp], rax
    xor     edi, edi
    mov     esi, 128
    mov     rdx, rsp
    mov     eax, SYS_sched_setaffinity
    syscall
    add     rsp, 136
.ret:
    ret

; int64 pl_readnum(edi = cpu, rsi = path suffix) -> the decimal number in
; /sys/devices/system/cpu/cpu<cpu><suffix>, or -1
pl_readnum:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     r8, [rel pl_path]
    mov     r9, [rel tp_sysfs_cpu]
    test    r9, r9
    jnz     .pre
    lea     r9, [rel s_pl_cpu]
.pre:
    mov     al, [r9]
    test    al, al
    jz      .num
    mov     [r8], al
    inc     r8
    inc     r9
    lea     rax, [rel pl_path + 64]
    cmp     r8, rax
    jae     .fail                       ; root too long
    jmp     .pre
.num:
    mov     eax, edi                    ; cpu number, digits reversed on the stack
    lea     r10, [rel pl_digits]
    xor     ecx, ecx
    mov     r11d, 10
.dig:
    xor     edx, edx
    div     r11d
    add     dl, '0'
    mov     [r10 + rcx], dl
    inc     ecx
    test    eax, eax
    jnz     .dig
.rev:
    dec     ecx
    mov     al, [r10 + rcx]
    mov     [r8], al
    inc     r8
    test    ecx, ecx
    jnz     .rev
.suf:
    mov     al, [rsi]
    mov     [r8], al
    inc     r8
    inc     rsi
    test    al, al
    jnz     .suf
    lea     rdi, [rel pl_path]
    call    sys_openat_ro
    test    rax, rax
    js      .fail
    mov     rbx, rax
    mov     rdi, rax
    lea     rsi, [rel pl_buf]
    mov     edx, 31
    mov     eax, SYS_read
    syscall
    mov     r12, rax
    mov     rdi, rbx
    call    sys_close
    test    r12, r12
    jle     .fail
    lea     rsi, [rel pl_buf]
    xor     eax, eax
    xor     ecx, ecx
.parse:
    cmp     rcx, r12
    jae     .got
    movzx   edx, byte [rsi + rcx]
    sub     edx, '0'
    cmp     edx, 9
    ja      .got_chk
    imul    rax, rax, 10
    add     rax, rdx
    inc     rcx
    jmp     .parse
.got_chk:
    test    rcx, rcx
    jz      .fail                       ; no digits
.got:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.fail:
    mov     rax, -1
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; void tp_set_sysfs_cpu(const char *dir): read the topology under dir/cpuN/
; instead of /sys/devices/system/cpu/cpuN/ (test hook --sysfs-cpu; dir ends
; in "/cpu")
tp_set_sysfs_cpu:
    mov     [rel tp_sysfs_cpu], rdi
    ret

; void tp_place_report(uint64 n_cpus, uint64 n_threads): plan n_threads over
; CPUs 0 .. n_cpus - 1 (topology from tp_set_sysfs_cpu) and write
; "placement: <cpu>,<cpu>,...\n" or "placement: none\n" to stderr
; (test hook --placement-test). n_threads 0: the automatic count over those
; CPUs, written first as "auto: <n>\n".
tp_place_report:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     [rel tp_place_test], rdi
    mov     r12, rsi
    test    r12, r12
    jnz     .plan
    call    tp_auto_threads             ; rdi = n_cpus
    mov     r12, rax
    mov     edi, 2
    lea     rsi, [rel s_pl_auto]
    call    write_cstr
    mov     rsi, r12
    mov     edi, 2
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel s_pl_nl]
    call    write_cstr
.plan:
    mov     rdi, r12
    call    tp_plan
    mov     r12, rax                    ; the pool's threads
    mov     edi, 2
    lea     rsi, [rel s_pl_rep]
    call    write_cstr
    cmp     dword [rel tp_pin], 0
    jne     .list
    mov     edi, 2
    lea     rsi, [rel s_pl_none]
    call    write_cstr
    jmp     .done
.list:
    xor     ebx, ebx
.lp:
    test    rbx, rbx
    jz      .num
    mov     edi, 2
    lea     rsi, [rel s_pl_comma]
    call    write_cstr
.num:
    lea     rax, [rel tp_place]
    mov     esi, [rax + rbx * 4]
    mov     edi, 2
    call    write_u64
    inc     rbx
    cmp     rbx, r12
    jb      .lp
    mov     edi, 2
    lea     rsi, [rel s_pl_nl]
    call    write_cstr
.done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void tp_set_cpus(uint64 n): n > 0 replaces avail_cpus in tp_init (--cpus)
; void tp_set_cgroup_root(const char *dir): quota files under dir
; void tp_set_proc_cgroup(const char *path): cgroup membership file
; ----------------------------------------------------------------------------
tp_set_cpus:
    mov     [rel tp_cpus_ovr], rdi
    ret

tp_set_cgroup_root:
    mov     [rel tp_cg_root], rdi
    ret

tp_set_proc_cgroup:
    mov     [rel tp_proc_cg], rdi
    ret

; ----------------------------------------------------------------------------
; uint64 tp_cgroup_cpus(void)
; CPU limit from the cgroup quota, 0 = no limit. Reads cpu.max (cgroup v2:
; "max ..." = no limit, "<quota> <period>" -> ceil(quota / period)) and
; cpu.cfs_quota_us / cpu.cfs_period_us (cgroup v1 under cpu/ and cpu,cpuacct/,
; -1 = no limit) at the mount root, then in the process's own cgroup and each
; parent from /proc/self/cgroup. The smallest limit wins; an unreadable or
; malformed file is no limit. r12 holds the limit across the cg_* helpers.
; Same rule as the AArch64 engine (aarch64/threads.s). Test hooks:
; tp_set_cgroup_root / tp_set_proc_cgroup replace CGROUP_ROOT and PROC_CGROUP
; at run time (--cgroup-root, --proc-cgroup).
; ----------------------------------------------------------------------------
tp_cgroup_cpus:
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbx
    xor     r12d, r12d

    ; Mount root (what a container with its own cgroup namespace sees)
    xor     esi, esi
    xor     edx, edx
    call    cg_v2
    xor     esi, esi
    xor     edx, edx
    call    cg_v1_both

    ; Own cgroup path from /proc/self/cgroup (at most CG_PROC_BYTES - 1 bytes)
    mov     rdi, [rel tp_proc_cg]
    test    rdi, rdi
    jnz     .open
    lea     rdi, [rel s_proc_cg]
.open:
    call    sys_openat_ro
    test    rax, rax
    js      .done
    mov     rbx, rax                    ; fd
    xor     r13d, r13d                  ; bytes read
.rd_lp:
    mov     edx, CG_PROC_BYTES - 1
    sub     rdx, r13
    jz      .rd_done
    mov     rdi, rbx
    lea     rsi, [rel tp_cg_proc]
    add     rsi, r13
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .rd_done
    add     r13, rax
    jmp     .rd_lp
.rd_done:
    mov     rdi, rbx
    call    sys_close
    lea     rdi, [rel tp_cg_proc]
    mov     byte [rdi + r13], 0
    call    cg_parse                    ; rax, rdx = v2 path; r8, r9 = v1 path
    mov     r14, r8
    mov     r15, r9
    test    rax, rax
    jz      .v1
    mov     rsi, rax
    xor     edi, edi
    call    cg_walk
.v1:
    test    r14, r14
    jz      .done
    mov     edi, 1
    mov     rsi, r14
    mov     rdx, r15
    call    cg_walk
.done:
    mov     rax, r12
    pop     rbx
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; cg_parse(rdi = NUL-terminated /proc/self/cgroup text)
; -> rax = v2 path (0 = none), rdx = its length,
;    r8 = v1 "cpu" path (0 = none), r9 = its length
; Lines are "<id>:<controllers>:<path>": an empty controller list is the v2
; line, a comma-separated list holding "cpu" is the v1 cpu line. Paths must
; start with '/'; the first match of each kind wins.
; ----------------------------------------------------------------------------
cg_parse:
    xor     eax, eax
    xor     edx, edx
    xor     r8d, r8d
    xor     r9d, r9d
.line:
    cmp     byte [rdi], 0
    je      .ret
    mov     rsi, rdi
.id_lp:                                 ; hierarchy id, up to ':'
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .ret
    cmp     ecx, 10
    je      .next
    inc     rsi
    cmp     ecx, ':'
    jne     .id_lp
    mov     r10, rsi                    ; controllers start
.ctl_lp:
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .ret
    cmp     ecx, 10
    je      .next
    cmp     ecx, ':'
    je      .ctl_end
    inc     rsi
    jmp     .ctl_lp
.ctl_end:
    mov     r11, rsi                    ; controllers end
    inc     rsi
    mov     rdi, rsi                    ; path start
.path_lp:
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .path_end
    cmp     ecx, 10
    je      .path_end
    inc     rsi
    jmp     .path_lp
.path_end:
    cmp     rsi, rdi
    je      .next
    cmp     byte [rdi], '/'
    jne     .next
    cmp     r10, r11
    jne     .v1_line
    test    rax, rax                    ; v2 line
    jnz     .next
    mov     rax, rdi
    mov     rdx, rsi
    sub     rdx, rdi
    jmp     .next
.v1_line:
    test    r8, r8
    jnz     .next
.tok:                                   ; controller token [r10, rcx)
    mov     rcx, r10
.tok_end:
    cmp     rcx, r11
    jae     .tok_chk
    cmp     byte [rcx], ','
    je      .tok_chk
    inc     rcx
    jmp     .tok_end
.tok_chk:
    push    rcx
    sub     rcx, r10
    cmp     rcx, 3
    pop     rcx
    jne     .tok_next
    cmp     word [r10], 'cp'
    jne     .tok_next
    cmp     byte [r10 + 2], 'u'
    jne     .tok_next
    mov     r8, rdi
    mov     r9, rsi
    sub     r9, rdi
    jmp     .next
.tok_next:
    cmp     rcx, r11
    jae     .next
    lea     r10, [rcx + 1]
    jmp     .tok
.next:                                  ; rsi at '\n' or NUL
    cmp     byte [rsi], 0
    je      .ret
    lea     rdi, [rsi + 1]
    jmp     .line
.ret:
    ret

; ----------------------------------------------------------------------------
; cg_walk(edi = 0: v2 / 1: v1, rsi = path, rdx = length)
; Quota files of <path> and each parent, stopping before "/" (the mount root
; is read by tp_cgroup_cpus).
; ----------------------------------------------------------------------------
cg_walk:
    push    rbx
    push    r13
    push    r14
    mov     ebx, edi
    mov     r13, rsi
    mov     r14, rdx
.lp:
    cmp     r14, 1
    jbe     .done
    mov     rsi, r13
    mov     rdx, r14
    test    ebx, ebx
    jnz     .v1
    call    cg_v2
    jmp     .parent
.v1:
    call    cg_v1_both
.parent:                                ; strip the last path component
    dec     r14
    cmp     byte [r13 + r14], '/'
    je      .lp
    test    r14, r14
    jnz     .parent
.done:
    pop     r14
    pop     r13
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; cg_v2(rsi = dir, rdx = length): <root><dir>/cpu.max into r12
; ----------------------------------------------------------------------------
cg_v2:
    push    rbx
    lea     rdi, [rel s_cg_none]
    lea     rcx, [rel s_cg_v2]
    call    cg_read
    test    rax, rax
    jle     .done
    lea     rdi, [rel tp_cg_buf]
    call    parse_u64                   ; "max" -> 0; rdi = first non-digit
    mov     rbx, rax                    ; quota
    cmp     byte [rdi], ' '
    jne     .done
    inc     rdi
    call    parse_u64
    mov     rsi, rax                    ; period
    mov     rax, rbx
    call    cg_min_ceil
.done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; cg_v1_both(rsi = dir, rdx = length): cg_v1 under <root>/cpu and
; <root>/cpu,cpuacct
; ----------------------------------------------------------------------------
cg_v1_both:
    push    r13
    push    r14
    push    rbx
    mov     r13, rsi
    mov     r14, rdx
    lea     rdi, [rel s_cg_v1a]
    call    cg_v1
    lea     rdi, [rel s_cg_v1b]
    mov     rsi, r13
    mov     rdx, r14
    call    cg_v1
    pop     rbx
    pop     r14
    pop     r13
    ret

; ----------------------------------------------------------------------------
; cg_v1(rdi = controller dir, rsi = dir, rdx = length)
; cpu.cfs_quota_us (-1 = no limit) / cpu.cfs_period_us under
; <root><controller><dir> into r12
; ----------------------------------------------------------------------------
cg_v1:
    push    rbx
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r13, rdi
    mov     r14, rsi
    mov     r15, rdx
    lea     rcx, [rel s_cg_v1q]
    call    cg_read
    test    rax, rax
    jle     .done
    lea     rdi, [rel tp_cg_buf]
    call    parse_u64                   ; "-1" -> 0
    test    rax, rax
    jz      .done
    mov     rbx, rax                    ; quota
    mov     rdi, r13
    mov     rsi, r14
    mov     rdx, r15
    lea     rcx, [rel s_cg_v1p]
    call    cg_read
    test    rax, rax
    jle     .done
    lea     rdi, [rel tp_cg_buf]
    call    parse_u64
    mov     rsi, rax                    ; period
    mov     rax, rbx
    call    cg_min_ceil
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; cg_min_ceil(rax = quota, rsi = period)
; r12 = smaller non-zero of r12 and ceil(quota / period); zero = no limit
; ----------------------------------------------------------------------------
cg_min_ceil:
    test    rax, rax
    jz      .ret
    test    rsi, rsi
    jz      .ret
    lea     rax, [rax + rsi - 1]
    xor     edx, edx
    div     rsi
    test    r12, r12
    jz      .take
    cmp     rax, r12
    jae     .ret
.take:
    mov     r12, rax
.ret:
    ret

; ----------------------------------------------------------------------------
; cg_cat: append C string r8 to tp_cg_path (r10) at index r9;
; r9 = CG_PATH_BYTES if it does not fit (r11 scratch)
; ----------------------------------------------------------------------------
cg_cat:
    movzx   r11d, byte [r8]
    test    r11d, r11d
    jz      .ret
    inc     r8
    cmp     r9, CG_PATH_BYTES - 1       ; keep room for the NUL
    jae     .full
    mov     [r10 + r9], r11b
    inc     r9
    jmp     cg_cat
.full:
    mov     r9d, CG_PATH_BYTES
.ret:
    ret

; ----------------------------------------------------------------------------
; int64 cg_read(rdi = C string, rsi = dir, rdx = dir length, rcx = C string)
; Reads <root><rdi><dir><rcx> into tp_cg_buf (at most 63 bytes, NUL-terminated)
; -> bytes read, <= 0 if unreadable, empty or the path is too long
; ----------------------------------------------------------------------------
cg_read:
    push    rbx
    lea     r10, [rel tp_cg_path]
    xor     r9d, r9d
    mov     r8, [rel tp_cg_root]
    test    r8, r8
    jnz     .root
    lea     r8, [rel s_cg_root]
.root:
    call    cg_cat
    mov     r8, rdi
    call    cg_cat
    xor     eax, eax
.dir_lp:
    cmp     rax, rdx
    jae     .dir_done
    cmp     r9, CG_PATH_BYTES - 1
    jae     .dir_full
    movzx   r11d, byte [rsi + rax]
    mov     [r10 + r9], r11b
    inc     r9
    inc     rax
    jmp     .dir_lp
.dir_full:
    mov     r9d, CG_PATH_BYTES
.dir_done:
    mov     r8, rcx
    call    cg_cat
    cmp     r9, CG_PATH_BYTES
    jae     .fail
    mov     byte [r10 + r9], 0
    mov     rdi, r10
    call    sys_openat_ro
    test    rax, rax
    js      .fail
    mov     rbx, rax                    ; fd
    mov     rdi, rax
    lea     rsi, [rel tp_cg_buf]
    mov     edx, 63
    mov     eax, SYS_read
    syscall
    push    rax
    mov     rdi, rbx
    call    sys_close
    pop     rax
    test    rax, rax
    jle     .ret
    lea     rdi, [rel tp_cg_buf]
    mov     byte [rdi + rax], 0
    jmp     .ret
.fail:
    mov     rax, -1
.ret:
    pop     rbx
    ret

section .rodata
%ifdef TP_PROF
pr_kind: db "prof kind ", 0
pr_n:    db " jobs ", 0
pr_wall: db " wall ", 0
pr_main: db " caller ", 0
pr_wait: db " wait_on_last ", 0
pr_tid:  db "prof tid ", 0
pr_busy: db " pub_to_done ", 0
pr_last: db " last ", 0
pr_lat:  db " start_lat ", 0
pr_nl:   db 10, 0
pr_latch: db "prof latches ", 0
pr_latched: db " latched_at_exit ", 0
%endif
s_pl_cpu:   db "/sys/devices/system/cpu/cpu", 0
s_pl_l3:    db "/cache/index3/id", 0
s_pl_core:  db "/topology/core_id", 0
s_pl_pkg:   db "/topology/physical_package_id", 0
s_pl_rep:   db "placement: ", 0
s_pl_auto:  db "auto: ", 0
s_pl_none:  db "none", 10, 0
s_pl_comma: db ",", 0
s_pl_nl:    db 10, 0
s_cg_root:  db CGROUP_ROOT, 0
s_proc_cg:  db PROC_CGROUP, 0
s_cg_none:  db 0
s_cg_v2:    db "/cpu.max", 0
s_cg_v1a:   db "/cpu", 0
s_cg_v1b:   db "/cpu,cpuacct", 0
s_cg_v1q:   db "/cpu.cfs_quota_us", 0
s_cg_v1p:   db "/cpu.cfs_period_us", 0

section .bss
alignb 64
tp_gen:         resd 1
tp_stop:        resd 1
tp_worker_spin: resd 1
tp_wait_spin:   resd 1
tp_yields:      resd 1
tp_ywin:        resd 1                  ; job that opened the miss window, or that latched
tp_latched:     resd 1                  ; 1: contended mode by the latch (tried again later)
%ifdef TP_PROF
tp_nlatch:      resd 1                  ; latches so far (tp_prof_report)
%endif
tp_n_threads:   resq 1
tp_W:         resq 1
tp_x:         resq 1
tp_out:       resq 1
tp_M:         resq 1
tp_K:         resq 1

%if FAST_Q8
alignb 64
tp_next:      resq 1                    ; next row / item to claim (TP_SET_CHUNK)
alignb 64
tp_chunk:     resq 1                    ; rows / items per claim
tp_chunk_align: resq 1                  ; 0, or tp_run claims in multiples of this
tp_S:         resq 1                    ; static shares cover [0, tp_S) (tp_static 1, 2)
tp_static:    resd 1                    ; 1: static slices (1-token matmul, attention)
%endif
alignb 64
tp_waiters:   resd 1
resb 60

alignb 64
; 64-byte isolated completion slot per worker (MAX_THREADS * 64 = 4096 bytes in .bss)
tp_done_arr:  resb MAX_THREADS * 64
%ifdef TP_PROF
alignb 64
tp_prof_st:   resb MAX_THREADS * 64     ; per thread: tsc it saw the job
tp_prof_fin:  resb MAX_THREADS * 64     ; per thread: tsc of its done store
tp_prof_thr:  resb MAX_THREADS * 64     ; per thread: work, times last, start latency
tp_prof_kind: resb 3 * 64               ; per kind: jobs, wall, caller, waiting on the last
tp_prof_pub:  resq 1
%endif

alignb 8
tp_cpus_ovr:  resq 1                    ; tp_set_cpus value (0 = none)
tp_pin:       resd 1                    ; 1: threads pinned to tp_place (tp_plan)
tp_sysfs_cpu: resq 1                    ; tp_set_sysfs_cpu value (0 = /sys/devices/system/cpu/cpu)
tp_place_test: resq 1                   ; tp_place_report: fake CPU count (0 = real)
tp_place:     resd MAX_THREADS          ; CPU of each thread id
pl_tcore:     resd MAX_THREADS          ; core key of each thread id (tp_plan)
tp_alone:     resd MAX_THREADS          ; 1: no other pool thread on this thread's core (tp_plan)
pl_tdom:      resd MAX_THREADS          ; L3 domain of each thread id
tp_shared:    resd 1                    ; 1: some of the pool's threads share a core
tp_ndom:      resd 1                    ; L3 domains of the pool's CPUs (tp_plan)
tp_q8cap:     resd 1                    ; 0, or threads that run Q8_0 1-token matmuls
alignb 8
tp_wpre:      resq MAX_THREADS + 1      ; prefix sums of the share weights (tp_plan)
tp_wsum:      resq 1                    ; their total
%if FAST_Q8
tp_wt:        resq 3 * MAX_THREADS      ; weights per kind (tp_adapt: kinds 0, 1)
tp_wpre2:     resq 3 * (MAX_THREADS + 1) ; their prefix sums per kind
tp_wsum2:     resq 3                    ; their totals
tp_acc:       resq 2 * MAX_THREADS * 2  ; per kind and thread: cycles, rows
tp_rate:      resq MAX_THREADS          ; tp_adapt scratch
tp_acnt:      resd 2                    ; jobs counted per kind
%endif
pl_cpu:       resd PL_MAX_CPUS          ; tp_plan scratch, per allowed CPU
pl_l3:        resd PL_MAX_CPUS
pl_core:      resd PL_MAX_CPUS
pl_dom:       resd PL_MAX_CPUS
pl_used:      resb PL_MAX_CPUS
pl_prim:      resb PL_MAX_CPUS
pl_path:      resb 96
pl_digits:    resb 16
pl_buf:       resb 32
tp_cg_root:   resq 1                    ; tp_set_cgroup_root value (0 = default)
tp_proc_cg:   resq 1                    ; tp_set_proc_cgroup value (0 = default)
tp_cg_path:   resb CG_PATH_BYTES
tp_cg_proc:   resb CG_PROC_BYTES
tp_cg_buf:    resb 64
