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
;     (TP_SET_CHUNK), except 1-token matmuls and attention (static
;     ceiling-balanced slices);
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
%define CONTEND_LATCH_YIELDS 8
%define DEFAULT_MAX_THREADS 32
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
extern sys_detect_cpus
extern sys_openat_ro
extern sys_close
extern parse_u64
extern write_cstr
extern write_u64
extern matmul_q8_0_range_any
extern q8b_n
%if FAST_Q8
extern quantize_x_q8_0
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
global tp_run
%endif

%define TP_JOB_FN           1           ; tp_K of a tp_run job (a matmul has K >= 32)

%if FAST_Q8
; TP_SET_CHUNK (rbx = threads; tp_M, tp_K set): before a job is published,
; tp_next = 0 and tp_chunk = the rows / items each claim takes. Every thread
; (the caller too) claims [r0, r0 + chunk) from tp_next until it passes M, so
; a thread slowed down by an SMT sibling, another process or an interrupt
; takes fewer chunks instead of holding up the job. Rows and items are
; independent, so the output does not depend on who runs what.
;   1-token matmul (q8b_n = 0) and 1-token attention (tp_gqa_attn): no
;     claims (tp_static = 1): every thread takes its static slice
;     [ceil(tid*M/N), ceil((tid+1)*M/N)), the same rows (and the same heads'
;     chunks, merged where they were computed) every token
;   batched matmul: ceil(M / 4N), at most TP_CHUNK_BYTES / K rows (L2)
;   attention, tp_run items: ceil(M / 4N)
; Clobbers rax, rcx, rdx.
%define TP_CHUNK_BYTES      262144
%macro TP_SET_CHUNK 0
    mov     rcx, rbx
    mov     rax, [rel tp_K]
    cmp     rax, TP_JOB_FN
    jbe     %%quarter                   ; attention (0) or tp_run (1)
    cmp     qword [rel q8b_n], 0
    je      %%div
%%quarter:
    shl     rcx, 2
%%div:
    mov     rax, [rel tp_M]
    lea     rax, [rax + rcx - 1]
    xor     edx, edx
    div     rcx
    test    rax, rax
    jnz     %%cap
    mov     eax, 1
%%cap:
    mov     rcx, [rel tp_K]
    cmp     rcx, TP_JOB_FN
    jbe     %%set
    cmp     qword [rel q8b_n], 0
    je      %%set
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
    mov     [rel tp_chunk], rax
    mov     qword [rel tp_next], 0
    mov     eax, 1                      ; tp_static: a 1-token attention job,
    mov     rcx, [rel tp_K]
    test    rcx, rcx
    jz      %%stat
    xor     eax, eax
    cmp     rcx, TP_JOB_FN
    jbe     %%stat
    cmp     qword [rel q8b_n], 0
    sete    al                          ; or a 1-token matmul
%%stat:
    mov     [rel tp_static], eax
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
    mov     dword [rel tp_quota_cap], 0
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
    mov     dword [rel tp_quota_cap], 1 ; the quota sets the count
.have_avail:

    test    r12, r12
    jnz     .chk_min
    ; Auto default: one thread per usable CPU, less one with SMT unless a CPU
    ; quota sets the count, at most 32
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
    mov     [rel tp_n_threads], rdi
    push    rdi
    sub     rsp, 8
    call    tp_plan
    add     rsp, 8
    pop     rdi
    mov     dword [rel tp_gen], 0
    mov     dword [rel tp_stop], 0
    mov     dword [rel tp_waiters], 0
    mov     dword [rel tp_yields], 0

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
    lea     rcx, [rel tp_done_arr]      ; started: next to its done slot
    mov     rdx, r12
    shl     rdx, 6
    mov     [rcx + rdx + 4], eax

%if FAST_Q8
    xor     ebx, ebx                    ; static slice not taken yet
.claim:
    cmp     dword [rel tp_static], 0
    je      .dyn
    test    ebx, ebx
    jnz     .job_done
    mov     ebx, 1
    ; this thread's static slice, ceiling-balanced:
    ; r0 = ceil(tid * M / N), r1 = ceil((tid + 1) * M / N)
    mov     rcx, [rel tp_M]
    mov     r8, [rel tp_n_threads]
    lea     r9, [r8 - 1]
    mov     rax, rcx
    imul    rax, r12
    add     rax, r9
    xor     edx, edx
    div     r8
    mov     r14, rax                    ; r0
    lea     rax, [r12 + 1]
    imul    rax, rcx
    add     rax, r9
    xor     edx, edx
    div     r8
    mov     r15, rax                    ; r1
    cmp     r15, r14
    jbe     .job_done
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
    call    matmul_q8_0_range_any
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

; ----------------------------------------------------------------------------
; void tp_shutdown(void)
; ----------------------------------------------------------------------------
tp_shutdown:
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
    cmp     dword [rel tp_static], 0
    je      .main_dyn
    test    r13d, r13d
    jnz     .main_done
    mov     r13d, 1
    xor     r14d, r14d
    mov     rax, [rel tp_M]
    lea     rax, [rax + rbx - 1]
    xor     edx, edx
    div     rbx
    mov     r15, rax
    test    r15, r15
    jz      .main_done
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
    call    matmul_q8_0_range_any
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
    ; Contended mode latches after CONTEND_LATCH_YIELDS jobs in which a
    ; worker had not even started when the spin ran out (it was not
    ; scheduled: more busy threads than CPUs). A worker that is running and
    ; only slower than this thread (long batched matmuls, an SMT sibling)
    ; does not count: latching then would put every worker to sleep on the
    ; futex between all later jobs.
    cmp     dword [rel tp_worker_spin], SPIN_LIMIT_CONTEND
    je      .do_yield
    test    r10d, r10d
    jnz     .do_yield
    cmp     dword [rdi + rdx + 4], r12d
    je      .do_yield
    mov     r10d, 1
    inc     dword [rel tp_yields]
    cmp     dword [rel tp_yields], CONTEND_LATCH_YIELDS
    jb      .do_yield
    mov     dword [rel tp_worker_spin], SPIN_LIMIT_CONTEND
    mov     dword [rel tp_wait_spin], WAIT_SPIN_CONTEND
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

; ----------------------------------------------------------------------------
; Thread placement. When the pool has fewer threads than the CPUs it may run
; on, the threads are pinned to CPUs chosen round-robin over the L3 cache
; domains, one per physical core before any second hardware thread of a core:
; on chips with several L3 domains (AMD CCDs) or SMT, the scheduler can
; otherwise stack the threads on one domain or one core. Topology comes from
; /sys/devices/system/cpu/cpuN/{cache/index3/id, topology/core_id,
; topology/physical_package_id}; without it, or with one L3 domain and no SMT,
; or with --cpus, nothing is pinned.
; ----------------------------------------------------------------------------
; void tp_plan(uint64 n_threads): tp_place[0..n) and tp_pin = 1, or tp_pin = 0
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
    jbe     .out                        ; no fewer threads than CPUs: nothing to choose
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
.out:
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
; usable CPU, min(32, avail), or one less (at least 1) when some of the CPUs
; are hardware threads of one core (SMT; tp_cores) and no cgroup CPU quota
; smaller than the affinity mask set avail (tp_quota_cap). Measured
; (docs/BENCHMARKS.md, "Default thread count"): on a 16-vCPU Graviton or
; Zen 4 all 16 threads are fastest; on a Sapphire Rapids c7i.4xlarge (8
; cores, 16 hardware threads) 15 threads beat 16 on Qwen3-0.6B decode with
; 2,000 tokens in the cache (3%), 16 the rest. Under docker --cpus=N,
; N threads beat N - 1 by 1 to 35%, with SMT too. --cpus counts as given.
tp_auto_threads:
    push    rbx
    mov     rbx, rdi
    cmp     qword [rel tp_cpus_ovr], 0
    jne     .cap
    cmp     dword [rel tp_quota_cap], 0
    jne     .cap
    call    tp_cores                    ; rdi = avail
    test    rax, rax
    jz      .cap
    cmp     rax, rdx                    ; cores < CPUs: SMT
    jae     .cap
    cmp     rbx, 1
    jbe     .cap
    dec     rbx
.cap:
    test    rbx, rbx
    jnz     .max
    mov     ebx, 1
.max:
    cmp     rbx, DEFAULT_MAX_THREADS
    jbe     .done
    mov     ebx, DEFAULT_MAX_THREADS
.done:
    mov     rax, rbx
    pop     rbx
    ret

; uint64 tp_cores(uint64 avail) -> rax, rdx: physical cores among the CPUs
; the pool may run on (rax) and those CPUs (rdx): distinct
; physical_package_id / core_id under /sys/devices/system/cpu/cpuN/topology.
; Without that topology (bare metal, a container without /sys): the CPUs
; (avail if the mask is unknown) over the hardware threads per core of CPUID
; leaf 0xB, at least 1.
tp_cores:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r13, rdi
    call    pl_list
    test    rax, rax
    jz      .nosys
    mov     r13, rax
    xor     r12d, r12d                  ; CPU index
    xor     r14d, r14d                  ; cores
.lp:
    cmp     r12, r13
    jae     .counted
    lea     rbx, [rel pl_cpu]
    mov     edi, [rbx + r12 * 4]
    lea     rsi, [rel s_pl_pkg]
    call    pl_readnum
    test    rax, rax
    js      .nosys
    shl     rax, 20
    mov     [rsp], rax
    lea     rbx, [rel pl_cpu]
    mov     edi, [rbx + r12 * 4]
    lea     rsi, [rel s_pl_core]
    call    pl_readnum
    test    rax, rax
    js      .nosys
    or      rax, [rsp]
    lea     rbx, [rel pl_core]
    mov     [rbx + r12 * 4], eax
    xor     ecx, ecx
.scan:
    cmp     rcx, r12
    jae     .new
    cmp     [rbx + rcx * 4], eax
    je      .next
    inc     rcx
    jmp     .scan
.new:
    inc     r14
.next:
    inc     r12
    jmp     .lp
.counted:
    mov     rax, r14
    mov     rdx, r13
    jmp     .done
.nosys:
    xor     eax, eax
    cpuid
    mov     r8d, 1
    cmp     eax, 0xB
    jb      .div
    mov     eax, 0xB
    xor     ecx, ecx
    cpuid
    shr     ecx, 8
    and     ecx, 0xFF
    cmp     ecx, 1                      ; level 0 is the SMT level
    jne     .div
    movzx   ebx, bx                     ; hardware threads per core
    test    ebx, ebx
    jz      .div
    mov     r8d, ebx
.div:
    mov     rax, r13
    xor     edx, edx
    div     r8
    test    rax, rax
    jnz     .cpus
    mov     eax, 1
.cpus:
    mov     rdx, r13
.done:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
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
tp_static:    resd 1                    ; 1: static slices (1-token matmul, attention)
%endif
alignb 64
tp_waiters:   resd 1
resb 60

alignb 64
; 64-byte isolated completion slot per worker (MAX_THREADS * 64 = 4096 bytes in .bss)
tp_done_arr:  resb MAX_THREADS * 64

alignb 8
tp_cpus_ovr:  resq 1                    ; tp_set_cpus value (0 = none)
tp_pin:       resd 1                    ; 1: threads pinned to tp_place (tp_plan)
tp_quota_cap: resd 1                    ; 1: the cgroup quota set avail_cpus (tp_init)
tp_sysfs_cpu: resq 1                    ; tp_set_sysfs_cpu value (0 = /sys/devices/system/cpu/cpu)
tp_place_test: resq 1                   ; tp_place_report: fake CPU count (0 = real)
tp_place:     resd MAX_THREADS          ; CPU of each thread id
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
