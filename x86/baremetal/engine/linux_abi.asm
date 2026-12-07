; ============================================================================
; linux_abi.asm -- run the static Linux x86-64 engine as a guest of the
; platform. The x86 counterpart of aarch64/baremetal/engine/linux_abi.s.
;
; The inference engine (01-qwen3-inference/main.asm, shared/*.asm) is a Linux
; program (argv on the stack, raw `syscall`), and its objects are linked into
; the bare-metal image unchanged. It stays at ring 0: SYSCALL works from CPL
; 0 (RIP to RCX, RFLAGS to R11, no stack switch), so la_syscall steps below
; the guest's 128-byte red zone, serves the call on top of the platform
; (plat_* services) and returns with POPFQ and JMP RCX (SYSRET would drop to
; ring 3). Every register but rax, rcx and r11 is kept, as on Linux.
;
;   read write close fstat openat   files registered with la_add_file, fd 0/1
;                                   through the guest_stdin/stdout/poll hooks
;   mmap munmap madvise             plat_alloc / plat_free (thread stacks:
;                                   plat_stack_alloc, with a guard page); a
;                                   file's mmap is the file itself (it is in
;                                   memory already)
;   clone exit                      one core per thread (plat_cpu_start)
;   futex                           plat_event_seq / wait / wake
;   clock_gettime sched_getaffinity sched_setaffinity sched_yield ppoll
;   exit_group; anything else: -ENOSYS
;
; la_start(argc, argv) prepares the guest; la_resume() runs it until it blocks
; reading fd 0 (returns 0), exits (returns 1), or polls fd 0 and the adapter
; wants the platform to run first (returns 2). The adapter that owns fd 0/1
; (asmllm.asm) provides guest_stdin(buf, n) -> bytes or -1 to block,
; guest_stdout(buf, n) and guest_poll() -> 0/1, or 2: yield, then ask again.
; The guest's vector state is
; saved (XSAVE) around the hooks and while the platform runs.
; ============================================================================

%include "bm.inc"

%define GUEST_STACK     1048576
; the size of the engine's thread stacks (WORKER_STACK_SIZE of
; shared/constants.inc): an anonymous mmap of exactly this size comes from
; plat_stack_alloc, with a guard page below it
%define LA_WORKER_STACK 262144
%define LA_MAX_FILES    4
%define LA_MAX_FDS      8
%define XSAVE_SIZE      16384
%define MSR_EFER        0xC0000080
%define MSR_STAR        0xC0000081
%define MSR_LSTAR       0xC0000082
%define MSR_FMASK       0xC0000084
%define ENOENT          2
%define EBADF           9
%define EAGAIN          11
%define ENOMEM          12
%define EINVAL          22
%define EROFS           30
%define ENOSYS          38

; the guest's registers on the handler stack (la_syscall)
%define S_RAX           0
%define S_RBX           8
%define S_RCX           16              ; guest RIP
%define S_RDX           24
%define S_RSI           32
%define S_RDI           40
%define S_R8            48
%define S_R9            56
%define S_R10           64
%define S_R11           72              ; guest RFLAGS
%define S_R12           80
%define S_R13           88
%define S_R14           96
%define S_R15           104
%define S_RBP           112
%define S_RSP           120             ; guest RSP
%define S_SIZE          128

extern plat_alloc, plat_stack_alloc, plat_free, plat_ncpus, plat_clock_ns, plat_cpu_start, plat_cpu_park
extern plat_event_seq, plat_event_wait, plat_event_wake, plat_fatal
extern k_memcpy, k_memset, kwrite
extern guest_stdin, guest_stdout, guest_poll
extern _start

section .text
global la_start, la_resume, la_add_file, g_la_exit_code

; la_add_file(rdi = name, rsi = data, rdx = length): the guest can open it by name
la_add_file:
    mov     rax, [rel g_la_nfiles]
    cmp     rax, LA_MAX_FILES
    jae     .r
    imul    rcx, rax, 24
    lea     r8, [rel g_la_files]
    add     rcx, r8
    mov     [rcx], rdi
    mov     [rcx + 8], rsi
    mov     [rcx + 16], rdx
    inc     rax
    mov     [rel g_la_nfiles], rax
.r: ret

; la_msrs(): SYSCALL on this core enters la_syscall at ring 0. Clobbers rax,
; rcx, rdx.
la_msrs:
    mov     ecx, MSR_EFER
    rdmsr
    or      eax, 1                      ; SCE
    wrmsr
    mov     ecx, MSR_STAR
    xor     eax, eax
    mov     edx, 0x00100008             ; SYSRET 0x10 (unused), SYSCALL CS 0x08 / SS 0x10
    wrmsr
    mov     ecx, MSR_LSTAR
    lea     rax, [rel la_syscall]
    mov     rdx, rax
    shr     rdx, 32
    wrmsr
    mov     ecx, MSR_FMASK
    mov     eax, 0x44700                ; TF, IF, DF, NT, AC
    xor     edx, edx
    wrmsr
    ret

; ----------------------------------------------------------------------------
; la_start(rdi = argc, rsi = argv): build the Linux process stack
; (argc, argv, NULL, envp NULL, auxv) and the SYSCALL entry. -> rax = 0 or -1
; ----------------------------------------------------------------------------
la_start:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdi
    mov     eax, 1
    cpuid                               ; (clobbers rbx)
    shr     ecx, 27                     ; OSXSAVE
    and     ecx, 1
    mov     [rel g_la_xsave_ok], rcx
    mov     rbx, r13
    mov     edi, XSAVE_SIZE
    call    plat_alloc                  ; 4 KiB aligned
    test    rax, rax
    jz      .fail
    mov     [rel g_la_xsave], rax
    mov     edi, GUEST_STACK
    call    plat_stack_alloc
    test    rax, rax
    jz      .fail
    lea     r13, [rax + GUEST_STACK]
    ; words: argc + argv[argc] + NULL + NULL + 2 auxv pairs, an even count
    lea     rax, [rbx + 3 + 4 + 1]
    and     rax, -2
    shl     rax, 3
    sub     r13, rax
    mov     rdi, r13
    mov     [rdi], rbx
    add     rdi, 8
    xor     ecx, ecx
.argv:
    cmp     rcx, rbx
    jae     .argv_end
    mov     rax, [r12 + rcx * 8]
    mov     [rdi], rax
    add     rdi, 8
    inc     rcx
    jmp     .argv
.argv_end:
    xor     eax, eax
    mov     [rdi], rax                  ; argv end
    mov     [rdi + 8], rax              ; envp end
    mov     qword [rdi + 16], 6         ; AT_PAGESZ
    mov     qword [rdi + 24], 4096
    mov     [rdi + 32], rax             ; AT_NULL
    mov     [rdi + 40], rax
    mov     [rel g_la_guest_sp], r13
    mov     qword [rel g_la_fresh], 1
    call    la_msrs
    xor     eax, eax
    jmp     .r
.fail:
    mov     rax, -1
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; la_resume() -> rax = 0: the guest waits for input on fd 0; 1: it has exited;
; 2: it polls fd 0 and the adapter wants the platform to run first.
; Called on the platform stack; the guest continues where la_yield left it.
; ----------------------------------------------------------------------------
la_resume:
    cmp     qword [rel g_la_dead], 0
    je      .run
    mov     eax, 1
    ret
.run:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     [rel g_la_plat_sp], rsp
    cmp     qword [rel g_la_fresh], 0
    je      .back
    mov     qword [rel g_la_fresh], 0
    mov     rsp, [rel g_la_guest_sp]    ; first entry: _start, as the kernel leaves it
    xor     eax, eax
    xor     ebx, ebx
    xor     ecx, ecx
    xor     edx, edx
    xor     esi, esi
    xor     edi, edi
    xor     ebp, ebp
    xor     r8d, r8d
    xor     r9d, r9d
    xor     r10d, r10d
    xor     r11d, r11d
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r14d, r14d
    xor     r15d, r15d
    jmp     _start
.back:
    mov     rsp, [rel g_la_guest_ksp]   ; back into la_yield
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; la_yield(rdi = value la_resume returns): from the guest's handler back to
; the platform. Returns when la_resume is called again.
la_yield:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     [rel g_la_guest_ksp], rsp
    mov     rsp, [rel g_la_plat_sp]
    mov     rax, rdi
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; fp_save / fp_restore: the guest's vector state, around platform code that
; may use it (fd 0 / 1 belong to one thread, so one buffer does)
fp_save:
    mov     r8, [rel g_la_xsave]
    cmp     qword [rel g_la_xsave_ok], 0
    je      .fx
    mov     eax, -1
    mov     edx, -1
    xsave64 [r8]
    ret
.fx:
    fxsave64 [r8]
    ret
fp_restore:
    mov     r8, [rel g_la_xsave]
    cmp     qword [rel g_la_xsave_ok], 0
    je      .fx
    mov     eax, -1
    mov     edx, -1
    xrstor64 [r8]
    ret
.fx:
    fxrstor64 [r8]
    ret

; ----------------------------------------------------------------------------
; la_syscall: SYSCALL entry (LSTAR). rax = number, rdi rsi rdx r10 r8 r9 =
; arguments, rcx = return address, r11 = RFLAGS. Runs on the guest's stack,
; below its red zone; rbx = the saved registers.
; ----------------------------------------------------------------------------
la_syscall:
    lea     rsp, [rsp - 128]            ; the red zone
    push    rbx
    mov     rbx, rsp
    and     rsp, -16
    sub     rsp, S_SIZE
    mov     [rsp + S_RAX], rax
    mov     rax, [rbx]
    mov     [rsp + S_RBX], rax
    lea     rax, [rbx + 8 + 128]
    mov     [rsp + S_RSP], rax
    mov     [rsp + S_RCX], rcx
    mov     [rsp + S_RDX], rdx
    mov     [rsp + S_RSI], rsi
    mov     [rsp + S_RDI], rdi
    mov     [rsp + S_R8], r8
    mov     [rsp + S_R9], r9
    mov     [rsp + S_R10], r10
    mov     [rsp + S_R11], r11
    mov     [rsp + S_R12], r12
    mov     [rsp + S_R13], r13
    mov     [rsp + S_R14], r14
    mov     [rsp + S_R15], r15
    mov     [rsp + S_RBP], rbp
    mov     rbx, rsp
    mov     rax, [rbx + S_RAX]
    cmp     eax, 202
    je      .futex
    cmp     eax, 0
    je      .read
    cmp     eax, 1
    je      .write
    cmp     eax, 271
    je      .ppoll
    cmp     eax, 228
    je      .clock
    cmp     eax, 9
    je      .mmap
    cmp     eax, 11
    je      .munmap
    cmp     eax, 28
    je      .zero                       ; madvise: advisory
    cmp     eax, 24
    je      .yield
    cmp     eax, 203
    je      .zero                       ; sched_setaffinity: one thread per core already
    cmp     eax, 204
    je      .affinity
    cmp     eax, 257
    je      .openat
    cmp     eax, 3
    je      .close
    cmp     eax, 5
    je      .fstat
    cmp     eax, 56
    je      .clone
    cmp     eax, 60
    je      .exit
    cmp     eax, 231
    je      .exit_group
    mov     rax, -ENOSYS
    jmp     .ret
.yield:
    pause
.zero:
    xor     eax, eax
.ret:
    ; rax = result; everything else as the guest left it
    mov     rcx, [rbx + S_RCX]
    mov     rdx, [rbx + S_RDX]
    mov     rsi, [rbx + S_RSI]
    mov     rdi, [rbx + S_RDI]
    mov     r8, [rbx + S_R8]
    mov     r9, [rbx + S_R9]
    mov     r10, [rbx + S_R10]
    mov     r11, [rbx + S_R11]
    mov     r12, [rbx + S_R12]
    mov     r13, [rbx + S_R13]
    mov     r14, [rbx + S_R14]
    mov     r15, [rbx + S_R15]
    mov     rbp, [rbx + S_RBP]
    mov     rsp, rbx
    push    r11
    popfq                               ; the guest's flags (DF / AC / TF as they were)
    mov     rsp, [rbx + S_RSP]          ; MOV keeps the flags
    mov     rbx, [rbx + S_RBX]
    jmp     rcx

.futex:                                 ; (uaddr, op, val, ...)
    mov     rax, [rbx + S_RSI]
    and     eax, 0x7F
    jnz     .wake
    call    plat_event_seq              ; before the compare: no lost wake
    mov     rcx, [rbx + S_RDI]
    mov     edx, [rbx + S_RDX]
    cmp     [rcx], edx
    je      .wait
    mov     rax, -EAGAIN
    jmp     .ret
.wait:
    mov     edi, eax
    call    plat_event_wait
    jmp     .zero
.wake:
    call    plat_event_wake
    jmp     .zero

.read:                                  ; (fd, buf, n)
    mov     rax, [rbx + S_RDI]
    test    rax, rax
    jnz     .read_file
    call    fp_save
.read_again:
    mov     rdi, [rbx + S_RSI]
    mov     rsi, [rbx + S_RDX]
    call    guest_stdin
    cmp     rax, -1
    jne     .read_got
    xor     edi, edi
    call    la_yield                    ; idle until the adapter has input
    jmp     .read_again
.read_got:
    mov     [rbx + S_RAX], rax
    call    fp_restore
    mov     rax, [rbx + S_RAX]
    jmp     .ret
.read_file:
    call    fd_slot
    test    rax, rax
    jz      .ebadf
    mov     rcx, [rax + 8]              ; length
    sub     rcx, [rax + 16]             ; less the position
    mov     rdx, [rbx + S_RDX]
    cmp     rdx, rcx
    jbe     .rf_n
    mov     rdx, rcx
.rf_n:
    mov     rsi, [rax]
    add     rsi, [rax + 16]
    add     [rax + 16], rdx
    mov     rdi, [rbx + S_RSI]
    mov     [rbx + S_RAX], rdx
    call    k_memcpy
    mov     rax, [rbx + S_RAX]
    jmp     .ret
.ebadf:
    mov     rax, -EBADF
    jmp     .ret

.write:                                 ; (fd, buf, n)
    cmp     qword [rbx + S_RDI], 1
    jne     .write_con
    call    fp_save
    mov     rdi, [rbx + S_RSI]
    mov     rsi, [rbx + S_RDX]
    call    guest_stdout
    call    fp_restore
    mov     rax, [rbx + S_RDX]
    jmp     .ret
.write_con:                             ; fd 2 (and others): the console
    mov     rdi, [rbx + S_RSI]
    mov     rsi, [rbx + S_RDX]
    call    kwrite
    mov     rax, [rbx + S_RDX]
    jmp     .ret

.ppoll:                                 ; (fds, nfds, ...): fd 0 only
    cmp     qword [rbx + S_RSI], 1
    jne     .zero
    mov     rax, [rbx + S_RDI]
    cmp     dword [rax], 0
    jne     .zero
    call    fp_save
.poll_again:
    call    guest_poll
    cmp     rax, 2                      ; 2: let the platform run first
    jne     .polled
    mov     edi, 2
    call    la_yield                    ; la_resume returns 2
    jmp     .poll_again
.polled:
    mov     [rbx + S_RAX], rax
    call    fp_restore
    cmp     qword [rbx + S_RAX], 0
    je      .zero
    mov     rax, [rbx + S_RDI]
    mov     word [rax + 6], 1           ; POLLIN
    mov     eax, 1
    jmp     .ret

.clock:                                 ; (clock, timespec)
    call    plat_clock_ns
    xor     edx, edx
    mov     ecx, 1000000000
    div     rcx
    mov     rcx, [rbx + S_RSI]
    mov     [rcx], rax
    mov     [rcx + 8], rdx
    jmp     .zero

.mmap:                                  ; (addr, len, prot, flags, fd, off)
    cmp     dword [rbx + S_R8], -1
    jne     .mmap_file
    mov     rdi, [rbx + S_RSI]
    cmp     rdi, LA_WORKER_STACK        ; a thread stack: with a guard page
    jne     .mmap_heap
    call    plat_stack_alloc
    jmp     .mmap_got
.mmap_heap:
    call    plat_alloc
.mmap_got:
    test    rax, rax
    jnz     .ret
    mov     rax, -ENOMEM
    jmp     .ret
.mmap_file:
    mov     rax, [rbx + S_R8]
    call    fd_slot_rax
    test    rax, rax
    jz      .ebadf
    mov     rax, [rax]                  ; the file is in memory already
    add     rax, [rbx + S_R9]
    jmp     .ret

.munmap:                                ; (addr, len): files stay
    mov     rdi, [rbx + S_RDI]
    lea     rcx, [rel g_la_files]
    mov     rdx, [rel g_la_nfiles]
.mu:
    test    rdx, rdx
    jz      .mu_free
    mov     rax, [rcx + 8]
    cmp     rdi, rax
    jb      .mu_next
    add     rax, [rcx + 16]
    cmp     rdi, rax
    jb      .zero
.mu_next:
    add     rcx, 24
    dec     rdx
    jmp     .mu
.mu_free:
    mov     rsi, [rbx + S_RSI]
    call    plat_free
    jmp     .zero

.openat:                                ; (dirfd, path, flags, mode)
    test    qword [rbx + S_RDX], 3
    jz      .open_ro
    mov     rax, -EROFS
    jmp     .ret
.open_ro:
    lea     r12, [rel g_la_files]
    mov     r13, [rel g_la_nfiles]
.of:
    test    r13, r13
    jz      .enoent
    mov     rdi, [r12]
    mov     rsi, [rbx + S_RSI]
    call    strcaseeq
    test    eax, eax
    jnz     .of_found
    add     r12, 24
    dec     r13
    jmp     .of
.of_found:
    lea     rcx, [rel g_la_fds]
    xor     edx, edx
.slot:
    cmp     edx, LA_MAX_FDS
    jae     .enoent
    mov     rax, rdx
    shl     rax, 5
    add     rax, rcx
    cmp     qword [rax], 0
    je      .slot_take
    inc     edx
    jmp     .slot
.slot_take:
    mov     rsi, [r12 + 8]
    mov     [rax], rsi
    mov     rsi, [r12 + 16]
    mov     [rax + 8], rsi
    mov     qword [rax + 16], 0
    lea     eax, [rdx + 3]
    jmp     .ret
.enoent:
    mov     rax, -ENOENT
    jmp     .ret

.close:
    call    fd_slot
    test    rax, rax
    jz      .zero
    mov     qword [rax], 0
    jmp     .zero

.fstat:                                 ; (fd, struct stat *)
    call    fd_slot
    test    rax, rax
    jz      .ebadf
    mov     r12, [rax + 8]
    mov     rdi, [rbx + S_RSI]
    xor     esi, esi
    mov     edx, 144
    call    k_memset
    mov     rdi, [rbx + S_RSI]
    mov     dword [rdi + 24], 0x8124    ; st_mode: S_IFREG | 0444
    mov     [rdi + 48], r12             ; st_size
    jmp     .zero

.affinity:                              ; (pid, len, mask)
    cmp     qword [rbx + S_RSI], 8
    jae     .aff
    mov     rax, -EINVAL
    jmp     .ret
.aff:
    call    plat_ncpus
    mov     rdx, -1
    cmp     rax, 64
    jae     .aff_set
    mov     ecx, eax
    mov     edx, 1
    shl     rdx, cl
    dec     rdx
.aff_set:
    mov     rcx, [rbx + S_RDX]
    mov     [rcx], rdx
    mov     eax, 8
    jmp     .ret

.clone:                                 ; (flags, stack, ...)
    mov     eax, 1
.clone_lock:
    xchg    [rel g_la_clone_busy], eax  ; one child in flight at a time
    test    eax, eax
    jz      .clone_go
    pause
    mov     eax, 1
    jmp     .clone_lock
.clone_go:
    lea     rdi, [rel g_la_clone_frame]
    mov     rsi, rbx
    mov     edx, S_SIZE
    call    k_memcpy
    lea     rsi, [rel g_la_clone_frame]
    mov     qword [rsi + S_RAX], 0      ; the child sees clone() = 0
    mov     rax, [rbx + S_RSI]
    mov     [rsi + S_RSP], rax          ; on its new stack
    lea     rdi, [rel la_thread]
    call    plat_cpu_start
    test    rax, rax
    jns     .clone_ok
    mov     dword [rel g_la_clone_busy], 0
    mov     rax, -EAGAIN
    jmp     .ret
.clone_ok:
    add     rax, 1000                   ; thread id
    jmp     .ret

.exit:                                  ; this thread only
    jmp     plat_cpu_park

.exit_group:
    mov     rax, [rbx + S_RDI]
    mov     [rel g_la_exit_code], rax
    mov     qword [rel g_la_dead], 1
    mov     edi, 1
    call    la_yield
    lea     rdi, [rel s_resumed]
    call    plat_fatal

; fd_slot() -> rax = the g_la_fds record of the fd in the frame's rdi, or 0
fd_slot:
    mov     rax, [rbx + S_RDI]
fd_slot_rax:
    sub     rax, 3
    cmp     rax, LA_MAX_FDS
    jae     .no
    shl     rax, 5
    lea     rcx, [rel g_la_fds]
    add     rax, rcx
    cmp     qword [rax], 0
    je      .no
    ret
.no:
    xor     eax, eax
    ret

; strcaseeq(rdi, rsi = strings) -> rax = 1 if equal ignoring ASCII case
; (FAT names come in capitals)
strcaseeq:
.l: movzx   eax, byte [rdi]
    movzx   ecx, byte [rsi]
    lea     edx, [rax - 'a']
    cmp     edx, 25
    ja      .a
    sub     eax, 32
.a: lea     edx, [rcx - 'a']
    cmp     edx, 25
    ja      .c
    sub     ecx, 32
.c: cmp     eax, ecx
    jne     .no
    test    eax, eax
    jz      .yes
    inc     rdi
    inc     rsi
    jmp     .l
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; la_thread(rdi = &g_la_clone_frame): first code of a cloned thread, on its
; core's kernel stack
la_thread:
    call    la_msrs
    sub     rsp, S_SIZE + 8
    mov     rsi, rdi
    mov     rdi, rsp
    mov     edx, S_SIZE
    call    k_memcpy
    mov     dword [rel g_la_clone_busy], 0
    mov     rbx, rsp
    xor     eax, eax
    jmp     la_syscall.ret

section .rodata
s_resumed:      db "guest resumed after exit", 0

section .bss
alignb 16
g_la_clone_frame: resb S_SIZE
g_la_files:     resb LA_MAX_FILES * 24  ; name, data, length
g_la_fds:       resb LA_MAX_FDS * 32    ; data, length, position
g_la_nfiles:    resq 1
g_la_xsave:     resq 1                  ; XSAVE area (4 KiB aligned)
g_la_xsave_ok:  resq 1
g_la_plat_sp:   resq 1
g_la_guest_sp:  resq 1                  ; initial stack of the guest
g_la_guest_ksp: resq 1                  ; where la_yield left the guest
g_la_exit_code: resq 1
g_la_fresh:     resq 1
g_la_dead:      resq 1
g_la_clone_busy: resq 1
