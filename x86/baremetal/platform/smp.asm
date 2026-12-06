; ============================================================================
; smp.asm -- the other cores, events, and a parallel-for pool (x86-64).
;
; CPUs come from the ACPI MADT (local APIC and local x2APIC entries). At
; boot every core is started at once: INIT to each, 10 ms, then SIPI (twice
; for a core that has not answered) with the vector of a page below 1 MiB
; that holds a 16 -> 32 -> 64-bit start sequence (the shape of upstream's
; 02-baremetal-os/smp.asm trampoline, made position independent: efi.asm
; asks the firmware for the page). A started core loads the boot core's page
; tables, GDT and IDT, takes its own kernel stack, and parks; it then runs
; one function at a time (plat_cpu_start). The local APIC is driven in
; xAPIC (MMIO) or x2APIC (MSR) mode, whichever the firmware left on.
;
; No interrupts, no scheduler: one job per core, everything polled. A
; parked core spins on its sequence word with PAUSE (the counterpart of WFE
; on the ARM platform).
;
;   plat_ncpus()                 usable cores, the boot core included
;   plat_cpu_start(fn, arg)      run fn(arg) on a parked core -> cpu index or -1
;   plat_cpu_park()              (on a secondary) drop the current job, park
;   plat_event_seq/wait/wake     sleep until someone signals
;   plat_parallel_for(fn, arg, n)  fn(arg, i, worker) for i in 0..n-1 on all
;                                free cores plus the caller; returns when done
; The API and the pool's logic are those of aarch64/baremetal/platform/smp.s.
; ============================================================================

%include "bm.inc"

%define MB_EFER         0xFE8           ; mailbox in the start page: EFER bits besides LME
%define MB_CR3          0xFF0
%define MB_ENTRY        0xFF8
%define INIT_DELAY_US   10000
%define SIPI_DELAY_US   200
%define START_WAIT_US   200000

extern acpi_find, plat_alloc, clock_delay_us, plat_clock_ns, kputs, kputu, kputx
extern g_cfg, g_pml4, g_gdt_ptr, g_idt_ptr, cpu_regs_init, k_memcpy
extern plat_stack_alloc, pt_set, tss_load, g_nx

section .text
global cpu_discover, cpu_init, plat_ncpus, plat_cpu_start, plat_cpu_park, plat_cpu_self
global plat_event_seq, plat_event_wait, plat_event_wake, plat_parallel_for
global g_cpus, g_ncpus, g_tramp_page, g_x2apic, g_gs_ok

; cpu_self_id() -> eax = this core's (x2)APIC id from CPUID. Clobbers rbx, rcx, rdx.
cpu_self_id:
    xor     eax, eax
    cpuid
    cmp     eax, 0x0B
    jb      .leaf1
    mov     eax, 0x0B
    xor     ecx, ecx
    cpuid
    test    ebx, ebx
    jz      .leaf1
    mov     eax, edx
    ret
.leaf1:
    mov     eax, 1
    cpuid
    shr     ebx, 24
    mov     eax, ebx
    ret

; ----------------------------------------------------------------------------
; cpu_discover(): fill g_cpus from the MADT. Reads tables and writes globals
; only, so efi.asm calls it before ExitBootServices (plat_ncpus for the
; engine's load step).
; ----------------------------------------------------------------------------
cpu_discover:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     r12, [rel g_cpus]
    call    cpu_self_id
    mov     r13d, eax                   ; boot core's id
    mov     [r12 + CPU_APIC_ID], rax
    mov     qword [r12 + CPU_STATE], CPU_RUN
    mov     qword [r12 + CPU_INDEX], 0
    mov     qword [rel g_ncpus], 1
    mov     edi, 'APIC'
    call    acpi_find
    test    rax, rax
    jz      .done
    mov     ecx, [rax + 4]
    lea     r14, [rax + rcx]            ; end
    lea     r15, [rax + 44]             ; first entry
    mov     ebx, 1                      ; cpus so far
.entry:
    lea     rax, [r15 + 2]
    cmp     rax, r14
    ja      .end
    movzx   eax, byte [r15]             ; type
    movzx   ecx, byte [r15 + 1]         ; length
    test    ecx, ecx
    jz      .end
    cmp     eax, 0                      ; processor local APIC
    jne     .x2
    test    byte [r15 + 4], 1           ; enabled
    jz      .next
    movzx   edx, byte [r15 + 3]
    jmp     .record
.x2:
    cmp     eax, 9                      ; processor local x2APIC
    jne     .next
    test    byte [r15 + 8], 1
    jz      .next
    mov     edx, [r15 + 4]
.record:
    cmp     edx, r13d
    je      .next
    cmp     ebx, MAX_CPUS
    jae     .next
    xor     r8d, r8d                    ; listed twice (both entry types)?
.dup:
    cmp     r8d, ebx
    jae     .new
    mov     r9, r8
    shl     r9, 7                       ; * CPU_SIZE
    cmp     [r12 + r9 + CPU_APIC_ID], rdx
    je      .next
    inc     r8d
    jmp     .dup
.new:
    mov     r9, rbx
    shl     r9, 7
    mov     [r12 + r9 + CPU_APIC_ID], rdx
    mov     [r12 + r9 + CPU_INDEX], rbx
    mov     qword [r12 + r9 + CPU_STATE], CPU_OFF
    inc     ebx
.next:
    movzx   ecx, byte [r15 + 1]
    add     r15, rcx
    jmp     .entry
.end:
    mov     [rel g_ncpus], rbx
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

plat_ncpus:
    mov     rax, [rel g_ncpus]
    ret

; plat_cpu_self() -> rax = index of the calling core
plat_cpu_self:
    mov     rax, [gs:CPU_INDEX]
    ret

; ----------------------------------------------------------------------------
; cpu_init(): after ExitBootServices, page tables and clock. The boot core's
; record becomes its GS base; the local APIC mode is read (or switched to
; x2APIC with x2apic=1); every other core is started and parks.
; ----------------------------------------------------------------------------
cpu_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     r12, [rel g_cpus]
    xor     ecx, ecx                    ; every record points at itself
.self:
    mov     rax, rcx
    shl     rax, 7
    lea     rdx, [r12 + rax]
    mov     [rdx + CPU_SELF], rdx
    inc     ecx
    cmp     ecx, MAX_CPUS
    jb      .self
    mov     rax, r12
    mov     rdx, r12
    shr     rdx, 32
    mov     ecx, MSR_GS_BASE
    wrmsr
    mov     qword [rel g_gs_ok], 1

    ; local APIC: base and mode
    mov     ecx, MSR_APIC_BASE
    rdmsr
    mov     r13d, eax
    mov     r14d, edx
    lea     rax, [rel g_cfg]
    mov     rax, [rax + CFG_X2APIC]
    test    rax, rax
    jz      .mode
    cmp     byte [rax], '1'
    jne     .mode
    test    r13d, 1 << 10
    jnz     .mode
    mov     eax, 1
    cpuid
    test    ecx, 1 << 21                ; x2APIC supported
    jnz     .x2_try
    KPUTS   `cpu: x2apic=1, but this CPU has no x2APIC\n`
    jmp     .mode
.x2_try:
    mov     eax, r13d
    or      eax, (1 << 10) | (1 << 11)
    mov     edx, r14d
    mov     ecx, MSR_APIC_BASE
    wrmsr
    mov     ecx, MSR_APIC_BASE
    rdmsr
    mov     r13d, eax
    test    eax, 1 << 10
    jnz     .mode
    KPUTS   `cpu: x2apic=1, but the local APIC stayed in xAPIC mode\n`
.mode:
    mov     eax, r13d
    and     eax, ~0xFFF
    mov     edx, r14d
    shl     rdx, 32
    or      rax, rdx
    mov     [rel g_lapic], rax
    xor     eax, eax
    test    r13d, 1 << 10
    setnz   al
    mov     [rel g_x2apic], rax
    ; software-enable the local APIC (spurious vector 0xFF); its interrupts
    ; never reach the core (IF stays clear)
    test    eax, eax
    jnz     .svr_x2
    mov     rdx, [rel g_lapic]
    or      dword [rdx + LAPIC_SVR], 0x1FF
    jmp     .svr_done
.svr_x2:
    mov     ecx, MSR_X2APIC_SVR
    rdmsr
    or      eax, 0x1FF
    wrmsr
.svr_done:
    KPUTS   "cpu: local APIC "
    cmp     qword [rel g_x2apic], 0
    jne     .say_x2
    KPUTS   "xAPIC at "
    mov     rdi, [rel g_lapic]
    call    kputx
    jmp     .said
.say_x2:
    KPUTS   "x2APIC"
.said:
    KPUTS   `, boot core id `
    mov     rdi, [r12 + CPU_APIC_ID]
    call    kputu
    KPUTS   `\n`
    mov     qword [rel g_cpus_up], 1
    cmp     qword [rel g_ncpus], 1
    jbe     .ret
    cmp     qword [rel g_tramp_page], 0
    je      .one
    call    cpu_wake_all
    jmp     .ret
.one:
    mov     qword [rel g_ncpus], 1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ipi(edi = destination id, esi = ICR low word). Clobbers rax, rcx, rdx.
ipi:
    cmp     qword [rel g_x2apic], 0
    jne     .x2
    mov     rdx, [rel g_lapic]
    mov     dword [rdx + LAPIC_ESR], 0
    mov     eax, edi
    shl     eax, 24
    mov     [rdx + LAPIC_ICR_HI], eax
    mov     [rdx + LAPIC_ICR_LO], esi
    mov     ecx, 1000000
.wait:
    test    dword [rdx + LAPIC_ICR_LO], 1 << 12 ; delivery status
    jz      .ok
    pause
    dec     ecx
    jnz     .wait
.ok:
    ret
.x2:
    mov     eax, esi
    mov     edx, edi
    mov     ecx, MSR_X2APIC_ICR
    wrmsr
    ret

; ----------------------------------------------------------------------------
; cpu_wake_all(): copy the start sequence to the page below 1 MiB, give every
; core a kernel stack, INIT, wait, SIPI, SIPI again for the late ones, and
; wait for them to check in. Cores that never do are CPU_DEAD.
; ----------------------------------------------------------------------------
cpu_wake_all:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     r12, [rel g_cpus]
    mov     r13, [rel g_ncpus]
    call    plat_clock_ns
    mov     r15, rax                    ; start
    mov     rdi, [rel g_tramp_page]
    lea     rsi, [rel tramp_start]
    mov     edx, tramp_end - tramp_start
    call    k_memcpy
    mov     rdi, [rel g_tramp_page]
    mov     rax, [rel g_pml4]
    mov     [rdi + MB_CR3], eax
    lea     rax, [rel ap_entry64]
    mov     [rdi + MB_ENTRY], rax
    xor     eax, eax
    cmp     qword [rel g_nx], 0
    je      .efer
    mov     eax, 1 << 11                ; NXE: the page tables use bit 63
.efer:
    mov     [rdi + MB_EFER], eax
    lea     rsi, [rdi + 4096]           ; read/execute while the cores start
    mov     edx, 3                      ; PG_CODE
    call    pt_set
    mov     ebx, 1
.stacks:
    cmp     rbx, r13
    jae     .init
    mov     r14, rbx
    shl     r14, 7
    mov     edi, ESTACK_SIZE
    call    plat_stack_alloc
    test    rax, rax
    jz      .nostack
    add     rax, ESTACK_SIZE
    mov     [r12 + r14 + CPU_ESTACK], rax
    mov     edi, KSTACK_SIZE
    call    plat_stack_alloc
    test    rax, rax
    jz      .nostack
    add     rax, KSTACK_SIZE
    mov     [r12 + r14 + CPU_KSTACK], rax
    jmp     .snext
.nostack:
    mov     qword [r12 + r14 + CPU_STATE], CPU_DEAD
    inc     qword [rel g_cpus_dead]
.snext:
    inc     ebx
    jmp     .stacks
.init:
    mov     ebx, 1
.init_l:
    cmp     rbx, r13
    jae     .init_wait
    mov     r14, rbx
    shl     r14, 7
    cmp     qword [r12 + r14 + CPU_STATE], CPU_OFF
    jne     .init_n
    mov     edi, [r12 + r14 + CPU_APIC_ID]
    mov     esi, 0x00004500             ; INIT, assert
    call    ipi
.init_n:
    inc     ebx
    jmp     .init_l
.init_wait:
    mov     edi, INIT_DELAY_US
    call    clock_delay_us
    mov     r14d, 2                     ; two SIPI rounds
.sipi:
    mov     rax, [rel g_tramp_page]
    shr     eax, 12
    or      eax, 0x00004600             ; start-up, vector = page number
    mov     [rel g_sipi], eax
    mov     ebx, 1
.sipi_l:
    cmp     rbx, r13
    jae     .sipi_wait
    mov     rax, rbx
    shl     rax, 7
    cmp     qword [r12 + rax + CPU_STATE], CPU_OFF ; not checked in yet
    jne     .sipi_n
    mov     edi, [r12 + rax + CPU_APIC_ID]
    mov     esi, [rel g_sipi]
    call    ipi
.sipi_n:
    inc     ebx
    jmp     .sipi_l
.sipi_wait:
    mov     edi, SIPI_DELAY_US
    call    clock_delay_us
    dec     r14d
    jnz     .sipi
    call    plat_clock_ns               ; wait for every core to check in
    lea     r14, [rax + START_WAIT_US * 1000]
.wait:
    mov     rax, [rel g_cpus_up]
    mov     rcx, [rel g_cpus_dead]
    add     rax, rcx
    cmp     rax, r13
    jae     .waited
    call    plat_clock_ns
    cmp     rax, r14
    jae     .waited
    pause
    jmp     .wait
.waited:
    mov     rdi, [rel g_tramp_page]     ; the start page is done with
    lea     rsi, [rdi + 4096]
    xor     edx, edx                    ; PG_NONE
    call    pt_set
    mov     ebx, 1
.dead:
    cmp     rbx, r13
    jae     .report
    mov     rax, rbx
    shl     rax, 7
    lea     rdx, [r12 + rax + CPU_STATE]
    mov     eax, CPU_OFF                ; never checked in: given up on
    mov     ecx, CPU_DEAD
    lock cmpxchg [rdx], rcx
.dn:
    inc     ebx
    jmp     .dead
.report:
    KPUTS   "cpu: "
    mov     rdi, [rel g_cpus_up]
    call    kputu
    KPUTS   " of "
    mov     rdi, r13
    call    kputu
    KPUTS   " cores started in "
    call    plat_clock_ns
    sub     rax, r15
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     rdi, rax
    call    kputu
    KPUTS   ` us\n`
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; ap_entry64: the start sequence jumps here in 64-bit mode, on the boot
; core's page tables, with no stack yet.
; ----------------------------------------------------------------------------
ap_entry64:
    lgdt    [rel g_gdt_ptr]
    mov     ax, 0x10
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    xor     eax, eax
    mov     fs, ax
    mov     gs, ax
    lidt    [rel g_idt_ptr]             ; (CS 0x08 is the same descriptor in both GDTs)
    ; this core's record, by APIC id (CPUID needs no stack)
    xor     eax, eax
    cpuid
    cmp     eax, 0x0B
    jb      .l1
    mov     eax, 0x0B
    xor     ecx, ecx
    cpuid
    test    ebx, ebx
    jz      .l1
    mov     r8d, edx
    jmp     .look
.l1:
    mov     eax, 1
    cpuid
    shr     ebx, 24
    mov     r8d, ebx
.look:
    lea     r9, [rel g_cpus]
    mov     r10, [rel g_ncpus]
    mov     ecx, 1
.lk:
    cmp     rcx, r10
    jae     .lost
    mov     rax, rcx
    shl     rax, 7
    lea     r11, [r9 + rax]
    cmp     [r11 + CPU_APIC_ID], r8
    je      .mine
    inc     ecx
    jmp     .lk
.lost:
    cli
    hlt
    jmp     .lost
.mine:
    mov     eax, CPU_OFF                ; claim it, unless the boot core gave up on it
    mov     ecx, CPU_RUN
    lock cmpxchg [r11 + CPU_STATE], rcx
    jne     .lost
    mov     rsp, [r11 + CPU_KSTACK]
    mov     rax, r11
    mov     rdx, r11
    shr     rdx, 32
    mov     ecx, MSR_GS_BASE
    wrmsr
    mov     edi, [r11 + CPU_INDEX]      ; its TSS: exceptions on its own exception stack
    mov     rsi, [r11 + CPU_ESTACK]
    call    tss_load
    call    cpu_regs_init               ; FPU / SSE / AVX state, PAT (kernel.asm)
    lock inc qword [rel g_cpus_up]
    ; fall through

; plat_cpu_park(): (on a secondary) drop the current job and park
plat_cpu_park:
    mov     rbx, [gs:CPU_SELF]
    mov     rsp, [rbx + CPU_KSTACK]
    mov     r12, [rbx + CPU_SEQ]
    mov     qword [rbx + CPU_STATE], CPU_PARKED
.wait:
    pause
    cmp     [rbx + CPU_SEQ], r12
    je      .wait
    mov     rax, cr3                    ; drop translations other cores have changed
    mov     cr3, rax                    ; since (start page, freed stacks)
    xor     ebp, ebp
    mov     rdi, [rbx + CPU_ARG]
    call    [rbx + CPU_FN]
    jmp     plat_cpu_park

; ----------------------------------------------------------------------------
; plat_cpu_start(rdi = fn, rsi = arg) -> rax = cpu index, or -1 if no core is free
; ----------------------------------------------------------------------------
plat_cpu_start:
    mov     eax, 1
.lock:
    xchg    [rel g_cpu_lock], eax
    test    eax, eax
    jz      .locked
    pause
    mov     eax, 1
    jmp     .lock
.locked:
    lea     r8, [rel g_cpus]
    mov     r9, [rel g_ncpus]
    mov     ecx, 1
.l: cmp     rcx, r9
    jae     .none
    mov     rax, rcx
    shl     rax, 7
    lea     rdx, [r8 + rax]
    cmp     qword [rdx + CPU_STATE], CPU_PARKED
    je      .take
    inc     ecx
    jmp     .l
.take:
    mov     [rdx + CPU_FN], rdi
    mov     [rdx + CPU_ARG], rsi
    mov     qword [rdx + CPU_STATE], CPU_RUN
    lock inc qword [rdx + CPU_SEQ]
    mov     rax, rcx
    jmp     .out
.none:
    mov     rax, -1
.out:
    mov     dword [rel g_cpu_lock], 0
    ret

; ---- events: a global sequence number; a waiter spins until it moves ------
plat_event_seq:
    mov     eax, [rel g_event_seq]
    ret

; plat_event_wait(edi = sequence read earlier): returns once it has moved
plat_event_wait:
    cmp     [rel g_event_seq], edi
    jne     .r
    pause
    jmp     plat_event_wait
.r: ret

plat_event_wake:
    lock inc dword [rel g_event_seq]
    ret

; ----------------------------------------------------------------------------
; plat_parallel_for(rdi = fn, rsi = arg, rdx = n)
; fn(arg, index, worker) runs once for every index in 0..n-1; worker is 0 for
; the caller and 1.. for pool cores. The pool takes every core that is free
; at the first call. One caller at a time.
; Job word: generation << 32 | next index; claims are compare-and-swap on the
; whole word, so a core late for an old job cannot claim from a new one.
; ----------------------------------------------------------------------------
%define PF_WORD         0
%define PF_DONE         8
%define PF_FN           16
%define PF_ARG          24
%define PF_N            32

plat_parallel_for:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    test    r14, r14
    jz      .ret
    lea     rbx, [rel g_pf]
    cmp     qword [rel g_pf_started], 0
    jne     .go
    mov     qword [rel g_pf_started], 1
    mov     r15d, 1
.start:
    lea     rdi, [rel pf_worker]
    mov     rsi, r15
    call    plat_cpu_start
    test    rax, rax
    js      .go
    inc     r15
    jmp     .start
.go:
    mov     [rbx + PF_FN], r12
    mov     [rbx + PF_ARG], r13
    mov     [rbx + PF_N], r14
    mov     qword [rbx + PF_DONE], 0
    mov     rax, [rbx + PF_WORD]
    shr     rax, 32
    inc     rax
    shl     rax, 32                     ; next generation, index 0
    mov     [rbx + PF_WORD], rax        ; (x86 stores are release stores)
    call    plat_event_wake
    xor     edi, edi
    call    pf_claim
.wait:                                  ; wait for the other cores
    cmp     [rbx + PF_DONE], r14
    jae     .ret
    pause
    jmp     .wait
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pf_claim(rdi = worker id): run indices of the current job until none is left
pf_claim:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    lea     rbx, [rel g_pf]
.l: mov     rax, [rbx + PF_WORD]        ; generation | next
    mov     r13, [rbx + PF_FN]
    mov     r14, [rbx + PF_ARG]
    mov     r15d, eax                   ; index
    cmp     r15, [rbx + PF_N]
    jae     .ret
    lea     rcx, [rax + 1]
    lock cmpxchg [rbx + PF_WORD], rcx
    jne     .l
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, r12
    call    r13
    lock inc qword [rbx + PF_DONE]
    jmp     .l
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pool core: wait for a new generation, claim, repeat
pf_worker:
    mov     r12, rdi
    lea     rbx, [rel g_pf]
    xor     r13d, r13d                  ; generation served last
    sub     rsp, 8
.l: call    plat_event_seq
    mov     r14d, eax
    mov     rax, [rbx + PF_WORD]
    shr     rax, 32
    cmp     rax, r13
    jne     .new
    mov     edi, r14d
    call    plat_event_wait
    jmp     .l
.new:
    mov     r13, rax
    mov     rdi, r12
    call    pf_claim
    jmp     .l

; ============================================================================
; Start sequence, copied to the page below 1 MiB (g_tramp_page = P). A core
; arrives in real mode with CS = P >> 4, IP = 0. Only differences of labels
; in this block are used, so it has no relocations; the linear addresses it
; needs are computed from CS. Selectors: 0x08 64-bit code, 0x10 data,
; 0x18 32-bit code, 0x20 32-bit data (the kernel GDT has the same first two).
; ============================================================================
section .rodata
align 16
tramp_start:
bits 16
default abs
    cli
    cld
    mov     ax, cs
    mov     ds, ax
    movzx   ebx, ax
    shl     ebx, 4                      ; ebx = P
    lea     eax, [ebx + (tramp_gdt - tramp_start)]
    mov     [tramp_gdtr + 2 - tramp_start], eax
    o32 lgdt [tramp_gdtr - tramp_start]
    lea     eax, [ebx + (tramp_pm32 - tramp_start)]
    mov     [tramp_far32 - tramp_start], eax
    mov     word [tramp_far32 + 4 - tramp_start], 0x18
    mov     eax, cr0
    or      eax, 1                      ; protected mode
    mov     cr0, eax
    o32 jmp far [tramp_far32 - tramp_start]
bits 32
tramp_pm32:
    mov     ax, 0x20
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    mov     eax, [ebx + MB_CR3]         ; the boot core's PML4 (below 4 GiB)
    mov     cr3, eax
    mov     eax, cr4
    or      eax, 1 << 5                 ; PAE
    mov     cr4, eax
    mov     ecx, MSR_EFER
    rdmsr
    or      eax, 1 << 8                 ; long mode
    or      eax, [ebx + MB_EFER]        ; and NXE where the tables use it
    wrmsr
    lea     eax, [ebx + (tramp_lm64 - tramp_start)]
    mov     [ebx + tramp_far64 - tramp_start], eax ; (the page is read-only once paging is on)
    mov     word [ebx + tramp_far64 + 4 - tramp_start], 0x08
    mov     eax, 0x80010031             ; PG, WP, NE, ET, PE; caches on (CD = NW = 0)
    mov     cr0, eax
    jmp     far [ebx + tramp_far64 - tramp_start]
bits 64
tramp_lm64:
    mov     ax, 0x10
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    mov     ebx, ebx                    ; upper halves are undefined after the switch
    jmp     [rbx + MB_ENTRY]
align 8
tramp_gdt:                              ; accessed bits set: the CPU need not write
    dq      0                           ; them once the page is read-only
    dq      0x00AF9B000000FFFF          ; 0x08 64-bit code
    dq      0x00CF93000000FFFF          ; 0x10 data
    dq      0x00CF9B000000FFFF          ; 0x18 32-bit code
    dq      0x00CF93000000FFFF          ; 0x20 32-bit data
tramp_gdt_end:
align 4
tramp_gdtr:
    dw      tramp_gdt_end - tramp_gdt - 1
    dd      0
tramp_far32:
    dd      0
    dw      0
tramp_far64:
    dd      0
    dw      0
tramp_end:

bits 64
default rel

section .bss
alignb 64
g_pf:           resb 64
g_event_seq:    resq 1
g_cpu_lock:     resq 1
g_ncpus:        resq 1
g_cpus_up:      resq 1                  ; cores checked in, the boot core included
g_cpus_dead:    resq 1
g_pf_started:   resq 1
g_tramp_page:   resq 1
g_lapic:        resq 1
g_x2apic:       resq 1
g_sipi:         resq 1
g_gs_ok:        resq 1
alignb 64
g_cpus:         resb MAX_CPUS * CPU_SIZE
