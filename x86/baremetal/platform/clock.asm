; ============================================================================
; clock.asm -- time on x86-64: the TSC, with its frequency from the first
; source that has it (LLM.CFG clock= picks one):
;
;   cpuid    CPUID leaf 0x15: crystal frequency times the TSC/crystal ratio
;            (Intel since Skylake, when the crystal frequency is filled in)
;   hv       the hypervisor's own figure: CPUID leaf 0x40000010 (TSC kHz;
;            VMware's interface, offered by KVM / QEMU and others), or the
;            Hyper-V TSC frequency MSR 0x40000022 when Hyper-V says it may
;            be read
;   hpet     measured against the HPET main counter (ACPI HPET table)
;   pmtimer  measured against the ACPI PM timer (FADT, 3.579545 MHz)
;   pit      measured against PIT channel 2 (1.193182 MHz)
;   stall    measured by efi.asm against the firmware's Stall(20 ms)
;
; auto (the default) takes the first of these that answers. One reference
; is measured even when CPUID gives the frequency, as a cross-check: the
; first of hpet, pmtimer, pit that exists (or the one clock= names); trace=1
; measures all of them. A measurement counts the TSC over 10 ms of the
; reference, three times, and keeps the median; a run whose reads were held
; up (an emulated core not scheduled) is taken again. The boot line lists every
; figure there is, so a log shows how far they agree.
;
;   plat_clock_ns()     nanoseconds since efi_entry (the TSC from there)
;   plat_unix_time()    seconds since 1970 (from the firmware's GetTime)
;   clock_delay_us(n)   spin for n microseconds
;   clock_ms(ticks)     TSC ticks -> milliseconds
; The TSC is taken to be invariant and the same on every core, as the
; clouds' hypervisors give it; the boot line says when CPUID does not
; promise invariance.
; ============================================================================

%include "bm.inc"

%define WINDOW_MS       10
%define SRC_NONE        0
%define SRC_CPUID       1
%define SRC_HV          2
%define SRC_HPET        3
%define SRC_PMTIMER     4
%define SRC_PIT         5
%define SRC_STALL       6
%define SRC_COUNT       7

extern acpi_find, g_cfg, kputs, kputu, k_streq, g_boot_t0, g_epoch_base, g_epoch_tsc

section .text
global clock_init, plat_clock_ns, plat_unix_time, clock_delay_us, clock_ms
global g_tsc_hz, g_tsc_stall_hz

; rdtsc64 -> rax. Clobbers rdx.
%macro  RDTSC64 0
    rdtsc
    shl     rdx, 32
    or      rax, rdx
%endmacro

; ----------------------------------------------------------------------------
; clock_init(): fill g_khz[] for every source that answers, pick one, print
; ----------------------------------------------------------------------------
clock_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    ; cpuid 0x15
    xor     eax, eax
    cpuid
    cmp     eax, 0x15
    jb      .hv
    mov     eax, 0x15
    cpuid                               ; eax = denominator, ebx = numerator, ecx = crystal Hz
    test    eax, eax
    jz      .hv
    test    ebx, ebx
    jz      .hv
    test    ecx, ecx
    jz      .hv
    mov     r8d, eax
    mov     eax, ecx
    mul     rbx                         ; crystal * numerator
    div     r8                          ; / denominator = Hz
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     [rel g_khz + 8 * SRC_CPUID], rax
.hv:
    mov     eax, 1
    cpuid
    test    ecx, 1 << 31                ; running under a hypervisor
    jz      .hpet
    mov     eax, 0x40000000
    cpuid
    mov     r12d, eax                   ; highest hypervisor leaf
    cmp     ebx, 'Micr'                 ; "Microsoft Hv"
    jne     .vmw
    cmp     ecx, 'osof'
    jne     .vmw
    cmp     r12d, 0x40000003
    jb      .hpet
    mov     eax, 0x40000003
    cpuid
    test    eax, 1 << 11                ; AccessFrequencyMsrs
    jz      .hpet
    mov     ecx, 0x40000022             ; HV_X64_MSR_TSC_FREQUENCY (Hz)
    rdmsr
    shl     rdx, 32
    or      rax, rdx
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     [rel g_khz + 8 * SRC_HV], rax
    jmp     .hpet
.vmw:
    cmp     r12d, 0x40000010
    jb      .hpet
    mov     eax, 0x40000010
    cpuid
    mov     eax, eax                    ; TSC kHz
    mov     [rel g_khz + 8 * SRC_HV], rax
.hpet:
    call    plan                        ; which references to measure
    mov     edi, 'HPET'
    call    acpi_find
    test    rax, rax
    jz      .pmt
    mov     rbx, [rax + 44]             ; register block
    test    rbx, rbx
    jz      .pmt
    mov     [rel g_hpet], rbx
    mov     rax, [rbx]                  ; capabilities
    shr     rax, 32                     ; period, fs
    test    eax, eax
    jz      .pmt
    mov     ecx, eax
    mov     rax, 1000000000000000
    xor     edx, edx
    div     rcx                         ; Hz
    mov     r12, rax
    or      qword [rbx + 0x10], 1       ; ENABLE_CNF: the main counter runs
    mov     r13d, 0xFFFFFFFF            ; a 32-bit counter unless COUNT_SIZE_CAP
    test    dword [rbx], 1 << 13
    jz      .hpet32
    mov     r13, -1
.hpet32:
    mov     edi, SRC_HPET
    call    want_src
    test    eax, eax
    jz      .pmt
    lea     rdi, [rel ref_hpet]
    mov     rsi, r12
    mov     rdx, r13
    call    measure3
    mov     [rel g_khz + 8 * SRC_HPET], rax
.pmt:
    mov     edi, 'FACP'
    call    acpi_find
    test    rax, rax
    jz      .pit
    test    dword [rax + 112], 1 << 20  ; hardware-reduced ACPI: no PM timer
    jnz     .pit
    mov     ebx, [rax + 76]             ; PM_TMR_BLK
    test    ebx, ebx
    jnz     .pmt_port
    cmp     dword [rax + 4], 220        ; X_PM_TMR_BLK, if the table has it
    jb      .pit
    cmp     byte [rax + 208], 1         ; system I/O space
    jne     .pit
    mov     ebx, [rax + 212]
    test    ebx, ebx
    jz      .pit
.pmt_port:
    mov     [rel g_pmt_port], rbx
    mov     r13d, 0xFFFFFF
    test    dword [rax + 112], 1 << 8   ; TMR_VAL_EXT: 32 bits
    jz      .pmt24
    mov     r13d, 0xFFFFFFFF
.pmt24:
    mov     edi, SRC_PMTIMER
    call    want_src
    test    eax, eax
    jz      .pit
    lea     rdi, [rel ref_pmt]
    mov     esi, 3579545
    mov     rdx, r13
    call    measure3
    mov     [rel g_khz + 8 * SRC_PMTIMER], rax
.pit:
    mov     edi, SRC_PIT
    call    want_src
    test    eax, eax
    jz      .stall
    in      al, 0x61
    and     al, 0xFC
    or      al, 1                       ; gate on, speaker off
    out     0x61, al
    mov     al, 0xB4                    ; channel 2, lo/hi byte, mode 2
    out     0x43, al
    mov     al, 0xFF
    out     0x42, al
    out     0x42, al
    lea     rdi, [rel ref_pit]
    mov     esi, 1193182
    mov     edx, 0xFFFF
    call    measure3
    mov     [rel g_khz + 8 * SRC_PIT], rax
.stall:                                 ; the firmware's Stall(), measured before ExitBootServices
    mov     rax, [rel g_tsc_stall_hz]
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     [rel g_khz + 8 * SRC_STALL], rax

    ; pick: clock=NAME, else the first that answered
    xor     r14d, r14d
    lea     rax, [rel g_cfg]
    mov     r15, [rax + CFG_CLOCK]
    test    r15, r15
    jz      .auto
    mov     ebx, 1
.byname:
    cmp     ebx, SRC_COUNT
    jae     .auto
    lea     rax, [rel src_names]
    mov     rsi, [rax + rbx * 8]
    mov     rdi, r15
    call    k_streq
    test    eax, eax
    jz      .bn_next
    lea     rax, [rel g_khz]
    cmp     qword [rax + rbx * 8], 0
    je      .auto                       ; named, but it gave nothing
    mov     r14d, ebx
    jmp     .picked
.bn_next:
    inc     ebx
    jmp     .byname
.auto:
    mov     ebx, 1
.first:
    cmp     ebx, SRC_COUNT
    jae     .picked
    lea     rax, [rel g_khz]
    cmp     qword [rax + rbx * 8], 0
    jne     .take
    inc     ebx
    jmp     .first
.take:
    mov     r14d, ebx
.picked:
    mov     [rel g_src], r14
    lea     rax, [rel g_khz]
    mov     rax, [rax + r14 * 8]
    test    rax, rax
    jnz     .have
    mov     eax, 1000000                ; nothing at all: assume 1 GHz
.have:
    imul    rax, rax, 1000
    mov     [rel g_tsc_hz], rax
    mov     rcx, rax
    mov     rax, 1000000000 << 32     ; (fits: 1e9 * 2^32 < 2^63)
    xor     edx, edx
    div     rcx
    mov     [rel g_ns_mult], rax

    ; clock: TSC N kHz from SRC[, not invariant]; measured kHz: ...
    KPUTS   "clock: TSC "
    mov     rax, [rel g_tsc_hz]
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     rdi, rax
    call    kputu
    KPUTS   " kHz from "
    lea     rax, [rel src_names]
    mov     rdi, [rax + r14 * 8]
    call    kputs
    mov     eax, 0x80000000
    cpuid
    cmp     eax, 0x80000007
    jb      .noinv
    mov     eax, 0x80000007
    cpuid
    test    edx, 1 << 8
    jnz     .inv
.noinv:
    KPUTS   " (CPUID does not say invariant)"
.inv:
    KPUTS   "; sources kHz:"
    mov     ebx, 1
.list:
    cmp     ebx, SRC_COUNT
    jae     .listed
    lea     rax, [rel g_khz]
    mov     r12, [rax + rbx * 8]
    test    r12, r12
    jz      .ln
    KPUTS   " "
    lea     rax, [rel src_names]
    mov     rdi, [rax + rbx * 8]
    call    kputs
    KPUTS   " "
    mov     rdi, r12
    call    kputu
.ln:
    inc     ebx
    jmp     .list
.listed:
    KPUTS   `\n`
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; plan(): g_trace (trace=1: measure every reference) and g_named (the
; reference clock= names, or 0)
plan:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_cfg]
    xor     eax, eax
    mov     rcx, [rbx + CFG_TRACE]
    test    rcx, rcx
    jz      .t
    cmp     byte [rcx], '1'
    sete    al
.t: mov     [rel g_trace], rax
    mov     qword [rel g_named], 0
    mov     r12, [rbx + CFG_CLOCK]
    test    r12, r12
    jz      .r
    mov     ebx, SRC_HPET
.n: cmp     ebx, SRC_PIT
    ja      .r
    lea     rax, [rel src_names]
    mov     rsi, [rax + rbx * 8]
    mov     rdi, r12
    call    k_streq
    test    eax, eax
    jz      .nx
    mov     [rel g_named], rbx
    jmp     .r
.nx:
    inc     ebx
    jmp     .n
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; want_src(edi = SRC_HPET / SRC_PMTIMER / SRC_PIT) -> eax = 1 if it is to be
; measured: with trace=1 every one; the one clock= names; otherwise the first
; that exists (the source when CPUID gives no frequency, else a cross-check).
want_src:
    mov     eax, 1
    cmp     qword [rel g_trace], 0
    jne     .r
    mov     rcx, [rel g_named]
    cmp     rcx, rdi
    je      .r
    xor     eax, eax
    test    rcx, rcx
    jnz     .r
    mov     rcx, [rel g_khz + 8 * SRC_HPET]
    or      rcx, [rel g_khz + 8 * SRC_PMTIMER]
    or      rcx, [rel g_khz + 8 * SRC_PIT]
    setz    al
.r: ret

; measure3(rdi, rsi, rdx as for measure) -> rax = the median of three good
; measurements, taken in at most eight tries (a measurement whose reads were
; held up, as an emulator's core can be for longer than the PIT's 55 ms
; wrap, does not count); with fewer than three, the first good one; 0 if none.
measure3:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 40                     ; three results
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    xor     r14d, r14d                  ; good ones
    mov     r15d, 8                     ; tries left
.try:
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    call    measure
    test    rax, rax
    jz      .next
    mov     [rsp + r14 * 8], rax
    inc     r14d
    cmp     r14d, 3
    je      .median
.next:
    dec     r15d
    jnz     .try
    xor     eax, eax
    test    r14d, r14d
    jz      .r
    mov     rax, [rsp]
    jmp     .r
.median:
    mov     rax, [rsp]
    mov     rcx, [rsp + 8]
    mov     rdx, [rsp + 16]
    cmp     rax, rcx
    jbe     .o
    xchg    rax, rcx                    ; rax <= rcx
.o: cmp     rdx, rcx
    jae     .hi                         ; rdx >= max: median is rcx
    cmp     rdx, rax
    cmovb   rdx, rax                    ; median = max(rax, rdx)
    mov     rax, rdx
    jmp     .r
.hi:
    mov     rax, rcx
.r: add     rsp, 40
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; measure(rdi = reader -> rax, rsi = reference Hz, rdx = counter mask) ->
; rax = TSC kHz, or 0 if the reference does not move or the reads were held
; up. Counts the TSC from one edge of the reference over WINDOW_MS of it.
measure:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     rax, r12
    imul    rax, rax, WINDOW_MS
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     r14, rax                    ; reference ticks to wait
    RDTSC64
    mov     rbp, rax                    ; give up after 2^28 TSC ticks without an edge
    call    rbx
    mov     r15, rax
.edge:                                  ; start on a change of the reference
    call    rbx
    cmp     rax, r15
    jne     .start
    RDTSC64
    sub     rax, rbp
    shr     rax, 28
    jnz     .dead
    jmp     .edge
.start:
    mov     r15, rax                    ; reference at the start
    RDTSC64
    mov     [rsp], rax                  ; TSC at the start
    mov     [rel g_prev], rax
    mov     qword [rel g_maxgap], 0
.run:
    RDTSC64                             ; longest time between two reads
    mov     rcx, rax
    sub     rcx, [rel g_prev]
    mov     [rel g_prev], rax
    cmp     rcx, [rel g_maxgap]
    jbe     .read
    mov     [rel g_maxgap], rcx
.read:
    call    rbx
    sub     rax, r15
    and     rax, r13
    cmp     rax, r14
    jae     .end
    RDTSC64
    sub     rax, rbp
    shr     rax, 31                     ; or 2^31 in all
    jnz     .dead
    jmp     .run
.end:
    mov     rcx, rax                    ; reference ticks elapsed
    RDTSC64
    sub     rax, [rsp]                  ; TSC ticks
    mov     rdx, [rel g_maxgap]         ; held up between two reads for more
    shl     rdx, 2                      ; than a quarter of the run (an emulator
    cmp     rdx, rax                    ; not scheduled): the reference may have
    ja      .dead                       ; wrapped unseen, so this one does not count
    mul     r12                         ; * reference Hz
    div     rcx                         ; = TSC Hz
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    jmp     .ret
.dead:
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

ref_hpet:
    mov     rax, [rel g_hpet]
    mov     rax, [rax + 0xF0]
    ret
ref_pmt:
    mov     rdx, [rel g_pmt_port]
    in      eax, dx
    ret
ref_pit:                                ; channel 2 counts down: return -count
    mov     al, 0x80                    ; latch channel 2
    out     0x43, al
    in      al, 0x42
    mov     ah, al
    in      al, 0x42
    xchg    al, ah
    movzx   eax, ax
    neg     eax
    and     eax, 0xFFFF
    ret

; plat_clock_ns() -> rax = nanoseconds since efi_entry. Clobbers rdx.
plat_clock_ns:
    RDTSC64
    sub     rax, [rel g_boot_t0]
    mul     qword [rel g_ns_mult]
    shrd    rax, rdx, 32
    ret

; plat_unix_time() -> rax = seconds since 1970 (0-based if the firmware had no clock)
plat_unix_time:
    RDTSC64
    sub     rax, [rel g_epoch_tsc]
    xor     edx, edx
    div     qword [rel g_tsc_hz]
    add     rax, [rel g_epoch_base]
    ret

; clock_ms(rdi = TSC ticks) -> rax = milliseconds. Clobbers rdx, rcx.
clock_ms:
    mov     rax, rdi
    mov     ecx, 1000
    mul     rcx
    div     qword [rel g_tsc_hz]
    ret

; clock_delay_us(rdi = microseconds). Clobbers rax, rcx, rdx.
clock_delay_us:
    imul    rcx, rdi, 1000
    call    plat_clock_ns
    add     rcx, rax
.l: pause
    call    plat_clock_ns
    cmp     rax, rcx
    jb      .l
    ret

section .rodata
align 8
src_names:      dq s_none, s_cpuid, s_hv, s_hpet, s_pmt, s_pit, s_stall
s_none:         db "nothing (1 GHz assumed)", 0
s_cpuid:        db "cpuid", 0
s_hv:           db "hv", 0
s_hpet:         db "hpet", 0
s_pmt:          db "pmtimer", 0
s_pit:          db "pit", 0
s_stall:        db "stall", 0

section .bss
alignb 8
g_tsc_hz:       resq 1
g_tsc_stall_hz: resq 1
g_ns_mult:      resq 1                  ; ns = (ticks * g_ns_mult) >> 32
g_src:          resq 1
g_hpet:         resq 1
g_pmt_port:     resq 1
g_trace:        resq 1
g_prev:         resq 1                  ; measure: TSC at the last read
g_maxgap:       resq 1                  ; measure: longest time between two reads
g_named:        resq 1
g_khz:          resq SRC_COUNT
