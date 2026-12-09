; ============================================================================
; kernel.asm -- the platform after ExitBootServices (x86-64): descriptor
; tables and exceptions, per-core register state, memory, power, and
; kernel_main.
;
; The machine stays in long mode at ring 0 with an identity map of its own
; (mmu.asm). Interrupts stay masked for good (IF = 0); everything is polled.
; Only EfiConventionalMemory is handed out, so the firmware's runtime data
; and the ACPI tables are never overwritten. The counterpart of
; aarch64/baremetal/platform/kernel.s.
; ============================================================================

%include "bm.inc"

%define MAX_REGIONS     32
%define REG_BASE        0
%define REG_END         8
%define REG_CUR         16
%define REG_SIZE        24
%define ST_RUNTIME      88
%define RT_RESET        104

extern con_init, kputs, kputu, kputx, mmu_init, clock_init, cpu_init, plat_main, power_init
extern boot_mark, boot_mem_mark, g_mmap_buf, g_mmap_size, g_mmap_desc_size
extern g_cfg, g_efi_systab, acpi_find, _image_base, g_gs_ok, g_map_top, g_cpus, g_arena_end
extern plat_stack_alloc, plat_stack_free, plat_in_stack_arena, mmu_fw_exec, g_arena
%ifdef BM_CVMPROBE
extern cvm_probe_late
%endif

section .text
global kernel_main, plat_alloc, plat_alloc_low, plat_free, plat_mem_total, plat_exit, plat_fatal
global cpu_regs_init, g_gdt_ptr, g_idt_ptr, g_mem_used, tss_load

; ----------------------------------------------------------------------------
; kernel_main: entered from efi_entry right after ExitBootServices, still on
; the firmware's stack (boot services data, never handed out).
; ----------------------------------------------------------------------------
kernel_main:
    cli
    and     rsp, -16
    call    con_init
    call    tables_init
    call    cpu_regs_init
    call    mem_init
    call    mmu_init
    mov     [rel g_mmu_fw], rax
    mov     rax, [rel g_arena_end]      ; the stack arena is not page tables
    sub     rax, [rel g_arena]
    sub     [rel g_mem_used], rax
    mov     edi, MEM_PT
    call    boot_mem_mark
    KPUTS   "mmu: identity map of "
    mov     rdi, [rel g_map_top]
    shr     rdi, 20
    call    kputu
    KPUTS   " MiB in 2 MiB pages, "
    mov     rdi, [rel g_mem_used]
    call    kputu
    KPUTS   ` bytes of page tables\n`
    mov     rax, [rel g_arena_end]
    sub     rax, [rel g_arena]
    add     [rel g_mem_used], rax
    mov     edi, ESTACK_SIZE            ; core 0's exception stack, from the arena
    call    plat_stack_alloc
    test    rax, rax
    jz      .no_mem
    lea     rsi, [rax + ESTACK_SIZE]
    lea     rax, [rel g_cpus]
    mov     [rax + CPU_ESTACK], rsi
    xor     edi, edi
    call    tss_load
    mov     edi, MAIN_STACK_SIZE
    call    plat_stack_alloc
    test    rax, rax
    jz      .no_mem
    lea     rsp, [rax + MAIN_STACK_SIZE]
    xor     ebp, ebp
    call    clock_init
    call    cpu_init
%ifdef BM_CVMPROBE
    call    cvm_probe_late              ; before power_init brings VMBus up
%endif
    call    power_init                  ; the stop signal (power.asm)
    mov     edi, BOOT_PLATFORM
    call    boot_mark
    call    plat_main                   ; main.asm, does not return
    xor     edi, edi
    jmp     plat_exit
.no_mem:
    lea     rdi, [rel s_no_mem]
    jmp     plat_fatal

; ----------------------------------------------------------------------------
; tables_init(): this image's GDT (selectors 0x08 code, 0x10 data, the same
; as the start sequence of smp.asm; from 0x28 one TSS per core) and an IDT
; whose 32 exception vectors print the fault and stop. Every vector switches
; to the core's exception stack (IST 1 of its TSS), so a stack that ran into
; its guard page can still be reported. Core 0 starts on a stack in the
; image's bss until kernel_main has one from the arena.
; ----------------------------------------------------------------------------
tables_init:
    lea     rax, [rel g_gdt]
    mov     [rel g_gdt_ptr + 2], rax
    mov     word [rel g_gdt_ptr], 8 * 5 + 16 * MAX_CPUS - 1
    lea     rdi, [rel g_idt]
    lea     rsi, [rel isr_table]
    xor     ecx, ecx
.fill:
    mov     rax, [rsi + rcx * 8]
    mov     [rdi], ax                   ; offset 15..0
    mov     word [rdi + 2], 0x08
    mov     word [rdi + 4], 0x8E01      ; present, DPL 0, interrupt gate, IST 1
    shr     rax, 16
    mov     [rdi + 6], ax
    shr     rax, 16
    mov     [rdi + 8], eax
    mov     dword [rdi + 12], 0
    add     rdi, 16
    inc     ecx
    cmp     ecx, 32
    jb      .fill
    lea     rax, [rel g_idt]
    mov     [rel g_idt_ptr + 2], rax
    mov     word [rel g_idt_ptr], 32 * 16 - 1
    lgdt    [rel g_gdt_ptr]
    mov     ax, 0x10
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    xor     edi, edi
    lea     rsi, [rel g_estack0 + ESTACK_SIZE]
    call    tss_load
    pop     rcx                         ; return address
    push    0x08
    push    rcx
    lidt    [rel g_idt_ptr]
    retfq                               ; reloads CS

; tss_load(edi = core index, rsi = top of its exception stack): the core's
; TSS (IST 1 = rsi), its descriptor in the GDT, LTR. Clobbers rax, rcx, rdx, r8.
tss_load:
    mov     eax, edi
    shl     eax, 7                      ; 128 bytes per TSS
    lea     r8, [rel g_tss]
    add     r8, rax
    mov     [r8 + 36], rsi              ; IST 1
    mov     word [r8 + 102], 104        ; no I/O permission map
    lea     rcx, [rel g_gdt + 40]
    mov     eax, edi
    shl     eax, 4
    add     rcx, rax                    ; the descriptor
    mov     rax, r8
    and     eax, 0xFFFFFF
    shl     rax, 16                     ; base 23..0
    or      rax, 103                    ; limit
    mov     rdx, 0x89                   ; present, 64-bit TSS (available)
    shl     rdx, 40
    or      rax, rdx
    mov     rdx, r8
    shr     rdx, 24
    and     edx, 0xFF
    shl     rdx, 56                     ; base 31..24
    or      rax, rdx
    mov     [rcx], rax
    mov     rdx, r8
    shr     rdx, 32
    mov     [rcx + 8], rdx              ; base 63..32
    mov     eax, edi
    shl     eax, 4
    add     eax, TSS_SEL
    ltr     ax
    ret

; ----------------------------------------------------------------------------
; cpu_regs_init(): FPU, SSE and AVX state (and AVX-512 where the CPU has it)
; enabled for this core, MXCSR at its default, the PAT at its default but
; for entry 1 (write-combining, for plat_map_wc). Run on every
; core. Clobbers rax, rcx, rdx.
; ----------------------------------------------------------------------------
cpu_regs_init:
    push    rbx
    push    r12
    mov     rax, cr0
    and     eax, ~(1 << 2)              ; EM off
    or      eax, (1 << 1) | (1 << 5) | (1 << 16) ; MP, NE, WP: read-only pages hold for the kernel too
    mov     cr0, rax
    mov     eax, 1
    cpuid
    mov     r12d, ecx
    mov     rax, cr4
    or      eax, (1 << 9) | (1 << 10)   ; OSFXSR, OSXMMEXCPT
    test    r12d, 1 << 26               ; XSAVE
    jz      .cr4
    or      eax, 1 << 18                ; OSXSAVE
.cr4:
    mov     cr4, rax
    test    r12d, 1 << 26
    jz      .fpu
    mov     r8d, 3                      ; x87, SSE
    test    r12d, 1 << 28               ; AVX
    jz      .xcr
    or      r8d, 4
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    test    ebx, 1 << 16                ; AVX-512F
    jz      .xcr
    or      r8d, 0xE0                   ; opmask, ZMM_Hi256, Hi16_ZMM
.xcr:
    mov     eax, 0x0D
    xor     ecx, ecx
    cpuid                               ; eax = XCR0 bits the CPU supports
    and     r8d, eax
    mov     eax, r8d
    xor     edx, edx
    xor     ecx, ecx
    xsetbv
.fpu:
    fninit
    mov     dword [rsp - 8], 0x1F80
    ldmxcsr [rsp - 8]
    mov     ecx, 0x277                  ; IA32_PAT: WB, WC, UC-, UC; WB, WT, UC-, UC
    mov     eax, 0x00070106             ; (entry 1 WC, as Linux: plat_map_wc)
    mov     edx, 0x00070406
    wrmsr
    pop     r12
    pop     rbx
    ret

; ---- exception stubs: [error code], vector, then isr_common --------------
%macro  ISR_NOERR 1
isr%1:
    push    0
    push    %1
    jmp     isr_common
%endmacro
%macro  ISR_ERR 1
isr%1:
    push    %1
    jmp     isr_common
%endmacro
ISR_NOERR 0
ISR_NOERR 1
ISR_NOERR 2
ISR_NOERR 3
ISR_NOERR 4
ISR_NOERR 5
ISR_NOERR 6
ISR_NOERR 7
ISR_ERR   8
ISR_NOERR 9
ISR_ERR   10
ISR_ERR   11
ISR_ERR   12
ISR_ERR   13
ISR_ERR   14
ISR_NOERR 15
ISR_NOERR 16
ISR_ERR   17
ISR_NOERR 18
ISR_NOERR 19
ISR_NOERR 20
ISR_ERR   21
ISR_NOERR 22
ISR_NOERR 23
ISR_NOERR 24
ISR_NOERR 25
ISR_NOERR 26
ISR_NOERR 27
ISR_NOERR 28
ISR_ERR   29
ISR_ERR   30
ISR_NOERR 31

; isr_common: frame as FR_* (bm.inc); print it and stop the machine
isr_common:
    push    r15
    push    r14
    push    r13
    push    r12
    push    r11
    push    r10
    push    r9
    push    r8
    push    rbp
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    rbx
    push    rax
    mov     rbx, rsp                    ; frame
    and     rsp, -16
    KPUTS   `\n*** exception: vector `
    mov     rdi, [rbx + FR_VEC]
    call    kputu
    KPUTS   " error "
    mov     rdi, [rbx + FR_ERR]
    call    kputx
    KPUTS   " cr2 "
    mov     rdi, cr2
    call    kputx
    KPUTS   `\n    rip `
    mov     rdi, [rbx + FR_RIP]
    call    kputx
    KPUTS   " (image+"
    mov     rdi, [rbx + FR_RIP]
    lea     rax, [rel _image_base]
    sub     rdi, rax
    call    kputx
    KPUTS   ") rsp "
    mov     rdi, [rbx + FR_RSP]
    call    kputx
    KPUTS   " rflags "
    mov     rdi, [rbx + FR_RFLAGS]
    call    kputx
    KPUTS   " cpu "
    cmp     qword [rel g_gs_ok], 0      ; GS base set (cpu_init)?
    je      .c0
    mov     rax, [gs:CPU_SELF]
    mov     rdi, [rax + CPU_INDEX]
    jmp     .cp
.c0:
    xor     edi, edi
.cp:
    call    kputu
    KPUTS   `\n`
    mov     rdi, cr2
    call    plat_in_stack_arena
    test    eax, eax
    jz      .x
    KPUTS   `    cr2 is a page of the stack arena that is not present: a stack overflowed its guard page\n`
.x:
    mov     edi, 70
    jmp     plat_exit

; plat_fatal(rdi = message): print and stop the machine.
plat_fatal:
    and     rsp, -16
    push    rdi
    push    rdi
    KPUTS   `\n*** fatal: `
    pop     rdi
    call    kputs
    KPUTS   `\n`
    mov     edi, 71
    jmp     plat_exit

; ----------------------------------------------------------------------------
; mem_init: free regions = EfiConventionalMemory (type 7) of at least 1 MiB.
; ----------------------------------------------------------------------------
mem_init:
    lea     rsi, [rel g_mmap_buf]
    mov     r8, [rel g_mmap_size]
    add     r8, rsi                     ; end
    mov     r9, [rel g_mmap_desc_size]
    lea     rdi, [rel g_regions]
    xor     r10d, r10d                  ; regions
    xor     r11d, r11d                  ; total bytes
    test    r9, r9
    jz      .done
.l: lea     rax, [rsi + r9]
    cmp     rax, r8
    ja      .done
    cmp     dword [rsi], 7
    jne     .n
    mov     rcx, [rsi + 8]              ; PhysicalStart
    mov     rdx, [rsi + 24]             ; NumberOfPages
    shl     rdx, 12
    cmp     rdx, 0x100000
    jb      .n
    cmp     r10d, MAX_REGIONS
    jae     .n
    add     r11, rdx
    add     rdx, rcx                    ; end
    test    rcx, rcx
    jnz     .nz
    add     rcx, 0x1000                 ; never hand out address 0
.nz:
    mov     [rdi + REG_BASE], rcx
    mov     [rdi + REG_END], rdx
    mov     [rdi + REG_CUR], rcx
    add     rdi, REG_SIZE
    inc     r10d
.n: add     rsi, r9
    jmp     .l
.done:
    mov     [rel g_nregions], r10
    mov     [rel g_mem_total], r11
    ret

; plat_mem_total() -> rax = bytes of free memory found at boot
plat_mem_total:
    mov     rax, [rel g_mem_total]
    ret

; ----------------------------------------------------------------------------
; plat_alloc(rdi = bytes) -> rax = zeroed block (4 KiB aligned; 2 MiB aligned
; from 2 MiB up), or 0. Bump allocation, first region that fits.
; plat_alloc_low(rdi = bytes): the same, below 4 GiB (page tables, which the
; other cores' start sequence loads in 32-bit mode).
; ----------------------------------------------------------------------------
plat_alloc:
    mov     rsi, -1
    jmp     alloc_below
plat_alloc_low:
    mov     rsi, 0x100000000
alloc_below:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rdi + 0xFFF]
    and     rbx, ~0xFFF                 ; size
    mov     r12d, 0xFFF
    cmp     rbx, 0x200000
    jb      .mask
    mov     r12d, 0x1FFFFF              ; alignment mask
.mask:
    mov     eax, 1
.lock:
    xchg    [rel g_mem_lock], eax
    test    eax, eax
    jz      .locked
    pause
    mov     eax, 1
    jmp     .lock
.locked:
    lea     rcx, [rel g_regions]
    mov     rdx, [rel g_nregions]
    xor     r13d, r13d
.r: test    rdx, rdx
    jz      .got
    mov     rax, [rcx + REG_CUR]
    add     rax, r12
    mov     r8, r12
    not     r8
    and     rax, r8
    lea     r8, [rax + rbx]
    cmp     r8, [rcx + REG_END]
    ja      .nx
    cmp     r8, rsi
    ja      .nx
    mov     [rcx + REG_CUR], r8
    mov     r13, rax
    add     [rel g_mem_used], rbx
    jmp     .got
.nx:
    add     rcx, REG_SIZE
    dec     rdx
    jmp     .r
.got:
    mov     dword [rel g_mem_lock], 0
    test    r13, r13
    jz      .ret
    mov     rdi, r13
    xor     eax, eax
    mov     rcx, rbx
    rep     stosb
.ret:
    mov     rax, r13
    pop     r13
    pop     r12
    pop     rbx
    ret

; plat_free(rdi = block, rsi = bytes): gives memory back only when the block
; is the most recent allocation of its region (enough for start-up scratch).
; A stack from the arena goes to plat_stack_free.
plat_free:
    cmp     rdi, [rel g_arena]
    jb      .heap
    cmp     rdi, [rel g_arena_end]
    jb      plat_stack_free
.heap:
    add     rsi, 0xFFF
    and     rsi, ~0xFFF
    lea     r8, [rdi + rsi]             ; block end
    mov     eax, 1
.lock:
    xchg    [rel g_mem_lock], eax
    test    eax, eax
    jz      .locked
    pause
    mov     eax, 1
    jmp     .lock
.locked:
    lea     rcx, [rel g_regions]
    mov     rdx, [rel g_nregions]
.r: test    rdx, rdx
    jz      .out
    cmp     [rcx + REG_CUR], r8
    jne     .nx
    cmp     rdi, [rcx + REG_BASE]
    jb      .nx
    mov     [rcx + REG_CUR], rdi
    sub     [rel g_mem_used], rsi
    jmp     .out
.nx:
    add     rcx, REG_SIZE
    dec     rdx
    jmp     .r
.out:
    mov     dword [rel g_mem_lock], 0
    ret

; ----------------------------------------------------------------------------
; plat_exit(rdi = code): print the exit line, then power off, reboot or halt
; (LLM.CFG onexit=, default poweroff). Does not return.
; Power-off: the firmware's ResetSystem (runtime services, which the
; identity map keeps reachable), then ACPI S5 through the FADT and the
; DSDT's \_S5 package. Reboot: ResetSystem, then port 0xCF9, then a triple
; fault.
; ----------------------------------------------------------------------------
plat_exit:
    and     rsp, -16
    mov     rbx, rdi
    KPUTS   `\n[exit `
    mov     rdi, rbx
    call    kputu
    KPUTS   `]\n`
    lea     rax, [rel g_cfg]
    mov     rax, [rax + CFG_ONEXIT]
    test    rax, rax
    jz      .off
    cmp     byte [rax], 'h'
    je      .halt
    cmp     byte [rax], 'r'
    jne     .off
    call    mmu_fw_exec                 ; the firmware's code may run now
    xor     edi, edi                    ; EfiResetCold
    call    efi_reset
    mov     dx, 0xCF9
    mov     al, 0x06
    out     dx, al
    lidt    [rel null_idt]
    int3                                ; no IDT: triple fault, reset
.off:
    call    mmu_fw_exec
    mov     edi, 2                      ; EfiResetShutdown
    call    efi_reset
    call    acpi_s5
.halt:
    cli
    hlt
    jmp     .halt

; efi_reset(edi = EFI_RESET_TYPE): RuntimeServices->ResetSystem, if it returns
efi_reset:
    push    rbx
    sub     rsp, 32
    mov     rax, [rel g_efi_systab]
    test    rax, rax
    jz      .r
    mov     rax, [rax + ST_RUNTIME]
    test    rax, rax
    jz      .r
    mov     ecx, edi
    xor     edx, edx
    xor     r8d, r8d
    xor     r9d, r9d
    call    [rax + RT_RESET]
.r: add     rsp, 32
    pop     rbx
    ret

; acpi_s5(): SLP_TYPa of \_S5 into PM1a_CNT with SLP_EN; returns if it cannot
acpi_s5:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     edi, 'FACP'
    call    acpi_find
    test    rax, rax
    jz      .r
    mov     rbx, rax
    mov     r12d, [rbx + 64]            ; PM1a_CNT_BLK
    test    r12d, r12d
    jz      .r
    mov     rsi, [rbx + 140]            ; X_DSDT
    cmp     dword [rbx + 4], 148
    jae     .xd
    xor     esi, esi
.xd:
    test    rsi, rsi
    jnz     .dsdt
    mov     esi, [rbx + 40]             ; DSDT
    test    rsi, rsi
    jz      .r
.dsdt:
    mov     ecx, [rsi + 4]
    lea     rdx, [rsi + rcx - 8]        ; end of the scan
    add     rsi, 36
.scan:
    cmp     rsi, rdx
    jae     .r
    cmp     dword [rsi], '_S5_'
    jne     .sn
    cmp     byte [rsi + 4], 0x12        ; PackageOp
    je      .pkg
.sn:
    inc     rsi
    jmp     .scan
.pkg:
    movzx   eax, byte [rsi + 5]         ; PkgLength: 1 byte, or more (bits 7..6)
    shr     eax, 6
    lea     rsi, [rsi + rax + 7]        ; past PkgLength and NumElements
    movzx   eax, byte [rsi]
    cmp     eax, 0x0A                   ; BytePrefix
    jne     .typ
    movzx   eax, byte [rsi + 1]
.typ:
    and     eax, 7
    shl     eax, 10
    or      eax, 1 << 13                ; SLP_EN
    mov     edx, r12d
    out     dx, ax
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

section .rodata
align 8
isr_table:
%assign i 0
%rep 32
    dq      isr %+ i
%assign i i + 1
%endrep
s_no_mem:       db "no memory for the platform stack", 0
align 8
null_idt:       dw 0
                dq 0

section .data
align 8                                 ; (writable: the CPU sets accessed bits)
g_gdt:
    dq      0
    dq      0x00AF9A000000FFFF          ; 0x08 64-bit code
    dq      0x00CF92000000FFFF          ; 0x10 data
    dq      0x00CF9A000000FFFF          ; 0x18 32-bit code
    dq      0x00CF92000000FFFF          ; 0x20 32-bit data
    times MAX_CPUS * 2 dq 0             ; 0x28: one TSS per core (tss_load)

section .bss
alignb 16
g_gdt_ptr:      resb 16
g_idt_ptr:      resb 16
g_idt:          resb 32 * 16
alignb 128
g_tss:          resb MAX_CPUS * 128     ; 104 bytes each
alignb 16
g_estack0:      resb ESTACK_SIZE        ; core 0's exception stack until kernel_main
global g_mmu_fw
g_mmu_fw:       resq 1                  ; 1: still on the firmware's page tables
g_mem_lock:     resq 1
g_nregions:     resq 1
g_mem_total:    resq 1
g_mem_used:     resq 1                  ; bytes handed out and not given back
g_regions:      resb MAX_REGIONS * REG_SIZE
