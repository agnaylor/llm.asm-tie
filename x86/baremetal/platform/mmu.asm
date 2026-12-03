; ============================================================================
; mmu.asm -- the image's own identity map (x86-64, 4-level paging).
;
; Every address from 0 to the end of the highest range of RAM or MMIO in the
; UEFI memory map (at least 4 GiB, rounded up to 1 GiB; reserved ranges do
; not count) is mapped to itself with 2 MiB
; pages, read / write / execute. A 2 MiB page that overlaps a range of RAM
; in the map is write-back; every other one (the PCI hole, the local APIC,
; the HPET, ranges the map calls MMIO or reserved) is uncacheable (PCD and
; PWT: PAT entry 3, UC). The firmware's MTRRs stay as it set them, so
; their uncacheable ranges hold whatever the page says.
;
; The tables come from below 4 GiB: the other cores' start sequence loads
; CR3 in 32-bit mode. If there is no memory for them the firmware's tables
; are kept (their CR3 is used for the other cores too).
;
; Device memory above that end (64-bit PCI BARs outside the map) is mapped
; when a driver asks for it: plat_map_mmio adds uncacheable 2 MiB pages.
; plat_map_wc makes a mapped range write-combining (PWT alone: PAT entry 1,
; which cpu_regs_init sets to WC on every core, as Linux does), splitting a
; 2 MiB page into 4 KiB pages where the range covers only part of it: ENA's
; LLQ memory BAR.
; ============================================================================

%include "bm.inc"

%define PTE_P           1
%define PTE_RW          2
%define PTE_PWT         8
%define PTE_PCD         16
%define PTE_PS          0x80
; EFI memory types that are RAM: loader code / data, boot services code /
; data, runtime services code / data, conventional, ACPI reclaim, ACPI NVS,
; persistent memory
%define RAM_TYPES ((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 14))

extern plat_alloc, plat_alloc_low, g_mmap_buf, g_mmap_size, g_mmap_desc_size

section .text
global mmu_init, plat_map_mmio, plat_map_wc, g_pml4, g_map_top

; mmu_init() -> rax = 0 (own tables in CR3), or 1 (the firmware's kept)
mmu_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    ; top: the highest end in the map, at least 4 GiB, rounded up to 1 GiB
    mov     r12, 0x100000000
    lea     rsi, [rel g_mmap_buf]
    mov     r8, [rel g_mmap_size]
    add     r8, rsi
    mov     r9, [rel g_mmap_desc_size]
    test    r9, r9
    jz      .top_done
.top:
    lea     rax, [rsi + r9]
    cmp     rax, r8
    ja      .top_done
    mov     eax, [rsi]                  ; RAM or MMIO; not reserved ranges (QEMU
    cmp     eax, 31                     ; q35 reserves 0xfd00000000 up to 1 TiB)
    ja      .tn
    mov     edx, RAM_TYPES | (1 << 11) | (1 << 12)
    bt      edx, eax
    jnc     .tn
    mov     rax, [rsi + 24]
    shl     rax, 12
    add     rax, [rsi + 8]
    cmp     rax, r12
    cmova   r12, rax
.tn:
    add     rsi, r9
    jmp     .top
.top_done:
    add     r12, (1 << 30) - 1
    shr     r12, 30                     ; r12 = page directories (1 GiB each)
    mov     [rel g_map_top], r12
    shl     qword [rel g_map_top], 30
    lea     r13, [r12 + 511]
    shr     r13, 9                      ; r13 = PDPTs
    lea     rdi, [r12 + r13 + 1]
    shl     rdi, 12
    call    plat_alloc_low              ; zeroed
    test    rax, rax
    jz      .keep
    mov     rbx, rax                    ; PML4
    lea     r14, [rbx + 0x1000]         ; PDPTs
    mov     r15, r13
    shl     r15, 12
    add     r15, r14                    ; PDs
    ; PML4 -> PDPTs
    xor     ecx, ecx
.l4:
    mov     rax, rcx
    shl     rax, 12
    add     rax, r14
    or      rax, PTE_P | PTE_RW
    mov     [rbx + rcx * 8], rax
    inc     rcx
    cmp     rcx, r13
    jb      .l4
    ; PDPT entries (contiguous across the PDPTs) -> PDs
    xor     ecx, ecx
.l3:
    mov     rax, rcx
    shl     rax, 12
    add     rax, r15
    or      rax, PTE_P | PTE_RW
    mov     [r14 + rcx * 8], rax
    inc     rcx
    cmp     rcx, r12
    jb      .l3
    ; every 2 MiB page uncacheable first
    mov     rdx, r12
    shl     rdx, 9                      ; 2 MiB pages
    xor     ecx, ecx
.l2:
    mov     rax, rcx
    shl     rax, 21
    or      rax, PTE_P | PTE_RW | PTE_PS | PTE_PCD | PTE_PWT
    mov     [r15 + rcx * 8], rax
    inc     rcx
    cmp     rcx, rdx
    jb      .l2
    ; write-back where the map has RAM
    lea     rsi, [rel g_mmap_buf]
    mov     r8, [rel g_mmap_size]
    add     r8, rsi
    mov     r9, [rel g_mmap_desc_size]
.ram:
    lea     rax, [rsi + r9]
    cmp     rax, r8
    ja      .load
    mov     eax, [rsi]                  ; type
    cmp     eax, 31
    ja      .rn
    mov     edx, RAM_TYPES
    bt      edx, eax
    jnc     .rn
    mov     rcx, [rsi + 8]              ; start
    mov     rdx, [rsi + 24]
    test    rdx, rdx
    jz      .rn
    shl     rdx, 12
    add     rdx, rcx
    dec     rdx                         ; last byte
    shr     rcx, 21
    shr     rdx, 21
.wb:
    and     qword [r15 + rcx * 8], ~(PTE_PCD | PTE_PWT)
    inc     rcx
    cmp     rcx, rdx
    jbe     .wb
.rn:
    add     rsi, r9
    jmp     .ram
.load:
    mov     cr3, rbx
    mov     [rel g_pml4], rbx
    xor     eax, eax
    jmp     .ret
.keep:
    mov     rax, cr3
    and     rax, ~0xFFF
    mov     [rel g_pml4], rax
    mov     eax, 1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; plat_map_mmio(rdi = address, rsi = bytes) -> rax = 0, or -1 if there was no
; memory for a table. Device registers: every 1 GiB slot the range touches
; that the identity map does not have yet gets a page directory of
; uncacheable 2 MiB pages (and a PDPT for a slot past 512 GiB). Ranges
; inside the map are left as mmu_init made them (uncacheable unless RAM).
; Called on the boot core before the engine runs.
; ----------------------------------------------------------------------------
plat_map_mmio:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    test    rsi, rsi
    jz      .ok
    mov     r12, rdi
    shr     r12, 30                     ; first slot
    lea     r13, [rdi + rsi - 1]
    shr     r13, 30                     ; last slot
    mov     rbx, [rel g_pml4]
.slot:
    cmp     r12, r13
    ja      .flush
    mov     rax, r12
    shl     rax, 30
    cmp     rax, [rel g_map_top]
    jb      .next                       ; already in the map
    mov     r14, r12
    shr     r14, 9                      ; PML4 index
    mov     rax, [rbx + r14 * 8]
    test    eax, PTE_P
    jnz     .pdpt
    mov     edi, 4096
    call    plat_alloc                  ; zeroed
    test    rax, rax
    jz      .fail
    or      rax, PTE_P | PTE_RW
    mov     [rbx + r14 * 8], rax
.pdpt:
    and     rax, ~0xFFF
    mov     r15, rax
    mov     r14, r12
    and     r14, 511
    test    qword [r15 + r14 * 8], PTE_P
    jnz     .next
    mov     edi, 4096
    call    plat_alloc
    test    rax, rax
    jz      .fail
    mov     rdx, r12
    shl     rdx, 30
    or      rdx, PTE_P | PTE_RW | PTE_PS | PTE_PCD | PTE_PWT
    xor     ecx, ecx
.pde:
    mov     [rax + rcx * 8], rdx
    add     rdx, 1 << 21
    inc     ecx
    cmp     ecx, 512
    jb      .pde
    or      rax, PTE_P | PTE_RW
    mov     [r15 + r14 * 8], rax
.next:
    inc     r12
    jmp     .slot
.flush:
    mov     rax, cr3
    mov     cr3, rax
.ok:
    xor     eax, eax
    jmp     .ret
.fail:
    mov     rax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; plat_map_wc(rdi = address, rsi = bytes) -> rax = 0, or -1 (no memory for a
; table, or the range is not in the map: call plat_map_mmio first). The pages
; of the range become write-combining (PWT, not PCD: PAT entry 1); a 2 MiB
; page the range does not cover whole is split into 4 KiB pages that keep
; its attributes. The calling core's TLB is flushed; the other cores never
; touch device memory.
; ----------------------------------------------------------------------------
%define PTE_ADDR        0x000FFFFFFFFFF000
plat_map_wc:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    test    rsi, rsi
    jz      .done
    mov     r12, rdi
    and     r12, ~0xFFF                 ; current page
    lea     r13, [rdi + rsi]            ; end
.page:
    cmp     r12, r13
    jae     .done
    mov     rax, [rel g_pml4]
    mov     rcx, r12
    shr     rcx, 39
    and     ecx, 511
    mov     rax, [rax + rcx * 8]
    test    eax, PTE_P
    jz      .fail
    mov     rdx, PTE_ADDR
    and     rax, rdx
    mov     rcx, r12
    shr     rcx, 30
    and     ecx, 511
    mov     rax, [rax + rcx * 8]
    test    eax, PTE_P
    jz      .fail
    test    eax, PTE_PS                 ; 1 GiB pages: not made by mmu.asm
    jnz     .fail
    and     rax, rdx
    mov     rcx, r12
    shr     rcx, 21
    and     ecx, 511
    lea     rbx, [rax + rcx * 8]        ; the PDE
    mov     rax, [rbx]
    test    eax, PTE_P
    jz      .fail
    test    eax, PTE_PS
    jz      .pte
    test    r12, 0x1FFFFF               ; a whole 2 MiB page inside the range?
    jnz     .split
    lea     rcx, [r12 + 0x200000]
    cmp     rcx, r13
    ja      .split
    and     rax, ~PTE_PCD
    or      rax, PTE_PWT
    mov     [rbx], rax
    mov     r12, rcx
    jmp     .page
.split:
    mov     r14, rax
    mov     edi, 4096
    call    plat_alloc                  ; zeroed
    test    rax, rax
    jz      .fail
    mov     rdx, r14
    and     rdx, 0x000FFFFFFFE00000     ; the 2 MiB frame
    mov     r8, r14
    and     r8, PTE_P | PTE_RW | PTE_PWT | PTE_PCD
    or      rdx, r8
    xor     ecx, ecx
.fill:
    mov     [rax + rcx * 8], rdx
    add     rdx, 4096
    inc     ecx
    cmp     ecx, 512
    jb      .fill
    or      rax, PTE_P | PTE_RW
    mov     [rbx], rax
.pte:
    mov     rdx, PTE_ADDR
    and     rax, rdx
    mov     rcx, r12
    shr     rcx, 12
    and     ecx, 511
    lea     rax, [rax + rcx * 8]
    mov     rdx, [rax]
    and     rdx, ~PTE_PCD
    or      rdx, PTE_PWT
    mov     [rax], rdx
    add     r12, 4096
    jmp     .page
.done:
    mov     rax, cr3
    mov     cr3, rax
    xor     eax, eax
    jmp     .ret
.fail:
    mov     rax, cr3
    mov     cr3, rax
    mov     rax, -1
.ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .bss
alignb 8
g_pml4:         resq 1
g_map_top:      resq 1                  ; end of the identity map
