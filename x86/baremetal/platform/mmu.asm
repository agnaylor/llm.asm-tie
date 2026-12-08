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
;
; No page is both writable and executable. With EFER.NXE (every x86-64 CPU
; this runs on has NX) every 2 MiB page is no-execute, RAM and devices
; alike, and the image is mapped in 4 KiB pages by its parts (link.ld): code
; read/execute, constants and relocation tables read-only, data and bss
; read/write. CR0.WP makes read-only hold for the kernel too
; (cpu_regs_init). Two exceptions, both brief: the other cores' start page
; is read/execute while they start (smp.asm), and the firmware's runtime
; code is made executable just before plat_exit calls its ResetSystem.
;
; Stacks come from an arena mapped in 4 KiB pages (plat_stack_alloc): each
; stack has a page below it that is not present, and the arena's unused
; pages are not present at all, so running off the bottom of a stack faults
; instead of writing over the memory beneath it.
; ============================================================================

%include "bm.inc"

%define PTE_P           1
%define PTE_RW          2
%define PTE_PWT         8
%define PTE_PCD         16
%define PTE_PS          0x80
%define FREE_SLOTS      16
%define PG_NONE         0               ; pt_set: not present
%define PG_RW           1               ;         read/write, no execute
%define PG_RO           2               ;         read-only, no execute
%define PG_CODE         3               ;         read-only, executable
; EFI memory types that are RAM: loader code / data, boot services code /
; data, runtime services code / data, conventional, ACPI reclaim, ACPI NVS,
; persistent memory
%define RAM_TYPES ((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 14))

extern plat_alloc, plat_alloc_low, plat_free, g_mmap_buf, g_mmap_size, g_mmap_desc_size
extern g_ncpus, g_tramp_page, _image_base, _text, _etext, _erodata, _end
%ifdef BM_SELFTEST
extern g_cfg, k_streq
section .rodata
s_st_nonx:      db "no_nx", 0
s_st_nopt:      db "no_page_tables", 0
%endif

section .text
global mmu_init, plat_map_mmio, plat_map_wc, g_pml4, g_map_top, g_nx
global plat_stack_alloc, plat_stack_free, plat_in_stack_arena, pt_set, mmu_fw_exec
global g_arena, g_arena_end

; mmu_init() -> rax = 0 (own tables in CR3), or 1 (the firmware's kept)
mmu_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    ; no-execute: EFER.NXE on this core, bit 63 in every page that is not code
%ifdef BM_SELFTEST
    mov     rdi, [rel g_cfg + CFG_SELFTEST] ; selftest=no_nx: as if the CPU had none
    test    rdi, rdi
    jz      .st_nx
    lea     rsi, [rel s_st_nonx]
    call    k_streq
    test    rax, rax
    jnz     .nonx
.st_nx:
%endif
    mov     eax, 0x80000000
    cpuid
    cmp     eax, 0x80000001
    jb      .nonx
    mov     eax, 0x80000001
    cpuid
    bt      edx, 20
    jnc     .nonx
    mov     rax, 1 << 63
    mov     [rel g_nx], rax
    mov     ecx, MSR_EFER
    rdmsr
    or      eax, 1 << 11
    wrmsr
.nonx:
%ifdef BM_SELFTEST
    mov     rdi, [rel g_cfg + CFG_SELFTEST] ; selftest=no_page_tables: as if there
    test    rdi, rdi                    ; were no memory for them
    jz      .st_pt
    lea     rsi, [rel s_st_nopt]
    call    k_streq
    test    rax, rax
    jnz     .keep
.st_pt:
%endif
    ; the stack arena: cores x STACK_ARENA_PER_CPU + STACK_ARENA_FIXED,
    ; rounded up to 2 MiB (and so 2 MiB aligned by plat_alloc)
    mov     rax, [rel g_ncpus]
    test    rax, rax
    jnz     .nc
    inc     eax
.nc:
    imul    rdi, rax, STACK_ARENA_PER_CPU
    add     rdi, STACK_ARENA_FIXED + 0x1FFFFF
    and     rdi, ~0x1FFFFF
    mov     r12, rdi
    call    plat_alloc
    test    rax, rax
    jz      .keep
    mov     [rel g_arena], rax
    mov     [rel g_arena_cur], rax
    add     rax, r12
    mov     [rel g_arena_end], rax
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
    ; every 2 MiB page uncacheable and no-execute first
    mov     rdx, r12
    shl     rdx, 9                      ; 2 MiB pages
    mov     r8, [rel g_nx]
    xor     ecx, ecx
.l2:
    mov     rax, rcx
    shl     rax, 21
    or      rax, PTE_P | PTE_RW | PTE_PS | PTE_PCD | PTE_PWT
    or      rax, r8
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
    mov     [rel g_pml4], rbx
    ; the image by its parts, in 4 KiB pages
    lea     rdi, [rel _image_base]
    lea     rsi, [rel _text]
    mov     edx, PG_RO
    call    pt_set
    test    rax, rax
    jnz     .keep
    lea     rdi, [rel _text]
    lea     rsi, [rel _etext]
    mov     edx, PG_CODE
    call    pt_set
    test    rax, rax
    jnz     .keep
    lea     rdi, [rel _etext]
    lea     rsi, [rel _erodata]
    mov     edx, PG_RO
    call    pt_set
    test    rax, rax
    jnz     .keep
    lea     rdi, [rel _erodata]
    lea     rsi, [rel _end]
    mov     edx, PG_RW
    call    pt_set
    test    rax, rax
    jnz     .keep
    ; the stack arena: nothing present until a stack is handed out
    mov     rdi, [rel g_arena]
    mov     rsi, [rel g_arena_end]
    mov     edx, PG_NONE
    call    pt_set
    test    rax, rax
    jnz     .keep
    ; the other cores' start page in its own 4 KiB page (smp.asm flips it)
    mov     rdi, [rel g_tramp_page]
    test    rdi, rdi
    jz      .cr3
    lea     rsi, [rdi + 4096]
    mov     edx, PG_RW
    call    pt_set
    test    rax, rax
    jnz     .keep
.cr3:
    mov     cr3, rbx
    mov     qword [rel g_mmu_live], 1
    xor     eax, eax
    jmp     .ret
.keep:
    mov     rax, cr3
    and     rax, ~0xFFF
    mov     [rel g_pml4], rax
    xor     eax, eax
    mov     [rel g_arena], rax          ; no arena without our own map
    mov     [rel g_arena_end], rax
    mov     [rel g_arena_cur], rax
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
    or      rdx, [rel g_nx]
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
    mov     rdx, 0x000FFFFFFFE00000     ; the 2 MiB frame (a 64-bit mask:
    and     rdx, r14                    ; AND takes 32-bit immediates only)
    mov     r8, r14
    and     r8, PTE_P | PTE_RW | PTE_PWT | PTE_PCD
    or      rdx, r8
    mov     r8, [rel g_nx]
    and     r8, r14                     ; and its no-execute bit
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

; ----------------------------------------------------------------------------
; pt_pte(rdi = address) -> rax = its 4 KiB page table entry's address, or 0
; if the address is not mapped. A 2 MiB page on the way is split into 4 KiB
; pages that keep its attributes (the caller flushes the TLB once the
; tables are live). Clobbers rcx, rdx, rsi, r8-r11.
; ----------------------------------------------------------------------------
pt_pte:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12, rdi
    mov     r10, PTE_ADDR
    mov     rax, [rel g_pml4]
    mov     rcx, r12
    shr     rcx, 39
    and     ecx, 511
    mov     rax, [rax + rcx * 8]
    test    eax, PTE_P
    jz      .none
    and     rax, r10
    mov     rcx, r12
    shr     rcx, 30
    and     ecx, 511
    mov     rax, [rax + rcx * 8]
    test    eax, PTE_P
    jz      .none
    test    eax, PTE_PS                 ; 1 GiB pages: not made by mmu.asm
    jnz     .none
    and     rax, r10
    mov     rcx, r12
    shr     rcx, 21
    and     ecx, 511
    lea     rbx, [rax + rcx * 8]        ; the PDE
    mov     rax, [rbx]
    test    eax, PTE_P
    jz      .none
    test    eax, PTE_PS
    jz      .pt
    mov     [rsp], rax                  ; split the 2 MiB page
    mov     edi, 4096
    call    plat_alloc                  ; zeroed
    test    rax, rax
    jz      .none
    mov     r11, [rsp]
    mov     rdx, r11
    mov     r8, 0x000FFFFFFFE00000
    and     rdx, r8                     ; the 2 MiB frame
    mov     r8, r11
    and     r8, PTE_P | PTE_RW | PTE_PWT | PTE_PCD
    or      rdx, r8
    mov     r8, [rel g_nx]
    and     r8, r11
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
.pt:
    mov     r10, PTE_ADDR
    and     rax, r10
    mov     rcx, r12
    shr     rcx, 12
    and     ecx, 511
    lea     rax, [rax + rcx * 8]
    jmp     .ret
.none:
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; pt_set(rdi = start, rsi = end, edx = PG_*) -> rax = 0, or -1 (no memory for
; a table, or a page not mapped). Every 4 KiB page that [start, end) touches
; gets the attributes (write-back memory). Once the tables are live this
; core's TLB is flushed; other cores drop stale entries when they next start
; a job (plat_cpu_park reloads CR3).
; ----------------------------------------------------------------------------
pt_set:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    and     r12, ~0xFFF
    mov     r13, rsi
    xor     r14d, r14d                  ; descriptor bits
    cmp     edx, PG_NONE
    je      .go
    mov     r14d, PTE_P | PTE_RW
    or      r14, [rel g_nx]
    cmp     edx, PG_RW
    je      .go
    mov     r14d, PTE_P
    or      r14, [rel g_nx]
    cmp     edx, PG_RO
    je      .go
    mov     r14d, PTE_P                 ; code: read-only, executable
.go:
    xor     r15d, r15d                  ; result
.page:
    cmp     r12, r13
    jae     .done
    mov     rdi, r12
    call    pt_pte
    test    rax, rax
    jz      .miss
    xor     edx, edx
    test    r14, r14
    jz      .put
    mov     rdx, r12
    or      rdx, r14
.put:
    mov     [rax], rdx
    add     r12, 4096
    jmp     .page
.miss:
    mov     r15, -1
    add     r12, 4096
    jmp     .page
.done:
    cmp     qword [rel g_mmu_live], 0
    je      .r
    mov     rax, cr3
    mov     cr3, rax
.r: mov     rax, r15
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Stacks. plat_stack_alloc(rdi = bytes) -> rax = the stack's lowest address
; (its top is rax + bytes), zeroed, or 0. From the arena: a page that is
; not present, then the stack's pages, read/write. Without an arena (the
; firmware's tables are in use) or with the arena full, the stack comes
; from plat_alloc, with no guard page.
; plat_stack_free(rdi = stack, rsi = bytes): an arena stack's pages stop
; being present; a stack of the same size reuses them. Anything else goes
; to plat_free.
; plat_in_stack_arena(rdi = address) -> rax = 1 if it is in the arena.
; ----------------------------------------------------------------------------
plat_stack_alloc:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rdi + 0xFFF]
    and     rbx, ~0xFFF                 ; size
    cmp     qword [rel g_arena], 0
    je      .plain
    mov     eax, 1
.lock:
    xchg    [rel g_arena_lock], eax
    test    eax, eax
    jz      .locked
    pause
    mov     eax, 1
    jmp     .lock
.locked:
    lea     rcx, [rel g_arena_free]     ; a freed stack of this size?
    xor     edx, edx
.f: cmp     edx, FREE_SLOTS
    jae     .new
    mov     rax, rdx
    shl     rax, 4
    mov     r8, [rcx + rax]
    test    r8, r8
    jz      .fn
    cmp     [rcx + rax + 8], rbx
    jne     .fn
    mov     qword [rcx + rax], 0
    mov     qword [rcx + rax + 8], 0
    mov     r12, r8
    jmp     .got
.fn:
    inc     edx
    jmp     .f
.new:
    mov     r12, [rel g_arena_cur]
    add     r12, 4096                   ; above its guard page
    lea     rax, [r12 + rbx]
    cmp     rax, [rel g_arena_end]
    ja      .full
    mov     [rel g_arena_cur], rax
.got:
    mov     dword [rel g_arena_lock], 0
    mov     rdi, r12
    lea     rsi, [r12 + rbx]
    mov     edx, PG_RW
    call    pt_set
    mov     rdi, r12
    xor     eax, eax
    mov     rcx, rbx
    rep     stosb
    mov     rax, r12
    jmp     .ret
.full:
    mov     dword [rel g_arena_lock], 0
.plain:
    mov     rdi, rbx
    call    plat_alloc
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

plat_stack_free:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    lea     r12, [rsi + 0xFFF]
    and     r12, ~0xFFF
    call    plat_in_stack_arena
    test    eax, eax
    jnz     .arena
    mov     rdi, rbx
    mov     rsi, r12
    call    plat_free
    jmp     .ret
.arena:
    mov     rdi, rbx
    lea     rsi, [rbx + r12]
    mov     edx, PG_NONE
    call    pt_set
    mov     eax, 1
.lock:
    xchg    [rel g_arena_lock], eax
    test    eax, eax
    jz      .locked
    pause
    mov     eax, 1
    jmp     .lock
.locked:
    lea     rcx, [rel g_arena_free]
    xor     edx, edx
.f: cmp     edx, FREE_SLOTS             ; with the list full, the pages stay unused
    jae     .out
    mov     rax, rdx
    shl     rax, 4
    cmp     qword [rcx + rax], 0
    je      .put
    inc     edx
    jmp     .f
.put:
    mov     [rcx + rax], rbx
    mov     [rcx + rax + 8], r12
.out:
    mov     dword [rel g_arena_lock], 0
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

plat_in_stack_arena:
    xor     eax, eax
    cmp     rdi, [rel g_arena]
    jb      .r
    cmp     rdi, [rel g_arena_end]
    jae     .r
    inc     eax
.r: ret

; ----------------------------------------------------------------------------
; mmu_fw_exec(): the firmware's runtime code (EfiRuntimeServicesCode in the
; memory map) becomes executable, for plat_exit's ResetSystem call: the
; machine stops right after. Its 2 MiB pages stay writable.
; ----------------------------------------------------------------------------
mmu_fw_exec:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    cmp     qword [rel g_mmu_live], 0
    je      .ret
    lea     rbx, [rel g_mmap_buf]
    mov     r12, [rel g_mmap_size]
    add     r12, rbx
    mov     r13, [rel g_mmap_desc_size]
    test    r13, r13
    jz      .ret
.d: lea     rax, [rbx + r13]
    cmp     rax, r12
    ja      .flush
    cmp     dword [rbx], 5              ; EfiRuntimeServicesCode
    jne     .dn
    mov     r14, [rbx + 8]              ; start
    mov     r15, [rbx + 24]
    shl     r15, 12
    add     r15, r14                    ; end
.p: cmp     r14, r15
    jae     .dn
    mov     rdi, r14
    call    pt_leaf
    test    rax, rax
    jz      .pn
    btr     qword [rax], 63
.pn:
    add     r14, rdx
    and     r14, rcx
    jmp     .p
.dn:
    add     rbx, r13
    jmp     .d
.flush:
    mov     rax, cr3
    mov     cr3, rax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pt_leaf(rdi = address) -> rax = the entry that maps it (PDE of a 2 MiB
; page, or PTE), or 0; rdx = that page's size, rcx = ~(size - 1).
pt_leaf:
    mov     r10, PTE_ADDR
    mov     edx, 0x200000
    mov     rax, [rel g_pml4]
    mov     rcx, rdi
    shr     rcx, 39
    and     ecx, 511
    mov     rax, [rax + rcx * 8]
    test    eax, PTE_P
    jz      .none
    and     rax, r10
    mov     rcx, rdi
    shr     rcx, 30
    and     ecx, 511
    mov     rax, [rax + rcx * 8]
    test    eax, PTE_P
    jz      .none
    test    eax, PTE_PS
    jnz     .none
    and     rax, r10
    mov     rcx, rdi
    shr     rcx, 21
    and     ecx, 511
    lea     rax, [rax + rcx * 8]
    mov     r8, [rax]
    test    r8d, PTE_P
    jz      .none
    test    r8d, PTE_PS
    jnz     .ok
    mov     edx, 4096
    and     r8, r10
    mov     rcx, rdi
    shr     rcx, 12
    and     ecx, 511
    lea     rax, [r8 + rcx * 8]
    jmp     .ok
.none:
    xor     eax, eax
.ok:
    mov     rcx, rdx
    neg     rcx
    ret

section .bss
alignb 8
g_pml4:         resq 1
g_map_top:      resq 1                  ; end of the identity map
g_nx:           resq 1                  ; 1 << 63 if the CPU has NX, else 0
g_mmu_live:     resq 1                  ; 1: these tables are in CR3
g_arena:        resq 1                  ; stack arena: start, end, next free byte
g_arena_end:    resq 1
g_arena_cur:    resq 1
g_arena_lock:   resq 1
g_arena_free:   resq FREE_SLOTS * 2     ; freed stacks: address, bytes
