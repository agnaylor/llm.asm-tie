// ============================================================================
// mmu.s -- the platform's own identity map, with write-xor-execute.
//
// The firmware's page tables are only guaranteed to cover what the firmware
// used. This map covers the whole physical address space, so the console
// UART, PCI configuration space, device BARs (also ones the platform assigns
// itself) and an SMMU can be reached without knowing how the firmware mapped
// them.
//
// 4 KiB granule, 48-bit input (or the CPU's physical size if smaller):
//   1 GiB that is all RAM in the UEFI memory map   normal memory block
//   1 GiB with no RAM                              device block (nGnRE)
//   1 GiB with both                                level-2 table, 2 MiB blocks
//                                                  (a 2 MiB piece with any RAM is normal)
// RAM = every memory-map type except reserved, MMIO and PAL code.
//
// No page is both writable and executable. RAM is read/write and never
// executable, device memory is never executable, and the image is mapped in
// 4 KiB pages by its parts (link.ld): code read/execute, constants and
// relocation tables read-only, data and bss read/write. SCTLR.WXN is set as
// well, so a writable page could not be executed even if one were mapped.
//
// Stacks come from an arena mapped in 4 KiB pages (plat_stack_alloc): each
// stack has an unmapped page below it, and the arena's unused pages are not
// mapped at all, so running off the bottom of a stack faults instead of
// writing over the memory beneath it.
//
// mmu_init() builds the tables (plat_alloc) and switches to them; the values
// go to g_sysregs for the other cores.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    GIB,            0x40000000
        .equ    BLK_NORMAL,     0x701           // block, attr 0, inner shareable, AF
        .equ    BLK_DEVICE,     0x405           // block, attr 1, AF (+ XN bits, set below)
        .equ    PG_NORMAL,      0x703           // page, attr 0, inner shareable, AF
        .equ    AP_RO,          0x80            // AP[2]: read-only
        .equ    MAIR_VALUE,     0x04FF          // attr 0: normal write-back, attr 1: device nGnRE
        .equ    OA_MASK,        0x0000FFFFFFFFF000
        .equ    ATTR_MASK,      0xFFF0000000000FFC
        .equ    SCTLR_WXN,      (1 << 19)
        .equ    SCTLR_SPAN,     (1 << 23)
        .equ    FREE_SLOTS,     16
        .equ    PG_NONE,        0               // pt_set: not mapped
        .equ    PG_RW,          1               //         read/write, no execute
        .equ    PG_RO,          2               //         read-only, no execute
        .equ    PG_CODE,        3               //         read-only, executable

        .text
        .global mmu_init, plat_stack_alloc, plat_stack_free, plat_in_stack_arena

// ram_in(x0 = start, x1 = end) -> x0 = bytes of RAM in [start, end).
// Clobbers x9-x16.
ram_in:
        ADRL    x9, g_mmap_buf
        LDG     x10, g_mmap_size
        add     x10, x9, x10
        LDG     x11, g_mmap_desc_size
        mov     x12, #0
        cbz     x11, 3f
1:      add     x13, x9, x11
        cmp     x13, x10
        b.hi    3f
        ldr     w14, [x9]                       // type
        cbz     w14, 2f                         // reserved
        cmp     w14, #11                        // MMIO, MMIO port space, PAL code
        b.lo    11f
        cmp     w14, #13
        b.ls    2f
11:     ldr     x14, [x9, #8]                   // start
        ldr     x15, [x9, #24]
        add     x15, x14, x15, lsl #12          // end
        cmp     x14, x0
        csel    x14, x14, x0, hi                // max(start, lo)
        cmp     x15, x1
        csel    x15, x15, x1, lo                // min(end, hi)
        subs    x16, x15, x14
        b.ls    2f
        add     x12, x12, x16
2:      mov     x9, x13
        b       1b
3:      mov     x0, x12
        ret

// mmu_init() -> x0 = 0, or 1 if there is no memory for the tables (the
// firmware's map then stays in use).
        .type mmu_init, %function
mmu_init:
        ENTER
.ifdef BM_SELFTEST
        LDG     x0, g_cfg + CFG_SELFTEST        // selftest=no_page_tables: as if
        cbz     x0, 0f                          // there were no memory for them
        ADRL    x1, s_st_nopt
        bl      k_streq
        cbnz    x0, .Lfail
0:
.endif
        // physical address bits, at most 48
        mrs     x9, id_aa64mmfr0_el1
        and     x19, x9, #15                    // PARange
        cmp     x19, #5
        mov     x10, #5
        csel    x19, x19, x10, lo
        ADRL    x10, pa_bits
        ldrb    w20, [x10, x19]
        mov     x21, #1
        sub     x10, x20, #30
        lsl     x21, x21, x10                   // GiB to map
        // attribute bits that depend on the exception level
        LDG     w9, g_el2
        mov     x27, #0
        mov     x28, #(3 << 53)                 // EL1: UXN | PXN
        mov     x10, #(1 << 54)                 //      code: UXN only
        cbz     w9, 1f
        mrs     x11, hcr_el2
        tbnz    x11, #34, 1f                    // E2H: EL2&0 has EL1's descriptor format
        mov     x27, #(1 << 6)                  // EL2: AP[1] is RES1
        mov     x28, #(1 << 54)                 //      XN
        mov     x10, #0
1:      ADRL    x9, g_pg_xn
        stp     x28, x10, [x9]                  // g_pg_xn, g_pg_code_xn
        str     x27, [x9, #16]                  // g_pg_ap

        // the stack arena: cores x STACK_ARENA_PER_CPU + STACK_ARENA_FIXED,
        // rounded up to 2 MiB (and so 2 MiB aligned by plat_alloc)
        LDG     x9, g_ncpus
        cmp     x9, #1
        csinc   x9, x9, xzr, hs
        mov     x10, #STACK_ARENA_PER_CPU
        mul     x9, x9, x10
        add     x9, x9, #STACK_ARENA_FIXED
        mov     x10, #0x1FFFFF
        add     x9, x9, x10
        bic     x26, x9, x10                    // arena bytes
        mov     x0, x26
        bl      plat_alloc
        cbz     x0, .Lfail
        ADRL    x9, g_arena
        add     x10, x0, x26
        stp     x0, x10, [x9]                   // g_arena, g_arena_end
        str     x0, [x9, #16]                   // g_arena_cur

        mov     x0, #4096
        bl      plat_alloc
        cbz     x0, .Lfail
        mov     x22, x0                         // level 0
        STG     x22, g_pt_root
        mov     x23, #0                         // GiB index
        mov     x24, #0                         // current level 1 table
.Lgib:  cmp     x23, x21
        b.hs    .Lparts
        tst     x23, #511
        b.ne    2f
        mov     x0, #4096
        bl      plat_alloc
        cbz     x0, .Lfail
        mov     x24, x0
        orr     x9, x24, #3                     // table descriptor
        lsr     x10, x23, #9
        str     x9, [x22, x10, lsl #3]
2:      lsl     x25, x23, #30                   // base address
        mov     x0, x25
        mov     x1, #GIB
        add     x1, x25, x1
        bl      ram_in
        and     x26, x23, #511
        cbnz    x0, 3f
        mov     x9, #BLK_DEVICE
        b       4f
3:      mov     x9, #GIB
        cmp     x0, x9
        b.ne    5f
        mov     x9, #BLK_NORMAL
4:      orr     x9, x9, x28                     // never executable
        orr     x9, x9, x27
        orr     x9, x9, x25
        str     x9, [x24, x26, lsl #3]
        b       .Lnext
5:      // mixed: 2 MiB blocks
        mov     x0, #4096
        bl      plat_alloc
        cbz     x0, .Lfail
        mov     x19, x0                         // level 2 (PARange no longer needed)
        orr     x9, x19, #3
        str     x9, [x24, x26, lsl #3]
        mov     x26, #0
6:      add     x0, x25, x26, lsl #21
        add     x1, x0, #0x200000
        bl      ram_in
        mov     x9, #BLK_NORMAL
        cbnz    x0, 7f
        mov     x9, #BLK_DEVICE
7:      orr     x9, x9, x28
        orr     x9, x9, x27
        add     x10, x25, x26, lsl #21
        orr     x9, x9, x10
        str     x9, [x19, x26, lsl #3]
        add     x26, x26, #1
        cmp     x26, #512
        b.lo    6b
        mrs     x9, id_aa64mmfr0_el1            // restore PARange for the TCR
        and     x19, x9, #15
        cmp     x19, #5
        mov     x10, #5
        csel    x19, x19, x10, lo
.Lnext: add     x23, x23, #1
        b       .Lgib

.Lparts: // the image by its parts, in 4 KiB pages
        ADRL    x0, _image_base
        ADRL    x1, _text
        mov     x2, #PG_RO
        bl      pt_set
        cbnz    x0, .Lfail
        ADRL    x0, _text
        ADRL    x1, _etext
        mov     x2, #PG_CODE
        bl      pt_set
        cbnz    x0, .Lfail
        ADRL    x0, _etext
        ADRL    x1, _erodata
        mov     x2, #PG_RO
        bl      pt_set
        cbnz    x0, .Lfail
        ADRL    x0, _erodata
        ADRL    x1, _end
        mov     x2, #PG_RW
        bl      pt_set
        cbnz    x0, .Lfail
        // the stack arena: nothing mapped until a stack is handed out
        ADRL    x9, g_arena
        ldp     x0, x1, [x9]
        mov     x2, #PG_NONE
        bl      pt_set
        cbnz    x0, .Lfail

        mov     x2, #MAIR_VALUE
        ADRL    x12, g_sysregs
        LDG     w9, g_el2
        dsb     sy
        cbnz    w9, 8f
        // ---- EL1: MMU off, new registers, MMU on (code runs identity mapped) ----
        ldr     x1, =0x803510                   // T0SZ 16, WB walks, inner shareable, 4K, EPD1
        orr     x1, x1, x19, lsl #32            // IPS
        mrs     x3, sctlr_el1
        bic     x4, x3, #1
        msr     sctlr_el1, x4
        isb
        msr     mair_el1, x2
        msr     tcr_el1, x1
        msr     ttbr0_el1, x22
        isb
        tlbi    vmalle1
        dsb     nsh
        isb
        mov     x4, #0x1005                     // M, C, I
        orr     x3, x3, x4
        orr     x3, x3, #SCTLR_WXN              // and no execution of writable memory
        msr     sctlr_el1, x3
        isb
        b       9f
8:      // ---- EL2 ----
        ldr     x1, =0x80803510                 // as above, RES1 bits 31 and 23
        orr     x1, x1, x19, lsl #16            // PS
        mrs     x9, hcr_el2
        tbz     x9, #34, 81f
        ldr     x1, =0x803510                   // E2H: TCR_EL2 has TCR_EL1's layout
        orr     x1, x1, x19, lsl #32
81:     mrs     x3, sctlr_el2
        bic     x4, x3, #1
        msr     sctlr_el2, x4
        isb
        msr     mair_el2, x2
        msr     tcr_el2, x1
        msr     ttbr0_el2, x22
        isb
        tlbi    alle2
        dsb     nsh
        isb
        mov     x4, #0x1005
        orr     x3, x3, x4
        orr     x3, x3, #SCTLR_WXN
        orr     x3, x3, #SCTLR_SPAN             // E2H: exceptions leave PSTATE.PAN alone (else RES1)
        msr     sctlr_el2, x3
        isb
9:      str     x3, [x12, #0]                   // for the other cores (smp.s)
        str     x1, [x12, #8]
        str     x22, [x12, #16]
        str     x2, [x12, #24]
        mov     w9, #1
        STG     w9, g_mmu_live
        mov     x0, #0
        b       10f
.Lfail: ADRL    x9, g_arena                     // no arena without our own map
        stp     xzr, xzr, [x9]
        str     xzr, [x9, #16]
        mov     x0, #1
10:     LEAVE
        .size mmu_init, . - mmu_init
        .ltorg

// pt_pte(x0 = address) -> x0 = its level 3 descriptor's address, or 0 if the
// address is not mapped. Before the switch (g_mmu_live = 0) a block on the way
// is split into a table that keeps its attributes; afterwards a block gives 0.
// Clobbers x0-x6, x9-x13.
pt_pte:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        LDG     x1, g_pt_root
        mov     x2, #39                         // shift of the current level
1:      lsr     x3, x19, x2
        and     x3, x3, #511
        add     x4, x1, x3, lsl #3              // the descriptor's address
        cmp     x2, #12
        b.eq    5f
        ldr     x5, [x4]
        tbz     x5, #0, 8f                      // invalid
        tbnz    x5, #1, 4f                      // table
        LDG     w9, g_mmu_live                  // a block: split it
        cbnz    w9, 8f
        stp     x4, x5, [sp, #-16]!
        str     x2, [sp, #-16]!
        mov     x0, #4096
        bl      plat_alloc
        ldr     x2, [sp], #16
        ldp     x4, x5, [sp], #16
        cbz     x0, 8f
        sub     x6, x2, #9                      // the next level's shift
        ldr     x9, =ATTR_MASK
        and     x10, x5, x9
        orr     x10, x10, #1                    // block
        cmp     x6, #12
        b.ne    2f
        orr     x10, x10, #2                    // level 3: page
2:      mov     x9, #OA_MASK
        and     x11, x5, x9                     // output address
        mov     x12, #0
3:      lsl     x13, x12, x6
        add     x13, x11, x13
        orr     x13, x13, x10
        str     x13, [x0, x12, lsl #3]
        add     x12, x12, #1
        cmp     x12, #512
        b.lo    3b
        orr     x5, x0, #3
        str     x5, [x4]
4:      mov     x9, #OA_MASK
        and     x1, x5, x9                      // next table
        sub     x2, x2, #9
        b       1b
5:      mov     x0, x4
        b       9f
8:      mov     x0, #0
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .ltorg

// pt_set(x0 = start, x1 = end, x2 = PG_*) -> x0 = 0, or -1 (no memory for a
// table, or a page not mapped in 4 KiB pages after the switch). Every page
// that [start, end) touches gets the attributes. After the switch the TLBs
// of every core are cleaned of the pages.
pt_set:
        ENTER
        bic     x19, x0, #0xFFF
        mov     x20, x1
        ADRL    x9, g_pg_xn
        ldp     x21, x22, [x9]                  // XN bits, code's XN bits
        ldr     x23, [x9, #16]                  // AP bits of the exception level
        mov     x24, #PG_NORMAL
        orr     x24, x24, x23
        cmp     x2, #PG_NONE
        b.ne    1f
        mov     x24, #0                         // descriptor: nothing
        b       4f
1:      cmp     x2, #PG_RW
        b.ne    2f
        orr     x24, x24, x21
        b       4f
2:      cmp     x2, #PG_RO
        b.ne    3f
        orr     x24, x24, x21
        orr     x24, x24, #AP_RO
        b       4f
3:      orr     x24, x24, x22                   // code: read-only, executable
        orr     x24, x24, #AP_RO
4:      LDG     w25, g_mmu_live
        LDG     w26, g_el2
        mov     x27, #0                         // result
5:      cmp     x19, x20
        b.hs    8f
        mov     x0, x19
        bl      pt_pte
        cbz     x0, 7f
        mov     x9, #0
        cbz     x24, 6f
        orr     x9, x19, x24
6:      str     x9, [x0]
        cbz     w25, 62f
        dsb     ishst
        lsr     x10, x19, #12
        cbnz    w26, 61f
        tlbi    vaae1is, x10
        b       62f
61:     tlbi    vae2is, x10
62:     add     x19, x19, #4096
        b       5b
7:      mov     x27, #-1
        add     x19, x19, #4096
        b       5b
8:      cbz     w25, 9f
        dsb     ish
        isb
9:      mov     x0, x27
        LEAVE

// ----------------------------------------------------------------------------
// Stacks. plat_stack_alloc(x0 = bytes) -> x0 = the stack's lowest address
// (its top is x0 + bytes), zeroed, or 0. From the arena: an unmapped page,
// then the stack's pages, mapped read/write. Without an arena (the
// firmware's tables are in use) or with the arena full, the stack comes
// from plat_alloc, with no guard page.
// plat_stack_free(x0 = stack, x1 = bytes): unmaps an arena stack; a stack of
// the same size reuses it. Anything else goes to plat_free.
// plat_in_stack_arena(x0 = address) -> x0 = 1 if it is in the arena.
// Clobbers x9-x11.
// ----------------------------------------------------------------------------
        .type plat_stack_alloc, %function
plat_stack_alloc:
        ENTER
        add     x0, x0, #0xFFF
        and     x19, x0, #~0xFFF                // size
        ADRL    x20, g_arena
        ldr     x9, [x20]
        cbz     x9, .Lsa_plain
        ADRL    x21, g_arena_lock
        mov     w9, #1
1:      swpal   w9, w10, [x21]
        cbnz    w10, 1b
        ADRL    x9, g_arena_free                // a freed stack of this size?
        mov     x10, #0
2:      cmp     x10, #FREE_SLOTS
        b.hs    3f
        add     x11, x9, x10, lsl #4
        ldp     x12, x13, [x11]
        cbz     x12, 21f
        cmp     x13, x19
        b.ne    21f
        stp     xzr, xzr, [x11]
        mov     x22, x12
        b       4f
21:     add     x10, x10, #1
        b       2b
3:      ldp     x10, x11, [x20, #8]             // g_arena_end, g_arena_cur
        add     x22, x11, #4096                 // above its guard page
        add     x12, x22, x19
        cmp     x12, x10
        b.hi    .Lsa_full
        str     x12, [x20, #16]
4:      stlr    wzr, [x21]
        mov     x0, x22
        add     x1, x22, x19
        mov     x2, #PG_RW
        bl      pt_set
        mov     x0, x22
        mov     w1, #0
        mov     x2, x19
        bl      k_memset
        mov     x0, x22
        b       9f
.Lsa_full:
        stlr    wzr, [x21]
.Lsa_plain:
        mov     x0, x19
        bl      plat_alloc
9:      LEAVE
        .size plat_stack_alloc, . - plat_stack_alloc

        .type plat_stack_free, %function
plat_stack_free:
        ENTER
        mov     x19, x0
        add     x1, x1, #0xFFF
        and     x20, x1, #~0xFFF
        bl      plat_in_stack_arena
        cbnz    x0, 1f
        mov     x0, x19
        mov     x1, x20
        bl      plat_free
        b       9f
1:      mov     x0, x19
        add     x1, x19, x20
        mov     x2, #PG_NONE
        bl      pt_set
        ADRL    x21, g_arena_lock
        mov     w9, #1
2:      swpal   w9, w10, [x21]
        cbnz    w10, 2b
        ADRL    x9, g_arena_free
        mov     x10, #0
3:      cmp     x10, #FREE_SLOTS                // with the list full, the pages stay unused
        b.hs    4f
        add     x11, x9, x10, lsl #4
        ldr     x12, [x11]
        cbz     x12, 31f
        add     x10, x10, #1
        b       3b
31:     stp     x19, x20, [x11]
4:      stlr    wzr, [x21]
9:      LEAVE
        .size plat_stack_free, . - plat_stack_free

plat_in_stack_arena:
        ADRL    x9, g_arena
        ldp     x10, x11, [x9]
        cmp     x0, x10
        ccmp    x0, x11, #2, hs                 // lo: inside
        cset    x0, lo
        ret

        .section .rodata
pa_bits:        .byte 32, 36, 40, 42, 44, 48
.ifdef BM_SELFTEST
s_st_nopt:      .asciz "no_page_tables"
.endif

        .bss
        .balign 8
        .global g_arena, g_mmu_live
g_pt_root:      .quad 0
g_pg_xn:        .quad 0                         // XN bits of data and devices
g_pg_code_xn:   .quad 0                         // XN bits of code (EL1: UXN)
g_pg_ap:        .quad 0                         // AP bits the exception level needs
g_mmu_live:     .quad 0                         // 1: these tables are in use
g_arena:        .quad 0                         // stack arena: start, end, next free byte
g_arena_end:    .quad 0
g_arena_cur:    .quad 0
g_arena_lock:   .quad 0
g_arena_free:   .skip FREE_SLOTS * 16           // freed stacks: address, bytes
