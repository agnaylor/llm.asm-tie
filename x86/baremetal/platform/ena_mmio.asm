; ============================================================================
; ena_mmio.asm -- the three ways ena.asm touches the device. Kept apart so the
; off-hardware test (tests/ena_mock.asm) can stand in for the card. The
; counterpart of aarch64/baremetal/platform/ena_mmio.s.
;
; The register BAR is uncacheable; the LLQ BAR is write-combining when
; plat_map_wc could map it so (ena.asm), so an entry is written as sixteen
; 64-bit stores and then fenced (SFENCE) before the doorbell, which is an
; uncacheable store and would otherwise be free to pass the combined ones.
; ============================================================================

%include "bm.inc"

section .text
global ena_rd32, ena_wr32, ena_llq_put, g_ena_regs, g_ena_mem

; ena_rd32(edi = register offset) -> eax. Clobbers rcx.
ena_rd32:
    mov     rcx, [rel g_ena_regs]
    mov     edi, edi
    mov     eax, [rcx + rdi]
    ret

; ena_wr32(edi = register offset, esi = value). Clobbers rcx.
ena_wr32:
    mov     rcx, [rel g_ena_regs]
    mov     edi, edi
    mov     [rcx + rdi], esi
    ret

; ena_llq_put(rdi = entry in device memory, rsi = 128-byte entry): sixteen
; 64-bit stores, lowest address first, then SFENCE. Clobbers rax, rcx.
ena_llq_put:
    mov     ecx, 16
.l: mov     rax, [rsi]
    mov     [rdi], rax
    add     rsi, 8
    add     rdi, 8
    dec     ecx
    jnz     .l
    sfence
    ret

section .bss
alignb 8
g_ena_regs:     resq 1
g_ena_mem:      resq 1
