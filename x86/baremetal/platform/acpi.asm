; ============================================================================
; acpi.asm -- find ACPI tables through the RSDP that UEFI handed over
; (efi.asm stores it in g_rsdp). The XSDT is used when the RSDP has one
; (revision 2 and up), otherwise the RSDT. ACPI tables live in ACPI reclaim
; or NVS memory, which the allocator never hands out.
; ============================================================================

%include "bm.inc"

section .text
global acpi_find, g_rsdp

; acpi_find(edi = signature, 4 ASCII bytes little-endian) -> rax = table or 0
; Clobbers rcx, rdx, rsi, r8.
acpi_find:
    mov     rsi, [rel g_rsdp]
    test    rsi, rsi
    jz      .none
    cmp     byte [rsi + 15], 2          ; revision
    jb      .rsdt
    mov     rsi, [rsi + 24]             ; XsdtAddress
    test    rsi, rsi
    jz      .rsdt_again
    mov     r8d, 8
    jmp     .scan
.rsdt_again:
    mov     rsi, [rel g_rsdp]
.rsdt:
    mov     esi, [rsi + 16]             ; RsdtAddress
    test    rsi, rsi
    jz      .none
    mov     r8d, 4
.scan:
    mov     ecx, [rsi + 4]              ; table length
    lea     rdx, [rsi + rcx]            ; end
    add     rsi, 36                     ; first entry
.next:
    lea     rcx, [rsi + r8]
    cmp     rcx, rdx
    ja      .none
    cmp     r8d, 8
    jne     .p32
    mov     rax, [rsi]
    jmp     .have
.p32:
    mov     eax, [rsi]
.have:
    mov     rsi, rcx
    test    rax, rax
    jz      .next
    cmp     [rax], edi
    jne     .next
    ret
.none:
    xor     eax, eax
    ret

section .bss
alignb 8
g_rsdp: resq    1
