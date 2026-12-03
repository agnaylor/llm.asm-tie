; ============================================================================
; util.asm -- string and memory helpers of the platform (no libc).
; Each clobbers only rax, rcx, rdx, rsi, rdi, r8 unless it says otherwise.
; ============================================================================

%include "bm.inc"

section .text
global k_strlen, k_streq, k_atou, k_atox, k_memcpy, k_memset, k_memeq

; k_strlen(rdi = string) -> rax = bytes before the NUL
k_strlen:
    mov     rax, rdi
.l: cmp     byte [rax], 0
    je      .e
    inc     rax
    jmp     .l
.e: sub     rax, rdi
    ret

; k_streq(rdi, rsi = strings) -> rax = 1 if equal, else 0
k_streq:
.l: mov     al, [rdi]
    cmp     al, [rsi]
    jne     .no
    test    al, al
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

; k_atou(rdi = decimal string) -> rax = value, rdx = first unparsed byte
k_atou:
    xor     eax, eax
.l: movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .e
    imul    rax, rax, 10
    add     rax, rcx
    inc     rdi
    jmp     .l
.e: mov     rdx, rdi
    ret

; k_atox(rdi = hex string, optional 0x) -> rax = value, rdx = first unparsed byte
k_atox:
    xor     eax, eax
    cmp     byte [rdi], '0'
    jne     .l
    movzx   ecx, byte [rdi + 1]
    or      ecx, 0x20
    cmp     ecx, 'x'
    jne     .l
    add     rdi, 2
.l: movzx   ecx, byte [rdi]
    lea     edx, [rcx - '0']
    cmp     edx, 9
    jbe     .d
    or      ecx, 0x20
    lea     edx, [rcx - 'a']
    cmp     edx, 5
    ja      .e
    add     edx, 10
.d: shl     rax, 4
    or      rax, rdx
    inc     rdi
    jmp     .l
.e: mov     rdx, rdi
    ret

; k_memcpy(rdi = dst, rsi = src, rdx = n) -> rax = dst + n
k_memcpy:
    mov     rcx, rdx
    rep     movsb
    mov     rax, rdi
    ret

; k_memset(rdi = dst, esi = byte, rdx = n)
k_memset:
    mov     eax, esi
    mov     rcx, rdx
    rep     stosb
    ret

; k_memeq(rdi, rsi, rdx = n) -> rax = 1 if the n bytes are equal
k_memeq:
    mov     rcx, rdx
    cmp     rcx, rcx                    ; ZF = 1: n = 0 compares equal
    repe    cmpsb
    sete    al
    movzx   eax, al
    ret
