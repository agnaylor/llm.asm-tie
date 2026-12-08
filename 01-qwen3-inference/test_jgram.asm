; ============================================================================
; test_jgram.asm -- the grammar code (shared/jgram.asm) on its own, driven
; over stdin / stdout by scripts/test_jgram.py; the protocol of
; aarch64/tests/jgram_test.s (the same requests, the same answers).
; ============================================================================

bits 64
default rel

%define RX_MAX  8388608

extern jg_vocab, jg_new, jg_compile, jg_reset, jg_mask, jg_check, jg_accept
extern jg_feed_bytes, jg_can_finish

section .text
global _start

; read_n(rdi = buffer, rsi = bytes): all of them, or exit 0 at EOF
read_n:
    mov     r8, rdi
    mov     r9, rsi
.l: test    r9, r9
    jz      .r
    xor     edi, edi
    mov     rsi, r8
    mov     rdx, r9
    xor     eax, eax                        ; read
    syscall
    test    rax, rax
    jle     .eof
    add     r8, rax
    sub     r9, rax
    jmp     .l
.eof:
    xor     edi, edi
    mov     eax, 60                         ; exit
    syscall
.r: ret

; write_n(rdi = buffer, rsi = bytes)
write_n:
    mov     r8, rdi
    mov     r9, rsi
.l: test    r9, r9
    jz      .r
    mov     edi, 1
    mov     rsi, r8
    mov     rdx, r9
    mov     eax, 1                          ; write
    syscall
    test    rax, rax
    jle     .r
    add     r8, rax
    sub     r9, rax
    jmp     .l
.r: ret

; reply(rdi = payload, rsi = length)
reply:
    push    rdi
    push    rsi
    sub     rsp, 8
    mov     [hdr], esi
    lea     rdi, [hdr]
    mov     esi, 4
    call    write_n
    add     rsp, 8
    pop     rsi
    pop     rdi
    jmp     write_n

; now_ns() -> rax: CLOCK_MONOTONIC in nanoseconds
now_ns:
    sub     rsp, 24
    mov     eax, 228                        ; clock_gettime
    mov     edi, 1
    mov     rsi, rsp
    syscall
    imul    rax, [rsp], 1000000000
    add     rax, [rsp + 8]
    add     rsp, 24
    ret

_start:
    call    jg_new
    mov     [arena], rax
.loop:
    lea     rdi, [hdr]
    mov     esi, 5
    call    read_n
    movzx   r12d, byte [hdr]                ; op
    mov     r13d, [hdr + 1]                 ; length
    lea     rdi, [rx]
    mov     esi, r13d
    call    read_n
    lea     r14, [rx]
    mov     r15, [arena]
    cmp     r12d, 'Q'
    je      .quit
    cmp     r12d, 'V'
    je      .vocab
    cmp     r12d, 'C'
    je      .compile
    cmp     r12d, 'F'
    je      .feed
    cmp     r12d, 'R'
    je      .reset
    cmp     r12d, 'M'
    je      .mask
    cmp     r12d, 'K'
    je      .check
    cmp     r12d, 'A'
    je      .accept
    cmp     r12d, 'T'
    je      .time
    jmp     .quit

.vocab:
    mov     ebx, [r14]                      ; n
    lea     rax, [offs]
    mov     [jv], rax
    lea     rax, [bytes]
    mov     [jv + 8], rax
    mov     [jv + 16], rbx
    mov     eax, [r14 + 4]
    mov     [jv + 24], rax
    mov     eax, [r14 + 8]
    mov     [jv + 32], rax
    mov     eax, [r14 + 12]
    mov     [jv + 40], rax
    xor     ecx, ecx
.ex:
    mov     eax, [r14 + rcx * 4 + 16]
    mov     [jv + rcx * 8 + 48], rax
    inc     ecx
    cmp     ecx, 4
    jb      .ex
    lea     rsi, [r14 + 32]                 ; tokens
    lea     rdi, [offs]
    lea     r8, [bytes]
    xor     edx, edx                        ; bytes so far
    xor     ecx, ecx                        ; id
.t: cmp     ecx, ebx
    jae     .td
    mov     [rdi + rcx * 4], edx
    movzx   eax, word [rsi]
    add     rsi, 2
.tb:
    test    eax, eax
    jz      .tn
    mov     r9b, [rsi]
    inc     rsi
    mov     [r8 + rdx], r9b
    inc     edx
    dec     eax
    jmp     .tb
.tn:
    inc     ecx
    jmp     .t
.td:
    mov     [rdi + rcx * 4], edx
    lea     rdi, [jv]
    call    jg_vocab
    mov     [out], eax
    lea     rdi, [out]
    mov     esi, 4
    call    reply
    jmp     .loop

.compile:
    mov     rdi, r15
    mov     esi, [r14]
    lea     rdx, [r14 + 4]
    lea     ecx, [r13 - 4]
    call    jg_compile
    xor     ecx, ecx
    test    rax, rax
    setnz   cl
    mov     [out], ecx
    mov     esi, 4
    test    ecx, ecx
    jz      .cr
    lea     rdx, [r15 + 1536]               ; JG_ERR
.cm:
    mov     al, [rdx]
    test    al, al
    jz      .cr
    inc     rdx
    lea     rdi, [out]
    mov     [rdi + rsi], al
    inc     esi
    jmp     .cm
.cr:
    lea     rdi, [out]
    call    reply
    jmp     .loop

.feed:
    mov     rdi, r15
    mov     rsi, r14
    mov     edx, r13d
    call    jg_feed_bytes
    mov     [out], eax
    mov     eax, [r15 + 8]                  ; H_DONE
    mov     [out + 4], eax
    mov     rdi, r15
    call    jg_can_finish
    mov     [out + 8], eax
    lea     rdi, [out]
    mov     esi, 12
    call    reply
    jmp     .loop

.reset:
    mov     rdi, r15
    call    jg_reset
    lea     rdi, [out]
    xor     esi, esi
    call    reply
    jmp     .loop

.mask:
    mov     rdi, r15
    lea     rsi, [out + 8]
    call    jg_mask
    mov     [out + 4], eax
    mov     rsi, [jv + 16]
    add     rsi, 63
    shr     rsi, 6
    shl     rsi, 3
    add     rsi, 4
    lea     rdi, [out + 4]
    call    reply
    jmp     .loop

.time:                                  ; u32 n: the mask n times -> u64 ns
    mov     ebx, [r14]
    call    now_ns
    mov     r12, rax
.tl:
    test    ebx, ebx
    jz      .te
    mov     rdi, r15
    lea     rsi, [out + 8]
    call    jg_mask
    dec     ebx
    jmp     .tl
.te:
    call    now_ns
    sub     rax, r12
    mov     [out], rax
    lea     rdi, [out]
    mov     esi, 8
    call    reply
    jmp     .loop

.check:
    mov     rdi, r15
    mov     esi, [r14]
    call    jg_check
    jmp     .one
.accept:
    mov     rdi, r15
    mov     esi, [r14]
    call    jg_accept
.one:
    mov     [out], eax
    lea     rdi, [out]
    mov     esi, 4
    call    reply
    jmp     .loop

.quit:
    xor     edi, edi
    mov     eax, 60
    syscall

section .bss
alignb 16
hdr:    resb    16
arena:  resq    1
jv:     resq    10
alignb 16
out:    resb    65536
rx:     resb    RX_MAX
offs:   resb    2097152
bytes:  resb    8388608
