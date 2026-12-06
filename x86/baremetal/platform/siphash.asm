; ============================================================================
; siphash.asm -- SipHash-2-4, the network stack's secret, and numbers drawn
; from it. The x86 counterpart of aarch64/baremetal/platform/siphash.s (the
; same functions, keys and uses).
;
; The secret (48 bytes: ISN key, cookie key, rand key) comes from RDSEED,
; else RDRAND, where CPUID has them; otherwise from a hash of TSC jitter
; around memory accesses, the boot time, the wall clock and the network
; card's address, which is weaker. Once the bearer token is known it is
; hashed into the TCP keys too (net_key_mix).
;
;   siphash24(rdi = key, rsi = data, rdx = len) -> rax
;   net_secret_init()          fills g_net_key; says where it came from
;   net_rand()                 -> rax: SipHash of the TSC and a sequence
;   net_key_mix(rdi = data, rsi = len)   hashes data into the ISN and cookie keys
; ============================================================================

%include "bm.inc"

%define POOL            128
%define JITTER_SAMPLES  64

extern kputs, k_memset, g_boot_t0, g_epoch_base, g_nic_mac, g_mmap_buf, g_mem_used

section .text
global siphash24, net_secret_init, net_rand, net_key_mix, g_net_key

; v0..v3 = r8..r11
%macro SIPROUND 0
    add     r8, r9
    rol     r9, 13
    xor     r9, r8
    rol     r8, 32
    add     r10, r11
    rol     r11, 16
    xor     r11, r10
    add     r8, r11
    rol     r11, 21
    xor     r11, r8
    add     r10, r9
    rol     r9, 17
    xor     r9, r10
    rol     r10, 32
%endmacro

; siphash24(rdi = 16-byte key, rsi = data, rdx = length) -> rax.
; Clobbers rcx, rsi, r8-r11.
siphash24:
    push    rbx
    mov     rax, 0x736f6d6570736575
    mov     r8, [rdi]
    xor     r8, rax                     ; v0
    mov     rax, 0x646f72616e646f6d
    mov     r9, [rdi + 8]
    xor     r9, rax                     ; v1
    mov     rax, 0x6c7967656e657261
    mov     r10, [rdi]
    xor     r10, rax                    ; v2
    mov     rax, 0x7465646279746573
    mov     r11, [rdi + 8]
    xor     r11, rax                    ; v3
    mov     rbx, rdx
    shl     rbx, 56                     ; last block: length byte on top
    mov     rcx, rdx
    and     rcx, ~7
    add     rcx, rsi                    ; end of the whole words
.w: cmp     rsi, rcx
    jae     .tail
    mov     rax, [rsi]
    add     rsi, 8
    xor     r11, rax
    SIPROUND
    SIPROUND
    xor     r8, rax
    jmp     .w
.tail:
    mov     rcx, rdx
    and     ecx, 7                      ; bytes left over
    jz      .last
    xor     eax, eax
.t: dec     ecx                         ; from the last one down
    shl     rax, 8
    movzx   edi, byte [rsi + rcx]
    or      rax, rdi
    test    ecx, ecx
    jnz     .t
    or      rbx, rax
.last:
    xor     r11, rbx
    SIPROUND
    SIPROUND
    xor     r8, rbx
    xor     r10, 0xFF
    SIPROUND
    SIPROUND
    SIPROUND
    SIPROUND
    mov     rax, r8
    xor     rax, r9
    xor     rax, r10
    xor     rax, r11
    pop     rbx
    ret

; net_secret_init(): g_net_key from RDSEED or RDRAND, or from the fallback pool
net_secret_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     r12, [rel g_net_key]
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    bt      ebx, 18                     ; RDSEED
    jnc     .rdrand
    xor     r13d, r13d                  ; words
    xor     r14d, r14d                  ; failures
.seed:
    cmp     r13d, 6
    jae     .seed_ok
    rdseed  rax
    jnc     .seed_no
    mov     [r12 + r13 * 8], rax
    inc     r13d
    jmp     .seed
.seed_no:
    pause
    inc     r14d
    cmp     r14d, 10000
    jb      .seed
    jmp     .rdrand
.seed_ok:
    KPUTS   `net: keys from RDSEED\n`
    jmp     .ret
.rdrand:
    mov     eax, 1
    cpuid
    bt      ecx, 30                     ; RDRAND
    jnc     .pool
    xor     r13d, r13d
    xor     r14d, r14d
.rr:
    cmp     r13d, 6
    jae     .rr_ok
    rdrand  rax
    jnc     .rr_no
    mov     [r12 + r13 * 8], rax
    inc     r13d
    jmp     .rr
.rr_no:
    inc     r14d
    cmp     r14d, 1000
    jb      .rr
    jmp     .pool
.rr_ok:
    KPUTS   `net: keys from RDRAND\n`
    jmp     .ret
.pool:                                  ; TSC jitter around memory accesses,
    lea     r13, [rel g_rand_pool]      ; boot and wall-clock times, the card's
    rdtsc                               ; address, the CPU's identity
    shl     rdx, 32
    or      rax, rdx
    mov     [r13], rax
    mov     rax, [rel g_boot_t0]
    mov     [r13 + 8], rax
    mov     rax, [rel g_epoch_base]
    mov     [r13 + 16], rax
    mov     rax, [rel g_nic_mac]
    mov     [r13 + 24], rax
    mov     eax, 1
    cpuid
    mov     [r13 + 32], eax
    mov     [r13 + 36], ebx
    mov     rax, [rel g_mem_used]
    mov     [r13 + 40], rax
    lea     r14, [rel g_mmap_buf]       ; memory to touch (64 KiB)
    xor     r15d, r15d                  ; accumulated
    xor     ebx, ebx                    ; sample
.s: cmp     ebx, JITTER_SAMPLES
    jae     .hash
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rdi, rax                    ; start
    mov     ecx, r15d
    and     ecx, 15
    add     ecx, 16                     ; a varying amount of work
.j: mov     rax, r15
    mov     rdx, rcx
    shl     rdx, 12
    xor     rax, rdx
    and     eax, 0xFFC0
    add     r15, [r14 + rax]
    dec     ecx
    jnz     .j
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, rdi
    xor     r15, rax
    ror     r15, 7
    mov     ecx, ebx
    and     ecx, 7
    add     [r13 + 64 + rcx * 8], rax
    xor     [r13 + 64 + rcx * 8], r15
    inc     ebx
    jmp     .s
.hash:
    xor     ebx, ebx                    ; key word i = SipHash(constant i, pool)
.h: mov     rdi, rbx
    shl     rdi, 4
    lea     rax, [rel pool_keys]
    add     rdi, rax
    mov     rsi, r13
    mov     edx, POOL
    call    siphash24
    mov     [r12 + rbx * 8], rax
    inc     ebx
    cmp     ebx, 6
    jb      .h
    mov     rdi, r13                    ; the pool is not kept
    xor     esi, esi
    mov     edx, POOL
    call    k_memset
    KPUTS   `net: keys from TSC jitter and boot data (this CPU has neither RDSEED nor RDRAND)\n`
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; net_rand() -> rax = SipHash(rand key, TSC, sequence number)
net_rand:
    sub     rsp, 24
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [rsp], rax
    mov     eax, 1
    lock xadd [rel g_rand_seq], rax
    mov     [rsp + 8], rax
    lea     rdi, [rel g_net_key + 32]
    mov     rsi, rsp
    mov     edx, 16
    call    siphash24
    add     rsp, 24
    ret

; net_key_mix(rdi = data, rsi = length): each of the ISN and cookie keys'
; words becomes SipHash(the old key with that word's index in, data)
net_key_mix:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 32
    mov     r12, rdi
    mov     r13, rsi
    lea     r14, [rel g_net_key]
    movdqu  xmm0, [r14]                 ; the old ISN and cookie keys
    movdqu  [rsp], xmm0
    movdqu  xmm0, [r14 + 16]
    movdqu  [rsp + 16], xmm0
    xor     ebx, ebx
.w: lea     r15, [rsp]
    test    ebx, 2
    jz      .k
    add     r15, 16                     ; words 2 and 3: the cookie key
.k: xor     [r15], rbx
    mov     rdi, r15
    mov     rsi, r12
    mov     rdx, r13
    call    siphash24
    mov     [r14 + rbx * 8], rax
    xor     [r15], rbx                  ; back to the old word
    inc     ebx
    cmp     ebx, 4
    jb      .w
    pxor    xmm0, xmm0
    movdqu  [rsp], xmm0
    movdqu  [rsp + 16], xmm0
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
align 8
pool_keys:
    dq      0x0123456789abcdef, 0xfedcba9876543210
    dq      0x243f6a8885a308d3, 0x13198a2e03707344
    dq      0xa4093822299f31d0, 0x082efa98ec4e6c89
    dq      0x452821e638d01377, 0xbe5466cf34e90c6c
    dq      0xc0ac29b7c97c50dd, 0x3f84d5b5b5470917
    dq      0x9216d5d98979fb1b, 0xd1310ba698dfb5ac

section .bss
alignb 16
g_net_key:      resb 48                 ; ISN key, cookie key, rand key
g_rand_seq:     resq 1
alignb 16
g_rand_pool:    resb POOL
