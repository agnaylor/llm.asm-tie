; ============================================================================
; ena_mock.asm -- off-hardware test of platform/ena.asm (Linux x86-64 user
; program; driven by aarch64/baremetal/tests/ena_test.py, the same checks as
; the ARM driver's). A port of aarch64/baremetal/tests/ena_mock.s.
;
; The driver object is linked unchanged. This file replaces its three MMIO
; entry points (ena_rd32, ena_wr32, ena_llq_put) with a small model of the
; device: it answers admin commands, completes transmitted packets and
; delivers received ones. Everything the driver hands to the "device" is
; written to stdout as records {u32 type, u32 length, bytes}.
;
; The model refuses a CREATE_SQ the way the real device was seen to (first
; EC2 Graviton run: placement 2 in sq_caps_2 -> status 6), and checks the
; other fields a queue creation depends on.
;
;   argv[1]: host      the device offers no LLQ
;            llq       it does (answers as a c7g.xlarge did)
;            llq256    LLQ, but TX queues under 256 entries are refused
;            llqhost   LLQ offered, every LLQ queue refused: host memory
; ============================================================================

bits 64
default rel

%define SYS_write       1
%define SYS_exit        60
%define LOG_SIZE        16 * 1048576
%define HEAP_SIZE       2 * 1048576
%define REC_REG         1
%define REC_ADMIN       2
%define REC_TX          3
%define REC_LLQ         4
%define REC_RXDESC      5
%define REC_RXFRAME     6
%define REC_RESULT      7
%define REC_SENT        8
%define REC_INJECT      9
%define DB_TX           0x200
%define DB_RX           0x204
%define LLQ_OFFSET      0x1000

extern ena_start, ena_tx, ena_rx, ena_mac, k_memcpy

section .text
global _start
global ena_rd32, ena_wr32, ena_llq_put, g_ena_regs, g_ena_mem
global plat_alloc, plat_clock_ns, plat_ncpus, kputs, kputx, kputc, g_nic_trace
global pci_find, pci_bdf, pci_enable, pci_bar_fix, pci_bar_size, plat_map_mmio, plat_map_wc

; ---- log -------------------------------------------------------------------
; rec(edi = type, rsi = bytes, rdx = length). Clobbers rax, rcx, rdi, rsi.
rec:
    mov     rax, [rel m_logp]
    mov     [rax], edi
    mov     [rax + 4], edx
    lea     rdi, [rax + 8]
    mov     rcx, rdx
    rep     movsb
    mov     [rel m_logp], rdi
    ret
; rec2(edi = type, esi = a, edx = b): a two-word record. Clobbers rax.
rec2:
    mov     rax, [rel m_logp]
    mov     [rax], edi
    mov     dword [rax + 4], 8
    mov     [rax + 8], esi
    mov     [rax + 12], edx
    add     rax, 16
    mov     [rel m_logp], rax
    ret

; ---- platform stubs --------------------------------------------------------
plat_alloc:                             ; zeroed (.bss), page aligned
    add     rdi, 0xFFF
    and     rdi, ~0xFFF
    mov     rax, [rel m_heap]
    test    rax, rax
    jnz     .h
    lea     rax, [rel m_heap_mem]
    add     rax, 0xFFF
    and     rax, ~0xFFF
.h: lea     rcx, [rax + rdi]
    mov     [rel m_heap], rcx
    ret
plat_clock_ns:                          ; 1 ms per call: timeouts end quickly
    mov     rax, [rel m_clock]
    add     rax, 1000000
    mov     [rel m_clock], rax
    ret
plat_ncpus:
    mov     eax, 4
    ret
kputs:                                  ; console -> stderr
    xor     edx, edx
.l: cmp     byte [rdi + rdx], 0
    je      .w
    inc     rdx
    jmp     .l
.w: mov     rsi, rdi
    mov     edi, 2
    mov     eax, SYS_write
    syscall
    ret
kputx:
    sub     rsp, 24
    mov     ecx, 60
    xor     r8d, r8d
.l: mov     rax, rdi
    shr     rax, cl
    and     eax, 15
    lea     edx, [rax + '0']
    cmp     eax, 10
    jb      .d
    lea     edx, [rax + 'a' - 10]
.d: mov     [rsp + r8], dl
    inc     r8d
    sub     ecx, 4
    jns     .l
    mov     edi, 2
    mov     rsi, rsp
    mov     edx, 16
    mov     eax, SYS_write
    syscall
    add     rsp, 24
    ret
kputc:
    sub     rsp, 24
    mov     [rsp], dil
    mov     edi, 2
    mov     rsi, rsp
    mov     edx, 1
    mov     eax, SYS_write
    syscall
    add     rsp, 24
    ret
pci_find:
pci_bar_fix:
pci_bar_size:
plat_map_mmio:
plat_map_wc:
    xor     eax, eax
pci_bdf:
pci_enable:
    ret

; ---- device model ----------------------------------------------------------
ena_rd32:
    cmp     edi, 0x58                   ; device status
    jne     .v
    mov     eax, [rel m_sts]
    ret
.v: xor     eax, eax
    test    edi, edi
    jnz     .r
    mov     eax, 0x0200                 ; version 2.0
.r: ret

; ena_llq_put(rdi = device memory, rsi = entry): keep it for the TX doorbell
ena_llq_put:
    mov     ecx, 128
    rep     movsb
    ret

; ena_wr32(edi = offset, esi = value)
ena_wr32:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12d, edi                   ; offset
    mov     r13d, esi                   ; value
    mov     edi, REC_REG
    mov     esi, r12d
    mov     edx, r13d
    call    rec2
    cmp     r12d, 0x54                  ; device control: reset
    jne     .aq
    mov     eax, 0x01
    test    r13d, 1
    jz      .sts
    mov     eax, 0x09                   ; ready + reset in progress
.sts:
    mov     [rel m_sts], eax
    jmp     .ret
.aq:
    lea     r14, [rel m_aq]
    cmp     r12d, 0x10
    jne     .a1
    mov     [r14 + 0], r13d
    jmp     .ret
.a1:
    cmp     r12d, 0x14
    jne     .a2
    mov     [r14 + 4], r13d
    jmp     .ret
.a2:
    cmp     r12d, 0x20
    jne     .a3
    mov     [r14 + 8], r13d
    jmp     .ret
.a3:
    cmp     r12d, 0x24
    jne     .a4
    mov     [r14 + 12], r13d
    jmp     .ret
.a4:
    cmp     r12d, 0x2C
    je      .admin
    cmp     r12d, DB_TX
    je      .tx
    cmp     r12d, DB_RX
    jne     .ret
    ; ---- RX doorbell: log the descriptors posted since the last one ----
    mov     r15, [rel m_rx_posted]
.rxl:
    cmp     r15d, r13d
    je      .rxd
    mov     rsi, r15
    and     esi, 127
    shl     rsi, 4
    add     rsi, [rel m_rxsq]
    mov     edi, REC_RXDESC
    mov     edx, 16
    call    rec
    inc     r15
    jmp     .rxl
.rxd:
    mov     [rel m_rx_posted], r15
    jmp     .ret

    ; ---- TX doorbell ----
.tx:
    mov     r15, [rel m_tx_head]
.txl:
    cmp     r15d, r13d
    je      .txd
    mov     rbx, [rel m_txn]
    dec     rbx
    and     rbx, r15                    ; slot
    cmp     qword [rel m_txpol], 3
    jne     .txh
    lea     rbp, [rel m_devmem + LLQ_OFFSET]   ; LLQ entry in "device memory"
    mov     rax, rbx
    shl     rax, 7
    add     rbp, rax
    mov     edi, REC_LLQ
    mov     rsi, rbp
    mov     edx, 128
    call    rec
    add     rbp, 16                     ; its buffer descriptor
    jmp     .txdata
.txh:
    mov     rbp, rbx
    shl     rbp, 4
    add     rbp, [rel m_txsq]
    mov     edi, REC_TX
    mov     rsi, rbp
    mov     edx, 16
    call    rec
.txdata:
    mov     esi, [rbp + 8]              ; the data the descriptor points at
    movzx   eax, word [rbp + 12]
    shl     rax, 32
    or      rsi, rax
    movzx   edx, word [rbp]
    mov     edi, REC_TX
    call    rec
    mov     eax, [rbp + 4]
    shr     eax, 22                     ; request id
    lea     rcx, [rel m_pending]        ; completion owed
    mov     [rcx + rbx * 2], ax
    inc     r15
    jmp     .txl
.txd:
    mov     [rel m_tx_head], r15
    test    qword [rel m_mode], 2       ; completions held back
    jnz     .ret
    call    mock_complete_tx
    jmp     .ret

    ; ---- admin doorbell: answer every new command ----
.admin:
    mov     r15, [rel m_aq_head]
.al:
    cmp     r15d, r13d
    je      .ad
    mov     rbx, r15
    and     ebx, 1
    shl     rbx, 6
    add     rbx, [r14 + 0]              ; command
    mov     edi, REC_ADMIN
    mov     rsi, rbx
    mov     edx, 64
    call    rec
    mov     rax, [rel m_acq_tail]
    mov     rbp, rax
    and     ebp, 1
    shl     rbp, 6
    add     rbp, [r14 + 8]              ; completion
    xor     eax, eax
    mov     ecx, 8
.z: mov     [rbp + rcx * 8 - 8], rax
    dec     ecx
    jnz     .z
    mov     al, [rbx]
    mov     [rbp], al                   ; same command id
    movzx   eax, byte [rbx + 2]         ; opcode
    movzx   edx, byte [rbx + 17]        ; feature id
    cmp     eax, 8                      ; GET_FEATURE
    jne     .cq
    cmp     edx, 1
    jne     .mq
    mov     eax, 0x142059E6             ; device attributes (a c7g.xlarge's, less LLQ)
    test    qword [rel m_mode], 1
    jz      .da
    or      eax, 0x10                   ; LLQ offered
.da:
    mov     [rbp + 16], eax
    mov     dword [rbp + 32], 0x33221102    ; MAC 02:11:22:33:44:55
    mov     word [rbp + 36], 0x5544
    mov     dword [rbp + 40], 9216
    jmp     .phase
.mq:
    cmp     edx, 7                      ; MAX_QUEUES_EXT: needs feature_version 1
    jne     .lq
    cmp     byte [rbx + 18], 1
    jne     .refuse
    mov     byte [rbp + 8], 1
    mov     dword [rbp + 12], 4
    mov     dword [rbp + 16], 4
    mov     dword [rbp + 20], 4
    mov     dword [rbp + 24], 4
    mov     dword [rbp + 28], 1024
    mov     dword [rbp + 32], 1024
    mov     dword [rbp + 36], 1024
    mov     dword [rbp + 40], 1024
    jmp     .phase
.lq:
    cmp     edx, 4                      ; LLQ, as the c7g.xlarge answered
    jne     .phase
    mov     dword [rbp + 8], 4
    mov     dword [rbp + 12], 1024
    mov     word [rbp + 16], 1
    mov     word [rbp + 18], 1
    mov     word [rbp + 20], 5
    mov     word [rbp + 22], 1
    mov     word [rbp + 24], 2
    mov     word [rbp + 26], 2
    mov     word [rbp + 28], 2
    mov     word [rbp + 30], 2
    mov     word [rbp + 36], 3
    mov     word [rbp + 38], 0x200
    jmp     .phase
.cq:
    cmp     eax, 3                      ; CREATE_CQ: ids count up from 0
    jne     .sq
    mov     rcx, [rel m_ncq]
    mov     [rbp + 8], cx               ; cq_idx
    mov     ax, [rbx + 6]
    mov     [rbp + 10], ax              ; actual depth = requested
    mov     rax, [rbx + 12]
    lea     rdx, [rel m_txcq]
    cmp     byte [rbx + 5], 2           ; entry size in words: 2 = TX, 4 = RX
    je      .cqs
    lea     rdx, [rel m_rxcq]
.cqs:
    mov     [rdx], rax                  ; base, id
    mov     [rdx + 8], rcx
    inc     rcx
    mov     [rel m_ncq], rcx
    jmp     .phase
.sq:
    cmp     eax, 1                      ; CREATE_SQ
    jne     .phase
    movzx   eax, byte [rbx + 4]         ; sq_identity
    movzx   ecx, byte [rbx + 6]         ; sq_caps_2: placement
    mov     rsi, [rbx + 12]             ; sq_ba
    movzx   edx, word [rbx + 10]        ; sq_depth
    movzx   r8d, word [rbx + 8]         ; cq_idx
    test    byte [rbx + 7], 1           ; sq_caps_3: contiguous
    jz      .refuse
    test    edx, edx
    jz      .refuse
    lea     r9d, [rdx - 1]              ; a power of two, at most 1024
    test    edx, r9d
    jnz     .refuse
    cmp     edx, 1024
    ja      .refuse
    cmp     eax, 0x20
    jne     .sqrx
    cmp     r8, [rel m_txcq + 8]        ; must name the TX completion queue
    jne     .refuse
    mov     r9, [rel m_mode]
    cmp     ecx, 3                      ; device memory (LLQ)
    jne     .sqhost
    test    r9, 1                       ; not offered
    jz      .refuse
    test    r9, 8                       ; this device refuses LLQ queues
    jnz     .refuse
    test    rsi, rsi                    ; no host address with an LLQ
    jnz     .refuse
    test    r9, 4
    jz      .sqok
    cmp     edx, 256
    jb      .refuse
    jmp     .sqok
.sqhost:
    cmp     ecx, 1                      ; host memory (2 is what the first EC2 run sent)
    jne     .refuse
    test    rsi, rsi
    jz      .refuse
.sqok:
    mov     [rel m_txsq], rsi
    mov     [rel m_txn], rdx
    mov     [rel m_txpol], rcx
    mov     dword [rbp + 12], DB_TX
    mov     dword [rbp + 16], LLQ_OFFSET
    jmp     .phase
.sqrx:
    cmp     eax, 0x40
    jne     .refuse
    cmp     ecx, 1
    jne     .refuse
    test    rsi, rsi
    jz      .refuse
    cmp     r8, [rel m_rxcq + 8]
    jne     .refuse
    mov     [rel m_rxsq], rsi
    mov     word [rbp + 8], 1
    mov     dword [rbp + 12], DB_RX
    jmp     .phase
.refuse:
    mov     byte [rbp + 2], 6           ; ENA_ADMIN_UNKNOWN_ERROR, as seen
.phase:                                 ; 1 for the first pass over the two slots, then alternating
    mov     rax, [rel m_acq_tail]
    mov     rcx, rax
    shr     rcx, 1
    not     ecx
    and     ecx, 1
    mov     [rbp + 3], cl
    inc     rax
    mov     [rel m_acq_tail], rax
    inc     r15
    jmp     .al
.ad:
    mov     [rel m_aq_head], r15
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; mock_complete_tx: one completion for every transmitted packet not yet completed
mock_complete_tx:
    mov     r8, [rel m_tx_done]
    mov     r9, [rel m_tx_head]
    mov     r10, [rel m_txcq]
    lea     r11, [rel m_pending]
.l: cmp     r8, r9
    je      .d
    mov     rcx, [rel m_txn]
    lea     rsi, [rcx - 1]
    and     rsi, r8                     ; slot
    movzx   edi, word [r11 + rsi * 2]
    lea     rdx, [r10 + rsi * 8]
    mov     [rdx], di                   ; req_id
    mov     byte [rdx + 2], 0
    mov     rax, r8                     ; phase flips every pass over the ring
    xor     edx, edx
    div     rcx
    not     eax
    and     eax, 1
    lea     rdx, [r10 + rsi * 8]
    mov     [rdx + 3], al
    inc     r8
    jmp     .l
.d: mov     [rel m_tx_done], r8
    ret

; mock_inject(rdi = frame, rsi = length): the wire delivers one frame
mock_inject:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     edi, REC_INJECT
    mov     rsi, r12
    mov     rdx, r13
    call    rec
    mov     r14, [rel m_rx_head]
    mov     rbx, r14
    and     ebx, 127
    shl     rbx, 4
    mov     r15, rbx
    add     rbx, [rel m_rxsq]           ; next posted descriptor
    mov     edi, [rbx + 8]
    movzx   eax, word [rbx + 12]
    shl     rax, 32
    or      rdi, rax
    mov     rsi, r12
    mov     rdx, r13
    call    k_memcpy
    add     r15, [rel m_rxcq]
    xor     eax, eax
    mov     [r15], rax
    mov     [r15 + 8], rax
    mov     [r15 + 4], r13w             ; length
    mov     ax, [rbx + 4]
    mov     [r15 + 6], ax               ; req_id
    mov     rax, r14                    ; phase flips every 128
    shr     rax, 7
    not     eax
    and     eax, 1
    or      eax, 0x0C                   ; first | last
    mov     [r15 + 3], al
    inc     r14
    mov     [rel m_rx_head], r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---- the test --------------------------------------------------------------
_start:
    mov     rbx, [rsp]                  ; argc
    mov     r12, [rsp + 16]             ; argv[1]
    and     rsp, ~15
    lea     rax, [rel m_log]
    mov     [rel m_logp], rax
    xor     r13d, r13d
    cmp     rbx, 2
    jb      .mode
    cmp     byte [r12], 'l'
    jne     .mode
    mov     r13d, 1
    cmp     byte [r12 + 3], '2'         ; llq256 / llqhost
    jne     .m2
    or      r13d, 4
.m2:
    cmp     byte [r12 + 3], 'h'
    jne     .mode
    or      r13d, 8
.mode:
    mov     [rel m_mode], r13
    mov     dword [rel m_sts], 1
    mov     qword [rel g_nic_trace], 1
    mov     edi, 0x10000
    lea     rsi, [rel m_devmem]
    mov     edx, 0x0500
    call    ena_start
    mov     r14, rax
    mov     edi, REC_RESULT
    mov     esi, 1                      ; 1: ena_start
    mov     edx, r14d
    call    rec2
    test    r14, r14
    jnz     .out
    mov     edi, REC_RESULT
    mov     esi, [rel ena_mac]
    movzx   edx, word [rel ena_mac + 4]
    call    rec2

    ; 200 frames of five lengths; every third one, a frame arrives too
    xor     r12d, r12d                  ; frame number
.f: mov     eax, r12d
    xor     edx, edx
    mov     ecx, 5
    div     ecx
    lea     rax, [rel lengths]
    movzx   r13d, word [rax + rdx * 2]  ; length
    mov     edi, r12d
    mov     esi, r13d
    call    make_frame
    mov     edi, REC_SENT
    lea     rsi, [rel m_frame]
    mov     edx, r13d
    call    rec
    lea     rdi, [rel m_frame]
    mov     esi, r13d
    call    ena_tx
    mov     edx, eax
    mov     edi, REC_RESULT
    mov     esi, 2                      ; 2: ena_tx
    call    rec2
    mov     eax, r12d
    xor     edx, edx
    mov     ecx, 3
    div     ecx
    test    edx, edx
    jnz     .fn
    lea     edi, [r12 + 1000]           ; a different pattern for the received frame
    mov     esi, r13d
    call    make_frame
    lea     rdi, [rel m_frame]
    mov     esi, r13d
    call    mock_inject
    lea     rdi, [rel m_rxbuf]
    call    ena_rx
    mov     edi, REC_RXFRAME
    lea     rsi, [rel m_rxbuf]
    mov     rdx, rax
    call    rec
    lea     rdi, [rel m_rxbuf]          ; nothing more waiting
    call    ena_rx
    mov     edx, eax
    mov     edi, REC_RESULT
    mov     esi, 3                      ; 3: ena_rx with nothing pending
    call    rec2
.fn:
    inc     r12d
    cmp     r12d, 200
    jb      .f

    ; completions held back: the ring's worth fits, the next ones are refused
    or      qword [rel m_mode], 2
    xor     r12d, r12d
.h: mov     edi, r12d
    mov     esi, 64
    call    make_frame
    lea     rdi, [rel m_frame]
    mov     esi, 64
    call    ena_tx
    mov     edx, eax
    mov     edi, REC_RESULT
    mov     esi, 4                      ; 4: ena_tx while completions are held
    call    rec2
    inc     r12
    mov     rax, [rel m_txn]
    add     rax, 8
    cmp     r12, rax
    jb      .h
    and     qword [rel m_mode], 1
    call    mock_complete_tx
    mov     edi, r12d
    mov     esi, 64
    call    make_frame
    lea     rdi, [rel m_frame]
    mov     esi, 64
    call    ena_tx
    mov     edx, eax
    mov     edi, REC_RESULT
    mov     esi, 5                      ; 5: ena_tx after they are released
    call    rec2
.out:
    lea     rsi, [rel m_log]
    mov     rdx, [rel m_logp]
    sub     rdx, rsi
.w: test    rdx, rdx
    jz      .x
    mov     edi, 1
    mov     eax, SYS_write
    push    rdx
    push    rsi
    syscall
    pop     rsi
    pop     rdx
    test    rax, rax
    jle     .x
    add     rsi, rax
    sub     rdx, rax
    jmp     .w
.x: xor     edi, edi
    mov     eax, SYS_exit
    syscall

; make_frame(edi = n, esi = length): m_frame[i] = (n * 7 + i * 13) & 0xFF
make_frame:
    lea     r8, [rel m_frame]
    imul    eax, edi, 7
    xor     ecx, ecx
.l: cmp     ecx, esi
    jae     .r
    mov     [r8 + rcx], al
    add     eax, 13
    inc     ecx
    jmp     .l
.r: ret

section .rodata
align 2
lengths:        dw 60, 96, 97, 128, 1514

section .bss
alignb 16
g_ena_regs:     resq 1
g_ena_mem:      resq 1
g_nic_trace:    resq 1
m_logp:         resq 1
m_heap:         resq 1
m_clock:        resq 1
m_mode:         resq 1                  ; bit 0 LLQ offered, 1 hold TX completions, 2 LLQ needs 256 entries, 3 LLQ refused
m_sts:          resq 1
m_aq:           resq 2                  ; admin queue base, completion queue base
m_aq_head:      resq 1
m_acq_tail:     resq 1
m_ncq:          resq 1
m_txcq:         resq 2                  ; base, id
m_rxcq:         resq 2
m_txn:          resq 1
m_txpol:        resq 1
m_txsq:         resq 1
m_rxsq:         resq 1
m_tx_head:      resq 1
m_tx_done:      resq 1
m_rx_posted:    resq 1
m_rx_head:      resq 1
m_pending:      resw 256
m_frame:        resb 2048
m_rxbuf:        resb 2048
m_devmem:       resb LLQ_OFFSET + 256 * 128
m_heap_mem:     resb HEAP_SIZE
m_log:          resb LOG_SIZE
