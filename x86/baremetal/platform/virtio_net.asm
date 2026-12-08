; ============================================================================
; virtio_net.asm -- virtio network card, split virtqueues, polled. The card
; of QEMU, of most KVM hosts and of Google Cloud's x86 machine types that
; predate gVNIC (N1, N2, N2D, E2, C2).
;
; Modern PCI transport (virtio 1.x) when the device has it: VERSION_1 and MAC
; negotiated. A transitional device without the modern capabilities is
; driven through the legacy transport (virtio 0.9.5: registers in I/O BAR 0,
; the queue size the device's own, one contiguous ring per queue named by its
; page frame number): MAC only. No checksum or segmentation offload and no
; mergeable buffers either way, so each received frame is one buffer with a
; virtio_net_hdr in front (12 bytes modern, 10 legacy), and the stack
; computes all checksums.
; The counterpart of aarch64/baremetal/platform/virtio_net.s. x86 DMA is
; cache-coherent and its stores are ordered, so the only fence needed is
; between publishing an index and reading the device's "no notify" flag.
; ============================================================================

%include "bm.inc"

%define QSIZE           128             ; descriptors per queue (power of two)
%define BUF_SIZE        2048
%define HDR             12              ; virtio_net_hdr (version 1; legacy: 10, g_hdr)
; legacy registers (I/O BAR 0)
%define L_DF            0x00
%define L_GF            0x04
%define L_QPFN          0x08
%define L_QSIZE         0x0C
%define L_QSEL          0x0E
%define L_QNOTIFY       0x10
%define L_STATUS        0x12
%define L_MAC           0x14
; common configuration
%define C_DFSEL         0x00
%define C_DF            0x04
%define C_GFSEL         0x08
%define C_GF            0x0C
%define C_STATUS        0x14
%define C_QSEL          0x16
%define C_QSIZE         0x18
%define C_QENABLE       0x1C
%define C_QNOTIFY       0x1E
%define C_QDESC         0x20
%define C_QAVAIL        0x28
%define C_QUSED         0x30
; queue record
%define Q_DESC          0
%define Q_AVAIL         8
%define Q_USED          16
%define Q_BUFS          24
%define Q_NOTIFY        32
%define Q_LAST          40              ; used entries consumed
%define Q_AIDX          48              ; avail index
%define Q_MASK          56              ; ring entries - 1 (QSIZE - 1, or the legacy device's size - 1)
%define Q_INDEX         64              ; queue number, written to notify
%define Q_SIZE          72

extern pci_find, pci_enable, pci_enable_io, pci_bar, pci_bar_io, plat_alloc, plat_map_mmio
extern k_memcpy, kputs, kputx, g_nic_trace

section .text
global virtio_net_probe, virtio_net_tx, virtio_net_rx, virtio_net_mac

; virtio_net_probe() -> rax = 0 up, 1 no card, 2 found but not started
virtio_net_probe:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    mov     edi, 0x1AF4
    lea     rsi, [rel vn_ids]
    call    pci_find
    test    rax, rax
    jz      .absent
    mov     rbx, rax                    ; configuration page
    mov     rdi, rbx
    call    pci_enable
    xor     r12d, r12d                  ; common
    xor     r13d, r13d                  ; notify
    xor     r14d, r14d                  ; device
    mov     qword [rsp], 0              ; notify multiplier
    test    word [rbx + 6], 0x10        ; capability list
    jz      .caps_done
    movzx   ebp, byte [rbx + 0x34]
.cap:
    and     ebp, 0xFC
    jz      .caps_done
    lea     r15, [rbx + rbp]
    cmp     byte [r15], 0x09            ; vendor specific
    jne     .cap_next
    mov     rdi, rbx
    movzx   esi, byte [r15 + 4]
    call    pci_bar
    test    rax, rax
    jz      .cap_next
    mov     ecx, [r15 + 8]
    add     rax, rcx                    ; the structure's address
    push    rax
    push    rax
    mov     rdi, rax
    mov     esi, [r15 + 12]             ; its length
    call    plat_map_mmio
    pop     rax
    pop     rax
    movzx   ecx, byte [r15 + 3]         ; cfg_type
    cmp     ecx, 1
    cmove   r12, rax
    cmp     ecx, 4
    cmove   r14, rax
    cmp     ecx, 2
    jne     .cap_next
    mov     r13, rax
    mov     ecx, [r15 + 16]
    mov     [rsp], rcx
.cap_next:
    movzx   ebp, byte [r15 + 1]
    jmp     .cap
.caps_done:
    mov     qword [rel g_hdr], HDR
    test    r12, r12
    jz      .legacy
    test    r13, r13
    jz      .legacy
    test    r14, r14
    jz      .legacy
    mov     [rel g_common], r12
    mov     [rel g_notify], r13
    mov     rax, [rsp]
    mov     [rel g_notify_mul], rax
    cmp     qword [rel g_nic_trace], 0
    je      .reset0
    KPUTS   "virtio-net: device "
    movzx   edi, word [rbx + 2]
    call    kputx
    KPUTS   " common configuration at "
    mov     rdi, r12
    call    kputx
    KPUTS   `\n`
.reset0:
    mov     byte [r12 + C_STATUS], 0    ; reset
.reset:
    cmp     byte [r12 + C_STATUS], 0
    jne     .reset
    mov     byte [r12 + C_STATUS], 1    ; ACKNOWLEDGE
    mov     byte [r12 + C_STATUS], 3    ; + DRIVER
    mov     dword [r12 + C_DFSEL], 1    ; features 32..63: VERSION_1 (bit 32)
    test    dword [r12 + C_DF], 1
    jz      .fail
    mov     dword [r12 + C_GFSEL], 0
    mov     dword [r12 + C_GF], 1 << 5  ; MAC
    mov     dword [r12 + C_GFSEL], 1
    mov     dword [r12 + C_GF], 1
    mov     byte [r12 + C_STATUS], 11   ; + FEATURES_OK
    test    byte [r12 + C_STATUS], 8
    jz      .fail
    mov     eax, [r14]                  ; MAC from the device configuration
    mov     [rel virtio_net_mac], eax
    mov     ax, [r14 + 4]
    mov     [rel virtio_net_mac + 4], ax
    xor     edi, edi                    ; queue 0: receive
    lea     rsi, [rel g_rxq]
    call    vn_queue
    test    rax, rax
    jnz     .fail
    mov     edi, 1                      ; queue 1: transmit
    lea     rsi, [rel g_txq]
    call    vn_queue
    test    rax, rax
    jnz     .fail
    jmp     .buffers

    ; ---- legacy transport: a transitional device without the capabilities ----
.legacy:
    cmp     word [rbx + 2], 0x1000
    jne     .fail
    mov     rdi, rbx
    xor     esi, esi
    call    pci_bar_io
    test    rax, rax
    jz      .fail
    mov     r12, rax                    ; I/O base
    mov     [rel g_legacy], rax
    mov     qword [rel g_hdr], 10
    mov     rdi, rbx
    call    pci_enable_io
    cmp     qword [rel g_nic_trace], 0
    je      .lreset
    KPUTS   "virtio-net: device 1000, legacy transport at port "
    mov     rdi, r12
    call    kputx
    KPUTS   `\n`
.lreset:
    lea     edx, [r12 + L_STATUS]
    xor     eax, eax                    ; reset
    out     dx, al
    mov     al, 1                       ; ACKNOWLEDGE
    out     dx, al
    mov     al, 3                       ; + DRIVER
    out     dx, al
    mov     edx, r12d
    in      eax, dx                     ; device features
    test    eax, 1 << 5                 ; MAC
    jz      .fail
    lea     edx, [r12 + L_GF]
    mov     eax, 1 << 5
    out     dx, eax
    xor     ecx, ecx
.lmac:
    lea     edx, [r12 + L_MAC + rcx]
    in      al, dx
    lea     rdx, [rel virtio_net_mac]
    mov     [rdx + rcx], al
    inc     ecx
    cmp     ecx, 6
    jb      .lmac
    xor     edi, edi
    lea     rsi, [rel g_rxq]
    call    vn_queue_legacy
    test    rax, rax
    jnz     .fail
    mov     edi, 1
    lea     rsi, [rel g_txq]
    call    vn_queue_legacy
    test    rax, rax
    jnz     .fail

    ; every receive buffer goes to the device
.buffers:
    lea     r15, [rel g_rxq]
    mov     r8, [r15 + Q_DESC]
    mov     r9, [r15 + Q_AVAIL]
    mov     r10, [r15 + Q_BUFS]
    xor     ecx, ecx
.rxd:
    mov     rax, rcx
    shl     rax, 11
    add     rax, r10
    mov     rdx, rcx
    shl     rdx, 4
    mov     [r8 + rdx], rax
    mov     dword [r8 + rdx + 8], BUF_SIZE
    mov     word [r8 + rdx + 12], 2     ; device writes
    mov     [r9 + 4 + rcx * 2], cx      ; (every ring has at least QSIZE entries)
    inc     ecx
    cmp     ecx, QSIZE
    jb      .rxd
    mov     qword [r15 + Q_AIDX], QSIZE
    mov     word [r9 + 2], QSIZE
    ; transmit: buffer i belongs to descriptor i; all free
    lea     rax, [rel g_txq]
    mov     r8, [rax + Q_DESC]
    mov     r10, [rax + Q_BUFS]
    lea     r11, [rel g_tx_free]
    xor     ecx, ecx
.txd:
    mov     rax, rcx
    shl     rax, 11
    add     rax, r10
    mov     rdx, rcx
    shl     rdx, 4
    mov     [r8 + rdx], rax
    mov     [r11 + rcx * 2], cx
    inc     ecx
    cmp     ecx, QSIZE
    jb      .txd
    mov     qword [rel g_tx_nfree], QSIZE
    cmp     qword [rel g_legacy], 0
    jne     .lgo
    mov     byte [r12 + C_STATUS], 15   ; + DRIVER_OK
    jmp     .go
.lgo:
    lea     edx, [r12 + L_STATUS]
    mov     al, 7                       ; + DRIVER_OK (legacy has no FEATURES_OK)
    out     dx, al
.go:
    mfence
    mov     rbx, r15
    call    vn_kick
    xor     eax, eax
    jmp     .ret
.absent:
    mov     eax, 1
    jmp     .ret
.fail:
    KPUTS   `virtio-net: the card did not start\n`
    mov     eax, 2
.ret:
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; vn_queue(edi = index, rsi = record) -> rax = 0, or 1: rings and buffers
vn_queue:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    mov     r13, rsi
    mov     rbx, [rel g_common]
    mov     [rbx + C_QSEL], r12w
    cmp     word [rbx + C_QSIZE], QSIZE
    jb      .fail
    mov     word [rbx + C_QSIZE], QSIZE
    mov     edi, 16384                  ; descriptors, avail, used: a page each is plenty
    call    plat_alloc
    test    rax, rax
    jz      .fail
    mov     [r13 + Q_DESC], rax
    mov     [rbx + C_QDESC], rax
    lea     rcx, [rax + 4096]
    mov     [r13 + Q_AVAIL], rcx
    mov     [rbx + C_QAVAIL], rcx
    mov     word [rcx], 1               ; no interrupts wanted
    lea     rcx, [rax + 8192]
    mov     [r13 + Q_USED], rcx
    mov     [rbx + C_QUSED], rcx
    mov     edi, QSIZE * BUF_SIZE
    call    plat_alloc
    test    rax, rax
    jz      .fail
    mov     [r13 + Q_BUFS], rax
    movzx   eax, word [rbx + C_QNOTIFY]
    imul    rax, [rel g_notify_mul]
    add     rax, [rel g_notify]
    mov     [r13 + Q_NOTIFY], rax
    mov     word [rbx + C_QENABLE], 1
    mov     qword [r13 + Q_MASK], QSIZE - 1
    mov     [r13 + Q_INDEX], r12
    xor     eax, eax
    jmp     .r
.fail:
    mov     eax, 1
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; vn_queue_legacy(edi = index, rsi = record) -> rax = 0, or 1. The ring has
; the size the device reads out (a power of two, at least QSIZE; QSIZE of its
; descriptors are used): descriptors, the avail ring, then the used ring on
; the next 4 KiB boundary, in one allocation whose page frame number the
; device is given.
vn_queue_legacy:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    mov     r13, rsi
    mov     rbx, [rel g_legacy]
    lea     edx, [rbx + L_QSEL]
    mov     eax, r12d
    out     dx, ax
    lea     edx, [rbx + L_QSIZE]
    in      ax, dx
    movzx   r14d, ax                    ; entries
    cmp     r14d, QSIZE
    jb      .fail
    lea     eax, [r14 - 1]
    test    eax, r14d                   ; a power of two
    jnz     .fail
    mov     r15, r14                    ; where the used ring starts
    imul    r15, r15, 18                ; 16 n + 2 n
    add     r15, 6 + 4095
    and     r15, -4096
    lea     rdi, [r14 * 8 + 6 + 4095]
    and     rdi, -4096
    add     rdi, r15
    call    plat_alloc
    test    rax, rax
    jz      .fail
    mov     [r13 + Q_DESC], rax
    mov     rcx, r14
    shl     rcx, 4
    add     rcx, rax
    mov     [r13 + Q_AVAIL], rcx
    mov     word [rcx], 1               ; no interrupts wanted
    lea     rcx, [rax + r15]
    mov     [r13 + Q_USED], rcx
    lea     rcx, [r14 - 1]
    mov     [r13 + Q_MASK], rcx
    mov     [r13 + Q_INDEX], r12
    shr     rax, 12
    lea     edx, [rbx + L_QPFN]
    out     dx, eax
    mov     edi, QSIZE * BUF_SIZE
    call    plat_alloc
    test    rax, rax
    jz      .fail
    mov     [r13 + Q_BUFS], rax
    xor     eax, eax
    jmp     .r
.fail:
    mov     eax, 1
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; vn_kick(rbx = queue record): tell the device the queue has new entries
; (the queue number to its notify register, or to the legacy I/O port).
; Clobbers rax, rdx.
vn_kick:
    mov     rax, [rbx + Q_INDEX]
    mov     rdx, [rel g_legacy]
    test    rdx, rdx
    jnz     .io
    mov     rdx, [rbx + Q_NOTIFY]
    mov     [rdx], ax
    ret
.io:
    add     edx, L_QNOTIFY
    out     dx, ax
    ret

; ----------------------------------------------------------------------------
; virtio_net_rx(rdi = buffer) -> rax = frame length, 0 if none
; ----------------------------------------------------------------------------
virtio_net_rx:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel g_rxq]
    mov     r8, [rbx + Q_USED]
    mov     r9, [rbx + Q_LAST]
    cmp     [r8 + 2], r9w               ; anything new?
    je      .none
    mov     rax, r9
    and     rax, [rbx + Q_MASK]
    lea     rax, [r8 + 4 + rax * 8]     ; used element
    mov     r12d, [rax]                 ; descriptor id
    mov     r13d, [rax + 4]             ; bytes written
    inc     r9
    mov     [rbx + Q_LAST], r9
    and     r12d, QSIZE - 1
    sub     r13d, [rel g_hdr]
    jbe     .drop
    cmp     r13d, BUF_SIZE - HDR
    ja      .drop
    mov     rsi, r12
    shl     rsi, 11
    add     rsi, [rbx + Q_BUFS]
    add     rsi, [rel g_hdr]
    mov     edx, r13d
    call    k_memcpy                    ; rdi = caller's buffer
    jmp     .back
.drop:
    xor     r13d, r13d                  ; runt or oversize: dropped
.back:                                  ; hand the buffer back
    mov     r8, [rbx + Q_AVAIL]
    mov     r9, [rbx + Q_AIDX]
    mov     rax, r9
    and     rax, [rbx + Q_MASK]
    mov     [r8 + 4 + rax * 2], r12w
    inc     r9
    mov     [rbx + Q_AIDX], r9
    mov     [r8 + 2], r9w
    mfence
    mov     rax, [rbx + Q_USED]
    test    word [rax], 1               ; device asked not to be notified
    jnz     .done
    call    vn_kick
.done:
    mov     eax, r13d
    jmp     .r
.none:
    xor     eax, eax
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; virtio_net_tx(rdi = frame, rsi = length) -> rax = 0 queued, 1 dropped
; ----------------------------------------------------------------------------
virtio_net_tx:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    cmp     r13, BUF_SIZE - HDR
    ja      .drop
    lea     rbx, [rel g_txq]
    mov     r14d, 20000                 ; polls to wait for a free buffer
.reclaim:                               ; take back what the device has sent
    mov     r8, [rbx + Q_USED]
    mov     r9, [rbx + Q_LAST]
    lea     r10, [rel g_tx_free]
    mov     r11, [rel g_tx_nfree]
.rl:
    cmp     [r8 + 2], r9w
    je      .rl_done
    mov     rax, r9
    and     rax, [rbx + Q_MASK]
    mov     eax, [r8 + 4 + rax * 8]
    mov     [r10 + r11 * 2], ax
    inc     r11
    inc     r9
    jmp     .rl
.rl_done:
    mov     [rbx + Q_LAST], r9
    mov     [rel g_tx_nfree], r11
    test    r11, r11
    jnz     .take
    pause
    dec     r14d
    jnz     .reclaim
    jmp     .drop
.take:
    dec     r11
    mov     [rel g_tx_nfree], r11
    movzx   r15d, word [r10 + r11 * 2]  ; descriptor id
    and     r15d, QSIZE - 1
    mov     rdi, r15
    shl     rdi, 11
    add     rdi, [rbx + Q_BUFS]
    xor     eax, eax
    mov     [rdi], rax                  ; virtio_net_hdr: nothing offloaded
    mov     [rdi + 4], rax
    add     rdi, [rel g_hdr]
    mov     rsi, r12
    mov     rdx, r13
    call    k_memcpy
    mov     rax, r15
    shl     rax, 4
    add     rax, [rbx + Q_DESC]
    mov     rcx, r13
    add     rcx, [rel g_hdr]
    mov     [rax + 8], ecx
    mov     dword [rax + 12], 0         ; flags 0, next 0
    mov     r8, [rbx + Q_AVAIL]
    mov     r9, [rbx + Q_AIDX]
    mov     rax, r9
    and     rax, [rbx + Q_MASK]
    mov     [r8 + 4 + rax * 2], r15w
    inc     r9
    mov     [rbx + Q_AIDX], r9
    mov     [r8 + 2], r9w
    mfence
    mov     rax, [rbx + Q_USED]
    test    word [rax], 1
    jnz     .queued
    call    vn_kick
.queued:
    xor     eax, eax
    jmp     .r
.drop:
    mov     eax, 1
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
align 2
vn_ids: dw      0x1041, 0x1000, 0       ; modern, transitional

section .bss
alignb 8
virtio_net_mac: resq 1
g_common:       resq 1
g_notify:       resq 1
g_notify_mul:   resq 1
g_legacy:       resq 1                  ; I/O base of a legacy device, 0: modern
g_hdr:          resq 1                  ; bytes of virtio_net_hdr
g_rxq:          resb Q_SIZE
g_txq:          resb Q_SIZE
g_tx_nfree:     resq 1
g_tx_free:      resw QSIZE
