; ============================================================================
; nic.asm -- network card interface. A driver is four entries:
;
;   probe()             find and start the device -> rax = 0 if it is up,
;                       1 no such card, 2 found but not started (it said why)
;   tx(frame, len)      send one Ethernet frame (no FCS) -> rax = 0 if queued
;   rx(buffer)          copy the next received frame into buffer (NIC_MTU_BUF
;                       bytes) -> rax = its length, 0 if none is waiting
;   mac                 6 bytes, valid after probe
;
; plus retry() and json() (or 0), as on ARM. All polled. nic_init tries each
; driver of nic_drivers in turn. The counterpart of
; aarch64/baremetal/platform/nic.s; phase 2 has the virtio-net driver only.
; ============================================================================

%include "bm.inc"

extern g_cfg, cfg_num, pci_dump, k_memcpy
extern virtio_net_probe, virtio_net_tx, virtio_net_rx, virtio_net_mac

section .text
global nic_init, nic_tx, nic_rx, g_nic_mac, g_nic_name, g_nic_trace
global g_nic_sent, g_nic_rcvd, g_nic_mtu, g_net_stat

; nic_init() -> rax = 0 if a card is up
nic_init:
    push    rbx
    lea     rax, [rel g_cfg]
    mov     rdi, [rax + CFG_TRACE]
    call    cfg_num
    mov     [rel g_nic_trace], rax
    test    rax, rax
    jz      .drivers
    call    pci_dump
.drivers:
    lea     rbx, [rel nic_drivers]
.l: mov     rax, [rbx + NICD_PROBE]
    test    rax, rax
    jz      .none
    call    rax
    test    rax, rax
    jz      .up
    add     rbx, NICD_SIZE
    jmp     .l
.up:
    mov     [rel g_nic], rbx
    mov     rax, [rbx + NICD_NAME]
    mov     [rel g_nic_name], rax
    lea     rdi, [rel g_nic_mac]
    mov     rsi, [rbx + NICD_MAC]
    mov     edx, 6
    call    k_memcpy
    xor     eax, eax
    pop     rbx
    ret
.none:
    mov     eax, 1
    pop     rbx
    ret

; nic_tx(rdi = frame, rsi = length) -> rax = 0 if queued; counted
nic_tx:
    sub     rsp, 8
    inc     qword [rel g_nic_sent]
    mov     rax, [rel g_nic]
    call    [rax + NICD_TX]
    test    rax, rax
    jz      .r
    NSTAT   NS_SEND_REFUSED
.r: add     rsp, 8
    ret

; nic_rx(rdi = buffer) -> rax = frame length, 0 if none
nic_rx:
    sub     rsp, 8
    mov     rax, [rel g_nic]
    call    [rax + NICD_RX]
    test    rax, rax
    jz      .r
    inc     qword [rel g_nic_rcvd]
.r: add     rsp, 8
    ret

section .data
align 8
nic_drivers:
    dq      virtio_net_probe, virtio_net_tx, virtio_net_rx, virtio_net_mac, s_virtio, 0, 0
    dq      0
; largest IP packet the network carries (a driver may lower it in probe)
g_nic_mtu:      dq 1500

section .rodata
s_virtio:       db "virtio-net", 0

section .bss
alignb 8
g_nic:          resq 1
g_nic_name:     resq 1
g_nic_trace:    resq 1
g_nic_sent:     resq 1
g_nic_rcvd:     resq 1
g_nic_mac:      resq 1
g_net_stat:     resq NS_COUNT
