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
; driver of nic_drivers in turn; nic_json reports the counters for
; /v1/internal/boot. The counterpart of aarch64/baremetal/platform/nic.s,
; with the ENA, virtio-net and netvsc drivers.
; ============================================================================

%include "bm.inc"

extern g_cfg, cfg_num, pci_dump, k_memcpy, ob_s, ob_c, ob_u
extern virtio_net_probe, virtio_net_tx, virtio_net_rx, virtio_net_mac
extern ena_probe, ena_tx, ena_rx, ena_mac
extern netvsc_probe, netvsc_tx, netvsc_rx, netvsc_mac

section .text
global nic_init, nic_tx, nic_rx, g_nic_mac, g_nic_name, g_nic_trace
global g_nic_sent, g_nic_rcvd, g_nic_mtu, g_net_stat, nic_json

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

; nic_json(): append {"driver":"..","frames_sent":..,...} to the HTTP body
; buffer (ob_* of http.asm): the stack's counters, then the driver's own
nic_json:
    push    rbx
    lea     rdi, [rel s_j_driver]
    call    ob_s
    mov     rdi, [rel g_nic_name]
    test    rdi, rdi
    jnz     .n
    lea     rdi, [rel s_none]
.n: call    ob_s
    lea     rdi, [rel s_j_sent]
    call    ob_s
    mov     rdi, [rel g_nic_sent]
    call    ob_u
    lea     rdi, [rel s_j_rcvd]
    call    ob_s
    mov     rdi, [rel g_nic_rcvd]
    call    ob_u
    xor     ebx, ebx
.l: lea     rdi, [rel s_j_comma]
    call    ob_s
    lea     rax, [rel net_stat_names]
    mov     rdi, [rax + rbx * 8]
    call    ob_s
    lea     rdi, [rel s_j_colon]
    call    ob_s
    lea     rax, [rel g_net_stat]
    mov     rdi, [rax + rbx * 8]
    call    ob_u
    inc     ebx
    cmp     ebx, NS_COUNT
    jb      .l
    mov     rax, [rel g_nic]
    test    rax, rax
    jz      .e
    mov     rax, [rax + NICD_JSON]
    test    rax, rax
    jz      .e
    call    rax
.e: mov     edi, '}'
    call    ob_c
    pop     rbx
    ret

section .data
align 8
nic_drivers:
    dq      ena_probe, ena_tx, ena_rx, ena_mac, s_ena, 0, 0
    dq      virtio_net_probe, virtio_net_tx, virtio_net_rx, virtio_net_mac, s_virtio, 0, 0
    dq      netvsc_probe, netvsc_tx, netvsc_rx, netvsc_mac, s_netvsc, 0, 0
    dq      0
; largest IP packet the network carries (a driver may lower it in probe)
g_nic_mtu:      dq 1500
net_stat_names: dq s_ns0, s_ns1, s_ns2, s_ns3, s_ns4, s_ns5, s_ns6, s_ns7, s_ns8, s_ns9
                dq s_ns10, s_ns11, s_ns12, s_ns13, s_ns14, s_ns15, s_ns16, s_ns17, s_ns18
                dq s_ns19, s_ns20, s_ns21, s_ns22

section .rodata
s_ena:          db "ena", 0
s_virtio:       db "virtio-net", 0
s_netvsc:       db "netvsc", 0
s_none:         db "none", 0
s_j_driver:     db `{"driver":"`, 0
s_j_sent:       db `","frames_sent":`, 0
s_j_rcvd:       db `,"frames_received":`, 0
s_j_comma:      db `,"`, 0
s_j_colon:      db `":`, 0
s_ns0:          db "send_refused", 0
s_ns1:          db "ip_bad_checksum", 0
s_ns2:          db "tcp_bad_checksum", 0
s_ns3:          db "tcp_accepted", 0
s_ns4:          db "tcp_table_full", 0
s_ns5:          db "tcp_no_connection", 0
s_ns6:          db "tcp_syn", 0
s_ns7:          db "tcp_syn_again", 0
s_ns8:          db "tcp_synack_again", 0
s_ns9:          db "tcp_resent", 0
s_ns10:         db "tcp_given_up", 0
s_ns11:         db "tcp_reset_by_peer", 0
s_ns12:         db "tcp_reset_out_of_sequence", 0
s_ns13:         db "tcp_port_reused", 0
s_ns14:         db "tcp_syn_on_open", 0
s_ns15:         db "tcp_evicted", 0
s_ns16:         db "poll_gap_max_ms", 0
s_ns17:         db "poll_gaps_over_1s", 0
s_ns18:         db "rx_burst_max", 0
s_ns19:         db "tcp_syn_cookies_sent", 0
s_ns20:         db "tcp_syn_cookies_accepted", 0
s_ns21:         db "tcp_syn_cookies_waiting", 0
s_ns22:         db "tcp_peer_full", 0

section .bss
alignb 8
g_nic:          resq 1
g_nic_name:     resq 1
g_nic_trace:    resq 1
g_nic_sent:     resq 1
g_nic_rcvd:     resq 1
g_nic_mac:      resq 1
g_net_stat:     resq NS_COUNT
