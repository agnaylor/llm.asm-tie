// ============================================================================
// nic.s -- network card interface. A driver is four functions:
//
//   probe()             find and start the device -> x0 = 0 if it is ours
//   tx(frame, len)      send one Ethernet frame (no FCS) -> x0 = 0 if queued
//   rx(buffer)          copy the next received frame into buffer (NIC_MTU_BUF
//                       bytes) -> x0 = its length, 0 if none is waiting
//   mac                 6 bytes, valid after probe
//
// Drivers are polled; none uses interrupts. nic_init tries each driver of
// nic_drivers in turn. To add a card: write the four entries in a new file
// and add one line to nic_drivers.
//
// A driver with more than one way to run its card may add
//   retry()             called when the card started but no answer came from
//                       the network: start it another way -> x0 = 0 if done
//   json()              append ,"name":value pairs of its own counters to the
//                       HTTP body buffer (the "nic" member of /v1/internal/boot)
// ============================================================================

        .include "bm.inc"

        .text
        .global nic_init, nic_tx, nic_rx, g_nic_mac, g_nic_name, g_nic_trace
        .global g_nic_sent, g_nic_rcvd, g_nic_mtu, nic_retry, nic_json, g_net_stat

// nic_init() -> x0 = 0 if a card is up. A probe returns 0 (up), 1 (no such
// card) or 2 (found but not started; it has printed why).
        .type nic_init, %function
nic_init:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADRL    x9, g_cfg
        ldr     x0, [x9, #CFG_TRACE]
        bl      cfg_num
        STG     x0, g_nic_trace
        cbz     x0, 0f
        bl      pci_dump
0:      ADRL    x19, nic_drivers
1:      ldr     x9, [x19, #NICD_PROBE]
        cbz     x9, 3f
        blr     x9
        cbz     x0, 2f
        add     x19, x19, #NICD_SIZE
        b       1b
2:      STG     x19, g_nic
        ldr     x9, [x19, #NICD_NAME]
        STG     x9, g_nic_name
        ldr     x1, [x19, #NICD_MAC]
        ADRL    x0, g_nic_mac
        mov     x2, #6
        bl      k_memcpy
        mov     x0, #0
        b       4f
3:      mov     x0, #1
4:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size nic_init, . - nic_init

// counted, so a failed start can say whether anything moved at all
nic_tx: stp     x29, x30, [sp, #-16]!
        LDG     x9, g_nic_sent
        add     x9, x9, #1
        STG     x9, g_nic_sent
        LDG     x9, g_nic
        ldr     x9, [x9, #NICD_TX]
        blr     x9
        cbz     x0, 1f
        NSTAT   NS_SEND_REFUSED
1:      ldp     x29, x30, [sp], #16
        ret
nic_rx: stp     x29, x30, [sp, #-16]!
        LDG     x9, g_nic
        ldr     x9, [x9, #NICD_RX]
        blr     x9
        cbz     x0, 1f
        LDG     x9, g_nic_rcvd
        add     x9, x9, #1
        STG     x9, g_nic_rcvd
1:      ldp     x29, x30, [sp], #16
        ret

// nic_retry() -> x0 = 0 if the driver restarted its card in another way
nic_retry:
        LDG     x9, g_nic
        ldr     x9, [x9, #NICD_RETRY]
        cbz     x9, 1f
        br      x9
1:      mov     x0, #1
        ret

// nic_json(): append {"driver":"..","frames_sent":..,...} to the HTTP body
// buffer (ob_* of http.s): the stack's counters, then the driver's own
        .type nic_json, %function
nic_json:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADRL    x0, s_j_driver
        bl      ob_s
        LDG     x0, g_nic_name
        cbnz    x0, 1f
        ADRL    x0, s_none
1:      bl      ob_s
        ADRL    x0, s_j_sent
        bl      ob_s
        LDG     x0, g_nic_sent
        bl      ob_u
        ADRL    x0, s_j_rcvd
        bl      ob_s
        LDG     x0, g_nic_rcvd
        bl      ob_u
        mov     x19, #0
2:      ADRL    x0, s_j_comma
        bl      ob_s
        ADRL    x9, net_stat_names
        ldr     x0, [x9, x19, lsl #3]
        bl      ob_s
        ADRL    x0, s_j_colon
        bl      ob_s
        ADRL    x9, g_net_stat
        ldr     x0, [x9, x19, lsl #3]
        bl      ob_u
        add     x19, x19, #1
        cmp     x19, #NS_COUNT
        b.lo    2b
        LDG     x9, g_nic
        cbz     x9, 3f
        ldr     x9, [x9, #NICD_JSON]
        cbz     x9, 3f
        blr     x9
3:      mov     w0, #'}'
        bl      ob_c
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size nic_json, . - nic_json

        .section .data
        .balign 8
nic_drivers:
        .quad   ena_probe, ena_tx, ena_rx, ena_mac, s_ena_name, 0, 0
        .quad   gvnic_probe, gvnic_tx, gvnic_rx, gvnic_mac, s_gvnic_name, gvnic_retry, gvnic_json
        .quad   virtio_net_probe, virtio_net_tx, virtio_net_rx, virtio_net_mac, s_virtio, 0, 0
        .quad   netvsc_probe, netvsc_tx, netvsc_rx, netvsc_mac, s_netvsc, 0, 0
        .quad   0
// largest IP packet the network carries; a driver that learns a smaller one
// from its device stores it here in probe (TCP derives its segment size)
g_nic_mtu:      .quad 1500

        .section .rodata
s_virtio:       .asciz "virtio-net"
s_ena_name:     .asciz "ena"
s_netvsc:       .asciz "netvsc"
s_gvnic_name:   .asciz "gvnic"
s_none:         .asciz "none"
s_j_driver:     .asciz "{\"driver\":\""
s_j_sent:       .asciz "\",\"frames_sent\":"
s_j_rcvd:       .asciz ",\"frames_received\":"
s_j_comma:      .asciz ",\""
s_j_colon:      .asciz "\":"
s_ns0:          .asciz "send_refused"
s_ns1:          .asciz "ip_bad_checksum"
s_ns2:          .asciz "tcp_bad_checksum"
s_ns3:          .asciz "tcp_accepted"
s_ns4:          .asciz "tcp_table_full"
s_ns5:          .asciz "tcp_no_connection"
s_ns6:          .asciz "tcp_syn"
s_ns7:          .asciz "tcp_syn_again"
s_ns8:          .asciz "tcp_synack_again"
s_ns9:          .asciz "tcp_resent"
s_ns10:         .asciz "tcp_given_up"
s_ns11:         .asciz "tcp_reset_by_peer"
s_ns12:         .asciz "tcp_reset_out_of_sequence"
s_ns13:         .asciz "tcp_port_reused"
s_ns14:         .asciz "tcp_syn_on_open"
s_ns15:         .asciz "tcp_evicted"
s_ns16:         .asciz "poll_gap_max_ms"
s_ns17:         .asciz "poll_gaps_over_1s"
s_ns18:         .asciz "rx_burst_max"
s_ns19:         .asciz "tcp_syn_cookies_sent"
s_ns20:         .asciz "tcp_syn_cookies_accepted"
s_ns21:         .asciz "tcp_syn_cookies_waiting"
s_ns22:         .asciz "tcp_peer_full"
        .balign 8
net_stat_names: .quad s_ns0, s_ns1, s_ns2, s_ns3, s_ns4, s_ns5, s_ns6, s_ns7, s_ns8, s_ns9
                .quad s_ns10, s_ns11, s_ns12, s_ns13, s_ns14, s_ns15, s_ns16, s_ns17, s_ns18
                .quad s_ns19, s_ns20, s_ns21, s_ns22

        .bss
        .balign 8
g_nic:          .quad 0
g_nic_name:     .quad 0
g_nic_trace:    .quad 0                         // LLM.CFG trace=1
g_nic_sent:     .quad 0
g_net_stat:     .skip 8 * NS_COUNT
g_nic_rcvd:     .quad 0
g_nic_mac:      .skip 8
