// ============================================================================
// net.s -- Ethernet, ARP, IPv4, ICMP echo, UDP and a DHCP client.
//
// Polled from the boot core (net_poll); no interrupts, one frame at a time in
// two static buffers. IPv4 addresses are kept as the 32-bit word read from
// the packet ("raw": first byte in the low bits). Replies go to the Ethernet
// address the request came from, so no ARP cache is needed: this host only
// answers (ARP requests, pings, TCP connections it accepted) and the one
// thing it starts itself, DHCP, is broadcast. The one exception is the
// metadata client (metadata.s), which asks ARP for its next hop.
// Not done: IP fragments (dropped), IP options on output, UDP checksums on
// input, IPv6.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    ETH_HDR,        14
        .equ    TX_IP,          14              // offsets in g_net_tx
        .equ    TX_L4,          34
        .equ    DHCP_INIT,      0
        .equ    DHCP_SELECT,    1
        .equ    DHCP_FIRST_NS,  250000000
        .equ    DHCP_REQUEST,   2
        .equ    DHCP_BOUND,     3
        .equ    DHCP_RENEW,     4

        .text
        .global net_start, net_poll, ip_send, inet_sum, net_put_ip, parse_ip
        .global g_net_tx, g_net_ip

// ----------------------------------------------------------------------------
// net_start() -> x0 = 0 when the card is up and an address is configured
// ----------------------------------------------------------------------------
        .type net_start, %function
net_start:
        ENTER
        bl      nic_init
        cbz     x0, 1f
        KPUTS   "net: no supported network card\n"
        b       .Lfail
1:      KPUTS   "net: "
        LDG     x0, g_nic_name
        bl      kputs
        KPUTS   ", mac "
        ADRL    x19, g_nic_mac
        mov     x20, #0
2:      ldrb    w0, [x19, x20]
        bl      put_hex2
        add     x20, x20, #1
        cmp     x20, #6
        b.hs    3f
        mov     w0, #':'
        bl      kputc
        b       2b
3:      KPUTS   "\n"
        bl      net_secret_init                 // keys for ISNs, cookies, ids (siphash.s)
        bl      net_rand
        STG     w0, g_dhcp_xid
        mov     w0, #BOOT_NIC
        bl      boot_mark
        bl      tcp_init
        cbnz    x0, .Lfail

        ADRL    x19, g_cfg
        ldr     x0, [x19, #CFG_IP]
        cbz     x0, .Ldhcp
        bl      parse_ip                        // a.b.c.d/len
        STG     w0, g_net_ip
        mov     w20, #24
        ldrb    w9, [x1]
        cmp     w9, #'/'
        b.ne    4f
        add     x0, x1, #1
        bl      k_atou
        mov     w20, w0
4:      mov     w9, #-1
        mov     w10, #32
        sub     w10, w10, w20
        lsl     w9, w9, w10
        cmp     w20, #0
        csel    w9, wzr, w9, eq
        rev     w9, w9
        STG     w9, g_net_mask
        ldr     x0, [x19, #CFG_GW]
        cbz     x0, .Lup
        bl      parse_ip
        STG     w0, g_net_gw
        b       .Lup

.Ldhcp: mov     w9, #DHCP_SELECT
        STG     w9, g_dhcp_state
        mov     w0, #1
        bl      dhcp_send
        bl      plat_clock_ns
        mov     x20, x0
        ldr     x9, =DHCP_FIRST_NS              // a DISCOVER nobody answers is sent again
        STG     x9, g_dhcp_wait                 // after 0.25, 0.5, 1, then every 2 s
        add     x9, x0, x9
        STG     x9, g_dhcp_at
        ldr     x9, =20000000000
        add     x20, x20, x9                    // give up after 20 s
5:      bl      net_poll
        LDG     w9, g_dhcp_state
        cmp     w9, #DHCP_BOUND
        b.eq    .Lup
        bl      plat_clock_ns
        cmp     x0, x20
        b.lo    5b
        KPUTS   "net: no DHCP answer in 20 s; frames sent "
        LDG     x0, g_nic_sent
        bl      kputu
        KPUTS   ", received "
        LDG     x0, g_nic_rcvd
        bl      kputu
        KPUTS   "\n"
        bl      nic_retry                       // a card with another way to run: once more
        cbnz    x0, .Lfail
        STG     xzr, g_dhcp_sent
        b       .Ldhcp
.Lup:   mov     w0, #BOOT_DHCP
        bl      boot_mark
        KPUTS   "net: address "
        LDG     w0, g_net_ip
        bl      net_put_ip
        KPUTS   " mask "
        LDG     w0, g_net_mask
        bl      net_put_ip
        KPUTS   " gateway "
        LDG     w0, g_net_gw
        bl      net_put_ip
        LDG     x9, g_dhcp_sent
        cmp     x9, #1
        b.ls    6f
        KPUTS   " (the DHCP server answered DISCOVER number "
        LDG     x0, g_dhcp_sent
        bl      kputu
        KPUTS   ")"
6:      KPUTS   "\n"
        mov     x0, #0
        b       9f
.Lfail: mov     x0, #1
9:      LEAVE
        .size net_start, . - net_start
        .ltorg

// parse_ip(x0 = "a.b.c.d...") -> w0 = raw address, x1 = first unparsed byte
parse_ip:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, #0
        mov     w20, #0
1:      bl      k_atou
        and     w0, w0, #0xFF
        lsl     w0, w0, w20
        orr     w19, w19, w0
        add     w20, w20, #8
        ldrb    w9, [x1]
        cmp     w9, #'.'
        b.ne    2f
        cmp     w20, #32
        b.hs    2f
        add     x0, x1, #1
        b       1b
2:      mov     w0, w19
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// net_put_ip(w0 = raw address): print dotted decimal
net_put_ip:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        mov     w20, #0
1:      lsr     w0, w19, w20
        and     x0, x0, #0xFF
        bl      kputu
        add     w20, w20, #8
        cmp     w20, #32
        b.hs    2f
        mov     w0, #'.'
        bl      kputc
        b       1b
2:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

put_hex2:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     w19, w0
        lsr     w0, w19, #4
        bl      1f
        and     w0, w19, #15
        bl      1f
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
1:      cmp     w0, #10
        add     w9, w0, #'0'
        add     w0, w0, #'a' - 10
        csel    w0, w9, w0, lo
        b       kputc

// ----------------------------------------------------------------------------
// net_poll(): take up to 32 waiting frames through the stack, then run timers
// ----------------------------------------------------------------------------
        .type net_poll, %function
net_poll:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        // how long since the last look: a stall of this loop (the engine, the
        // console, anything that waits) shows here and nowhere else
        bl      plat_clock_ns
        LDG     x9, g_poll_at
        STG     x0, g_poll_at
        cbz     x9, 0f
        sub     x9, x0, x9
        ldr     x10, =1000000
        udiv    x9, x9, x10
        ADRL    x11, g_net_stat
        ldr     x10, [x11, #8 * NS_POLL_GAP_MS]
        cmp     x9, x10
        b.ls    0f
        str     x9, [x11, #8 * NS_POLL_GAP_MS]
0:      cmp     x9, #1000
        b.lo    0f
        NSTAT   NS_POLL_GAPS
0:      mov     w19, #32
1:      ADRL    x0, g_net_rx
        bl      nic_rx
        cbz     x0, 2f
        mov     x1, x0
        ADRL    x0, g_net_rx
        bl      eth_input
        subs    w19, w19, #1
        b.ne    1b
2:      mov     w9, #32
        sub     w9, w9, w19
        ADRL    x11, g_net_stat
        ldr     x10, [x11, #8 * NS_RX_BURST]
        cmp     x9, x10
        b.ls    3f
        str     x9, [x11, #8 * NS_RX_BURST]
3:      bl      tcp_timers
        bl      dhcp_timer
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size net_poll, . - net_poll

// inet_sum(x0 = data, x1 = length, x2 = initial sum) -> x0 = 16-bit one's
// complement sum (not inverted), in the byte order of the data.
// Clobbers x1, x2, x9.
        .type inet_sum, %function
inet_sum:
1:      cmp     x1, #2
        b.lo    2f
        ldrh    w9, [x0], #2
        add     x2, x2, x9
        sub     x1, x1, #2
        b       1b
2:      cbz     x1, 3f
        ldrb    w9, [x0]
        add     x2, x2, x9
3:      and     x9, x2, #0xFFFF
        add     x2, x9, x2, lsr #16
        and     x9, x2, #0xFFFF
        add     x2, x9, x2, lsr #16
        and     x9, x2, #0xFFFF
        add     x0, x9, x2, lsr #16
        ret
        .size inet_sum, . - inet_sum

// ----------------------------------------------------------------------------
// eth_input(x0 = frame, x1 = length)
// ----------------------------------------------------------------------------
        .type eth_input, %function
eth_input:
        ENTER
        mov     x19, x0
        mov     x20, x1
        cmp     x20, #ETH_HDR + 20
        b.lo    .Ldrop
        ldrh    w9, [x19, #12]
        cmp     w9, #0x0008                     // IPv4
        b.eq    .Lip
        mov     w10, #0x0608                    // ARP
        cmp     w9, w10
        b.ne    .Ldrop

        // ---- ARP: answer requests for our address ----
        cmp     x20, #42
        b.lo    .Ldrop
        ldrh    w9, [x19, #20]
        cmp     w9, #0x0100                     // request
        b.eq    0f
        cmp     w9, #0x0200                     // reply: the metadata client asked
        b.ne    .Ldrop
        mov     x0, x19
        bl      md_arp_input
        b       .Ldrop
0:
        LDG     w21, g_net_ip
        cbz     w21, .Ldrop
        ldr     w9, [x19, #38]                  // target address
        cmp     w9, w21
        b.ne    .Ldrop
        ADRL    x22, g_net_tx
        ldr     w9, [x19, #6]                   // requester's MAC -> destination
        ldrh    w10, [x19, #10]
        str     w9, [x22]
        strh    w10, [x22, #4]
        str     w9, [x22, #32]                  // and target hardware address
        strh    w10, [x22, #36]
        ADRL    x11, g_nic_mac
        ldr     w9, [x11]
        ldrh    w10, [x11, #4]
        str     w9, [x22, #6]
        strh    w10, [x22, #10]
        str     w9, [x22, #22]                  // sender hardware address
        strh    w10, [x22, #26]
        ldr     x9, =0x0200040600080100         // ethernet, IPv4, 6, 4, reply
        str     x9, [x22, #14]
        mov     w9, #0x0608
        strh    w9, [x22, #12]
        str     w21, [x22, #28]                 // sender address: ours
        ldr     w9, [x19, #28]
        str     w9, [x22, #38]                  // target address: the requester
        add     x0, x22, #42
        mov     w1, #0
        mov     x2, #18
        bl      k_memset                        // pad to the 60-byte minimum
        mov     x0, x22
        mov     x1, #60
        bl      nic_tx
        b       .Ldrop

        // ---- IPv4 ----
.Lip:   add     x21, x19, #ETH_HDR              // IP header
        sub     x22, x20, #ETH_HDR              // bytes available
        ldrb    w9, [x21]
        lsr     w10, w9, #4
        cmp     w10, #4
        b.ne    .Ldrop
        and     w23, w9, #15
        lsl     w23, w23, #2                    // header length
        cmp     w23, #20
        b.lo    .Ldrop
        ldrh    w24, [x21, #2]
        rev16   w24, w24                        // total length
        cmp     w24, w23
        b.lo    .Ldrop
        cmp     x24, x22
        b.hi    .Ldrop
        ldrh    w9, [x21, #6]
        mov     w10, #0xFF3F                    // more-fragments or an offset
        tst     w9, w10
        b.ne    .Ldrop
        mov     x0, x21
        mov     x1, x23
        mov     x2, #0
        bl      inet_sum
        mov     w9, #0xFFFF
        cmp     w0, w9
        b.eq    0f
        NSTAT   NS_IP_SUM
        b       .Ldrop
0:      LDG     w25, g_net_ip
        ldr     w9, [x21, #16]                  // destination
        cbz     w25, 1f                         // no address yet: DHCP replies
        cmp     w9, w25
        b.eq    1f
        cmn     w9, #1                          // limited broadcast
        b.ne    .Ldrop
1:      add     x26, x21, x23                   // payload
        sub     x27, x24, x23                   // payload length
        ldrb    w9, [x21, #9]
        cmp     w9, #6
        b.eq    .Ltcp
        cmp     w9, #17
        b.eq    .Ludp
        cmp     w9, #1
        b.ne    .Ldrop

        // ---- ICMP echo request -> reply ----
        cbz     w25, .Ldrop
        ldr     w9, [x21, #16]                  // sent to us, not to everyone
        cmp     w9, w25
        b.ne    .Ldrop
        cmp     x27, #8
        b.lo    .Ldrop
        cmp     x27, #1400
        b.hi    .Ldrop
        ldrb    w9, [x26]
        cmp     w9, #8
        b.ne    .Ldrop
        ADRL    x22, g_net_tx
        add     x0, x22, #TX_L4
        mov     x1, x26
        mov     x2, x27
        bl      k_memcpy
        add     x9, x22, #TX_L4
        str     wzr, [x9]                       // type 0, code 0, checksum 0
        mov     x0, x9
        mov     x1, x27
        mov     x2, #0
        bl      inet_sum
        mvn     w0, w0
        add     x9, x22, #TX_L4
        strh    w0, [x9, #2]
        add     x0, x19, #6
        ldr     w1, [x21, #12]
        mov     w2, #1
        mov     x3, x27
        mov     w4, w25
        bl      ip_send
        b       .Ldrop

.Ludp:  cmp     x27, #8
        b.lo    .Ldrop
        ldrh    w10, [x26, #2]
        mov     w9, #0x4400                     // port 68: DHCP client
        cmp     w9, w10
        b.ne    .Ldrop
        add     x0, x26, #8
        sub     x1, x27, #8
        bl      dhcp_input
        b       .Ldrop

.Ltcp:  cbz     w25, .Ldrop
        ldr     w9, [x21, #16]                  // broadcasts get no TCP answer
        cmp     w9, w25
        b.ne    .Ldrop
        LDG     w9, g_md_lport                  // the metadata client's connection
        cbz     w9, 2f
        ldrh    w10, [x26, #2]
        cmp     w9, w10
        b.ne    2f
        LDG     w9, g_md_ip
        ldr     w10, [x21, #12]
        cmp     w9, w10
        b.ne    2f
        mov     x0, x21
        mov     x1, x26
        mov     x2, x27
        bl      md_tcp_input
        b       .Ldrop
2:      mov     x0, x19
        mov     x1, x21
        mov     x2, x26
        mov     x3, x27
        bl      tcp_input
.Ldrop: LEAVE
        .size eth_input, . - eth_input
        .ltorg

// ----------------------------------------------------------------------------
// ip_send(x0 = destination MAC, w1 = destination address, w2 = protocol,
//         x3 = payload length, w4 = source address)
// The payload is already at g_net_tx + 34. -> x0 = 0 if queued
// ----------------------------------------------------------------------------
        .type ip_send, %function
ip_send:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADRL    x19, g_net_tx
        add     x20, x3, #TX_L4                 // frame length
        ldr     w9, [x0]
        ldrh    w10, [x0, #4]
        str     w9, [x19]
        strh    w10, [x19, #4]
        ADRL    x11, g_nic_mac
        ldr     w9, [x11]
        ldrh    w10, [x11, #4]
        str     w9, [x19, #6]
        strh    w10, [x19, #10]
        mov     w9, #0x0008
        strh    w9, [x19, #12]
        mov     w9, #0x0045                     // version 4, 20-byte header, TOS 0
        strh    w9, [x19, #14]
        add     w9, w3, #20
        rev16   w9, w9
        strh    w9, [x19, #16]
        LDG     w9, g_ip_id
        add     w9, w9, #1
        STG     w9, g_ip_id
        rev16   w9, w9
        strh    w9, [x19, #18]
        mov     w9, #0x0040                     // don't fragment
        strh    w9, [x19, #20]
        mov     w9, #64                         // TTL
        strb    w9, [x19, #22]
        strb    w2, [x19, #23]
        strh    wzr, [x19, #24]
        str     w4, [x19, #26]
        str     w1, [x19, #30]
        add     x0, x19, #TX_IP
        mov     x1, #20
        mov     x2, #0
        bl      inet_sum
        mvn     w0, w0
        strh    w0, [x19, #24]
        cmp     x20, #60
        b.hs    1f
        add     x0, x19, x20
        mov     w1, #0
        mov     x2, #60
        sub     x2, x2, x20
        bl      k_memset
        mov     x20, #60
1:      mov     x0, x19
        mov     x1, x20
        bl      nic_tx
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size ip_send, . - ip_send

// ----------------------------------------------------------------------------
// DHCP client (RFC 2131): DISCOVER -> OFFER -> REQUEST -> ACK, renewal at half
// the lease by a broadcast REQUEST. dhcp_send(w0 = 1 DISCOVER, 3 REQUEST)
// An answer counts only with our transaction id (a SipHash number, siphash.s)
// and our card's address in chaddr, and with a server identifier; an ACK or
// NAK only from the server whose OFFER was taken. Anything else is dropped.
// ----------------------------------------------------------------------------
        .type dhcp_send, %function
dhcp_send:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        cmp     w19, #1
        b.ne    0f
        LDG     x9, g_dhcp_sent
        add     x9, x9, #1
        STG     x9, g_dhcp_sent
0:      LDG     x9, g_nic_trace
        cbz     x9, 0f
        KPUTS   "dhcp: sending message type "
        mov     x0, x19
        bl      kputu
        KPUTS   "\n"
0:      ADRL    x20, g_net_tx
        add     x0, x20, #TX_L4
        mov     w1, #0
        mov     x2, #308
        bl      k_memset
        add     x9, x20, #TX_L4                 // UDP header
        ldr     w10, =0x43004400                // ports 68 -> 67
        str     w10, [x9]
        mov     w10, #0x3401                    // length 308
        strh    w10, [x9, #4]
        add     x9, x9, #8                      // BOOTP
        ldr     w10, =0x00060101                // request, ethernet, 6
        str     w10, [x9]
        LDG     w10, g_dhcp_xid
        str     w10, [x9, #4]
        mov     w10, #0x0080                    // answer by broadcast
        strh    w10, [x9, #10]
        LDG     w11, g_dhcp_state
        cmp     w11, #DHCP_RENEW
        b.ne    1f
        LDG     w10, g_net_ip
        str     w10, [x9, #12]                  // ciaddr
1:      ADRL    x12, g_nic_mac
        ldr     w10, [x12]
        ldrh    w13, [x12, #4]
        str     w10, [x9, #28]
        strh    w13, [x9, #32]
        ldr     w10, =0x63538263                // magic cookie
        str     w10, [x9, #236]
        add     x12, x9, #240
        mov     w10, #53
        strb    w10, [x12], #1
        mov     w10, #1
        strb    w10, [x12], #1
        strb    w19, [x12], #1
        cmp     w19, #3
        b.ne    2f
        cmp     w11, #DHCP_RENEW
        b.eq    2f
        mov     w10, #50                        // requested address
        strb    w10, [x12], #1
        mov     w10, #4
        strb    w10, [x12], #1
        LDG     w10, g_dhcp_offer
        str     w10, [x12], #4
        mov     w10, #54                        // server identifier
        strb    w10, [x12], #1
        mov     w10, #4
        strb    w10, [x12], #1
        LDG     w10, g_dhcp_server
        str     w10, [x12], #4
2:      ldr     w10, =0x03010337                // parameter list: mask, router
        str     w10, [x12], #4
        mov     w10, #51                        //                 lease time
        strb    w10, [x12], #1
        mov     w10, #255
        strb    w10, [x12]
        ADRL    x0, mac_bcast
        mov     w1, #-1
        mov     w2, #17
        mov     x3, #308
        mov     w4, #0
        cmp     w11, #DHCP_RENEW
        b.ne    3f
        LDG     w4, g_net_ip
3:      bl      ip_send
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size dhcp_send, . - dhcp_send
        .ltorg

// dhcp_input(x0 = BOOTP message, x1 = length)
        .type dhcp_input, %function
dhcp_input:
        ENTER
        mov     x19, x0
        add     x20, x0, x1                     // end
        cmp     x1, #244
        b.lo    .Ldh_ret
        ldrb    w9, [x19]
        cmp     w9, #2
        b.ne    .Ldh_ret
        ldr     w9, [x19, #4]
        LDG     w10, g_dhcp_xid
        cmp     w9, w10
        b.ne    .Ldh_ret
        ldr     w9, [x19, #28]                  // chaddr: our card's address, or
        ldrh    w10, [x19, #32]                 // the answer is someone else's
        ADRL    x11, g_nic_mac
        ldr     w12, [x11]
        ldrh    w13, [x11, #4]
        cmp     w9, w12
        ccmp    w10, w13, #0, eq
        b.ne    .Ldh_ret
        ldr     w9, [x19, #236]
        ldr     w10, =0x63538263
        cmp     w9, w10
        b.ne    .Ldh_ret
        mov     w21, #0                         // message type
        mov     w22, #0                         // mask
        mov     w23, #0                         // router
        mov     w24, #0                         // lease seconds
        mov     w25, #0                         // server
        add     x9, x19, #240
1:      cmp     x9, x20
        b.hs    3f
        ldrb    w10, [x9], #1
        cbz     w10, 1b                         // pad
        cmp     w10, #255
        b.eq    3f
        cmp     x9, x20
        b.hs    3f
        ldrb    w11, [x9], #1                   // length
        add     x12, x9, x11
        cmp     x12, x20
        b.hi    3f
        cmp     w10, #53
        b.ne    11f
        ldrb    w21, [x9]
11:     cmp     w11, #4
        b.lo    2f
        ldr     w13, [x9]
        cmp     w10, #1
        csel    w22, w13, w22, eq
        cmp     w10, #3
        csel    w23, w13, w23, eq
        cmp     w10, #54
        csel    w25, w13, w25, eq
        cmp     w10, #51
        b.ne    2f
        rev     w24, w13
2:      mov     x9, x12
        b       1b
3:      LDG     x9, g_nic_trace
        cbz     x9, 31f
        KPUTS   "dhcp: message type "
        mov     x0, x21
        bl      kputu
        KPUTS   " for "
        ldr     w0, [x19, #16]
        bl      net_put_ip
        KPUTS   " from server "
        mov     w0, w25
        bl      net_put_ip
        KPUTS   "\n"
31:     LDG     w26, g_dhcp_state
        cbz     w25, .Ldh_ret                   // no server identifier: not a DHCP server's
        cmp     w21, #2                         // OFFER
        b.ne    4f
        cmp     w26, #DHCP_SELECT
        b.ne    .Ldh_ret
        ldr     w9, [x19, #16]                  // yiaddr
        STG     w9, g_dhcp_offer
        STG     w25, g_dhcp_server
        mov     w9, #DHCP_REQUEST
        STG     w9, g_dhcp_state
        mov     w0, #3
        bl      dhcp_send
        b       .Ldh_timer
4:      LDG     w9, g_dhcp_server               // ACK and NAK: only from the server
        cmp     w25, w9                         // whose offer we took
        b.ne    .Ldh_ret
        cmp     w21, #5                         // ACK
        b.ne    5f
        cmp     w26, #DHCP_REQUEST
        b.eq    41f
        cmp     w26, #DHCP_RENEW
        b.ne    .Ldh_ret
41:     ldr     w9, [x19, #16]
        STG     w9, g_net_ip
        cbz     w22, 42f
        STG     w22, g_net_mask
42:     cbz     w23, 43f
        STG     w23, g_net_gw
43:     mov     w9, #DHCP_BOUND
        STG     w9, g_dhcp_state
        cbnz    w24, 44f
        mov     w24, #3600
44:     bl      plat_clock_ns
        ldr     x9, =500000000                  // renew at half the lease
        umull   x10, w24, w9
        add     x0, x0, x10
        STG     x0, g_dhcp_at
        b       .Ldh_ret
5:      cmp     w21, #6                         // NAK: start over
        b.ne    .Ldh_ret
        cmp     w26, #DHCP_REQUEST
        b.eq    51f
        cmp     w26, #DHCP_RENEW
        b.ne    .Ldh_ret
51:     mov     w9, #DHCP_SELECT
        STG     w9, g_dhcp_state
        mov     w0, #1
        bl      dhcp_send
.Ldh_timer:
        bl      plat_clock_ns
        ldr     x9, =2000000000
        add     x0, x0, x9
        STG     x0, g_dhcp_at
.Ldh_ret:
        LEAVE
        .size dhcp_input, . - dhcp_input
        .ltorg

// dhcp_timer(): retransmit while negotiating, renew when the lease is half gone
        .type dhcp_timer, %function
dhcp_timer:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDG     w9, g_dhcp_state
        cbz     w9, 9f
        bl      plat_clock_ns
        LDG     x10, g_dhcp_at
        cmp     x0, x10
        b.lo    9f
        ldr     x11, =2000000000
        add     x0, x0, x11
        STG     x0, g_dhcp_at
        LDG     w9, g_dhcp_state
        cmp     w9, #DHCP_BOUND
        b.ne    1f
        mov     w9, #DHCP_RENEW
        STG     w9, g_dhcp_state
        mov     w0, #3
        bl      dhcp_send
        b       9f
1:      cmp     w9, #DHCP_RENEW
        b.ne    2f
        mov     w0, #3
        bl      dhcp_send
        b       9f
2:      LDG     x9, g_dhcp_wait                 // no offer or no ACK: discover again,
        cbz     x9, 3f                          // at a doubling interval up to 2 s
        sub     x0, x0, x11
        lsl     x9, x9, #1
        cmp     x9, x11
        csel    x9, x9, x11, lo
        STG     x9, g_dhcp_wait
        add     x0, x0, x9
        STG     x0, g_dhcp_at
3:      mov     w9, #DHCP_SELECT
        STG     w9, g_dhcp_state
        mov     w0, #1
        bl      dhcp_send
9:      ldp     x29, x30, [sp], #16
        ret
        .size dhcp_timer, . - dhcp_timer
        .ltorg

        .section .rodata
mac_bcast:      .byte 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF

        .bss
        .balign 16
        .global g_net_mask, g_net_gw
g_net_ip:       .quad 0
g_net_mask:     .quad 0
g_net_gw:       .quad 0
g_ip_id:        .quad 0
g_poll_at:      .quad 0                         // time of the last net_poll
g_dhcp_state:   .quad 0
g_dhcp_xid:     .quad 0
g_dhcp_offer:   .quad 0
g_dhcp_server:  .quad 0
g_dhcp_at:      .quad 0
g_dhcp_wait:    .quad 0                         // interval before the next DISCOVER
g_dhcp_sent:    .quad 0                         // DISCOVERs sent
g_net_rx:       .skip NIC_MTU_BUF
g_net_tx:       .skip NIC_MTU_BUF
