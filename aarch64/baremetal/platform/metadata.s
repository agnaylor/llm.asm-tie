// ============================================================================
// metadata.s -- the bearer token from the cloud's instance metadata service.
//
// After DHCP and before the HTTP server starts, md_token asks the metadata
// service of the cloud the network card belongs to for the instance's user
// data and takes the token from a line "TIE_TOKEN=<token>" in it:
//
//   ena    AWS    PUT /latest/api/token (IMDSv2 session), then
//                 GET /latest/user-data with X-aws-ec2-metadata-token
//   netvsc Azure  GET /metadata/instance/compute/userData?api-version=
//                 2021-01-01&format=text with Metadata: true (base64)
//   gvnic  Google GET /computeMetadata/v1/instance/attributes/user-data
//                 with Metadata-Flavor: Google
//
// all on 169.254.169.254:80, plain HTTP. Other cards (virtio-net) ask
// nobody unless metadata= in LLM.CFG names a cloud.
//
// Which token the server requires, first match wins:
//   1. TIE_TOKEN in the user data (empty or not 1 to 256 printable
//      characters: every /v1/ request is refused);
//   2. token= in LLM.CFG;
//   3. none: every /v1/ request is refused. A cloud instance never serves
//      without a token unless LLM.CFG says metadata=off.
// The token is never printed. A line TIE_ALLOW_UNPROTECTED_MEMORY=1 lets the image
// serve without memory protection (md_allow, main.s); TIE_TCP_PEER_CONNS=N
// and TIE_ALLOW_UNPROTECTED_TCP=1 set the TCP per-peer cap (md_tcp, tcp.s).
//
// The HTTP client is one TCP connection at a time with its own small state
// machine (tcp.s only accepts connections): active open, the request in one
// segment, in-order receive into a buffer, FIN or Content-Length ends the
// answer. net.s hands it ARP replies and the segments addressed to its port.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    F_FIN,          1
        .equ    F_SYN,          2
        .equ    F_RST,          4
        .equ    F_PSH,          8
        .equ    F_ACK,          16
        .equ    S_IDLE,         0
        .equ    S_SYN,          1               // SYN sent
        .equ    S_OPEN,         2               // connected, answer coming
        .equ    S_DONE,         3               // FIN received
        .equ    S_FAIL,         4               // reset, or the answer does not fit
        .equ    S_CLOSED,       5               // over: late segments are acknowledged
        .equ    BUF_SIZE,       266240          // 256 KiB of user data (Google's limit) and its header
        .equ    REQ_MAX,        768
        .equ    TOKEN_MAX,      256
        .equ    ALLOW_LEN,      29              // "TIE_ALLOW_UNPROTECTED_MEMORY="
        .equ    SESS_MAX,       128
        .equ    ATTEMPTS,       3
        .equ    RETRY_NS,       1000000000      // pause between attempts
        .equ    REQ_NS,         3000000000      // one request: connect, send, answer
        .equ    RTO_NS,         250000000       // first retransmission, doubled each time
        .equ    ARP_NS,         3000000000
        .equ    ARP_EVERY_NS,   500000000
        .equ    C_AWS,          1
        .equ    C_AZURE,        2
        .equ    C_GCP,          3
        .equ    R_FOUND,        0               // md_fetch: user data in x1, x2
        .equ    R_NONE,         1               //           the instance has none
        .equ    R_FAIL,         2               //           no usable answer

        .text
        .global md_token, md_arp_input, md_tcp_input, g_md_lport, g_md_ip

// ----------------------------------------------------------------------------
// md_token(): settle g_cfg's token as described above
// ----------------------------------------------------------------------------
        .type md_token, %function
md_token:
        ENTER
        ADRL    x19, g_cfg
        mov     w20, #0                         // cloud
        ldr     x21, [x19, #CFG_METADATA]
        cbz     x21, .Lauto
        mov     x0, x21
        ADRL    x1, s_auto
        bl      k_streq
        cbnz    x0, .Lauto
        mov     x0, x21
        ADRL    x1, s_off
        bl      k_streq
        cbnz    x0, .Lret
        mov     w20, #C_AWS
        mov     x0, x21
        ADRL    x1, s_aws
        bl      k_streq
        cbnz    x0, .Lcloud
        mov     w20, #C_AZURE
        mov     x0, x21
        ADRL    x1, s_azure
        bl      k_streq
        cbnz    x0, .Lcloud
        mov     w20, #C_GCP
        mov     x0, x21
        ADRL    x1, s_gcp
        bl      k_streq
        cbnz    x0, .Lcloud
        mov     w20, #0
        KPUTS   "metadata: metadata= is not auto, off, aws, azure or gcp; taken as auto\n"
.Lauto: LDG     x21, g_nic_name
        cbz     x21, .Lret
        mov     w20, #C_AWS
        mov     x0, x21
        ADRL    x1, s_n_ena
        bl      k_streq
        cbnz    x0, .Lcloud
        mov     w20, #C_AZURE
        mov     x0, x21
        ADRL    x1, s_n_netvsc
        bl      k_streq
        cbnz    x0, .Lcloud
        mov     w20, #C_GCP
        mov     x0, x21
        ADRL    x1, s_n_gvnic
        bl      k_streq
        cbnz    x0, .Lcloud
        b       .Lret                           // no cloud: LLM.CFG alone, as before

.Lcloud:
        STG     w20, g_md_cloud
        ldr     w9, =0xFEA9FEA9                 // 169.254.169.254
        STG     w9, g_md_ip
        mov     w9, #0x5000                     // port 80, network order
        STG     w9, g_md_port
        ldr     x0, [x19, #CFG_MD_ADDR]         // metadata_addr=A.B.C.D[:PORT] (tests)
        cbz     x0, 1f
        bl      parse_ip
        STG     w0, g_md_ip
        ldrb    w9, [x1]
        cmp     w9, #':'
        b.ne    1f
        add     x0, x1, #1
        bl      k_atou
        rev16   w0, w0
        and     w0, w0, #0xFFFF
        STG     w0, g_md_port
1:      ldr     x0, =BUF_SIZE
        bl      plat_alloc
        STG     x0, g_md_buf
        bl      plat_clock_ns
        mov     x22, x0                         // start
        mov     w23, #R_FAIL
        LDG     x9, g_md_buf
        cbz     x9, .Lresult
        bl      md_resolve
        cbnz    x0, .Lresult
        mov     w24, #ATTEMPTS
2:      mov     w0, w20
        bl      md_fetch
        mov     w23, w0
        mov     x25, x1
        mov     x26, x2
        cmp     w23, #R_FAIL
        b.ne    .Lresult
        LDG     w9, g_md_why
        cmp     w9, #2                          // too large or not base64: no point asking again
        b.hs    .Lresult
        subs    w24, w24, #1
        b.eq    .Lresult
        bl      plat_clock_ns                   // a second before the next try
        ldr     x9, =RETRY_NS
        add     x27, x0, x9
3:      bl      net_poll
        bl      plat_clock_ns
        cmp     x0, x27
        b.lo    3b
        b       2b

.Lresult:
        cmp     w23, #R_FOUND
        b.ne    3f
        mov     x0, x25
        mov     x1, x26
        bl      md_allow
        mov     x0, x25
        mov     x1, x26
        bl      md_tcp
        mov     x0, x25
        mov     x1, x26
        bl      md_userdata
        mov     w27, w0
        LDG     x0, g_md_buf                    // nothing of the answer stays in memory
        mov     w1, #0
        ldr     x2, =BUF_SIZE
        bl      k_memset
        cbz     w27, .Lnone
        ADRL    x9, g_md_token
        str     x9, [x19, #CFG_TOKEN]
        cmp     w27, #1
        b.ne    21f
        KPUTS   "metadata: token from the "
        bl      put_cloud
        KPUTS   " user data"
        b       .Lms
21:     KPUTS   "metadata: TIE_TOKEN in the "
        bl      put_cloud
        KPUTS   " user data is not 1 to 256 printable characters: every /v1/ request is refused"
        b       .Lms
3:      cmp     w23, #R_NONE
        b.ne    .Lfail
.Lnone: KPUTS   "metadata: no TIE_TOKEN in the "
        bl      put_cloud
        KPUTS   " user data"
        b       .Ldisk
.Lfail: KPUTS   "metadata: nothing from the "
        bl      put_cloud
        KPUTS   " metadata service ("
        LDG     w9, g_md_why
        ADRL    x10, why_text
        ldr     x0, [x10, x9, lsl #3]
        bl      kputs
        LDG     w0, g_md_status
        cbz     w0, 4f
        bl      kputu
4:      KPUTS   ")"
.Ldisk: ldr     x9, [x19, #CFG_TOKEN]
        cbz     x9, 5f
        KPUTS   "; the token= of LLM.CFG is used"
        b       .Lms
5:      ADRL    x9, s_empty                     // an empty token matches no request (http.s)
        str     x9, [x19, #CFG_TOKEN]
        KPUTS   "; no token= in LLM.CFG: every /v1/ request is refused"
.Lms:   LDG     w9, g_md_v1
        cbz     w9, 6f
        KPUTS   "; without an IMDSv2 session"
6:      KPUTS   " ("
        bl      plat_clock_ns
        sub     x0, x0, x22
        ldr     x9, =1000000
        udiv    x0, x0, x9
        bl      kputu
        KPUTS   " ms)\n"
        ADRL    x0, g_md_req
        mov     w1, #0
        mov     x2, #REQ_MAX
        bl      k_memset
        ADRL    x0, g_md_sess
        mov     w1, #0
        mov     x2, #SESS_MAX + 8
        bl      k_memset
.Lret:  LEAVE
        .size md_token, . - md_token
        .ltorg

put_cloud:
        LDG     w9, g_md_cloud
        ADRL    x10, cloud_text
        ldr     x0, [x10, x9, lsl #3]
        b       kputs

// ----------------------------------------------------------------------------
// md_fetch(w0 = cloud) -> x0 = R_FOUND (x1 = user data, x2 = length), R_NONE
// or R_FAIL (g_md_why, g_md_status say why)
// ----------------------------------------------------------------------------
md_fetch:
        ENTER
        mov     w19, w0
        STG     wzr, g_md_why
        STG     wzr, g_md_status
        cmp     w19, #C_AWS
        b.ne    .Lf_azure
        // IMDSv2: a session token first; without one, IMDSv1 may still answer
        bl      rq_reset
        ADRL    x0, s_aws_put
        bl      rq_s
        bl      md_get
        cbz     x0, .Lf_fail
        mov     w20, #0                         // session token length
        cmp     x0, #200
        b.ne    1f
        cbz     x2, 1f
        cmp     x2, #SESS_MAX
        b.hi    1f
        mov     x20, x2
        ADRL    x0, g_md_sess
        bl      k_memcpy
        strb    wzr, [x0]
        ADRL    x9, g_md_sess                   // it goes into a header: printable only
        mov     x10, #0
0:      ldrb    w11, [x9, x10]
        sub     w11, w11, #0x21
        cmp     w11, #0x7E - 0x21
        csel    w20, wzr, w20, hi
        add     x10, x10, #1
        cmp     x10, x20
        b.lo    0b
1:      cmp     w20, #0
        cset    w9, eq
        STG     w9, g_md_v1
        bl      rq_reset
        ADRL    x0, s_aws_get
        bl      rq_s
        cbz     w20, 2f
        ADRL    x0, s_aws_hdr
        bl      rq_s
        ADRL    x0, g_md_sess
        bl      rq_s
        ADRL    x0, s_crlf
        bl      rq_s
2:      ADRL    x0, s_close
        bl      rq_s
        bl      md_get
        b       .Lf_plain

.Lf_azure:
        cmp     w19, #C_AZURE
        b.ne    .Lf_gcp
        bl      rq_reset
        ADRL    x0, s_az_get
        bl      rq_s
        bl      md_get
        cbz     x0, .Lf_fail
        cmp     x0, #404
        b.eq    .Lf_none
        cmp     x0, #200
        b.ne    .Lf_status
        cbz     x2, .Lf_none                    // no user data: an empty answer
        mov     x20, x1
        mov     x0, x1
        mov     x1, x2
        bl      md_b64
        tbnz    x0, #63, 3f
        cbz     x0, .Lf_none
        mov     x2, x0
        mov     x1, x20
        b       .Lf_found
3:      mov     w9, #3                          // not base64
        STG     w9, g_md_why
        b       .Lf_fail

.Lf_gcp:
        bl      rq_reset
        ADRL    x0, s_gcp_get
        bl      rq_s
        bl      md_get
.Lf_plain:
        cbz     x0, .Lf_fail
        cmp     x0, #404
        b.eq    .Lf_none
        cmp     x0, #200
        b.ne    .Lf_status
        cbz     x2, .Lf_none
.Lf_found:
        mov     x0, #R_FOUND
        b       9f
.Lf_none:
        mov     x0, #R_NONE
        b       9f
.Lf_status:
        STG     w0, g_md_status
        mov     w9, #1
        STG     w9, g_md_why
.Lf_fail:
        mov     x0, #R_FAIL
9:      LEAVE

// request buffer: rq_reset(), rq_s(x0 = NUL-terminated string)
rq_reset:
        STG     xzr, g_md_rlen
        ret
rq_s:   ADRL    x9, g_md_req
        LDG     x10, g_md_rlen
1:      ldrb    w11, [x0], #1
        cbz     w11, 2f
        cmp     x10, #REQ_MAX
        b.hs    2f
        strb    w11, [x9, x10]
        add     x10, x10, #1
        b       1b
2:      STG     x10, g_md_rlen
        ret

// ----------------------------------------------------------------------------
// md_resolve() -> x0 = 0 when g_md_mac holds the Ethernet address of the next
// hop to the metadata service: the service itself if it is on our subnet,
// otherwise the gateway (every cloud routes 169.254.169.254 that way)
// ----------------------------------------------------------------------------
md_resolve:
        ENTER
        LDG     w19, g_md_ip
        LDG     w9, g_net_ip
        LDG     w10, g_net_mask
        LDG     w11, g_net_gw
        eor     w9, w9, w19
        tst     w9, w10
        b.eq    1f
        cbz     w11, 1f
        mov     w19, w11
1:      STG     w19, g_md_arp_ip
        STG     wzr, g_md_mac_ok
        bl      plat_clock_ns
        ldr     x9, =ARP_NS
        add     x20, x0, x9                     // give up
        mov     x21, #0                         // next request
2:      bl      plat_clock_ns
        cmp     x0, x21
        b.lo    3f
        ldr     x9, =ARP_EVERY_NS
        add     x21, x0, x9
        bl      arp_ask
3:      bl      net_poll
        LDG     w9, g_md_mac_ok
        cbnz    w9, 4f
        bl      plat_clock_ns
        cmp     x0, x20
        b.lo    2b
        mov     w9, #4                          // no ARP answer
        STG     w9, g_md_why
        mov     x0, #1
        b       9f
4:      STG     wzr, g_md_arp_ip
        mov     x0, #0
9:      LEAVE
        .ltorg

// broadcast "who has g_md_arp_ip"
arp_ask:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADRL    x19, g_net_tx
        mov     x0, x19
        mov     w1, #0
        mov     x2, #60
        bl      k_memset
        mov     x9, #-1
        str     w9, [x19]                       // destination: everyone
        strh    w9, [x19, #4]
        ADRL    x10, g_nic_mac
        ldr     w9, [x10]
        ldrh    w11, [x10, #4]
        str     w9, [x19, #6]
        strh    w11, [x19, #10]
        str     w9, [x19, #22]                  // sender hardware address
        strh    w11, [x19, #26]
        mov     w9, #0x0608
        strh    w9, [x19, #12]
        ldr     x9, =0x0100040600080100         // ethernet, IPv4, 6, 4, request
        str     x9, [x19, #14]
        LDG     w9, g_net_ip
        str     w9, [x19, #28]
        LDG     w9, g_md_arp_ip
        str     w9, [x19, #38]
        mov     x0, x19
        mov     x1, #60
        bl      nic_tx
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .ltorg

// md_arp_input(x0 = ARP reply frame): the next hop's address, if asked for.
// Taken only while a request is outstanding and nothing has answered it yet,
// from the address asked about, naming us as its target (our Ethernet and IP
// addresses: not a gratuitous announcement) and an ordinary unicast address
// as the answer. Once resolved, the entry stays until md_resolve asks again:
// a later reply, gratuitous or not, does not change it.
md_arp_input:
        LDG     w9, g_md_arp_ip
        cbz     w9, 1f                          // nothing asked
        LDG     w10, g_md_mac_ok
        cbnz    w10, 1f                         // already answered
        ldr     w10, [x0, #28]                  // sender protocol address
        cmp     w9, w10
        b.ne    1f
        LDG     w9, g_net_ip                    // target protocol address: us
        ldr     w10, [x0, #38]
        cmp     w9, w10
        b.ne    1f
        ADRL    x11, g_nic_mac
        ldr     w9, [x11]
        ldrh    w10, [x11, #4]
        ldr     w12, [x0, #32]                  // target hardware address: us
        ldrh    w13, [x0, #36]
        cmp     w9, w12
        ccmp    w10, w13, #0, eq
        b.ne    1f
        ldrb    w9, [x0, #22]
        tbnz    w9, #0, 1f                      // a group address is no next hop
        ldr     w9, [x0, #22]
        ldrh    w10, [x0, #26]
        orr     w12, w9, w10
        cbz     w12, 1f                         // nor is zero
        ldr     w9, [x0, #22]                   // sender hardware address
        ldrh    w10, [x0, #26]
        ADRL    x11, g_md_mac
        str     w9, [x11]
        strh    w10, [x11, #4]
        mov     w9, #1
        STG     w9, g_md_mac_ok
1:      ret

// ----------------------------------------------------------------------------
// md_get(): send g_md_req on a new connection -> x0 = HTTP status (0: no
// usable answer), x1 = body, x2 = its length (in g_md_buf)
// ----------------------------------------------------------------------------
md_get:
        ENTER
        STG     xzr, g_md_len
        STG     wzr, g_md_acked
        bl      net_rand                        // sequence number and port: unpredictable
        mov     x9, x0
        STG     w9, g_md_iss
        LDG     w10, g_md_lport                 // a new port each time, 49152 and up
        rev16   w10, w10
        and     w10, w10, #0x3FFF
        add     w10, w10, #1
        eor     w10, w10, w9, lsr #4
        and     w10, w10, #0x3FFF
        orr     w10, w10, #0xC000
        rev16   w10, w10
        STG     w10, g_md_lport
        mov     w9, #S_SYN
        STG     w9, g_md_state
        bl      md_syn
        bl      plat_clock_ns
        ldr     x9, =REQ_NS
        add     x19, x0, x9                     // deadline
        ldr     x20, =RTO_NS
        add     x21, x0, x20                    // next retransmission
1:      bl      net_poll
        LDG     w9, g_md_state
        cmp     w9, #S_FAIL
        b.eq    .Lg_fail
        cmp     w9, #S_DONE
        b.eq    .Lg_got
        cmp     w9, #S_OPEN
        b.ne    2f
        LDG     x0, g_md_buf
        LDG     x1, g_md_len
        bl      md_head
        cbz     x0, 2f
        tbnz    x1, #63, 2f
        add     x0, x0, x1
        LDG     x9, g_md_len
        cmp     x9, x0
        b.hs    .Lg_got                         // all of Content-Length is in
2:      LDG     w9, g_md_state
        cmp     w9, #S_OPEN
        b.ne    21f
        LDG     x9, g_md_len                    // less room than a segment and not over:
        ldr     x10, =BUF_SIZE - 2048           // it does not fit
        cmp     x9, x10
        b.lo    21f
        mov     x9, #1
        STG     x9, g_md_big
        b       .Lg_abort
21:     bl      plat_clock_ns
        cmp     x0, x19
        b.hs    .Lg_timeout
        cmp     x0, x21
        b.lo    1b
        lsl     x20, x20, #1
        add     x21, x0, x20
        LDG     w9, g_md_state
        cmp     w9, #S_SYN
        b.ne    3f
        bl      md_syn
        b       1b
3:      LDG     w9, g_md_acked
        cbnz    w9, 1b
        bl      md_send_req
        b       1b
.Lg_got:
        LDG     w1, g_md_snd_nxt
        mov     w0, #F_FIN | F_ACK
        mov     x2, #0
        mov     x3, #0
        bl      md_seg
        LDG     w9, g_md_snd_nxt
        add     w9, w9, #1
        STG     w9, g_md_snd_nxt
        mov     w9, #S_CLOSED
        STG     w9, g_md_state
        LDG     x0, g_md_buf
        LDG     x1, g_md_len
        bl      md_parse
        b       9f
.Lg_timeout:
        LDG     w9, g_md_state
        cmp     w9, #S_OPEN
        b.ne    .Lg_fail
.Lg_abort:
        LDG     w1, g_md_snd_nxt                // connected: tell the peer we have gone
        mov     w0, #F_RST | F_ACK
        mov     x2, #0
        mov     x3, #0
        bl      md_seg
.Lg_fail:
        LDG     x9, g_md_big
        cbz     x9, 4f
        mov     w9, #2                          // the answer does not fit
        STG     w9, g_md_why
4:      mov     w9, #S_CLOSED
        STG     w9, g_md_state
        mov     x0, #0
        mov     x1, #0
        mov     x2, #0
9:      LEAVE
        .ltorg

md_syn: LDG     w1, g_md_iss
        mov     w0, #F_SYN
        mov     x2, #0
        mov     x3, #0
        b       md_seg
md_send_req:
        LDG     w1, g_md_iss
        add     w1, w1, #1
        mov     w0, #F_PSH | F_ACK
        ADRL    x2, g_md_req
        LDG     x3, g_md_rlen
        b       md_seg
md_ack: LDG     w1, g_md_snd_nxt
        mov     w0, #F_ACK
        mov     x2, #0
        mov     x3, #0
        b       md_seg

// md_seg(w0 = flags, w1 = sequence number, x2 = data, x3 = length): one
// segment to the metadata service with the current acknowledgement and window
md_seg:
        ENTER
        mov     w19, w0
        mov     w20, w1
        mov     x21, x2
        mov     x22, x3
        ADRL    x23, g_net_tx
        add     x23, x23, #34                   // TCP header
        LDG     w9, g_md_lport
        strh    w9, [x23]
        LDG     w9, g_md_port
        strh    w9, [x23, #2]
        rev     w9, w20
        str     w9, [x23, #4]
        LDG     w9, g_md_rcv_nxt
        rev     w9, w9
        tst     w19, #F_ACK
        csel    w9, w9, wzr, ne
        str     w9, [x23, #8]
        mov     x24, #20
        tbz     w19, #1, 1f
        mov     x24, #24                        // SYN: MSS option, the card's MTU less 40
        LDG     x9, g_nic_mtu
        sub     w9, w9, #40
        rev16   w9, w9
        mov     w10, #0x0402
        orr     w9, w10, w9, lsl #16
        str     w9, [x23, #20]
1:      lsl     w9, w24, #2
        strb    w9, [x23, #12]
        strb    w19, [x23, #13]
        LDG     x9, g_md_len                    // window: room left in the buffer
        ldr     x10, =BUF_SIZE
        sub     x9, x10, x9
        mov     x10, #0xFFFF
        cmp     x9, x10
        csel    x9, x9, x10, lo
        rev16   w9, w9
        strh    w9, [x23, #14]
        str     wzr, [x23, #16]
        cbz     x22, 2f
        add     x0, x23, x24
        mov     x1, x21
        mov     x2, x22
        bl      k_memcpy
2:      add     x25, x24, x22                   // TCP length
        LDG     w26, g_net_ip
        LDG     w27, g_md_ip
        and     x2, x26, #0xFFFF                // pseudo header
        add     x2, x2, x26, lsr #16
        and     x9, x27, #0xFFFF
        add     x2, x2, x9
        add     x2, x2, x27, lsr #16
        add     x2, x2, #0x0600
        rev16   w9, w25
        and     x9, x9, #0xFFFF
        add     x2, x2, x9
        mov     x0, x23
        mov     x1, x25
        bl      inet_sum
        mvn     w0, w0
        strh    w0, [x23, #16]
        ADRL    x0, g_md_mac
        mov     w1, w27
        mov     w2, #6
        mov     x3, x25
        mov     w4, w26
        bl      ip_send
        LEAVE

// ----------------------------------------------------------------------------
// md_tcp_input(x0 = IP header, x1 = TCP header, x2 = TCP length): a segment
// from the metadata service to our port (net.s has checked the addresses)
// ----------------------------------------------------------------------------
        .type md_tcp_input, %function
md_tcp_input:
        ENTER
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        cmp     x21, #20
        b.lo    9f
        ldrb    w9, [x20, #12]
        lsr     w9, w9, #4
        lsl     w22, w9, #2                     // header length
        cmp     w22, #20
        b.lo    9f
        cmp     x22, x21
        b.hi    9f
        ldr     w9, [x19, #12]                  // checksum with the pseudo header
        ldr     w10, [x19, #16]
        and     x2, x9, #0xFFFF
        add     x2, x2, x9, lsr #16
        and     x11, x10, #0xFFFF
        add     x2, x2, x11
        add     x2, x2, x10, lsr #16
        add     x2, x2, #0x0600
        rev16   w11, w21
        and     x11, x11, #0xFFFF
        add     x2, x2, x11
        mov     x0, x20
        mov     x1, x21
        bl      inet_sum
        mov     w9, #0xFFFF
        cmp     w0, w9
        b.ne    9f
        ldrb    w23, [x20, #13]                 // flags
        ldr     w24, [x20, #4]
        rev     w24, w24                        // sequence number
        ldr     w25, [x20, #8]
        rev     w25, w25                        // acknowledgement
        add     x26, x20, x22                   // data
        sub     x27, x21, x22                   // its length
        LDG     w9, g_md_state
        tbz     w23, #2, 1f
        // RST: taken if it acknowledges our SYN, or is at the next sequence number
        cmp     w9, #S_SYN
        b.ne    15f
        tbz     w23, #4, 9f
        LDG     w10, g_md_iss
        add     w10, w10, #1
        cmp     w25, w10
        b.ne    9f
        b       16f
15:     cmp     w9, #S_OPEN
        b.ne    9f
        LDG     w10, g_md_rcv_nxt
        cmp     w24, w10
        b.ne    9f
16:     mov     w9, #S_FAIL
        STG     w9, g_md_state
        b       9f
1:      cmp     w9, #S_SYN
        b.ne    2f
        mov     w11, #F_SYN | F_ACK
        and     w10, w23, w11
        cmp     w10, w11
        b.ne    9f
        LDG     w10, g_md_iss
        add     w10, w10, #1
        cmp     w25, w10
        b.ne    9f
        add     w24, w24, #1
        STG     w24, g_md_rcv_nxt
        LDG     x11, g_md_rlen
        add     w11, w10, w11
        STG     w11, g_md_snd_nxt
        mov     w9, #S_OPEN
        STG     w9, g_md_state
        bl      md_send_req                     // acknowledges the SYN as well
        b       9f
2:      cmp     w9, #S_OPEN
        b.eq    3f
        cmp     w9, #S_DONE
        b.eq    3f
        cmp     w9, #S_CLOSED
        b.ne    9f
3:      tbz     w23, #1, 31f
        cmp     w9, #S_OPEN                     // SYN-ACK again: our request was lost
        b.ne    9f
        bl      md_send_req
        b       9f
31:     tbz     w23, #4, 32f
        LDG     w10, g_md_snd_nxt
        cmp     w25, w10
        b.ne    32f
        mov     w10, #1
        STG     w10, g_md_acked
32:     cbnz    x27, 33f
        tbz     w23, #0, 9f                     // a bare ACK: nothing to answer
33:     LDG     w10, g_md_rcv_nxt
        cmp     w24, w10
        b.ne    38f                             // not the next byte: say what we have
        cbz     x27, 35f
        cmp     w9, #S_OPEN
        b.ne    34f                             // after the answer: taken, not kept
        LDG     x11, g_md_len
        add     x12, x11, x27
        cmp     x12, #BUF_SIZE
        b.hi    .Lt_big
        LDG     x0, g_md_buf
        add     x0, x0, x11
        mov     x1, x26
        mov     x2, x27
        bl      k_memcpy
        LDG     x11, g_md_len
        add     x11, x11, x27
        STG     x11, g_md_len
34:     LDG     w10, g_md_rcv_nxt
        add     w10, w10, w27
        STG     w10, g_md_rcv_nxt
35:     tbz     w23, #0, 38f
        LDG     w10, g_md_rcv_nxt
        add     w10, w10, #1
        STG     w10, g_md_rcv_nxt
        LDG     w9, g_md_state
        cmp     w9, #S_OPEN
        b.ne    38f
        mov     w9, #S_DONE
        STG     w9, g_md_state
38:     bl      md_ack
        b       9f
.Lt_big:
        mov     w9, #1
        STG     x9, g_md_big
        mov     w9, #S_FAIL
        STG     w9, g_md_state
9:      LEAVE
        .size md_tcp_input, . - md_tcp_input

// ----------------------------------------------------------------------------
// md_head(x0 = answer, x1 = length) -> x0 = offset of the body (0 while the
// header is incomplete), x1 = Content-Length (-1 if none), x2 = 1 if chunked
// ----------------------------------------------------------------------------
md_head:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x21, #-1                        // Content-Length
        mov     x22, #0                         // chunked
        cmp     x1, #4
        b.lo    8f
        sub     x10, x1, #3                     // find CR LF CR LF
        mov     x9, #0
        ldr     w12, =0x0A0D0A0D
1:      cmp     x9, x10
        b.hs    8f
        ldr     w11, [x19, x9]
        cmp     w11, w12
        b.eq    2f
        add     x9, x9, #1
        b       1b
2:      add     x20, x9, #4                     // body offset
        add     x23, x19, x9                    // end of the header lines
        mov     x24, x19                        // each line: after its LF
3:      cmp     x24, x23
        b.hs    7f
        ldrb    w9, [x24], #1
        cmp     w9, #'\n'
        b.ne    3b
        mov     x0, x24
        ADRL    x1, s_h_len
        bl      hmatch
        cbz     x0, 4f
        bl      k_atou
        mov     x21, x0
        b       3b
4:      mov     x0, x24
        ADRL    x1, s_h_te
        bl      hmatch
        cbz     x0, 3b
        ADRL    x1, s_chunked
        bl      hmatch
        cmp     x0, #0
        cset    x22, ne
        b       3b
7:      mov     x0, x20
        b       9f
8:      mov     x0, #0
9:      mov     x1, x21
        mov     x2, x22
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// hmatch(x0 = text, x1 = lower-case word) -> x0 = what follows it, blanks
// skipped, or 0 if the text does not start with the word (letters in any case)
hmatch:
1:      ldrb    w10, [x1], #1
        cbz     w10, 2f
        ldrb    w9, [x0], #1
        sub     w11, w9, #'A'
        cmp     w11, #25
        add     w12, w9, #32
        csel    w9, w12, w9, ls
        cmp     w9, w10
        b.eq    1b
        mov     x0, #0
        ret
2:      ldrb    w9, [x0]
        cmp     w9, #' '
        b.eq    3f
        cmp     w9, #'\t'
        b.ne    4f
3:      add     x0, x0, #1
        b       2b
4:      ret

// md_parse(x0 = answer, x1 = length) -> x0 = status (0 if it is not a whole
// HTTP answer), x1 = body, x2 = its length (chunks joined in place)
md_parse:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        cmp     x20, #16
        b.lo    8f
        ADRL    x1, s_http1
        mov     x2, #7
        bl      k_memeq
        cbz     x0, 8f
        mov     x21, #0                         // status: three digits at 9
        mov     x9, #9
1:      ldrb    w10, [x19, x9]
        sub     w10, w10, #'0'
        cmp     w10, #9
        b.hi    8f
        mov     x11, #10
        madd    x21, x21, x11, x10
        add     x9, x9, #1
        cmp     x9, #12
        b.lo    1b
        mov     x0, x19
        mov     x1, x20
        bl      md_head
        cbz     x0, 8f
        add     x22, x19, x0                    // body
        sub     x20, x20, x0                    // bytes after the header
        cbz     x2, 2f
        mov     x0, x22
        mov     x1, x20
        bl      md_unchunk
        tbnz    x0, #63, 8f
        mov     x20, x0
        b       3f
2:      tbnz    x1, #63, 3f                     // no Content-Length: up to the FIN
        cmp     x20, x1
        b.lo    8f                              // cut short
        mov     x20, x1
3:      mov     x0, x21
        mov     x1, x22
        mov     x2, x20
        b       9f
8:      mov     x0, #0
        mov     x1, #0
        mov     x2, #0
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// md_unchunk(x0 = chunked body, x1 = length) -> x0 = length of the data,
// joined in place, or -1 if malformed
md_unchunk:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0                         // source
        add     x20, x0, x1                     // end
        mov     x21, x0                         // destination
        mov     x22, x0                         // start
1:      mov     x9, #0                          // chunk size, hex
        mov     x10, #0                         // digits
2:      cmp     x19, x20
        b.hs    8f
        ldrb    w11, [x19]
        sub     w12, w11, #'0'
        cmp     w12, #9
        b.ls    3f
        orr     w11, w11, #0x20
        sub     w12, w11, #'a'
        cmp     w12, #5
        b.hi    4f
        add     w12, w12, #10
3:      add     x9, x12, x9, lsl #4
        add     x19, x19, #1
        add     x10, x10, #1
        cmp     x9, #BUF_SIZE
        b.hi    8f
        b       2b
4:      cbz     x10, 8f
5:      cmp     x19, x20                        // extensions, CR LF
        b.hs    8f
        ldrb    w11, [x19], #1
        cmp     w11, #'\n'
        b.ne    5b
        cbz     x9, 7f                          // last chunk
        sub     x10, x20, x19
        cmp     x10, x9
        b.lo    8f
        add     x10, x9, #2
        sub     x11, x20, x19
        cmp     x11, x10
        b.lo    8f
        add     x10, x19, x9
        ldrh    w11, [x10]
        mov     w12, #0x0A0D
        cmp     w11, w12
        b.ne    8f
        mov     x0, x21
        mov     x1, x19
        mov     x2, x9
        add     x19, x10, #2
        bl      k_memcpy                        // destination never passes the source
        mov     x21, x0
        b       1b
7:      sub     x0, x21, x22
        b       9f
8:      mov     x0, #-1
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// md_b64(x0 = base64 text, x1 = length) -> x0 = bytes decoded in place, or
// -1 if a byte is neither base64 nor a blank. Stops at the first '='.
md_b64:
        mov     x9, x0                          // source
        add     x10, x0, x1                     // end
        mov     x11, x0                         // destination
        mov     w12, #0                         // bits
        mov     w13, #0                         // how many
1:      cmp     x9, x10
        b.hs    7f
        ldrb    w14, [x9], #1
        cmp     w14, #' '
        b.eq    1b
        cmp     w14, #'\r'
        b.eq    1b
        cmp     w14, #'\n'
        b.eq    1b
        cmp     w14, #'\t'
        b.eq    1b
        cmp     w14, #'='
        b.eq    7f
        sub     w15, w14, #'A'
        cmp     w15, #25
        b.ls    2f
        sub     w15, w14, #'a'
        cmp     w15, #25
        add     w15, w15, #26
        b.ls    2f
        sub     w15, w14, #'0'
        cmp     w15, #9
        add     w15, w15, #52
        b.ls    2f
        mov     w15, #62
        cmp     w14, #'+'
        b.eq    2f
        mov     w15, #63
        cmp     w14, #'/'
        b.ne    8f
2:      orr     w12, w15, w12, lsl #6
        add     w13, w13, #6
        cmp     w13, #8
        b.lo    1b
        sub     w13, w13, #8
        lsr     w14, w12, w13
        strb    w14, [x11], #1
        b       1b
7:      sub     x0, x11, x0
        ret
8:      mov     x0, #-1
        ret

// md_allow(x0 = user data, x1 = length): the last line that starts with
// TIE_ALLOW_UNPROTECTED_MEMORY= sets g_allow_unprot (main.s) to 1 if its value,
// trailing CR and blanks aside, is "1", else 2; no such line leaves it 0.
md_allow:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0                         // line start
        add     x20, x0, x1                     // end
1:      cmp     x19, x20
        b.hs    9f
        mov     x21, x19                        // line end
2:      cmp     x21, x20
        b.hs    3f
        ldrb    w9, [x21]
        cmp     w9, #'\n'
        b.eq    3f
        add     x21, x21, #1
        b       2b
3:      sub     x9, x21, x19
        cmp     x9, #ALLOW_LEN
        b.lo    8f
        mov     x0, x19
        ADRL    x1, s_allow
        mov     x2, #ALLOW_LEN
        bl      k_memeq
        cbz     x0, 8f
        mov     x9, x21                         // trailing CR and blanks are not the value's
4:      add     x10, x19, #ALLOW_LEN
        cmp     x9, x10
        b.ls    5f
        ldrb    w10, [x9, #-1]
        cmp     w10, #'\r'
        b.eq    41f
        cmp     w10, #' '
        b.eq    41f
        cmp     w10, #'\t'
        b.ne    5f
41:     sub     x9, x9, #1
        b       4b
5:      mov     x22, #2
        add     x10, x19, #ALLOW_LEN
        sub     x11, x9, x10
        cmp     x11, #1
        b.ne    6f
        ldrb    w11, [x10]
        cmp     w11, #'1'
        b.ne    6f
        mov     x22, #1
6:      STG     x22, g_allow_unprot
8:      add     x19, x21, #1
        b       1b
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// md_line(x0 = user data, x1 = length, x2 = key, x3 = its length) -> x0 =
// the value of the last line that starts with the key, x1 = its length
// (trailing CR and blanks aside); x0 = 0 if no line does.
md_line:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x19, x0                         // line start
        add     x20, x0, x1                     // end
        mov     x23, x2
        mov     x24, x3
        mov     x22, #0                         // value
        mov     x25, #0                         // its length
1:      cmp     x19, x20
        b.hs    9f
        mov     x21, x19                        // line end
2:      cmp     x21, x20
        b.hs    3f
        ldrb    w9, [x21]
        cmp     w9, #'\n'
        b.eq    3f
        add     x21, x21, #1
        b       2b
3:      sub     x9, x21, x19
        cmp     x9, x24
        b.lo    8f
        mov     x0, x19
        mov     x1, x23
        mov     x2, x24
        bl      k_memeq
        cbz     x0, 8f
        add     x10, x19, x24
        mov     x9, x21
4:      cmp     x9, x10
        b.ls    5f
        ldrb    w11, [x9, #-1]
        cmp     w11, #'\r'
        b.eq    41f
        cmp     w11, #' '
        b.eq    41f
        cmp     w11, #'\t'
        b.ne    5f
41:     sub     x9, x9, #1
        b       4b
5:      mov     x22, x10
        sub     x25, x9, x10
8:      add     x19, x21, #1
        b       1b
9:      mov     x0, x22
        mov     x1, x25
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x25, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret

// md_tcp(x0 = user data, x1 = length): TIE_TCP_PEER_CONNS= sets g_md_tcp_cap
// (N, or -1 if not 1 to 32), TIE_ALLOW_UNPROTECTED_TCP= sets g_md_tcp_off
// (1 if "1", else 2); the last such line of each counts, none leaves 0
// (tcp.s, tcp_cap_note).
md_tcp:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        ADRL    x2, s_tcp_cap
        mov     x3, #19
        bl      md_line
        cbz     x0, 1f
        bl      tcp_cap_parse
        STG     x0, g_md_tcp_cap
1:      mov     x0, x19
        mov     x1, x20
        ADRL    x2, s_tcp_off
        mov     x3, #26
        bl      md_line
        cbz     x0, 9f
        mov     x9, #2
        cmp     x1, #1
        b.ne    2f
        ldrb    w10, [x0]
        cmp     w10, #'1'
        b.ne    2f
        mov     x9, #1
2:      STG     x9, g_md_tcp_off
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// md_userdata(x0 = user data, x1 = length) -> x0 = 0 if no line starts with
// TIE_TOKEN=, 1 if the last such line holds a usable token (now in
// g_md_token), 2 if it does not (g_md_token is empty)
md_userdata:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0                         // line start
        add     x20, x0, x1                     // end
        mov     x21, #0                         // value
        mov     x22, #0                         // its length
        mov     x24, #0                         // found
1:      cmp     x19, x20
        b.hs    5f
        mov     x23, x19                        // line end
2:      cmp     x23, x20
        b.hs    3f
        ldrb    w9, [x23]
        cmp     w9, #'\n'
        b.eq    3f
        add     x23, x23, #1
        b       2b
3:      sub     x9, x23, x19
        cmp     x9, #10
        b.lo    4f
        mov     x0, x19
        ADRL    x1, s_key
        mov     x2, #10
        bl      k_memeq
        cbz     x0, 4f
        mov     x24, #1
        add     x21, x19, #10
        mov     x9, x23                         // trailing CR and blanks are not the token's
31:     cmp     x9, x21
        b.ls    32f
        ldrb    w10, [x9, #-1]
        cmp     w10, #'\r'
        b.eq    33f
        cmp     w10, #' '
        b.eq    33f
        cmp     w10, #'\t'
        b.ne    32f
33:     sub     x9, x9, #1
        b       31b
32:     sub     x22, x9, x21
4:      add     x19, x23, #1
        b       1b
5:      mov     x0, #0
        cbz     x24, 9f
        ADRL    x23, g_md_token
        strb    wzr, [x23]
        mov     x0, #2
        cbz     x22, 9f
        cmp     x22, #TOKEN_MAX
        b.hi    9f
        mov     x9, #0
6:      ldrb    w10, [x21, x9]
        sub     w10, w10, #0x21
        cmp     w10, #0x7E - 0x21
        b.hi    9f
        add     x9, x9, #1
        cmp     x9, x22
        b.lo    6b
        mov     x0, x23
        mov     x1, x21
        mov     x2, x22
        bl      k_memcpy
        strb    wzr, [x0]
        mov     x0, #1
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

        .section .rodata
s_auto:         .asciz "auto"
s_off:          .asciz "off"
s_aws:          .asciz "aws"
s_azure:        .asciz "azure"
s_gcp:          .asciz "gcp"
s_n_ena:        .asciz "ena"
s_n_netvsc:     .asciz "netvsc"
s_n_gvnic:      .asciz "gvnic"
s_empty:        .byte 0
s_c_none:       .asciz "?"
s_c_aws:        .asciz "AWS"
s_c_azure:      .asciz "Azure"
s_c_gcp:        .asciz "Google Cloud"
s_w_none:       .asciz "no HTTP answer"
s_w_status:     .asciz "HTTP status "
s_w_big:        .asciz "answer larger than 256 KiB"
s_w_b64:        .asciz "user data not base64"
s_w_arp:        .asciz "no ARP answer from the next hop"
s_key:          .ascii "TIE_TOKEN="
s_allow:        .ascii "TIE_ALLOW_UNPROTECTED_MEMORY="
s_tcp_cap:      .ascii "TIE_TCP_PEER_CONNS="
s_tcp_off:      .ascii "TIE_ALLOW_UNPROTECTED_TCP="
s_http1:        .ascii "HTTP/1."
s_h_len:        .asciz "content-length:"
s_h_te:         .asciz "transfer-encoding:"
s_chunked:      .asciz "chunked"
s_crlf:         .asciz "\r\n"
s_close:        .asciz "Connection: close\r\n\r\n"
s_aws_put:      .ascii "PUT /latest/api/token HTTP/1.1\r\nHost: 169.254.169.254\r\n"
                .ascii "X-aws-ec2-metadata-token-ttl-seconds: 60\r\nContent-Length: 0\r\n"
                .asciz "Connection: close\r\n\r\n"
s_aws_get:      .asciz "GET /latest/user-data HTTP/1.1\r\nHost: 169.254.169.254\r\n"
s_aws_hdr:      .asciz "X-aws-ec2-metadata-token: "
s_az_get:       .ascii "GET /metadata/instance/compute/userData?api-version=2021-01-01&format=text HTTP/1.1\r\n"
                .asciz "Host: 169.254.169.254\r\nMetadata: true\r\nConnection: close\r\n\r\n"
s_gcp_get:      .ascii "GET /computeMetadata/v1/instance/attributes/user-data HTTP/1.1\r\n"
                .asciz "Host: metadata.google.internal\r\nMetadata-Flavor: Google\r\nConnection: close\r\n\r\n"
        .balign 8
cloud_text:     .quad s_c_none, s_c_aws, s_c_azure, s_c_gcp
why_text:       .quad s_w_none, s_w_status, s_w_big, s_w_b64, s_w_arp

        .bss
        .balign 8
g_md_cloud:     .quad 0
        .global g_md_tcp_cap, g_md_tcp_off
g_md_tcp_cap:   .quad 0                         // TIE_TCP_PEER_CONNS (md_tcp)
g_md_tcp_off:   .quad 0                         // TIE_ALLOW_UNPROTECTED_TCP (md_tcp)
g_md_ip:        .quad 0                         // raw, as net.s keeps addresses
g_md_port:      .quad 0                         // network order
g_md_lport:     .quad 0                         // our port, network order; 0: none
g_md_arp_ip:    .quad 0                         // asked for by ARP, 0 when not asking
g_md_mac_ok:    .quad 0
g_md_mac:       .quad 0
g_md_state:     .quad 0
g_md_iss:       .quad 0
g_md_snd_nxt:   .quad 0
g_md_rcv_nxt:   .quad 0
g_md_acked:     .quad 0                         // the request is acknowledged
g_md_buf:       .quad 0                         // BUF_SIZE bytes for the answer
g_md_len:       .quad 0
g_md_big:       .quad 0
g_md_why:       .quad 0                         // index into why_text
g_md_status:    .quad 0                         // last HTTP status that was not used
g_md_v1:        .quad 0                         // AWS: user data asked without a session
g_md_rlen:      .quad 0
g_md_req:       .skip REQ_MAX
g_md_sess:      .skip SESS_MAX + 8              // AWS session token
g_md_token:     .skip TOKEN_MAX + 8
