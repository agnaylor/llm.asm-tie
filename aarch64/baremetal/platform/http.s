// ============================================================================
// http.s -- HTTP/1.1 server on tcp.s: one request per connection
// ("Connection: close"), bodies by Content-Length, "Expect: 100-continue"
// answered. Routes:
//
//   GET  /healthz              "ok"
//   GET  /readyz               "ready" ("ready; no memory protection: WHAT" when
//                              serving without memory protection, main.s;
//                              "; tcp per-peer cap off" when that is off), and
//                              X-TIE-TCP-Peer-Cap: N or off (tcp.s)
//   GET  /v1/models            the one model
//   POST /v1/chat/completions  api.s (JSON or server-sent events)
//   GET  /v1/internal/boot     boot timings and memory use (boot.s)
//   GET  /v1/internal/power    the stop signal source and the request, if any
//   GET  /v1/internal/power/event   answered when a stop or reboot is requested
//   POST /v1/internal/poweroff, /v1/internal/reboot   (only with a token)
//
// With a token (TIE_TOKEN in the cloud's user data or token= in LLM.CFG,
// metadata.s) every /v1/ request needs "Authorization: Bearer".
// One loop on the boot core: the card, every connection whose request has
// arrived (answered at once, or a chat request becomes a job, api.s), the jobs
// (answers out to TCP as the clients take them, never waiting for one), and one
// step of the engine, whose slots run up to slots= chat requests together.
// Requests beyond the slots wait in their connections (up to queue=, then
// 503); up to TCP_MAX_CONN connections, further SYNs get SYN cookies (tcp.s).
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    H_STATE,        T_APP + 0       // 1 = "100 Continue" sent, 2 = waits
                                                // for the power event
        .equ    H_START,        T_APP + 8       // when this connection was first looked at (ns)
        .equ    MAX_WAITERS,    2
        .equ    HDR_MAX,        16384
        .equ    READ_TIMEOUT_S, 30
        .equ    DRAIN_MS,       500
        .equ    RESP_SIZE,      4 * 1048576
        .equ    CONTENT_SIZE,   524288
        .equ    UTF_SIZE,       3 * CONTENT_SIZE + 64

        .text
        .global http_serve, http_reply, http_error
        .global ob_reset, ob_s, ob_m, ob_c, ob_u, ob_json, utf8_push
        .global g_ob, g_resp, g_content, g_content_len, g_utf, g_utf_len
        .global g_http_method, g_http_path

        .type http_serve, %function
http_serve:
        ENTER
        ADRL    x19, g_cfg
        ldr     x0, [x19, #CFG_PORT]
        bl      cfg_num
        mov     x20, x0
        rev16   w9, w20
        and     w9, w9, #0xFFFF
        STG     w9, g_tcp_port
        mov     x0, #RESP_SIZE                  // scratch of the answer writers; each
        bl      plat_alloc                      // job has its own text and answer buffers
        STG     x0, g_resp
        mov     x21, x0
        ldr     x0, =UTF_SIZE
        bl      plat_alloc
        STG     x0, g_utf
        cbz     x0, 8f
        cbz     x21, 8f
        bl      api_init
        ldr     x0, [x19, #CFG_TOKEN]           // the token, which an attacker does not
        cbz     x0, 0f                          // have, into the ISN and cookie keys
        bl      k_strlen
        mov     x1, x0
        ldr     x0, [x19, #CFG_TOKEN]
        bl      net_key_mix
0:      KPUTS   "http: listening on "
        LDG     w0, g_net_ip
        bl      net_put_ip
        KPUTS   ":"
        mov     x0, x20
        bl      kputu
        ldr     x9, [x19, #CFG_TOKEN]
        cbz     x9, 1f
        KPUTS   " (bearer token required)"
        ldr     x9, [x19, #CFG_TOKEN]
        ldrb    w9, [x9]
        cbnz    w9, 1f
        KPUTS   "\nhttp: the token is empty: every /v1/ request is refused"
1:      KPUTS   "\n"
        mov     w0, #BOOT_LISTEN
        bl      boot_mark
        mov     w0, #0
        bl      boot_print
        // ---- the loop: the card, new requests, jobs, one engine step ----
2:      bl      net_poll
        bl      power_poll
        cbnz    x0, .Lhs_stop
        ADRL    x23, g_tcbs
        mov     x24, #0
3:      ldr     w9, [x23, #T_STATE]
        cmp     w9, #TS_OPEN
        b.ne    4f
        ldr     w9, [x23, #T_FLAGS]
        tbnz    w9, #5, 4f                      // already answered
        mov     x0, x23
        bl      api_has_job                     // its request is a job already
        cbnz    x0, 4f
        mov     x0, x23
        bl      http_conn
4:      add     x23, x23, #T_SIZE
        add     x24, x24, #1
        cmp     x24, #TCP_MAX_CONN
        b.lo    3b
        bl      api_tick
        bl      api_sched
        bl      engine_step
        b       2b
        // ---- stop requested: drop what has no answer yet, let running
        // requests go on for stop_ms, then cut them and send what they have,
        // let the answered connections finish closing (DRAIN_MS at most),
        // power off ----
.Lhs_stop:
        bl      api_stop
        ADRL    x23, g_tcbs
        mov     x24, #0
5:      ldr     w9, [x23, #T_STATE]
        cbz     w9, 6f
        ldr     w10, [x23, #T_FLAGS]
        tbnz    w10, #5, 6f
        mov     x0, x23
        bl      api_has_job                     // running or sending: goes on
        cbnz    x0, 6f
        ldr     w9, [x23, #T_STATE]
        cmp     w9, #TS_OPEN
        b.ne    51f
        ldr     x9, [x23, #H_STATE]
        cmp     x9, #2
        b.ne    51f
        mov     x19, x23                        // a waiter: tell it what happens
        ADRL    x0, g_http_method
        ADRL    x1, s_get
        mov     x2, #4
        bl      k_memcpy
        ADRL    x0, g_http_path
        ADRL    x1, s_p_event
        mov     x2, #(s_p_event_end - s_p_event)
        bl      k_memcpy
        bl      ob_reset
        bl      power_json
        ADRL    x0, s_nl
        bl      ob_s
        mov     w0, #200
        ADRL    x1, s_ct_json
        mov     x2, #0
        bl      http_reply
        mov     x0, x19
        bl      tcp_close
        b       6f
51:     mov     x0, x23
        bl      tcp_abort
6:      add     x23, x23, #T_SIZE
        add     x24, x24, #1
        cmp     x24, #TCP_MAX_CONN
        b.lo    5b
60:     bl      net_poll                        // running requests: on for stop_ms,
        bl      api_tick                        // then cut ("length"); answers out
        LDG     x9, g_power_cut
        cbnz    x9, 61f
        bl      power_expired
        cbz     x0, 61f
        mov     x9, #1
        STG     x9, g_power_cut
        bl      api_cancel_all
61:     bl      engine_step
        bl      api_active
        cbz     x0, 62f
        bl      power_late                      // a send that still waits 1 s later
        cbz     x0, 60b
        bl      api_abort_all
62:     bl      plat_clock_ns
        mov     x25, x0
7:      bl      net_poll
        ADRL    x23, g_tcbs
        mov     x24, #0
        mov     w26, #0
71:     ldr     w9, [x23, #T_STATE]
        orr     w26, w26, w9
        add     x23, x23, #T_SIZE
        add     x24, x24, #1
        cmp     x24, #TCP_MAX_CONN
        b.lo    71b
        cbz     w26, 72f
        bl      plat_clock_ns
        sub     x0, x0, x25
        ldr     x9, =DRAIN_MS * 1000000
        cmp     x0, x9
        b.lo    7b
72:     bl      power_off
8:      ADRL    x0, s_no_mem
        bl      plat_fatal
        .size http_serve, . - http_serve
        .ltorg

// ----------------------------------------------------------------------------
// http_conn(x0 = tcb): answer the request if it has arrived completely.
// x19 = tcb, x20 = request, x21 = bytes received, x22 = header length,
// x23 = Content-Length, x24 = Authorization value or 0, x25 = flags
// (bit 0 Expect: 100-continue, bit 1 Transfer-Encoding), x26 = path, x27 = body
// ----------------------------------------------------------------------------
        .type http_conn, %function
http_conn:
        ENTER
        mov     x19, x0
        ldr     w9, [x19, #T_FLAGS]
        tbnz    w9, #4, .Lhc_close              // reset by the peer
        ldr     x10, [x19, #H_STATE]
        cmp     x10, #2
        b.ne    1f
        tbnz    w9, #0, .Lhc_close              // a waiter that went away
        b       .Lhc_ret
1:      ldr     x9, [x19, #H_START]             // the request has READ_TIMEOUT_S from the
        cbnz    x9, 1f                          // first look, however slowly it trickles in
        bl      plat_clock_ns
        str     x0, [x19, #H_START]
1:      ldr     x20, [x19, #T_RX]
        ldr     x21, [x19, #T_RX_LEN]
        // end of the header block
        mov     x22, #0
        mov     x10, #HDR_MAX
        cmp     x21, x10
        csel    x10, x21, x10, lo
        cmp     x10, #4
        b.lo    .Lhc_wait
        sub     x10, x10, #3
        ldr     w11, =0x0A0D0A0D
1:      cmp     x22, x10
        b.hs    2f
        ldr     w12, [x20, x22]
        cmp     w12, w11
        b.eq    3f
        add     x22, x22, #1
        b       1b
2:      cmp     x21, #HDR_MAX
        b.lo    .Lhc_wait
        mov     w0, #431
        b       .Lhc_bad
3:      add     x22, x22, #4                    // header length
        // request line: METHOD SP PATH[?query] SP HTTP/1.x
        ADRL    x9, g_http_method
        mov     x10, #0
4:      ldrb    w11, [x20, x10]
        cmp     w11, #' '
        b.eq    5f
        cmp     x10, #7
        b.hs    .Lhc_400
        sub     w12, w11, #'A'                  // capital letters only: the method and
        cmp     w12, #25                        // the path are printed on the console
        b.hi    .Lhc_400
        strb    w11, [x9, x10]
        add     x10, x10, #1
        b       4b
5:      strb    wzr, [x9, x10]
        add     x10, x10, #1
        ADRL    x26, g_http_path
        mov     x12, #0
6:      ldrb    w11, [x20, x10]
        cmp     w11, #' '
        b.eq    7f
        cmp     w11, #'?'
        b.eq    7f
        sub     w13, w11, #0x21                 // printable ASCII only (a CR, a control
        cmp     w13, #0x7E - 0x21               // character or a byte over 0x7E: 400)
        b.hi    .Lhc_400
        cmp     x12, #63
        b.hs    7f
        strb    w11, [x26, x12]
        add     x12, x12, #1
        add     x10, x10, #1
        b       6b
7:      strb    wzr, [x26, x12]
        // header lines
        mov     x23, #0
        mov     x24, #0
        mov     x25, #0
        mov     x10, #0
8:      ldrb    w11, [x20, x10]                 // to the end of the current line
        add     x10, x10, #1
        cmp     w11, #'\n'
        b.ne    8b
        add     x11, x10, #2
        cmp     x11, x22
        b.hs    .Lhc_headers_done               // the empty line
        add     x28, x20, x10                   // header line
        mov     x0, x28
        ADRL    x1, s_h_len
        bl      hdr_match
        cbz     x0, 9f
        bl      k_atou
        mov     x23, x0
        b       12f
9:      mov     x0, x28
        ADRL    x1, s_h_expect
        bl      hdr_match
        cbz     x0, 10f
        orr     x25, x25, #1
        b       12f
10:     mov     x0, x28
        ADRL    x1, s_h_auth
        bl      hdr_match
        cbz     x0, 11f
        mov     x24, x0
        b       12f
11:     mov     x0, x28
        ADRL    x1, s_h_te
        bl      hdr_match
        cbz     x0, 12f
        orr     x25, x25, #2
12:     sub     x10, x28, x20
        b       8b
.Lhc_headers_done:
        tbnz    x25, #1, .Lhc_400               // chunked bodies: not supported
        mov     x9, #TCP_RX_SIZE
        sub     x9, x9, x22
        cmp     x23, x9
        b.ls    13f
        mov     w0, #413
        b       .Lhc_bad
13:     add     x9, x22, x23
        cmp     x21, x9
        b.hs    .Lhc_have
        // body still on its way
        tbz     x25, #0, .Lhc_wait
        ldr     x9, [x19, #H_STATE]
        cbnz    x9, .Lhc_wait
        mov     x9, #1
        str     x9, [x19, #H_STATE]
        mov     x0, x19
        ADRL    x1, s_continue
        mov     x2, #25
        bl      tcp_write
        b       .Lhc_ret
.Lhc_wait:
        ldr     w9, [x19, #T_FLAGS]
        tbnz    w9, #0, .Lhc_close              // peer closed before finishing
        bl      plat_clock_ns
        ldr     x9, [x19, #H_START]
        sub     x0, x0, x9
        ldr     x9, =READ_TIMEOUT_S * 1000000000
        cmp     x0, x9
        b.lo    .Lhc_ret
        mov     x0, x19
        bl      tcp_abort
        b       .Lhc_ret

.Lhc_have:
        add     x27, x20, x22                   // body
        // ---- routes ----
        mov     x0, x26
        ADRL    x1, s_p_health
        bl      k_streq
        cbz     x0, 14f
        ADRL    x28, s_ok
        b       .Lhc_text
14:     mov     x0, x26
        ADRL    x1, s_p_ready
        bl      k_streq
        cbz     x0, 15f
        bl      is_get
        cbz     x0, .Lhc_405get
        bl      ob_reset
        ADRL    x0, s_ready_w
        bl      ob_s
        LDG     x28, g_unprot                   // serving without memory protection (main.s)
        cbz     x28, 141f
        ADRL    x0, s_unprot
        bl      ob_s
        mov     x0, x28
        bl      ob_s
141:    LDG     x9, g_tcp_cap_off               // no TCP per-peer cap (tcp.s)
        cbz     x9, 142f
        ADRL    x0, s_tcp_off_txt
        bl      ob_s
142:    ADRL    x0, s_nl_txt
        bl      ob_s
        mov     w0, #200
        ADRL    x1, s_ct_text
        ADRL    x2, g_tcp_hdr                   // X-TIE-TCP-Peer-Cap: N or off
        bl      http_reply
        b       .Lhc_close
.Lhc_text:
        bl      is_get
        cbz     x0, .Lhc_405get
        bl      ob_reset
        mov     x0, x28
        bl      ob_s
        mov     w0, #200
        ADRL    x1, s_ct_text
        mov     x2, #0
        bl      http_reply
        b       .Lhc_close
15:     // everything else is under /v1/ and may need the token
        ldr     w9, [x26]
        ldr     w10, =0x2F31762F                // "/v1/"
        cmp     w9, w10
        b.ne    .Lhc_404
        bl      check_token
        cbnz    x0, 16f
        bl      ob_reset
        mov     w0, #401
        ADRL    x1, s_t_invalid
        ADRL    x2, s_c_key
        mov     x3, #0
        ADRL    x4, s_m_key
        bl      http_error
        b       .Lhc_close
16:     mov     x0, x26
        ADRL    x1, s_p_models
        bl      k_streq
        cbz     x0, 17f
        bl      is_get
        cbz     x0, .Lhc_405get
        bl      ob_reset
        ADRL    x0, s_models_a
        bl      ob_s
        ADRL    x9, g_engine_info               // the context, as the Go server reports it
        ldr     x0, [x9, #EI_CTX]
        bl      ob_u
        ADRL    x0, s_models_a2
        bl      ob_s
        bl      plat_unix_time
        bl      ob_u
        ADRL    x0, s_models_b
        bl      ob_s
        ADRL    x9, g_engine_info
        ldr     x0, [x9, #EI_NAME]
        mov     x28, x0
        bl      k_strlen
        mov     x1, x0
        mov     x0, x28
        bl      ob_json
        ADRL    x0, s_models_b2
        bl      ob_s
        ADRL    x9, g_engine_info
        ldr     x0, [x9, #EI_CTX]
        bl      ob_u
        ADRL    x0, s_models_c
        bl      ob_s
        mov     w0, #200
        ADRL    x1, s_ct_json
        mov     x2, #0
        bl      http_reply
        b       .Lhc_close
17:     mov     x0, x26
        ADRL    x1, s_p_boot
        bl      k_streq
        cbz     x0, 171f
        bl      is_get
        cbz     x0, .Lhc_405get
        bl      ob_reset
        bl      boot_json
        mov     w0, #200
        ADRL    x1, s_ct_json
        mov     x2, #0
        bl      http_reply
        b       .Lhc_close
171:    mov     x0, x26
        ADRL    x1, s_p_power
        bl      k_streq
        cbz     x0, 1711f
        bl      is_get
        cbz     x0, .Lhc_405get
        bl      ob_reset
        bl      power_json
        ADRL    x0, s_nl
        bl      ob_s
        mov     w0, #200
        ADRL    x1, s_ct_json
        mov     x2, #0
        bl      http_reply
        b       .Lhc_close
1711:   mov     x0, x26
        ADRL    x1, s_p_event
        bl      k_streq
        cbz     x0, 1713f
        bl      is_get
        cbz     x0, .Lhc_405get
        ADRL    x9, g_tcbs                      // a few connections may wait
        mov     x10, #0
        mov     x11, #0
1712:   ldr     w12, [x9, #T_STATE]
        cmp     w12, #TS_OPEN
        b.ne    1714f
        ldr     x12, [x9, #H_STATE]
        cmp     x12, #2
        cinc    x11, x11, eq
1714:   add     x9, x9, #T_SIZE
        add     x10, x10, #1
        cmp     x10, #TCP_MAX_CONN
        b.lo    1712b
        cmp     x11, #MAX_WAITERS
        b.hs    1715f
        mov     x9, #2
        str     x9, [x19, #H_STATE]
        b       .Lhc_ret
1715:   bl      ob_reset
        mov     w0, #503
        ADRL    x1, s_t_invalid
        ADRL    x2, s_c_busy
        mov     x3, #0
        ADRL    x4, s_m_waiters
        bl      http_error
        b       .Lhc_close
1713:   mov     x28, #0
        mov     x0, x26
        ADRL    x1, s_p_off
        bl      k_streq
        cbnz    x0, 1716f
        mov     x28, #1
        mov     x0, x26
        ADRL    x1, s_p_reboot
        bl      k_streq
        cbz     x0, 173f
1716:   ADRL    x0, g_http_method
        ADRL    x1, s_post
        bl      k_streq
        cbnz    x0, 172f
        bl      ob_reset
        mov     w0, #405
        ADRL    x1, s_t_invalid
        ADRL    x2, s_c_method
        mov     x3, #0
        ADRL    x4, s_m_post
        bl      http_error
        b       .Lhc_close
172:    ADRL    x9, g_cfg                       // never open to everyone
        ldr     x9, [x9, #CFG_TOKEN]
        cbnz    x9, 1721f
        bl      ob_reset
        mov     w0, #403
        ADRL    x1, s_t_invalid
        ADRL    x2, s_c_forbidden
        mov     x3, #0
        ADRL    x4, s_m_off
        bl      http_error
        b       .Lhc_close
1721:   bl      ob_reset
        ADRL    x0, s_off
        ADRL    x1, s_reboot
        cmp     x28, #0
        csel    x0, x0, x1, eq
        bl      ob_s
        mov     w0, #200
        ADRL    x1, s_ct_json
        mov     x2, #0
        bl      http_reply
        mov     x0, x28
        bl      power_request
        b       .Lhc_close
173:    mov     x0, x26
        ADRL    x1, s_p_chat
        bl      k_streq
        cbz     x0, .Lhc_404
        ADRL    x0, g_http_method
        ADRL    x1, s_post
        bl      k_streq
        cbnz    x0, 18f
        bl      ob_reset
        mov     w0, #405
        ADRL    x1, s_t_invalid
        ADRL    x2, s_c_method
        mov     x3, #0
        ADRL    x4, s_m_post
        bl      http_error
        b       .Lhc_close
18:     mov     w0, #BOOT_FIRST_REQ
        bl      boot_mark
        mov     x0, x19
        mov     x1, x27
        mov     x2, x23
        bl      api_chat                        // a job now, or answered (refused)
        mov     x0, x19
        bl      api_has_job
        cbz     x0, .Lhc_close
        b       .Lhc_ret
.Lhc_405get:
        bl      ob_reset
        mov     w0, #405
        ADRL    x1, s_t_invalid
        ADRL    x2, s_c_method
        mov     x3, #0
        ADRL    x4, s_m_get
        bl      http_error
        b       .Lhc_close
.Lhc_404:
        bl      ob_reset
        mov     w0, #404
        ADRL    x1, s_t_invalid
        ADRL    x2, s_c_notfound
        mov     x3, #0
        ADRL    x4, s_m_notfound
        bl      http_error
        b       .Lhc_close
.Lhc_400:
        mov     w0, #400
.Lhc_bad:                                       // w0 = status, before any routing
        mov     w28, w0
        ADRL    x9, g_http_method
        strb    wzr, [x9]
        ADRL    x9, g_http_path
        strb    wzr, [x9]
        bl      ob_reset
        mov     w0, w28
        ADRL    x1, s_t_invalid
        ADRL    x2, s_c_badreq
        mov     x3, #0
        ADRL    x4, s_m_badreq
        bl      http_error
.Lhc_close:
        mov     x0, x19
        bl      tcp_close
.Lhc_ret:
        LEAVE

is_get: stp     x29, x30, [sp, #-16]!
        ADRL    x0, g_http_method
        ADRL    x1, s_get
        bl      k_streq
        ldp     x29, x30, [sp], #16
        ret

// check_token() -> 1 if no token is configured or the Authorization header
// (x24) carries it. The comparison does not stop at the first difference.
// An empty token= value matches no request.
check_token:
        ADRL    x9, g_cfg
        ldr     x9, [x9, #CFG_TOKEN]
        mov     x0, #1
        cbz     x9, 9f
        mov     x0, #0
        ldrb    w10, [x9]                       // "token=" with nothing after it: nobody
        cbz     w10, 9f                         // holds that token
        cbz     x24, 9f
        ldr     w10, [x24]
        ldr     w11, =0x72616542                // "Bear"
        cmp     w10, w11
        b.ne    9f
        ldrh    w10, [x24, #4]
        mov     w11, #0x7265                    // "er"
        cmp     w10, w11
        b.ne    9f
        ldrb    w10, [x24, #6]
        cmp     w10, #' '
        b.ne    9f
        add     x10, x24, #7
        mov     w13, #0                         // difference bits
1:      ldrb    w11, [x9], #1
        ldrb    w12, [x10]
        cmp     w12, #'\r'
        csel    w12, wzr, w12, eq               // header value ends at CR
        cbz     w12, 2f
        add     x10, x10, #1
2:      eor     w14, w11, w12
        orr     w13, w13, w14
        cbnz    w11, 1b
        cmp     w13, #0
        cset    x0, eq
9:      ret
        .ltorg
        .size http_conn, . - http_conn

// hdr_match(x0 = header line, x1 = lower-case name with ':') -> x0 = value
// (leading blanks skipped) or 0. Clobbers x9-x12.
hdr_match:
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

// ----------------------------------------------------------------------------
// http_reply(w0 = status, x1 = content type, x2 = extra header lines or 0)
// Sends the status line, headers and the body built in g_resp. x19 = tcb.
// One line per request goes to the console (never any content).
// ----------------------------------------------------------------------------
        .type http_reply, %function
http_reply:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        str     x24, [sp, #48]
        mov     w20, w0
        mov     x21, x1
        mov     x22, x2
        bl      http_log
        LDG     x23, g_ob                       // body end
        ADRL    x24, g_hdr
        STG     x24, g_ob
        ADRL    x0, s_http11
        bl      ob_s
        mov     x0, x20
        bl      ob_u
        ADRL    x0, s_sp
        bl      ob_s
        mov     w0, w20
        bl      status_text
        bl      ob_s
        ADRL    x0, s_h_ctype
        bl      ob_s
        mov     x0, x21
        bl      ob_s
        cbz     x22, 1f
        mov     x0, x22
        bl      ob_s
1:      ADRL    x0, s_h_clen
        bl      ob_s
        LDG     x9, g_resp
        sub     x0, x23, x9
        bl      ob_u
        ADRL    x0, s_h_close
        bl      ob_s
        LDG     x9, g_reply_job                 // a job's answer: into its buffer
        cbz     x9, 2f
        mov     x0, x24
        LDG     x1, g_ob
        sub     x1, x1, x24
        bl      job_out
        LDG     x0, g_resp
        sub     x1, x23, x0
        bl      job_out
        b       3f
2:      LDG     x2, g_ob                        // the rest fit the empty send buffer
        sub     x2, x2, x24
        mov     x0, x19
        mov     x1, x24
        bl      tcp_send_all
        mov     x0, x19
        LDG     x1, g_resp
        sub     x2, x23, x1
        bl      tcp_send_all
3:      ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldr     x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
        .size http_reply, . - http_reply

// http_log(w0 = status): "http: 200 POST /v1/chat/completions"
        .global http_log
http_log:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x20, [sp, #16]
        mov     w20, w0
        KPUTS   "http: "
        mov     x0, x20
        bl      kputu
        KPUTS   " "
        ADRL    x0, g_http_method
        bl      kputs
        KPUTS   " "
        ADRL    x0, g_http_path
        bl      kputs
        KPUTS   "\n"
        ldr     x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// status_text(w0 = status) -> x0 = reason phrase
status_text:
        ADRL    x9, status_tab
1:      ldr     w10, [x9]
        cbz     w10, 2f
        cmp     w10, w0
        b.eq    2f
        add     x9, x9, #16
        b       1b
2:      ldr     x0, [x9, #8]
        ret

// ----------------------------------------------------------------------------
// http_error(w0 = status, x1 = type, x2 = code or 0, x3 = param or 0,
//            x4 = message): {"error":{"code":..,"message":..,"param":..,"type":..}}
// Appends to the body buffer (call ob_reset first) and sends the reply.
// ----------------------------------------------------------------------------
        .type http_error, %function
http_error:
        ENTER
        mov     w20, w0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        mov     x24, x4
        bl      err_body
        ADRL    x0, s_nl
        bl      ob_s
        mov     x2, #0
        cmp     w20, #401
        b.ne    1f
        ADRL    x2, s_h_wwwauth
1:      cmp     w20, #405
        b.ne    2f
        ADRL    x2, s_h_allow
2:      cmp     w20, #503
        b.ne    3f
        ADRL    x2, s_h_retry
3:      mov     w0, w20
        ADRL    x1, s_ct_json
        bl      http_reply
        LEAVE
        .size http_error, . - http_error

// err_body: x21 = type, x22 = code, x23 = param, x24 = message -> JSON at g_ob
        .global err_body
err_body:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADRL    x0, s_e_code
        bl      ob_s
        mov     x0, x22
        bl      ob_zjson
        ADRL    x0, s_e_msg
        bl      ob_s
        mov     x0, x24
        bl      ob_zjson
        ADRL    x0, s_e_param
        bl      ob_s
        mov     x0, x23
        bl      ob_zjson
        ADRL    x0, s_e_type
        bl      ob_s
        mov     x0, x21
        bl      ob_zjson
        ADRL    x0, s_e_end
        bl      ob_s
        ldp     x29, x30, [sp], #16
        ret

// ob_zjson(x0 = NUL-terminated string or 0): JSON string, or null
ob_zjson:
        cbnz    x0, 1f
        ADRL    x0, s_null
        b       ob_s
1:      stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        bl      k_strlen
        mov     x1, x0
        mov     x0, x19
        bl      ob_json
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ---- output buffer: g_ob points at the next free byte --------------------
ob_reset:
        LDG     x9, g_resp
        STG     x9, g_ob
        ret
// ob_c(w0 = byte). Clobbers x9, x10.
ob_c:   LDG     x9, g_ob
        strb    w0, [x9], #1
        STG     x9, g_ob, x10
        ret
// ob_m(x0 = bytes, x1 = length)
ob_m:   stp     x29, x30, [sp, #-16]!
        mov     x2, x1
        mov     x1, x0
        LDG     x0, g_ob
        bl      k_memcpy
        STG     x0, g_ob
        ldp     x29, x30, [sp], #16
        ret
// ob_s(x0 = NUL-terminated string)
ob_s:   LDG     x9, g_ob
1:      ldrb    w10, [x0], #1
        cbz     w10, 2f
        strb    w10, [x9], #1
        b       1b
2:      STG     x9, g_ob, x10
        ret
// ob_u(x0 = value): decimal
ob_u:   sub     sp, sp, #32
        add     x9, sp, #32
        mov     x11, #10
1:      udiv    x12, x0, x11
        msub    x13, x12, x11, x0
        add     w13, w13, #'0'
        strb    w13, [x9, #-1]!
        mov     x0, x12
        cbnz    x0, 1b
        LDG     x10, g_ob
        add     x12, sp, #32
2:      ldrb    w13, [x9], #1
        strb    w13, [x10], #1
        cmp     x9, x12
        b.lo    2b
        STG     x10, g_ob, x11
        add     sp, sp, #32
        ret

// ----------------------------------------------------------------------------
// ob_json(x0 = bytes, x1 = length): a JSON string literal, escaped the way
// Go's encoding/json does it (control characters, quote, backslash, < > &,
// U+2028, U+2029). Clobbers x0-x3, x9-x13.
// ----------------------------------------------------------------------------
        .type ob_json, %function
ob_json:
        LDG     x9, g_ob
        add     x1, x0, x1                      // end
        ADRL    x13, hex_digits
        mov     w10, #'"'
        strb    w10, [x9], #1
1:      cmp     x0, x1
        b.hs    9f
        ldrb    w10, [x0], #1
        cmp     w10, #'"'
        b.eq    .Lesc_self
        cmp     w10, #'\\'
        b.eq    .Lesc_self
        cmp     w10, #0x20
        b.lo    .Lesc_ctl
        cmp     w10, #'<'
        b.eq    .Lesc_u
        cmp     w10, #'>'
        b.eq    .Lesc_u
        cmp     w10, #'&'
        b.eq    .Lesc_u
        cmp     w10, #0xE2
        b.ne    2f
        add     x11, x0, #2                     // E2 80 A8 / E2 80 A9
        cmp     x11, x1
        b.hi    2f
        ldrb    w11, [x0]
        cmp     w11, #0x80
        b.ne    2f
        ldrb    w11, [x0, #1]
        and     w12, w11, #0xFE
        cmp     w12, #0xA8
        b.ne    2f
        mov     w12, #'\\'
        strb    w12, [x9], #1
        mov     w12, #'u'
        strb    w12, [x9], #1
        mov     w12, #'2'
        strb    w12, [x9], #1
        mov     w12, #'0'
        strb    w12, [x9], #1
        mov     w12, #'2'
        strb    w12, [x9], #1
        sub     w11, w11, #0xA8 - '8'           // '8' or '9'
        strb    w11, [x9], #1
        add     x0, x0, #2
        b       1b
2:      strb    w10, [x9], #1
        b       1b
.Lesc_self:
        mov     w11, #'\\'
        strb    w11, [x9], #1
        strb    w10, [x9], #1
        b       1b
.Lesc_ctl:
        mov     w11, #'n'
        cmp     w10, #'\n'
        b.eq    3f
        mov     w11, #'r'
        cmp     w10, #'\r'
        b.eq    3f
        mov     w11, #'t'
        cmp     w10, #'\t'
        b.eq    3f
        mov     w11, #'b'
        cmp     w10, #8
        b.eq    3f
        mov     w11, #'f'
        cmp     w10, #12
        b.ne    .Lesc_u
3:      mov     w12, #'\\'
        strb    w12, [x9], #1
        strb    w11, [x9], #1
        b       1b
.Lesc_u:
        mov     w11, #'\\'
        strb    w11, [x9], #1
        mov     w11, #'u'
        strb    w11, [x9], #1
        mov     w11, #'0'
        strb    w11, [x9], #1
        strb    w11, [x9], #1
        lsr     w11, w10, #4
        ldrb    w11, [x13, x11]
        strb    w11, [x9], #1
        and     w11, w10, #15
        ldrb    w11, [x13, x11]
        strb    w11, [x9], #1
        b       1b
9:      mov     w10, #'"'
        strb    w10, [x9], #1
        STG     x9, g_ob, x10
        ret
        .size ob_json, . - ob_json

// ----------------------------------------------------------------------------
// utf8_push(w0 = final): move the complete UTF-8 sequences of g_content into
// g_utf (replacing its contents); each invalid byte becomes U+FFFD. An
// unfinished sequence at the end stays in g_content for the next call, or,
// when final, becomes one U+FFFD. Same results as the Go front end
// (utf8Stream.push / flush). Clobbers x0-x4, x9-x15.
// ----------------------------------------------------------------------------
        .type utf8_push, %function
utf8_push:
        LDG     x9, g_content
        LDG     x10, g_content_len
        add     x10, x9, x10                    // end
        LDG     x11, g_utf
        mov     x15, x9                         // start
1:      cmp     x9, x10
        b.hs    .Lu_end
        ldrb    w12, [x9]
        cmp     w12, #0x80
        b.lo    .Lu_copy1
        mov     w2, #0x80                       // bounds of the second byte
        mov     w3, #0xBF
        mov     w1, #2                          // sequence length
        cmp     w12, #0xC2
        b.lo    .Lu_bad
        cmp     w12, #0xDF
        b.ls    .Lu_seq
        mov     w1, #3
        cmp     w12, #0xE0
        b.ne    2f
        mov     w2, #0xA0
        b       .Lu_seq
2:      cmp     w12, #0xED
        b.ne    3f
        mov     w3, #0x9F
        b       .Lu_seq
3:      cmp     w12, #0xEF
        b.ls    .Lu_seq
        mov     w1, #4
        cmp     w12, #0xF0
        b.ne    4f
        mov     w2, #0x90
        b       .Lu_seq
4:      cmp     w12, #0xF4
        b.hi    .Lu_bad
        b.ne    .Lu_seq
        mov     w3, #0x8F
.Lu_seq:
        sub     x4, x10, x9                     // bytes available
        cmp     x4, #1
        b.ls    .Lu_short
        ldrb    w13, [x9, #1]
        cmp     w13, w2
        b.lo    .Lu_bad
        cmp     w13, w3
        b.hi    .Lu_bad
        cmp     w1, #2
        b.eq    .Lu_copy
        cmp     x4, #2
        b.ls    .Lu_short
        ldrb    w13, [x9, #2]
        and     w14, w13, #0xC0
        cmp     w14, #0x80
        b.ne    .Lu_bad
        cmp     w1, #3
        b.eq    .Lu_copy
        cmp     x4, #3
        b.ls    .Lu_short
        ldrb    w13, [x9, #3]
        and     w14, w13, #0xC0
        cmp     w14, #0x80
        b.ne    .Lu_bad
.Lu_copy:
        ldrb    w13, [x9], #1
        strb    w13, [x11], #1
        subs    w1, w1, #1
        b.ne    .Lu_copy
        b       1b
.Lu_copy1:
        strb    w12, [x11], #1
        add     x9, x9, #1
        b       1b
.Lu_bad:
        add     x9, x9, #1
.Lu_fffd:
        mov     w13, #0xEF
        strb    w13, [x11], #1
        mov     w13, #0xBF
        strb    w13, [x11], #1
        mov     w13, #0xBD
        strb    w13, [x11], #1
        b       1b
.Lu_short:                                      // valid so far, but cut off
        cbz     w0, .Lu_keep
        mov     x9, x10                         // final: the rest is one U+FFFD
        b       .Lu_fffd
.Lu_keep:
        mov     x12, x15                        // keep the tail at the front
        sub     x13, x10, x9
5:      cmp     x9, x10
        b.hs    6f
        ldrb    w14, [x9], #1
        strb    w14, [x12], #1
        b       5b
6:      STG     x13, g_content_len, x14
        b       7f
.Lu_end:
        STG     xzr, g_content_len, x14
7:      LDG     x9, g_utf
        sub     x11, x11, x9
        STG     x11, g_utf_len, x14
        ret
        .size utf8_push, . - utf8_push

        .section .rodata
hex_digits:     .ascii "0123456789abcdef"
s_no_mem:       .asciz "no memory for the HTTP server"
s_continue:     .ascii "HTTP/1.1 100 Continue\r\n\r\n"
s_h_len:        .asciz "content-length:"
s_h_expect:     .asciz "expect:"
s_h_auth:       .asciz "authorization:"
s_h_te:         .asciz "transfer-encoding:"
s_get:          .asciz "GET"
s_post:         .asciz "POST"
s_p_health:     .asciz "/healthz"
s_p_ready:      .asciz "/readyz"
s_p_models:     .asciz "/v1/models"
s_p_chat:       .asciz "/v1/chat/completions"
s_p_boot:       .asciz "/v1/internal/boot"
s_p_off:        .asciz "/v1/internal/poweroff"
s_p_reboot:     .asciz "/v1/internal/reboot"
s_p_power:      .asciz "/v1/internal/power"
s_p_event:      .asciz "/v1/internal/power/event"
s_p_event_end:
s_off:          .asciz "{\"status\":\"powering off\"}\n"
s_reboot:       .asciz "{\"status\":\"rebooting\"}\n"
s_c_busy:       .asciz "busy"
s_m_waiters:    .asciz "too many connections wait for the power event"
s_c_forbidden:  .asciz "forbidden"
s_m_off:        .asciz "needs a token (TIE_TOKEN in the user data or token= in LLM.CFG)"
s_ok:           .asciz "ok\n"
s_ready_w:      .asciz "ready"
s_unprot:       .asciz "; no memory protection: "
s_nl_txt:       .asciz "\n"
s_tcp_off_txt:  .asciz "; tcp per-peer cap off"
s_nl:           .asciz "\n"
s_sp:           .asciz " "
s_null:         .asciz "null"
s_http11:       .asciz "HTTP/1.1 "
s_h_ctype:      .asciz "\r\nContent-Type: "
s_h_clen:       .asciz "\r\nContent-Length: "
s_h_close:      .asciz "\r\nConnection: close\r\n\r\n"
s_h_wwwauth:    .asciz "\r\nWWW-Authenticate: Bearer"
s_h_allow:      .asciz "\r\nAllow: GET, POST"
s_h_retry:      .asciz "\r\nRetry-After: 1"
        .global s_ct_json, s_t_invalid
s_ct_text:      .asciz "text/plain; charset=utf-8"
s_ct_json:      .asciz "application/json"
s_t_invalid:    .asciz "invalid_request_error"
s_c_key:        .asciz "invalid_api_key"
s_m_key:        .asciz "missing or wrong bearer token"
s_c_method:     .asciz "method_not_allowed"
s_m_post:       .asciz "use POST"
s_m_get:        .asciz "use GET"
s_c_notfound:   .asciz "not_found"
s_m_notfound:   .asciz "unknown path"
s_c_badreq:     .asciz "bad_request"
s_m_badreq:     .asciz "malformed, oversized or unsupported HTTP request"
s_models_a:     .asciz "{\"data\":[{\"context_length\":"
s_models_a2:    .asciz ",\"created\":"
s_models_b:     .asciz ",\"id\":"
s_models_b2:    .asciz ",\"max_model_len\":"
s_models_c:     .asciz ",\"object\":\"model\",\"owned_by\":\"llm.asm\"}],\"object\":\"list\"}\n"
s_e_code:       .asciz "{\"error\":{\"code\":"
s_e_msg:        .asciz ",\"message\":"
s_e_param:      .asciz ",\"param\":"
s_e_type:       .asciz ",\"type\":"
s_e_end:        .asciz "}}"
s_st_200:       .asciz "OK"
s_st_400:       .asciz "Bad Request"
s_st_401:       .asciz "Unauthorized"
s_st_403:       .asciz "Forbidden"
s_st_404:       .asciz "Not Found"
s_st_405:       .asciz "Method Not Allowed"
s_st_413:       .asciz "Request Entity Too Large"
s_st_431:       .asciz "Request Header Fields Too Large"
s_st_500:       .asciz "Internal Server Error"
s_st_503:       .asciz "Service Unavailable"

        .section .data
        .balign 8
status_tab:
        .quad   200, s_st_200, 400, s_st_400, 401, s_st_401, 403, s_st_403, 404, s_st_404
        .quad   405, s_st_405, 413, s_st_413, 431, s_st_431, 503, s_st_503
        .quad   0, s_st_500

        .bss
        .balign 16
g_ob:           .quad 0
g_resp:         .quad 0
g_content:      .quad 0
g_content_len:  .quad 0
g_utf:          .quad 0
g_utf_len:      .quad 0
g_http_method:  .skip 8
g_http_path:    .skip 64
g_hdr:          .skip 512
