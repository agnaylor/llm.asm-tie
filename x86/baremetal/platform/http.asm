; ============================================================================
; http.asm -- HTTP/1.1 server on tcp.asm: one request per connection
; ("Connection: close"), bodies by Content-Length, "Expect: 100-continue"
; answered. Routes:
;
;   GET  /healthz              "ok"
;   GET  /readyz               "ready" ("ready; no memory protection: WHAT" when
;                              serving without memory protection, main.asm;
;                              "; tcp per-peer cap off" when that is off), and
;                              X-TIE-TCP-Peer-Cap: N or off (tcp.asm)
;   GET  /v1/models            the one model
;   POST /v1/chat/completions  api.asm (JSON or server-sent events)
;   GET  /v1/internal/boot     boot timings and memory use (boot.asm)
;   GET  /v1/internal/power    the stop signal source and the request, if any
;   GET  /v1/internal/power/event   answered when a stop or reboot is requested
;   POST /v1/internal/poweroff, /v1/internal/reboot   (only with a token)
;
; With a token (token= in LLM.CFG; TIE_TOKEN from the cloud's user data comes
; with phase 5) every /v1/ request needs "Authorization: Bearer".
; One loop on the boot core: the card, every connection whose request has
; arrived (answered at once, or a chat request becomes a job, api.asm), the
; jobs (answers out to TCP as the clients take them, never waiting for one),
; and one step of the engine, whose slots run up to slots= chat requests
; together. Requests beyond the slots wait in their connections (up to
; queue=, then 503); up to TCP_MAX_CONN connections, further SYNs get SYN
; cookies (tcp.asm).
; A port of aarch64/baremetal/platform/http.s. http_reply and http_error
; take the connection in rbx, as the ARM ones take it in x19.
; ============================================================================

%include "bm.inc"

%define H_STATE         T_APP + 0       ; 1 = "100 Continue" sent, 2 = waits
                                        ; for the power event
%define H_START         T_APP + 8       ; when this connection was first looked at (ns)
%define MAX_WAITERS     2
%define HDR_MAX         16384
%define READ_TIMEOUT_S  30
%define DRAIN_MS        500
%define RESP_SIZE       4 * 1048576
%define CONTENT_SIZE    524288
%define UTF_SIZE        3 * CONTENT_SIZE + 64

extern net_key_mix
extern plat_alloc, plat_clock_ns, plat_unix_time, plat_fatal, k_memcpy, k_streq, k_strlen, k_atou
extern kputs, kputu, net_poll, net_put_ip, cfg_num, boot_mark, boot_print, boot_json
extern tcp_write, tcp_send_all, tcp_close, tcp_abort, api_chat
extern api_init, api_tick, api_sched, api_has_job, api_stop, api_cancel_all, api_active
extern api_abort_all, job_out, engine_step, power_late, g_reply_job
extern power_poll, power_json, power_off, power_request, power_expired
extern g_unprot, g_tcp_cap_off, g_tcp_hdr
extern g_cfg, g_net_ip, g_tcp_port, g_tcbs, g_engine_info, g_boot_ticks, g_power_cut
%ifdef BM_CVM
extern attest_http
%endif

section .text
global http_serve, http_reply, http_error, http_log, err_body
global ob_reset, ob_s, ob_m, ob_c, ob_u, ob_json, utf8_push
global g_ob, g_resp, g_content, g_content_len, g_utf, g_utf_len
global g_http_method, g_http_path, s_ct_json, s_t_invalid

; ----------------------------------------------------------------------------
; http_serve(): listen on port= and answer requests. Does not return.
; ----------------------------------------------------------------------------
http_serve:
    sub     rsp, 8
    mov     rdi, [rel g_cfg + CFG_PORT]
    call    cfg_num
    mov     r12, rax
    xchg    al, ah
    movzx   eax, ax
    mov     [rel g_tcp_port], rax
    mov     edi, RESP_SIZE              ; scratch of the answer writers; each
    call    plat_alloc                  ; job has its own text and answer buffers
    mov     [rel g_resp], rax
    mov     r13, rax
    mov     edi, UTF_SIZE
    call    plat_alloc
    mov     [rel g_utf], rax
    test    rax, rax
    jz      .no_mem
    test    r13, r13
    jz      .no_mem
    call    api_init
    mov     rdi, [rel g_cfg + CFG_TOKEN] ; the token, which an attacker does not
    test    rdi, rdi                    ; have, into the ISN and cookie keys
    jz      .mixed
    call    k_strlen
    mov     rsi, rax
    mov     rdi, [rel g_cfg + CFG_TOKEN]
    call    net_key_mix
.mixed:
    KPUTS   "http: listening on "
    mov     edi, [rel g_net_ip]
    call    net_put_ip
    KPUTS   ":"
    mov     rdi, r12
    call    kputu
    mov     rax, [rel g_cfg + CFG_TOKEN]
    test    rax, rax
    jz      .said
    KPUTS   " (bearer token required)"
    mov     rax, [rel g_cfg + CFG_TOKEN]
    cmp     byte [rax], 0
    jne     .said
    KPUTS   `\nhttp: the token is empty: every /v1/ request is refused`
.said:
    KPUTS   `\n`
    mov     edi, BOOT_LISTEN
    call    boot_mark
    xor     edi, edi
    call    boot_print
    ; ---- the loop: the card, new requests, jobs, one engine step ----
.loop:
    call    net_poll
    call    power_poll
    test    rax, rax
    jnz     .stop
    lea     rbx, [rel g_tcbs]
    xor     r12d, r12d
.conn:
    cmp     dword [rbx + T_STATE], TS_OPEN
    jne     .next
    test    dword [rbx + T_FLAGS], TF_APP_DONE ; already answered
    jnz     .next
    mov     rdi, rbx
    call    api_has_job                 ; its request is a job already
    test    rax, rax
    jnz     .next
    mov     rdi, rbx
    call    http_conn
.next:
    add     rbx, T_SIZE
    inc     r12d
    cmp     r12d, TCP_MAX_CONN
    jb      .conn
    call    api_tick
    call    api_sched
    call    engine_step
    jmp     .loop
    ; ---- stop requested: drop what has no answer yet, let running
    ; requests go on for stop_ms, then cut them and send what they have,
    ; let the answered connections finish closing (DRAIN_MS at most),
    ; power off ----
.stop:
    call    api_stop
    lea     rbx, [rel g_tcbs]
    xor     r12d, r12d
.s1:
    mov     eax, [rbx + T_STATE]
    test    eax, eax
    jz      .s3
    test    dword [rbx + T_FLAGS], TF_APP_DONE
    jnz     .s3
    mov     rdi, rbx
    call    api_has_job                 ; running or sending: goes on
    test    rax, rax
    jnz     .s3
    mov     eax, [rbx + T_STATE]
    cmp     eax, TS_OPEN
    jne     .s2
    cmp     qword [rbx + H_STATE], 2
    jne     .s2
    lea     rdi, [rel g_http_method]    ; a waiter: tell it what happens
    lea     rsi, [rel s_get]
    mov     edx, 4
    call    k_memcpy
    lea     rdi, [rel g_http_path]
    lea     rsi, [rel s_p_event]
    mov     edx, s_p_event_end - s_p_event
    call    k_memcpy
    call    ob_reset
    call    power_json
    lea     rdi, [rel s_nl]
    call    ob_s
    mov     edi, 200
    lea     rsi, [rel s_ct_json]
    xor     edx, edx
    call    http_reply
    mov     rdi, rbx
    call    tcp_close
    jmp     .s3
.s2:
    mov     rdi, rbx
    call    tcp_abort
.s3:
    add     rbx, T_SIZE
    inc     r12d
    cmp     r12d, TCP_MAX_CONN
    jb      .s1
.run_out:                               ; running requests: on for stop_ms,
    call    net_poll                    ; then cut ("length"); answers out
    call    api_tick
    cmp     qword [rel g_power_cut], 0
    jne     .stepped
    call    power_expired
    test    rax, rax
    jz      .stepped
    mov     qword [rel g_power_cut], 1
    call    api_cancel_all
.stepped:
    call    engine_step
    call    api_active
    test    rax, rax
    jz      .ran_out
    call    power_late                  ; a send that still waits 1 s later
    test    rax, rax
    jz      .run_out
    call    api_abort_all
.ran_out:
    call    plat_clock_ns
    mov     r13, rax
.drain:
    call    net_poll
    lea     rbx, [rel g_tcbs]
    xor     ecx, ecx
    xor     eax, eax
.d1:
    or      eax, [rbx + T_STATE]
    add     rbx, T_SIZE
    inc     ecx
    cmp     ecx, TCP_MAX_CONN
    jb      .d1
    test    eax, eax
    jz      .off
    call    plat_clock_ns
    sub     rax, r13
    cmp     rax, DRAIN_MS * 1000000
    jb      .drain
.off:
    call    power_off
.no_mem:
    lea     rdi, [rel s_no_mem]
    call    plat_fatal

; ----------------------------------------------------------------------------
; http_conn(rdi = tcb): answer the request if it has arrived completely.
; rbx = tcb, r12 = request, r13 = bytes received, r14 = header length,
; r15 = Content-Length; on the stack the Authorization value (or 0) and the
; flags (bit 0 Expect: 100-continue, bit 1 Transfer-Encoding)
; ----------------------------------------------------------------------------
%define HC_AUTH         0
%define HC_FLAGS        8
%define HC_TMP          16
http_conn:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 24
    mov     rbx, rdi
    mov     eax, [rbx + T_FLAGS]
    test    eax, TF_DEAD
    jnz     .close                      ; reset by the peer
    cmp     qword [rbx + H_STATE], 2
    jne     .first
    test    eax, TF_FIN_RCVD
    jnz     .close                      ; a waiter that went away
    jmp     .ret
.first:
    cmp     qword [rbx + H_START], 0    ; the request has READ_TIMEOUT_S from the
    jne     .look                       ; first look, however slowly it trickles in
    call    plat_clock_ns
    mov     [rbx + H_START], rax
.look:
    mov     r12, [rbx + T_RX]
    mov     r13, [rbx + T_RX_LEN]
    ; end of the header block
    xor     r14d, r14d
    mov     rcx, r13
    cmp     rcx, HDR_MAX
    jb      .lim
    mov     ecx, HDR_MAX
.lim:
    cmp     rcx, 4
    jb      .wait
    sub     rcx, 3
.find:
    cmp     r14, rcx
    jae     .nohdr
    cmp     dword [r12 + r14], 0x0A0D0A0D
    je      .hdr
    inc     r14
    jmp     .find
.nohdr:
    cmp     r13, HDR_MAX
    jb      .wait
    mov     eax, 431
    jmp     .bad
.hdr:
    add     r14, 4                      ; header length
    ; request line: METHOD SP PATH[?query] SP HTTP/1.x
    lea     rdi, [rel g_http_method]
    xor     ecx, ecx
.meth:
    movzx   eax, byte [r12 + rcx]
    cmp     eax, ' '
    je      .meth_end
    cmp     ecx, 7
    jae     .e400
    lea     edx, [rax - 'A']            ; capital letters only: the method and
    cmp     edx, 25                     ; the path are printed on the console
    ja      .e400
    mov     [rdi + rcx], al
    inc     ecx
    jmp     .meth
.meth_end:
    mov     byte [rdi + rcx], 0
    inc     ecx
    lea     rdi, [rel g_http_path]
    xor     edx, edx
.path:
    movzx   eax, byte [r12 + rcx]
    cmp     eax, ' '
    je      .path_end
    cmp     eax, '?'
    je      .path_end
    lea     esi, [rax - 0x21]           ; printable ASCII only (a CR, a control
    cmp     esi, 0x7E - 0x21            ; character or a byte over 0x7E: 400)
    ja      .e400
    cmp     edx, 63
    jae     .path_end
    mov     [rdi + rdx], al
    inc     edx
    inc     ecx
    jmp     .path
.path_end:
    mov     byte [rdi + rdx], 0
    ; header lines
    xor     r15d, r15d
    mov     qword [rsp + HC_AUTH], 0
    mov     qword [rsp + HC_FLAGS], 0
    xor     ecx, ecx
.eol:
    movzx   eax, byte [r12 + rcx]       ; to the end of the current line
    inc     rcx
    cmp     eax, `\n`
    jne     .eol
    lea     rax, [rcx + 2]
    cmp     rax, r14
    jae     .headers_done               ; the empty line
    lea     rbp, [r12 + rcx]            ; header line
    mov     rdi, rbp
    lea     rsi, [rel s_h_len]
    call    hdr_match
    test    rax, rax
    jz      .h2
    mov     rdi, rax
    call    k_atou
    mov     r15, rax
    jmp     .hnext
.h2:
    mov     rdi, rbp
    lea     rsi, [rel s_h_expect]
    call    hdr_match
    test    rax, rax
    jz      .h3
    or      qword [rsp + HC_FLAGS], 1
    jmp     .hnext
.h3:
    mov     rdi, rbp
    lea     rsi, [rel s_h_auth]
    call    hdr_match
    test    rax, rax
    jz      .h4
    mov     [rsp + HC_AUTH], rax
    jmp     .hnext
.h4:
    mov     rdi, rbp
    lea     rsi, [rel s_h_te]
    call    hdr_match
    test    rax, rax
    jz      .hnext
    or      qword [rsp + HC_FLAGS], 2
.hnext:
    mov     rcx, rbp
    sub     rcx, r12
    jmp     .eol
.headers_done:
    test    qword [rsp + HC_FLAGS], 2   ; chunked bodies: not supported
    jnz     .e400
    mov     eax, TCP_RX_SIZE
    sub     rax, r14
    cmp     r15, rax
    jbe     .fits
    mov     eax, 413
    jmp     .bad
.fits:
    lea     rax, [r14 + r15]
    cmp     r13, rax
    jae     .have
    ; body still on its way
    test    qword [rsp + HC_FLAGS], 1
    jz      .wait
    cmp     qword [rbx + H_STATE], 0
    jne     .wait
    mov     qword [rbx + H_STATE], 1
    mov     rdi, rbx
    lea     rsi, [rel s_continue]
    mov     edx, 25
    call    tcp_write
    jmp     .ret
.wait:
    test    dword [rbx + T_FLAGS], TF_FIN_RCVD
    jnz     .close                      ; peer closed before finishing
    call    plat_clock_ns
    sub     rax, [rbx + H_START]
    mov     rcx, READ_TIMEOUT_S * 1000000000
    cmp     rax, rcx
    jb      .ret
    mov     rdi, rbx
    call    tcp_abort
    jmp     .ret

.have:
    ; ---- routes ----
    lea     rdi, [rel g_http_path]
    lea     rsi, [rel s_p_health]
    call    k_streq
    lea     rbp, [rel s_ok]
    test    rax, rax
    jnz     .text
    lea     rdi, [rel g_http_path]
    lea     rsi, [rel s_p_ready]
    call    k_streq
    test    rax, rax
    jz      .v1
    call    is_get
    test    rax, rax
    jz      .e405get
    call    ob_reset
    lea     rdi, [rel s_ready_w]
    call    ob_s
    mov     rbp, [rel g_unprot]         ; serving without memory protection (main.asm)
    test    rbp, rbp
    jz      .ready_nl
    lea     rdi, [rel s_unprot]
    call    ob_s
    mov     rdi, rbp
    call    ob_s
.ready_nl:
    cmp     qword [rel g_tcp_cap_off], 0 ; no TCP per-peer cap (tcp.asm)
    je      .ready_tcp
    lea     rdi, [rel s_tcp_off_txt]
    call    ob_s
.ready_tcp:
    lea     rdi, [rel s_nl_txt]
    call    ob_s
    mov     edi, 200
    lea     rsi, [rel s_ct_text]
    lea     rdx, [rel g_tcp_hdr]        ; X-TIE-TCP-Peer-Cap: N or off
    call    http_reply
    jmp     .close
.text:
    call    is_get
    test    rax, rax
    jz      .e405get
    call    ob_reset
    mov     rdi, rbp
    call    ob_s
    mov     edi, 200
    lea     rsi, [rel s_ct_text]
    xor     edx, edx
    call    http_reply
    jmp     .close
.v1:
    ; everything else is under /v1/ and may need the token
    cmp     dword [rel g_http_path], 0x2F31762F ; "/v1/"
    jne     .e404
    mov     rdi, [rsp + HC_AUTH]
    call    check_token
    test    rax, rax
    jnz     .models
    call    ob_reset
    mov     edi, 401
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_c_key]
    xor     ecx, ecx
    lea     r8, [rel s_m_key]
    call    http_error
    jmp     .close
.models:
    lea     rdi, [rel g_http_path]
    lea     rsi, [rel s_p_models]
    call    k_streq
    test    rax, rax
    jz      .boot
    call    is_get
    test    rax, rax
    jz      .e405get
    call    ob_reset
    lea     rdi, [rel s_models_a]
    call    ob_s
    mov     rdi, [rel g_engine_info + EI_CTX] ; the context, as the Go server reports it
    call    ob_u
    lea     rdi, [rel s_models_a2]
    call    ob_s
    call    plat_unix_time
    mov     rdi, rax
    call    ob_u
    lea     rdi, [rel s_models_b]
    call    ob_s
    mov     rbp, [rel g_engine_info + EI_NAME]
    mov     rdi, rbp
    call    k_strlen
    mov     rdi, rbp
    mov     rsi, rax
    call    ob_json
    lea     rdi, [rel s_models_b2]
    call    ob_s
    mov     rdi, [rel g_engine_info + EI_CTX]
    call    ob_u
    lea     rdi, [rel s_models_c]
    call    ob_s
    jmp     .json200
.boot:
%ifdef BM_CVM
    lea     rdi, [rel g_http_path]      ; attest.asm: the confidential VM image only
    lea     rsi, [rel s_p_attest]
    call    k_streq
    test    rax, rax
    jz      .boot1
    call    is_get
    test    rax, rax
    jz      .e405get
    call    ob_reset
    mov     rdi, r12
    mov     rsi, r14
    call    attest_http                 ; eax = status; else rdx = code, rcx = message
    cmp     eax, 200
    je      .json200
    mov     ebp, eax
    mov     [rsp + HC_TMP], rcx
    mov     r15, rdx
    call    ob_reset
    mov     edi, ebp
    lea     rsi, [rel s_t_invalid]
    lea     rax, [rel s_t_server]
    cmp     edi, 500
    cmove   rsi, rax
    mov     rdx, r15
    xor     ecx, ecx
    mov     r8, [rsp + HC_TMP]
    call    http_error
    jmp     .close
.boot1:
%endif
    lea     rdi, [rel g_http_path]
    lea     rsi, [rel s_p_boot]
    call    k_streq
    test    rax, rax
    jz      .power
    call    is_get
    test    rax, rax
    jz      .e405get
    call    ob_reset
    call    boot_json
    jmp     .json200
.power:
    lea     rdi, [rel g_http_path]
    lea     rsi, [rel s_p_power]
    call    k_streq
    test    rax, rax
    jz      .event
    call    is_get
    test    rax, rax
    jz      .e405get
    call    ob_reset
    call    power_json
    lea     rdi, [rel s_nl]
    call    ob_s
.json200:
    mov     edi, 200
    lea     rsi, [rel s_ct_json]
    xor     edx, edx
    call    http_reply
    jmp     .close
.event:
    lea     rdi, [rel g_http_path]
    lea     rsi, [rel s_p_event]
    call    k_streq
    test    rax, rax
    jz      .offreq
    call    is_get
    test    rax, rax
    jz      .e405get
    lea     rax, [rel g_tcbs]           ; a few connections may wait
    xor     ecx, ecx
    xor     edx, edx
.w1:
    cmp     dword [rax + T_STATE], TS_OPEN
    jne     .w2
    cmp     qword [rax + H_STATE], 2
    jne     .w2
    inc     edx
.w2:
    add     rax, T_SIZE
    inc     ecx
    cmp     ecx, TCP_MAX_CONN
    jb      .w1
    cmp     edx, MAX_WAITERS
    jae     .busy
    mov     qword [rbx + H_STATE], 2
    jmp     .ret
.busy:
    call    ob_reset
    mov     edi, 503
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_c_busy]
    xor     ecx, ecx
    lea     r8, [rel s_m_waiters]
    call    http_error
    jmp     .close
.offreq:
    xor     ebp, ebp
    lea     rdi, [rel g_http_path]
    lea     rsi, [rel s_p_off]
    call    k_streq
    test    rax, rax
    jnz     .offpost
    mov     ebp, 1
    lea     rdi, [rel g_http_path]
    lea     rsi, [rel s_p_reboot]
    call    k_streq
    test    rax, rax
    jz      .chat
.offpost:
    call    is_post
    test    rax, rax
    jz      .e405post
    cmp     qword [rel g_cfg + CFG_TOKEN], 0 ; never open to everyone
    jne     .offok
    call    ob_reset
    mov     edi, 403
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_c_forbidden]
    xor     ecx, ecx
    lea     r8, [rel s_m_off]
    call    http_error
    jmp     .close
.offok:
    call    ob_reset
    lea     rdi, [rel s_off]
    lea     rax, [rel s_reboot]
    test    ebp, ebp
    cmovnz  rdi, rax
    call    ob_s
    mov     edi, 200
    lea     rsi, [rel s_ct_json]
    xor     edx, edx
    call    http_reply
    mov     edi, ebp
    call    power_request
    jmp     .close
.chat:
    lea     rdi, [rel g_http_path]
    lea     rsi, [rel s_p_chat]
    call    k_streq
    test    rax, rax
    jz      .e404
    call    is_post
    test    rax, rax
    jz      .e405post
    mov     edi, BOOT_FIRST_REQ
    call    boot_mark
    mov     rdi, rbx
    lea     rsi, [r12 + r14]            ; body
    mov     rdx, r15
    call    api_chat                    ; a job now, or answered (refused)
    mov     rdi, rbx
    call    api_has_job
    test    rax, rax
    jz      .close
    jmp     .ret
.e405post:
    lea     r8, [rel s_m_post]
    jmp     .e405
.e405get:
    lea     r8, [rel s_m_get]
.e405:
    mov     [rsp + HC_TMP], r8
    call    ob_reset
    mov     edi, 405
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_c_method]
    xor     ecx, ecx
    mov     r8, [rsp + HC_TMP]
    call    http_error
    jmp     .close
.e404:
    call    ob_reset
    mov     edi, 404
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_c_notfound]
    xor     ecx, ecx
    lea     r8, [rel s_m_notfound]
    call    http_error
    jmp     .close
.e400:
    mov     eax, 400
.bad:                                   ; eax = status, before any routing
    mov     ebp, eax
    mov     byte [rel g_http_method], 0
    mov     byte [rel g_http_path], 0
    call    ob_reset
    mov     edi, ebp
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_c_badreq]
    xor     ecx, ecx
    lea     r8, [rel s_m_badreq]
    call    http_error
.close:
    mov     rdi, rbx
    call    tcp_close
.ret:
    add     rsp, 24
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

is_get:
    lea     rdi, [rel g_http_method]
    lea     rsi, [rel s_get]
    jmp     k_streq
is_post:
    lea     rdi, [rel g_http_method]
    lea     rsi, [rel s_post]
    jmp     k_streq

; check_token(rdi = Authorization value or 0) -> rax = 1 if no token is
; configured or the header carries it. The comparison does not stop at the
; first difference. An empty token= value matches no request.
check_token:
    mov     rsi, [rel g_cfg + CFG_TOKEN]
    mov     eax, 1
    test    rsi, rsi
    jz      .r
    xor     eax, eax
    cmp     byte [rsi], 0               ; "token=" with nothing after it: nobody
    je      .r                          ; holds that token
    test    rdi, rdi
    jz      .r
    cmp     dword [rdi], 0x72616542     ; "Bear"
    jne     .r
    cmp     word [rdi + 4], 0x7265      ; "er"
    jne     .r
    cmp     byte [rdi + 6], ' '
    jne     .r
    add     rdi, 7
    xor     r8d, r8d                    ; difference bits
.l: movzx   ecx, byte [rsi]
    inc     rsi
    movzx   edx, byte [rdi]
    cmp     edx, `\r`                   ; header value ends at CR
    jne     .c
    xor     edx, edx
.c: test    edx, edx
    jz      .x
    inc     rdi
.x: xor     edx, ecx
    or      r8d, edx
    test    ecx, ecx
    jnz     .l
    test    r8d, r8d
    sete    al
.r: ret

; hdr_match(rdi = header line, rsi = lower-case name with ':') -> rax = value
; (leading blanks skipped) or 0. Clobbers rcx, rdx, rsi, rdi.
hdr_match:
.l: movzx   edx, byte [rsi]
    inc     rsi
    test    edx, edx
    jz      .blank
    movzx   ecx, byte [rdi]
    inc     rdi
    lea     eax, [rcx - 'A']
    cmp     eax, 25
    ja      .c
    add     ecx, 32
.c: cmp     ecx, edx
    je      .l
    xor     eax, eax
    ret
.blank:
    movzx   ecx, byte [rdi]
    cmp     ecx, ' '
    je      .s
    cmp     ecx, `\t`
    jne     .v
.s: inc     rdi
    jmp     .blank
.v: mov     rax, rdi
    ret

; ----------------------------------------------------------------------------
; http_reply(edi = status, rsi = content type, rdx = extra header lines or 0)
; Sends the status line, headers and the body built in g_resp. rbx = tcb.
; One line per request goes to the console (never any content).
; ----------------------------------------------------------------------------
http_reply:
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx
    call    http_log
    mov     r15, [rel g_ob]             ; body end
    lea     rbp, [rel g_hdr]
    mov     [rel g_ob], rbp
    lea     rdi, [rel s_http11]
    call    ob_s
    mov     edi, r12d
    call    ob_u
    lea     rdi, [rel s_sp]
    call    ob_s
    mov     edi, r12d
    call    status_text
    mov     rdi, rax
    call    ob_s
    lea     rdi, [rel s_h_ctype]
    call    ob_s
    mov     rdi, r13
    call    ob_s
    test    r14, r14
    jz      .clen
    mov     rdi, r14
    call    ob_s
.clen:
    lea     rdi, [rel s_h_clen]
    call    ob_s
    mov     rdi, r15
    sub     rdi, [rel g_resp]
    call    ob_u
    lea     rdi, [rel s_h_close]
    call    ob_s
    cmp     qword [rel g_reply_job], 0  ; a job's answer: into its buffer
    je      .send
    mov     rdi, rbp
    mov     rsi, [rel g_ob]
    sub     rsi, rbp
    call    job_out
    mov     rdi, [rel g_resp]
    mov     rsi, r15
    sub     rsi, rdi
    call    job_out
    jmp     .sent
.send:                                  ; the rest fit the empty send buffer
    mov     rdx, [rel g_ob]
    sub     rdx, rbp
    mov     rdi, rbx
    mov     rsi, rbp
    call    tcp_send_all
    mov     rdi, rbx
    mov     rsi, [rel g_resp]
    mov     rdx, r15
    sub     rdx, rsi
    call    tcp_send_all
.sent:
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; http_log(edi = status): "http: 200 POST /v1/chat/completions"
http_log:
    push    rbx
    mov     ebx, edi
    KPUTS   "http: "
    mov     edi, ebx
    call    kputu
    KPUTS   " "
    lea     rdi, [rel g_http_method]
    call    kputs
    KPUTS   " "
    lea     rdi, [rel g_http_path]
    call    kputs
    KPUTS   `\n`
    pop     rbx
    ret

; status_text(edi = status) -> rax = reason phrase
status_text:
    lea     rcx, [rel status_tab]
.l: mov     rax, [rcx]
    test    rax, rax
    jz      .e
    cmp     eax, edi
    je      .e
    add     rcx, 16
    jmp     .l
.e: mov     rax, [rcx + 8]
    ret

; ----------------------------------------------------------------------------
; http_error(edi = status, rsi = type, rdx = code or 0, rcx = param or 0,
;            r8 = message): {"error":{"code":..,"message":..,"param":..,"type":..}}
; Appends to the body buffer (call ob_reset first) and sends the reply.
; rbx = tcb.
; ----------------------------------------------------------------------------
http_error:
    push    r12
    mov     r12d, edi
    call    err_body
    lea     rdi, [rel s_nl]
    call    ob_s
    xor     edx, edx
    cmp     r12d, 401
    jne     .a
    lea     rdx, [rel s_h_wwwauth]
.a: cmp     r12d, 405
    jne     .b
    lea     rdx, [rel s_h_allow]
.b: cmp     r12d, 503
    jne     .c
    lea     rdx, [rel s_h_retry]
.c: mov     edi, r12d
    lea     rsi, [rel s_ct_json]
    call    http_reply
    pop     r12
    ret

; err_body(rsi = type, rdx = code, rcx = param, r8 = message): the error
; JSON at g_ob
err_body:
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     r15, r8
    lea     rdi, [rel s_e_code]
    call    ob_s
    mov     rdi, r13
    call    ob_zjson
    lea     rdi, [rel s_e_msg]
    call    ob_s
    mov     rdi, r15
    call    ob_zjson
    lea     rdi, [rel s_e_param]
    call    ob_s
    mov     rdi, r14
    call    ob_zjson
    lea     rdi, [rel s_e_type]
    call    ob_s
    mov     rdi, r12
    call    ob_zjson
    lea     rdi, [rel s_e_end]
    call    ob_s
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; ob_zjson(rdi = NUL-terminated string or 0): JSON string, or null
ob_zjson:
    test    rdi, rdi
    jnz     .s
    lea     rdi, [rel s_null]
    jmp     ob_s
.s: push    rdi
    call    k_strlen
    pop     rdi
    mov     rsi, rax
    jmp     ob_json

; ---- output buffer: g_ob points at the next free byte. Each of these
; clobbers only rax, rcx, rdx, rsi, rdi. ----
ob_reset:
    mov     rax, [rel g_resp]
    mov     [rel g_ob], rax
    ret
; ob_c(dil = byte)
ob_c:
    mov     rax, [rel g_ob]
    mov     [rax], dil
    inc     rax
    mov     [rel g_ob], rax
    ret
; ob_m(rdi = bytes, rsi = length)
ob_m:
    mov     rcx, rsi
    mov     rsi, rdi
    mov     rdi, [rel g_ob]
    rep     movsb
    mov     [rel g_ob], rdi
    ret
; ob_s(rdi = NUL-terminated string)
ob_s:
    mov     rax, [rel g_ob]
.l: movzx   ecx, byte [rdi]
    test    ecx, ecx
    jz      .e
    mov     [rax], cl
    inc     rax
    inc     rdi
    jmp     .l
.e: mov     [rel g_ob], rax
    ret
; ob_u(rdi = value): decimal
ob_u:
    sub     rsp, 24
    lea     rsi, [rsp + 24]             ; digits backwards from the end
    mov     rax, rdi
    mov     ecx, 10
.d: xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .d
    lea     rcx, [rsp + 24]
    sub     rcx, rsi
    mov     rdi, [rel g_ob]
    rep     movsb
    mov     [rel g_ob], rdi
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; ob_json(rdi = bytes, rsi = length): a JSON string literal, escaped the way
; Go's encoding/json does it (control characters, quote, backslash, < > &,
; U+2028, U+2029). Clobbers rax, rcx, rdx, rsi, rdi, r8.
; ----------------------------------------------------------------------------
ob_json:
    mov     rax, [rel g_ob]
    add     rsi, rdi                    ; end
    lea     r8, [rel hex_digits]
    mov     byte [rax], '"'
    inc     rax
.l: cmp     rdi, rsi
    jae     .done
    movzx   ecx, byte [rdi]
    inc     rdi
    cmp     ecx, '"'
    je      .self
    cmp     ecx, '\'
    je      .self
    cmp     ecx, 0x20
    jb      .ctl
    cmp     ecx, '<'
    je      .u
    cmp     ecx, '>'
    je      .u
    cmp     ecx, '&'
    je      .u
    cmp     ecx, 0xE2
    jne     .plain
    lea     rdx, [rdi + 2]              ; E2 80 A8 / E2 80 A9
    cmp     rdx, rsi
    ja      .plain
    cmp     byte [rdi], 0x80
    jne     .plain
    movzx   edx, byte [rdi + 1]
    and     edx, 0xFE
    cmp     edx, 0xA8
    jne     .plain
    mov     dword [rax], '\u20'
    movzx   edx, byte [rdi + 1]
    sub     edx, 0xA8 - '8'             ; '8' or '9'
    mov     byte [rax + 4], '2'
    mov     [rax + 5], dl
    add     rax, 6
    add     rdi, 2
    jmp     .l
.plain:
    mov     [rax], cl
    inc     rax
    jmp     .l
.self:
    mov     byte [rax], '\'
    mov     [rax + 1], cl
    add     rax, 2
    jmp     .l
.ctl:
    mov     edx, 'n'
    cmp     ecx, `\n`
    je      .short
    mov     edx, 'r'
    cmp     ecx, `\r`
    je      .short
    mov     edx, 't'
    cmp     ecx, `\t`
    je      .short
    mov     edx, 'b'
    cmp     ecx, 8
    je      .short
    mov     edx, 'f'
    cmp     ecx, 12
    jne     .u
.short:
    mov     byte [rax], '\'
    mov     [rax + 1], dl
    add     rax, 2
    jmp     .l
.u: mov     dword [rax], '\u00'
    mov     edx, ecx
    shr     edx, 4
    movzx   edx, byte [r8 + rdx]
    mov     [rax + 4], dl
    and     ecx, 15
    movzx   edx, byte [r8 + rcx]
    mov     [rax + 5], dl
    add     rax, 6
    jmp     .l
.done:
    mov     byte [rax], '"'
    inc     rax
    mov     [rel g_ob], rax
    ret

; ----------------------------------------------------------------------------
; utf8_push(edi = final): move the complete UTF-8 sequences of g_content into
; g_utf (replacing its contents); each invalid byte becomes U+FFFD. An
; unfinished sequence at the end stays in g_content for the next call, or,
; when final, becomes one U+FFFD. Same results as the Go front end
; (utf8Stream.push / flush). Clobbers rax, rcx, rdx, rsi, rdi, r8-r11.
; rsi = next byte, r8 = end, rdi = output, r9 = start, ecx = length,
; r10d / r11d = bounds of the second byte
; ----------------------------------------------------------------------------
utf8_push:
    mov     rsi, [rel g_content]
    mov     r8, [rel g_content_len]
    add     r8, rsi                     ; end
    mov     r9, rsi                     ; start
    mov     edx, edi                    ; final
    mov     rdi, [rel g_utf]
.l: cmp     rsi, r8
    jae     .end
    movzx   eax, byte [rsi]
    cmp     eax, 0x80
    jb      .copy1
    mov     r10d, 0x80                  ; bounds of the second byte
    mov     r11d, 0xBF
    mov     ecx, 2                      ; sequence length
    cmp     eax, 0xC2
    jb      .bad
    cmp     eax, 0xDF
    jbe     .seq
    mov     ecx, 3
    cmp     eax, 0xE0
    jne     .e1
    mov     r10d, 0xA0
    jmp     .seq
.e1:
    cmp     eax, 0xED
    jne     .e2
    mov     r11d, 0x9F
    jmp     .seq
.e2:
    cmp     eax, 0xEF
    jbe     .seq
    mov     ecx, 4
    cmp     eax, 0xF0
    jne     .e3
    mov     r10d, 0x90
    jmp     .seq
.e3:
    cmp     eax, 0xF4
    ja      .bad
    jne     .seq
    mov     r11d, 0x8F
.seq:
    mov     rax, r8
    sub     rax, rsi                    ; bytes available
    cmp     rax, 1
    jbe     .short
    push    rax
    movzx   eax, byte [rsi + 1]
    cmp     eax, r10d
    jb      .bad_pop
    cmp     eax, r11d
    ja      .bad_pop
    pop     rax
    cmp     ecx, 2
    je      .copy
    cmp     rax, 2
    jbe     .short
    push    rax
    movzx   eax, byte [rsi + 2]
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .bad_pop
    pop     rax
    cmp     ecx, 3
    je      .copy
    cmp     rax, 3
    jbe     .short
    movzx   eax, byte [rsi + 3]
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .bad
.copy:
    rep     movsb
    jmp     .l
.copy1:
    mov     [rdi], al
    inc     rdi
    inc     rsi
    jmp     .l
.bad_pop:
    pop     rax
.bad:
    inc     rsi
.fffd:
    mov     word [rdi], 0xBFEF
    mov     byte [rdi + 2], 0xBD
    add     rdi, 3
    jmp     .l
.short:                                 ; valid so far, but cut off
    test    edx, edx
    jz      .keep
    mov     rsi, r8                     ; final: the rest is one U+FFFD
    jmp     .fffd
.keep:
    mov     rcx, r8                     ; keep the tail at the front
    sub     rcx, rsi
    mov     [rel g_content_len], rcx
    mov     rax, rdi
    mov     rdi, r9
    rep     movsb
    mov     rdi, rax
    jmp     .len
.end:
    mov     qword [rel g_content_len], 0
.len:
    sub     rdi, [rel g_utf]
    mov     [rel g_utf_len], rdi
    ret

section .rodata
hex_digits:     db "0123456789abcdef"
s_no_mem:       db "no memory for the HTTP server", 0
s_continue:     db `HTTP/1.1 100 Continue\r\n\r\n`
s_h_len:        db "content-length:", 0
s_h_expect:     db "expect:", 0
s_h_auth:       db "authorization:", 0
s_h_te:         db "transfer-encoding:", 0
s_get:          db "GET", 0
s_post:         db "POST", 0
s_p_health:     db "/healthz", 0
s_p_ready:      db "/readyz", 0
s_p_models:     db "/v1/models", 0
s_p_chat:       db "/v1/chat/completions", 0
s_p_boot:       db "/v1/internal/boot", 0
s_p_off:        db "/v1/internal/poweroff", 0
s_p_reboot:     db "/v1/internal/reboot", 0
s_p_power:      db "/v1/internal/power", 0
s_p_event:      db "/v1/internal/power/event", 0
s_p_event_end:
%ifdef BM_CVM
s_p_attest:     db "/v1/attestation", 0
s_t_server:     db "server_error", 0
%endif
s_off:          db `{"status":"powering off"}\n`, 0
s_reboot:       db `{"status":"rebooting"}\n`, 0
s_c_busy:       db "busy", 0
s_m_waiters:    db "too many connections wait for the power event", 0
s_c_forbidden:  db "forbidden", 0
s_m_off:        db "needs a token (TIE_TOKEN in the user data or token= in LLM.CFG)", 0
s_ok:           db `ok\n`, 0
s_ready_w:      db "ready", 0
s_unprot:       db "; no memory protection: ", 0
s_nl_txt:       db `\n`, 0
s_tcp_off_txt:  db "; tcp per-peer cap off", 0
s_nl:           db `\n`, 0
s_sp:           db " ", 0
s_null:         db "null", 0
s_http11:       db "HTTP/1.1 ", 0
s_h_ctype:      db `\r\nContent-Type: `, 0
s_h_clen:       db `\r\nContent-Length: `, 0
s_h_close:      db `\r\nConnection: close\r\n\r\n`, 0
s_h_wwwauth:    db `\r\nWWW-Authenticate: Bearer`, 0
s_h_allow:      db `\r\nAllow: GET, POST`, 0
s_h_retry:      db `\r\nRetry-After: 1`, 0
s_ct_text:      db "text/plain; charset=utf-8", 0
s_ct_json:      db "application/json", 0
s_t_invalid:    db "invalid_request_error", 0
s_c_key:        db "invalid_api_key", 0
s_m_key:        db "missing or wrong bearer token", 0
s_c_method:     db "method_not_allowed", 0
s_m_post:       db "use POST", 0
s_m_get:        db "use GET", 0
s_c_notfound:   db "not_found", 0
s_m_notfound:   db "unknown path", 0
s_c_badreq:     db "bad_request", 0
s_m_badreq:     db "malformed, oversized or unsupported HTTP request", 0
s_models_a:     db `{"data":[{"context_length":`, 0
s_models_a2:    db `,"created":`, 0
s_models_b:     db `,"id":`, 0
s_models_b2:    db `,"max_model_len":`, 0
s_models_c:     db `,"object":"model","owned_by":"llm.asm"}],"object":"list"}\n`, 0
s_e_code:       db `{"error":{"code":`, 0
s_e_msg:        db `,"message":`, 0
s_e_param:      db `,"param":`, 0
s_e_type:       db `,"type":`, 0
s_e_end:        db "}}", 0
s_st_200:       db "OK", 0
s_st_400:       db "Bad Request", 0
s_st_401:       db "Unauthorized", 0
s_st_403:       db "Forbidden", 0
s_st_404:       db "Not Found", 0
s_st_405:       db "Method Not Allowed", 0
s_st_413:       db "Request Entity Too Large", 0
s_st_431:       db "Request Header Fields Too Large", 0
s_st_500:       db "Internal Server Error", 0
s_st_503:       db "Service Unavailable", 0

section .data
align 8
status_tab:
    dq      200, s_st_200, 400, s_st_400, 401, s_st_401, 403, s_st_403, 404, s_st_404
    dq      405, s_st_405, 413, s_st_413, 431, s_st_431, 503, s_st_503
    dq      0, s_st_500

section .bss
alignb 16
g_ob:           resq 1
g_resp:         resq 1
g_content:      resq 1
g_content_len:  resq 1
g_utf:          resq 1
g_utf_len:      resq 1
g_http_method:  resb 8
g_http_path:    resb 64
g_hdr:          resb 512
