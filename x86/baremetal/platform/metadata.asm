; ============================================================================
; metadata.asm -- the bearer token from the cloud's instance metadata service.
; The x86 counterpart of aarch64/baremetal/platform/metadata.s, rule for rule.
;
; After DHCP and before the HTTP server starts, md_token asks the metadata
; service of the cloud the network card belongs to for the instance's user
; data and takes the token from a line "TIE_TOKEN=<token>" in it:
;
;   ena    AWS    PUT /latest/api/token (IMDSv2 session), then
;                 GET /latest/user-data with X-aws-ec2-metadata-token
;   netvsc Azure  GET /metadata/instance/compute/userData?api-version=
;                 2021-01-01&format=text with Metadata: true (base64)
;   gvnic  Google GET /computeMetadata/v1/instance/attributes/user-data
;                 with Metadata-Flavor: Google
;
; all on 169.254.169.254:80, plain HTTP. virtio-net is Google's too when
; the ACPI tables were made by Google (FADT OEM id "Google": the card of its
; x86 machine types before gVNIC); elsewhere (QEMU, KVM hosts) it asks nobody
; unless metadata= in LLM.CFG names a cloud.
;
; Which token the server requires, first match wins:
;   1. TIE_TOKEN in the user data (empty or not 1 to 256 printable
;      characters: every /v1/ request is refused);
;   2. token= in LLM.CFG;
;   3. none: every /v1/ request is refused. A cloud instance never serves
;      without a token unless LLM.CFG says metadata=off.
; The token is never printed. A line TIE_ALLOW_UNPROTECTED_MEMORY=1 lets the image
; serve without memory protection (md_allow, main.asm); TIE_TCP_PEER_CONNS=N
; and TIE_ALLOW_UNPROTECTED_TCP=1 set the TCP per-peer cap (md_tcp, tcp.asm).
;
; The HTTP client is one TCP connection at a time with its own small state
; machine (tcp.asm only accepts connections): active open, the request in one
; segment, in-order receive into a buffer, FIN or Content-Length ends the
; answer. net.asm hands it ARP replies and the segments addressed to its port.
; ============================================================================

%include "bm.inc"

%define F_FIN           1
%define F_SYN           2
%define F_RST           4
%define F_PSH           8
%define F_ACK           16
%define S_IDLE          0
%define S_SYN           1               ; SYN sent
%define S_OPEN          2               ; connected, answer coming
%define S_DONE          3               ; FIN received
%define S_FAIL          4               ; reset, or the answer does not fit
%define S_CLOSED        5               ; over: late segments are acknowledged
%define BUF_SIZE        266240          ; 256 KiB of user data (Google's limit) and its header
%define REQ_MAX         768
%define TOKEN_MAX       256
%define ALLOW_LEN       29              ; "TIE_ALLOW_UNPROTECTED_MEMORY="
%define SESS_MAX        128
%define ATTEMPTS        3
%define RETRY_NS        1000000000      ; pause between attempts
%define REQ_NS          3000000000      ; one request: connect, send, answer
%define RTO_NS          250000000       ; first retransmission, doubled each time
%define ARP_NS          3000000000
%define ARP_EVERY_NS    500000000
%define C_AWS           1
%define C_AZURE         2
%define C_GCP           3
%define R_FOUND         0               ; md_fetch: user data in rdx, rcx
%define R_NONE          1               ;           the instance has none
%define R_FAIL          2               ;           no usable answer

extern net_rand
extern g_allow_unprot, tcp_cap_parse
extern g_cfg, g_nic_name, g_nic_mac, g_nic_mtu, g_net_ip, g_net_mask, g_net_gw, g_net_tx
extern plat_alloc, plat_clock_ns, net_poll, parse_ip, ip_send, inet_sum, nic_tx
extern k_streq, k_atou, k_memcpy, k_memset, k_memeq, kputs, kputu, acpi_find

section .text
global md_token, md_arp_input, md_tcp_input, g_md_lport, g_md_ip

; ----------------------------------------------------------------------------
; md_token(): settle g_cfg's token as described above
; rbx = g_cfg, r12d = cloud, r13 = start, r14d = result, r15 = user data,
; rbp = its length; the attempts left on the stack
; ----------------------------------------------------------------------------
md_token:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_cfg]
    xor     r12d, r12d
    mov     rdi, [rbx + CFG_METADATA]
    test    rdi, rdi
    jz      .auto
    lea     rsi, [rel s_auto]
    call    k_streq
    test    eax, eax
    jnz     .auto
    mov     rdi, [rbx + CFG_METADATA]
    lea     rsi, [rel s_off]
    call    k_streq
    test    eax, eax
    jnz     .ret
    mov     r12d, C_AWS
    mov     rdi, [rbx + CFG_METADATA]
    lea     rsi, [rel s_aws]
    call    k_streq
    test    eax, eax
    jnz     .cloud
    mov     r12d, C_AZURE
    mov     rdi, [rbx + CFG_METADATA]
    lea     rsi, [rel s_azure]
    call    k_streq
    test    eax, eax
    jnz     .cloud
    mov     r12d, C_GCP
    mov     rdi, [rbx + CFG_METADATA]
    lea     rsi, [rel s_gcp]
    call    k_streq
    test    eax, eax
    jnz     .cloud
    xor     r12d, r12d
    KPUTS   `metadata: metadata= is not auto, off, aws, azure or gcp; taken as auto\n`
.auto:
    mov     rdi, [rel g_nic_name]
    test    rdi, rdi
    jz      .ret
    mov     r12d, C_AWS
    lea     rsi, [rel s_n_ena]
    call    k_streq
    test    eax, eax
    jnz     .cloud
    mov     r12d, C_AZURE
    mov     rdi, [rel g_nic_name]
    lea     rsi, [rel s_n_netvsc]
    call    k_streq
    test    eax, eax
    jnz     .cloud
    mov     r12d, C_GCP
    mov     rdi, [rel g_nic_name]
    lea     rsi, [rel s_n_gvnic]
    call    k_streq
    test    eax, eax
    jnz     .cloud
    mov     edi, 'FACP'                 ; another card on Google's tables
    call    acpi_find
    test    rax, rax
    jz      .ret
    cmp     dword [rax + 10], 'Goog'    ; OEM id
    jne     .ret
    cmp     word [rax + 14], 'le'
    je      .cloud                      ; (r12d is C_GCP)
    jmp     .ret                        ; no cloud: LLM.CFG alone, as before

.cloud:
    mov     [rel g_md_cloud], r12
    mov     dword [rel g_md_ip], 0xFEA9FEA9 ; 169.254.169.254
    mov     dword [rel g_md_port], 0x5000   ; port 80, network order
    mov     rdi, [rbx + CFG_MD_ADDR]    ; metadata_addr=A.B.C.D[:PORT] (tests)
    test    rdi, rdi
    jz      .buf
    call    parse_ip
    mov     [rel g_md_ip], eax
    cmp     byte [rdx], ':'
    jne     .buf
    lea     rdi, [rdx + 1]
    call    k_atou
    xchg    al, ah
    movzx   eax, ax
    mov     [rel g_md_port], eax
.buf:
    mov     edi, BUF_SIZE
    call    plat_alloc
    mov     [rel g_md_buf], rax
    call    plat_clock_ns
    mov     r13, rax                    ; start
    mov     r14d, R_FAIL
    cmp     qword [rel g_md_buf], 0
    je      .result
    call    md_resolve
    test    rax, rax
    jnz     .result
    mov     qword [rsp], ATTEMPTS
.try:
    mov     edi, r12d
    call    md_fetch
    mov     r14d, eax
    mov     r15, rdx
    mov     rbp, rcx
    cmp     r14d, R_FAIL
    jne     .result
    cmp     qword [rel g_md_why], 2     ; too large or not base64: no point asking again
    jae     .result
    dec     qword [rsp]
    jz      .result
    call    plat_clock_ns               ; a second before the next try
    mov     rcx, RETRY_NS
    add     rax, rcx
    mov     r15, rax
.pause:
    call    net_poll
    call    plat_clock_ns
    cmp     rax, r15
    jb      .pause
    jmp     .try

.result:
    cmp     r14d, R_FOUND
    jne     .not_found
    mov     rdi, r15
    mov     rsi, rbp
    call    md_allow
    mov     rdi, r15
    mov     rsi, rbp
    call    md_tcp
    mov     rdi, r15
    mov     rsi, rbp
    call    md_userdata
    mov     r14d, eax
    mov     rdi, [rel g_md_buf]         ; nothing of the answer stays in memory
    xor     esi, esi
    mov     edx, BUF_SIZE
    call    k_memset
    test    r14d, r14d
    jz      .none
    lea     rax, [rel g_md_token]
    mov     [rbx + CFG_TOKEN], rax
    cmp     r14d, 1
    jne     .unusable
    KPUTS   "metadata: token from the "
    call    put_cloud
    KPUTS   " user data"
    jmp     .ms
.unusable:
    KPUTS   "metadata: TIE_TOKEN in the "
    call    put_cloud
    KPUTS   " user data is not 1 to 256 printable characters: every /v1/ request is refused"
    jmp     .ms
.not_found:
    cmp     r14d, R_NONE
    jne     .fail
.none:
    KPUTS   "metadata: no TIE_TOKEN in the "
    call    put_cloud
    KPUTS   " user data"
    jmp     .disk
.fail:
    KPUTS   "metadata: nothing from the "
    call    put_cloud
    KPUTS   " metadata service ("
    lea     rax, [rel why_text]
    mov     rcx, [rel g_md_why]
    mov     rdi, [rax + rcx * 8]
    call    kputs
    mov     rdi, [rel g_md_status]
    test    rdi, rdi
    jz      .why_end
    call    kputu
.why_end:
    KPUTS   ")"
.disk:
    cmp     qword [rbx + CFG_TOKEN], 0
    je      .nodisk
    KPUTS   "; the token= of LLM.CFG is used"
    jmp     .ms
.nodisk:
    lea     rax, [rel s_empty]          ; an empty token matches no request (http.asm)
    mov     [rbx + CFG_TOKEN], rax
    KPUTS   "; no token= in LLM.CFG: every /v1/ request is refused"
.ms:
    cmp     qword [rel g_md_v1], 0
    je      .took
    KPUTS   "; without an IMDSv2 session"
.took:
    KPUTS   " ("
    call    plat_clock_ns
    sub     rax, r13
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    mov     rdi, rax
    call    kputu
    KPUTS   ` ms)\n`
    lea     rdi, [rel g_md_req]
    xor     esi, esi
    mov     edx, REQ_MAX
    call    k_memset
    lea     rdi, [rel g_md_sess]
    xor     esi, esi
    mov     edx, SESS_MAX + 8
    call    k_memset
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

put_cloud:
    lea     rax, [rel cloud_text]
    mov     rcx, [rel g_md_cloud]
    mov     rdi, [rax + rcx * 8]
    jmp     kputs

; ----------------------------------------------------------------------------
; md_fetch(edi = cloud) -> rax = R_FOUND (rdx = user data, rcx = length),
; R_NONE or R_FAIL (g_md_why, g_md_status say why)
; ----------------------------------------------------------------------------
md_fetch:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     qword [rel g_md_why], 0
    mov     qword [rel g_md_status], 0
    cmp     ebx, C_AWS
    jne     .azure
    ; IMDSv2: a session token first; without one, IMDSv1 may still answer
    call    rq_reset
    lea     rdi, [rel s_aws_put]
    call    rq_s
    call    md_get
    test    rax, rax
    jz      .failed
    xor     r12d, r12d                  ; session token length
    cmp     rax, 200
    jne     .v1
    test    rcx, rcx
    jz      .v1
    cmp     rcx, SESS_MAX
    ja      .v1
    mov     r12, rcx
    lea     rdi, [rel g_md_sess]
    mov     rsi, rdx
    mov     rdx, rcx
    call    k_memcpy
    mov     byte [rax], 0
    lea     rsi, [rel g_md_sess]        ; it goes into a header: printable only
    xor     ecx, ecx
.pr:
    movzx   eax, byte [rsi + rcx]
    sub     eax, 0x21
    cmp     eax, 0x7E - 0x21
    jbe     .pr_ok
    xor     r12d, r12d
.pr_ok:
    inc     rcx
    cmp     rcx, r12
    jb      .pr
.v1:
    xor     eax, eax
    test    r12, r12
    sete    al
    mov     [rel g_md_v1], rax
    call    rq_reset
    lea     rdi, [rel s_aws_get]
    call    rq_s
    test    r12, r12
    jz      .close
    lea     rdi, [rel s_aws_hdr]
    call    rq_s
    lea     rdi, [rel g_md_sess]
    call    rq_s
    lea     rdi, [rel s_crlf]
    call    rq_s
.close:
    lea     rdi, [rel s_close]
    call    rq_s
    call    md_get
    jmp     .plain

.azure:
    cmp     ebx, C_AZURE
    jne     .gcp
    call    rq_reset
    lea     rdi, [rel s_az_get]
    call    rq_s
    call    md_get
    test    rax, rax
    jz      .failed
    cmp     rax, 404
    je      .none
    cmp     rax, 200
    jne     .status
    test    rcx, rcx
    jz      .none                       ; no user data: an empty answer
    mov     r12, rdx
    mov     rdi, rdx
    mov     rsi, rcx
    call    md_b64
    test    rax, rax
    js      .not_b64
    jz      .none
    mov     rcx, rax
    mov     rdx, r12
    jmp     .found
.not_b64:
    mov     qword [rel g_md_why], 3
    jmp     .failed

.gcp:
    call    rq_reset
    lea     rdi, [rel s_gcp_get]
    call    rq_s
    call    md_get
.plain:
    test    rax, rax
    jz      .failed
    cmp     rax, 404
    je      .none
    cmp     rax, 200
    jne     .status
    test    rcx, rcx
    jz      .none
.found:
    mov     eax, R_FOUND
    jmp     .r
.none:
    mov     eax, R_NONE
    jmp     .r
.status:
    mov     [rel g_md_status], rax
    mov     qword [rel g_md_why], 1
.failed:
    mov     eax, R_FAIL
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; request buffer: rq_reset(), rq_s(rdi = NUL-terminated string)
rq_reset:
    mov     qword [rel g_md_rlen], 0
    ret
rq_s:
    lea     rsi, [rel g_md_req]
    mov     rcx, [rel g_md_rlen]
.l: movzx   eax, byte [rdi]
    test    eax, eax
    jz      .e
    cmp     rcx, REQ_MAX
    jae     .e
    mov     [rsi + rcx], al
    inc     rcx
    inc     rdi
    jmp     .l
.e: mov     [rel g_md_rlen], rcx
    ret

; ----------------------------------------------------------------------------
; md_resolve() -> rax = 0 when g_md_mac holds the Ethernet address of the next
; hop to the metadata service: the service itself if it is on our subnet,
; otherwise the gateway (every cloud routes 169.254.169.254 that way)
; ----------------------------------------------------------------------------
md_resolve:
    push    rbx
    push    r12
    push    r13
    mov     ebx, [rel g_md_ip]
    mov     eax, [rel g_net_ip]
    xor     eax, ebx
    test    eax, [rel g_net_mask]
    jz      .ask
    mov     eax, [rel g_net_gw]
    test    eax, eax
    jz      .ask
    mov     ebx, eax
.ask:
    mov     [rel g_md_arp_ip], ebx
    mov     qword [rel g_md_mac_ok], 0
    call    plat_clock_ns
    mov     r12, ARP_NS
    add     r12, rax                    ; give up
    xor     r13d, r13d                  ; next request
.l: call    plat_clock_ns
    cmp     rax, r13
    jb      .poll
    mov     r13, ARP_EVERY_NS
    add     r13, rax
    call    arp_ask
.poll:
    call    net_poll
    cmp     qword [rel g_md_mac_ok], 0
    jne     .got
    call    plat_clock_ns
    cmp     rax, r12
    jb      .l
    mov     qword [rel g_md_why], 4     ; no ARP answer
    mov     eax, 1
    jmp     .r
.got:
    mov     dword [rel g_md_arp_ip], 0
    xor     eax, eax
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; broadcast "who has g_md_arp_ip"
arp_ask:
    push    rbx
    lea     rbx, [rel g_net_tx]
    mov     rdi, rbx
    xor     esi, esi
    mov     edx, 60
    call    k_memset
    mov     dword [rbx], -1             ; destination: everyone
    mov     word [rbx + 4], -1
    mov     eax, [rel g_nic_mac]
    mov     cx, [rel g_nic_mac + 4]
    mov     [rbx + 6], eax
    mov     [rbx + 10], cx
    mov     [rbx + 22], eax             ; sender hardware address
    mov     [rbx + 26], cx
    mov     word [rbx + 12], 0x0608
    mov     rax, 0x0100040600080100     ; ethernet, IPv4, 6, 4, request
    mov     [rbx + 14], rax
    mov     eax, [rel g_net_ip]
    mov     [rbx + 28], eax
    mov     eax, [rel g_md_arp_ip]
    mov     [rbx + 38], eax
    mov     rdi, rbx
    mov     esi, 60
    call    nic_tx
    pop     rbx
    ret

; md_arp_input(rdi = ARP reply frame): the next hop's address, if asked for
md_arp_input:                           ; (taken only as on ARM, metadata.s)
    mov     eax, [rel g_md_arp_ip]
    test    eax, eax
    jz      .r                          ; nothing asked
    cmp     qword [rel g_md_mac_ok], 0
    jne     .r                          ; already answered
    cmp     [rdi + 28], eax             ; sender protocol address
    jne     .r
    mov     eax, [rel g_net_ip]         ; target protocol address: us
    cmp     [rdi + 38], eax
    jne     .r
    mov     eax, [rel g_nic_mac]
    movzx   ecx, word [rel g_nic_mac + 4]
    cmp     [rdi + 32], eax             ; target hardware address: us
    jne     .r
    cmp     [rdi + 36], cx
    jne     .r
    test    byte [rdi + 22], 1          ; a group address is no next hop
    jnz     .r
    mov     eax, [rdi + 22]
    or      ax, [rdi + 26]
    test    eax, eax                    ; nor is zero
    jz      .r
    mov     eax, [rdi + 22]             ; sender hardware address
    mov     cx, [rdi + 26]
    mov     [rel g_md_mac], eax
    mov     [rel g_md_mac + 4], cx
    mov     qword [rel g_md_mac_ok], 1
.r: ret

; ----------------------------------------------------------------------------
; md_get(): send g_md_req on a new connection -> rax = HTTP status (0: no
; usable answer), rdx = body, rcx = its length (in g_md_buf)
; rbx = deadline, r12 = retransmission interval, r13 = next retransmission
; ----------------------------------------------------------------------------
md_get:
    push    rbx
    push    r12
    push    r13
    mov     qword [rel g_md_len], 0
    mov     qword [rel g_md_acked], 0
    call    net_rand                    ; sequence number and port: unpredictable
    mov     [rel g_md_iss], eax
    mov     ecx, [rel g_md_lport]       ; a new port each time, 49152 and up
    xchg    cl, ch
    and     ecx, 0x3FFF
    inc     ecx
    shr     eax, 4
    xor     ecx, eax
    and     ecx, 0x3FFF
    or      ecx, 0xC000
    xchg    cl, ch
    mov     [rel g_md_lport], ecx
    mov     qword [rel g_md_state], S_SYN
    call    md_syn
    call    plat_clock_ns
    mov     rbx, REQ_NS
    add     rbx, rax                    ; deadline
    mov     r12, RTO_NS
    lea     r13, [rax + r12]            ; next retransmission
.l: call    net_poll
    mov     rax, [rel g_md_state]
    cmp     rax, S_FAIL
    je      .failed
    cmp     rax, S_DONE
    je      .got
    cmp     rax, S_OPEN
    jne     .room
    mov     rdi, [rel g_md_buf]
    mov     rsi, [rel g_md_len]
    call    md_head
    test    rax, rax
    jz      .room
    test    rdx, rdx
    js      .room
    add     rax, rdx
    cmp     [rel g_md_len], rax
    jae     .got                        ; all of Content-Length is in
.room:
    cmp     qword [rel g_md_state], S_OPEN
    jne     .timers
    cmp     qword [rel g_md_len], BUF_SIZE - 2048 ; less room than a segment and not over:
    jb      .timers                     ; it does not fit
    mov     qword [rel g_md_big], 1
    jmp     .abort
.timers:
    call    plat_clock_ns
    cmp     rax, rbx
    jae     .timeout
    cmp     rax, r13
    jb      .l
    shl     r12, 1
    lea     r13, [rax + r12]
    cmp     qword [rel g_md_state], S_SYN
    jne     .resend
    call    md_syn
    jmp     .l
.resend:
    cmp     qword [rel g_md_acked], 0
    jne     .l
    call    md_send_req
    jmp     .l
.got:
    mov     edi, F_FIN | F_ACK
    mov     esi, [rel g_md_snd_nxt]
    xor     edx, edx
    xor     ecx, ecx
    call    md_seg
    inc     dword [rel g_md_snd_nxt]
    mov     qword [rel g_md_state], S_CLOSED
    mov     rdi, [rel g_md_buf]
    mov     rsi, [rel g_md_len]
    call    md_parse
    jmp     .r
.timeout:
    cmp     qword [rel g_md_state], S_OPEN
    jne     .failed
.abort:
    mov     edi, F_RST | F_ACK          ; connected: tell the peer we have gone
    mov     esi, [rel g_md_snd_nxt]
    xor     edx, edx
    xor     ecx, ecx
    call    md_seg
.failed:
    cmp     qword [rel g_md_big], 0
    je      .closed
    mov     qword [rel g_md_why], 2     ; the answer does not fit
.closed:
    mov     qword [rel g_md_state], S_CLOSED
    xor     eax, eax
    xor     edx, edx
    xor     ecx, ecx
.r: pop     r13
    pop     r12
    pop     rbx
    ret

md_syn:
    mov     edi, F_SYN
    mov     esi, [rel g_md_iss]
    xor     edx, edx
    xor     ecx, ecx
    jmp     md_seg
md_send_req:
    mov     edi, F_PSH | F_ACK
    mov     esi, [rel g_md_iss]
    inc     esi
    lea     rdx, [rel g_md_req]
    mov     rcx, [rel g_md_rlen]
    jmp     md_seg
md_ack:
    mov     edi, F_ACK
    mov     esi, [rel g_md_snd_nxt]
    xor     edx, edx
    xor     ecx, ecx
    jmp     md_seg

; md_seg(edi = flags, esi = sequence number, rdx = data, rcx = length): one
; segment to the metadata service with the current acknowledgement and window
; rbx = TCP header, r12 = header length, r13 = data length
md_seg:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r14d, edi
    mov     r15, rdx
    mov     r13, rcx
    lea     rbx, [rel g_net_tx + 34]    ; TCP header
    mov     ax, [rel g_md_lport]
    mov     [rbx], ax
    mov     ax, [rel g_md_port]
    mov     [rbx + 2], ax
    bswap   esi
    mov     [rbx + 4], esi
    xor     eax, eax
    test    r14d, F_ACK
    jz      .ack
    mov     eax, [rel g_md_rcv_nxt]
    bswap   eax
.ack:
    mov     [rbx + 8], eax
    mov     r12d, 20
    test    r14d, F_SYN
    jz      .hl
    mov     r12d, 24                    ; SYN: MSS option, the card's MTU less 40
    mov     rax, [rel g_nic_mtu]
    sub     eax, 40
    xchg    al, ah
    shl     eax, 16
    or      eax, 0x0402
    mov     [rbx + 20], eax
.hl:
    mov     eax, r12d
    shl     eax, 2
    mov     [rbx + 12], al
    mov     [rbx + 13], r14b
    mov     eax, BUF_SIZE               ; window: room left in the buffer
    sub     rax, [rel g_md_len]
    cmp     rax, 0xFFFF
    jb      .win
    mov     eax, 0xFFFF
.win:
    xchg    al, ah
    mov     [rbx + 14], ax
    mov     dword [rbx + 16], 0
    test    r13, r13
    jz      .sum
    lea     rdi, [rbx + r12]
    mov     rsi, r15
    mov     rdx, r13
    call    k_memcpy
.sum:
    add     r13, r12                    ; TCP length
    mov     eax, [rel g_net_ip]         ; pseudo header
    mov     ecx, [rel g_md_ip]
    movzx   edx, ax
    shr     eax, 16
    add     edx, eax
    movzx   eax, cx
    add     edx, eax
    shr     ecx, 16
    add     edx, ecx
    add     edx, 0x0600
    mov     eax, r13d
    xchg    al, ah
    movzx   eax, ax
    add     edx, eax
    mov     rdi, rbx
    mov     rsi, r13
    call    inet_sum
    not     eax
    mov     [rbx + 16], ax
    lea     rdi, [rel g_md_mac]
    mov     esi, [rel g_md_ip]
    mov     edx, 6
    mov     rcx, r13
    mov     r8d, [rel g_net_ip]
    call    ip_send
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; md_tcp_input(rdi = IP header, rsi = TCP header, rdx = TCP length): a segment
; from the metadata service to our port (net.asm has checked the addresses)
; rbx = TCP header, r12 = TCP length, r13d = flags, r14d = sequence,
; r15d = acknowledgement, rbp = data; its length on the stack
; ----------------------------------------------------------------------------
md_tcp_input:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rsi
    mov     r12, rdx
    cmp     r12, 20
    jb      .r
    movzx   ecx, byte [rbx + 12]
    shr     ecx, 4
    shl     ecx, 2                      ; header length
    cmp     ecx, 20
    jb      .r
    cmp     rcx, r12
    ja      .r
    lea     rbp, [rbx + rcx]            ; data
    mov     rax, r12
    sub     rax, rcx
    mov     [rsp], rax                  ; its length
    mov     eax, [rdi + 12]             ; checksum with the pseudo header
    mov     ecx, [rdi + 16]
    movzx   edx, ax
    shr     eax, 16
    add     edx, eax
    movzx   eax, cx
    add     edx, eax
    shr     ecx, 16
    add     edx, ecx
    add     edx, 0x0600
    mov     eax, r12d
    xchg    al, ah
    movzx   eax, ax
    add     edx, eax
    mov     rdi, rbx
    mov     rsi, r12
    call    inet_sum
    cmp     eax, 0xFFFF
    jne     .r
    movzx   r13d, byte [rbx + 13]       ; flags
    mov     r14d, [rbx + 4]
    bswap   r14d                        ; sequence number
    mov     r15d, [rbx + 8]
    bswap   r15d                        ; acknowledgement
    mov     rax, [rel g_md_state]
    test    r13d, F_RST
    jz      .not_rst
    ; RST: taken if it acknowledges our SYN, or is at the next sequence number
    cmp     rax, S_SYN
    jne     .rst_open
    test    r13d, F_ACK
    jz      .r
    mov     ecx, [rel g_md_iss]
    inc     ecx
    cmp     r15d, ecx
    jne     .r
    jmp     .rst
.rst_open:
    cmp     rax, S_OPEN
    jne     .r
    cmp     r14d, [rel g_md_rcv_nxt]
    jne     .r
.rst:
    mov     qword [rel g_md_state], S_FAIL
    jmp     .r
.not_rst:
    cmp     rax, S_SYN
    jne     .est
    mov     ecx, r13d
    and     ecx, F_SYN | F_ACK
    cmp     ecx, F_SYN | F_ACK
    jne     .r
    mov     ecx, [rel g_md_iss]
    inc     ecx
    cmp     r15d, ecx
    jne     .r
    inc     r14d
    mov     [rel g_md_rcv_nxt], r14d
    add     ecx, [rel g_md_rlen]
    mov     [rel g_md_snd_nxt], ecx
    mov     qword [rel g_md_state], S_OPEN
    call    md_send_req                 ; acknowledges the SYN as well
    jmp     .r
.est:
    cmp     rax, S_OPEN
    je      .in
    cmp     rax, S_DONE
    je      .in
    cmp     rax, S_CLOSED
    jne     .r
.in:
    test    r13d, F_SYN
    jz      .noack
    cmp     rax, S_OPEN                 ; SYN-ACK again: our request was lost
    jne     .r
    call    md_send_req
    jmp     .r
.noack:
    test    r13d, F_ACK
    jz      .data
    cmp     r15d, [rel g_md_snd_nxt]
    jne     .data
    mov     qword [rel g_md_acked], 1
.data:
    cmp     qword [rsp], 0
    jne     .seq
    test    r13d, F_FIN                 ; a bare ACK: nothing to answer
    jz      .r
.seq:
    cmp     r14d, [rel g_md_rcv_nxt]
    jne     .ack                        ; not the next byte: say what we have
    mov     rcx, [rsp]
    test    rcx, rcx
    jz      .fin
    cmp     qword [rel g_md_state], S_OPEN
    jne     .taken                      ; after the answer: taken, not kept
    mov     rax, [rel g_md_len]
    add     rax, rcx
    cmp     rax, BUF_SIZE
    ja      .big
    mov     rdi, [rel g_md_buf]
    add     rdi, [rel g_md_len]
    mov     [rel g_md_len], rax
    mov     rsi, rbp
    mov     rdx, rcx
    call    k_memcpy
.taken:
    mov     eax, [rsp]
    add     [rel g_md_rcv_nxt], eax
.fin:
    test    r13d, F_FIN
    jz      .ack
    inc     dword [rel g_md_rcv_nxt]
    cmp     qword [rel g_md_state], S_OPEN
    jne     .ack
    mov     qword [rel g_md_state], S_DONE
.ack:
    call    md_ack
    jmp     .r
.big:
    mov     qword [rel g_md_big], 1
    mov     qword [rel g_md_state], S_FAIL
.r: add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; md_head(rdi = answer, rsi = length) -> rax = offset of the body (0 while the
; header is incomplete), rdx = Content-Length (-1 if none), rcx = 1 if chunked
; rbx = answer, r12 = Content-Length, r13 = chunked, r14 = body offset,
; r15 = end of the header lines, rbp = line
; ----------------------------------------------------------------------------
md_head:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, -1                     ; Content-Length
    xor     r13d, r13d                  ; chunked
    xor     r14d, r14d
    cmp     rsi, 4
    jb      .done
    lea     rcx, [rsi - 3]              ; find CR LF CR LF
    xor     eax, eax
.find:
    cmp     rax, rcx
    jae     .done
    cmp     dword [rbx + rax], 0x0A0D0A0D
    je      .hdr
    inc     rax
    jmp     .find
.hdr:
    lea     r14, [rax + 4]              ; body offset
    lea     r15, [rbx + rax]            ; end of the header lines
    mov     rbp, rbx                    ; each line: after its LF
.line:
    cmp     rbp, r15
    jae     .done
    movzx   eax, byte [rbp]
    inc     rbp
    cmp     eax, `\n`
    jne     .line
    mov     rdi, rbp
    lea     rsi, [rel s_h_len]
    call    hmatch
    test    rax, rax
    jz      .te
    mov     rdi, rax
    call    k_atou
    mov     r12, rax
    jmp     .line
.te:
    mov     rdi, rbp
    lea     rsi, [rel s_h_te]
    call    hmatch
    test    rax, rax
    jz      .line
    mov     rdi, rax
    lea     rsi, [rel s_chunked]
    call    hmatch
    xor     r13d, r13d
    test    rax, rax
    setnz   r13b
    jmp     .line
.done:
    mov     rax, r14
    mov     rdx, r12
    mov     rcx, r13
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; hmatch(rdi = text, rsi = lower-case word) -> rax = what follows it, blanks
; skipped, or 0 if the text does not start with the word (letters in any case)
hmatch:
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

; md_parse(rdi = answer, rsi = length) -> rax = status (0 if it is not a whole
; HTTP answer), rdx = body, rcx = its length (chunks joined in place)
md_parse:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    cmp     r12, 16
    jb      .bad
    lea     rsi, [rel s_http1]
    mov     edx, 7
    call    k_memeq
    test    eax, eax
    jz      .bad
    xor     r13d, r13d                  ; status: three digits at 9
    mov     ecx, 9
.d: movzx   eax, byte [rbx + rcx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .bad
    imul    r13, r13, 10
    add     r13, rax
    inc     ecx
    cmp     ecx, 12
    jb      .d
    mov     rdi, rbx
    mov     rsi, r12
    call    md_head
    test    rax, rax
    jz      .bad
    add     rbx, rax                    ; body
    sub     r12, rax                    ; bytes after the header
    test    rcx, rcx
    jz      .plain
    mov     rdi, rbx
    mov     rsi, r12
    call    md_unchunk
    test    rax, rax
    js      .bad
    mov     r12, rax
    jmp     .ok
.plain:
    test    rdx, rdx                    ; no Content-Length: up to the FIN
    js      .ok
    cmp     r12, rdx
    jb      .bad                        ; cut short
    mov     r12, rdx
.ok:
    mov     rax, r13
    mov     rdx, rbx
    mov     rcx, r12
    jmp     .r
.bad:
    xor     eax, eax
    xor     edx, edx
    xor     ecx, ecx
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; md_unchunk(rdi = chunked body, rsi = length) -> rax = length of the data,
; joined in place, or -1 if malformed
; rsi = source, r8 = end, r9 = destination, r10 = start, r11 = chunk size
md_unchunk:
    mov     r8, rdi
    add     r8, rsi                     ; end
    mov     rsi, rdi                    ; source
    mov     r9, rdi                     ; destination
    mov     r10, rdi                    ; start
.chunk:
    xor     r11d, r11d                  ; chunk size, hex
    xor     ecx, ecx                    ; digits
.hex:
    cmp     rsi, r8
    jae     .bad
    movzx   eax, byte [rsi]
    lea     edx, [rax - '0']
    cmp     edx, 9
    jbe     .digit
    or      eax, 0x20
    lea     edx, [rax - 'a']
    cmp     edx, 5
    ja      .ext
    add     edx, 10
.digit:
    shl     r11, 4
    add     r11, rdx
    inc     rsi
    inc     ecx
    cmp     r11, BUF_SIZE
    ja      .bad
    jmp     .hex
.ext:
    test    ecx, ecx
    jz      .bad
.eol:
    cmp     rsi, r8                     ; extensions, CR LF
    jae     .bad
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     eax, `\n`
    jne     .eol
    test    r11, r11
    jz      .last                       ; last chunk
    mov     rax, r8
    sub     rax, rsi
    lea     rdx, [r11 + 2]
    cmp     rax, rdx
    jb      .bad
    cmp     word [rsi + r11], 0x0A0D
    jne     .bad
    mov     rdi, r9                     ; destination never passes the source
    mov     rcx, r11
    rep     movsb
    mov     r9, rdi
    add     rsi, 2
    jmp     .chunk
.last:
    mov     rax, r9
    sub     rax, r10
    ret
.bad:
    mov     rax, -1
    ret

; md_b64(rdi = base64 text, rsi = length) -> rax = bytes decoded in place, or
; -1 if a byte is neither base64 nor a blank. Stops at the first '='.
md_b64:
    mov     r8, rdi                     ; start
    lea     r9, [rdi + rsi]             ; end
    mov     r10, rdi                    ; destination
    xor     edx, edx                    ; bits
    xor     ecx, ecx                    ; how many
.l: cmp     rdi, r9
    jae     .done
    movzx   eax, byte [rdi]
    inc     rdi
    cmp     eax, ' '
    je      .l
    cmp     eax, `\r`
    je      .l
    cmp     eax, `\n`
    je      .l
    cmp     eax, `\t`
    je      .l
    cmp     eax, '='
    je      .done
    lea     esi, [rax - 'A']
    cmp     esi, 25
    jbe     .v
    lea     esi, [rax - 'a']
    cmp     esi, 25
    lea     esi, [rsi + 26]
    jbe     .v
    lea     esi, [rax - '0']
    cmp     esi, 9
    lea     esi, [rsi + 52]
    jbe     .v
    mov     esi, 62
    cmp     eax, '+'
    je      .v
    mov     esi, 63
    cmp     eax, '/'
    jne     .bad
.v: shl     edx, 6
    or      edx, esi
    add     ecx, 6
    cmp     ecx, 8
    jb      .l
    sub     ecx, 8
    mov     eax, edx
    shr     eax, cl
    mov     [r10], al
    inc     r10
    jmp     .l
.done:
    mov     rax, r10
    sub     rax, r8
    ret
.bad:
    mov     rax, -1
    ret

; md_allow(rdi = user data, rsi = length): the last line that starts with
; TIE_ALLOW_UNPROTECTED_MEMORY= sets g_allow_unprot (main.asm) to 1 if its value,
; trailing CR and blanks aside, is "1", else 2; no such line leaves it 0.
md_allow:
    push    rbx
    push    rbp
    push    r12
    mov     rbx, rdi                    ; line start
    lea     r12, [rdi + rsi]            ; end
.line:
    cmp     rbx, r12
    jae     .done
    mov     rbp, rbx                    ; line end
.eol:
    cmp     rbp, r12
    jae     .have
    cmp     byte [rbp], `\n`
    je      .have
    inc     rbp
    jmp     .eol
.have:
    mov     rax, rbp
    sub     rax, rbx
    cmp     rax, ALLOW_LEN
    jb      .next
    mov     rdi, rbx
    lea     rsi, [rel s_allow]
    mov     edx, ALLOW_LEN
    call    k_memeq
    test    eax, eax
    jz      .next
    lea     rdx, [rbx + ALLOW_LEN]      ; value
    mov     rcx, rbp                    ; trailing CR and blanks are not the value's
.trim:
    cmp     rcx, rdx
    jbe     .trimmed
    movzx   eax, byte [rcx - 1]
    cmp     eax, `\r`
    je      .t
    cmp     eax, ' '
    je      .t
    cmp     eax, `\t`
    jne     .trimmed
.t: dec     rcx
    jmp     .trim
.trimmed:
    mov     eax, 2
    sub     rcx, rdx
    cmp     rcx, 1
    jne     .set
    cmp     byte [rdx], '1'
    jne     .set
    mov     eax, 1
.set:
    mov     [rel g_allow_unprot], rax
.next:
    lea     rbx, [rbp + 1]
    jmp     .line
.done:
    pop     r12
    pop     rbp
    pop     rbx
    ret

; md_line(rdi = user data, rsi = length, rdx = key, rcx = its length) ->
; rax = the value of the last line that starts with the key, rdx = its length
; (trailing CR and blanks aside); rax = 0 if no line does.
md_line:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi                    ; line start
    lea     r12, [rdi + rsi]            ; end
    mov     r13, rdx                    ; key
    mov     r14, rcx                    ; its length
    xor     r15d, r15d                  ; value
    mov     qword [rsp], 0              ; its length
.line:
    cmp     rbx, r12
    jae     .done
    mov     rbp, rbx                    ; line end
.eol:
    cmp     rbp, r12
    jae     .have
    cmp     byte [rbp], `\n`
    je      .have
    inc     rbp
    jmp     .eol
.have:
    mov     rax, rbp
    sub     rax, rbx
    cmp     rax, r14
    jb      .next
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, r14
    call    k_memeq
    test    eax, eax
    jz      .next
    lea     rdx, [rbx + r14]            ; value
    mov     rcx, rbp
.trim:
    cmp     rcx, rdx
    jbe     .trimmed
    movzx   eax, byte [rcx - 1]
    cmp     eax, `\r`
    je      .t
    cmp     eax, ' '
    je      .t
    cmp     eax, `\t`
    jne     .trimmed
.t: dec     rcx
    jmp     .trim
.trimmed:
    mov     r15, rdx
    sub     rcx, rdx
    mov     [rsp], rcx
.next:
    lea     rbx, [rbp + 1]
    jmp     .line
.done:
    mov     rax, r15
    mov     rdx, [rsp]
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; md_tcp(rdi = user data, rsi = length): TIE_TCP_PEER_CONNS= sets g_md_tcp_cap
; (N, or -1 if not 1 to 32), TIE_ALLOW_UNPROTECTED_TCP= sets g_md_tcp_off (1
; if "1", else 2); the last such line of each counts, none leaves 0 (tcp.asm,
; tcp_cap_note). As metadata.s on ARM.
md_tcp:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    lea     rdx, [rel s_tcp_cap]
    mov     ecx, 19
    call    md_line
    test    rax, rax
    jz      .off
    mov     rdi, rax
    mov     rsi, rdx
    call    tcp_cap_parse
    mov     [rel g_md_tcp_cap], rax
.off:
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [rel s_tcp_off]
    mov     ecx, 26
    call    md_line
    test    rax, rax
    jz      .r
    mov     ecx, 2
    cmp     rdx, 1
    jne     .set
    cmp     byte [rax], '1'
    jne     .set
    mov     ecx, 1
.set:
    mov     [rel g_md_tcp_off], rcx
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; md_userdata(rdi = user data, rsi = length) -> rax = 0 if no line starts with
; TIE_TOKEN=, 1 if the last such line holds a usable token (now in
; g_md_token), 2 if it does not (g_md_token is empty)
; rbx = line start, r12 = end, r13 = value, r14 = its length, r15 = found,
; rbp = line end
md_userdata:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    lea     r12, [rdi + rsi]
    xor     r13d, r13d
    xor     r14d, r14d
    xor     r15d, r15d
.line:
    cmp     rbx, r12
    jae     .scanned
    mov     rbp, rbx                    ; line end
.eol:
    cmp     rbp, r12
    jae     .have
    cmp     byte [rbp], `\n`
    je      .have
    inc     rbp
    jmp     .eol
.have:
    mov     rax, rbp
    sub     rax, rbx
    cmp     rax, 10
    jb      .next
    mov     rdi, rbx
    lea     rsi, [rel s_key]
    mov     edx, 10
    call    k_memeq
    test    eax, eax
    jz      .next
    mov     r15d, 1
    lea     r13, [rbx + 10]
    mov     rcx, rbp                    ; trailing CR and blanks are not the token's
.trim:
    cmp     rcx, r13
    jbe     .trimmed
    movzx   eax, byte [rcx - 1]
    cmp     eax, `\r`
    je      .t
    cmp     eax, ' '
    je      .t
    cmp     eax, `\t`
    jne     .trimmed
.t: dec     rcx
    jmp     .trim
.trimmed:
    mov     r14, rcx
    sub     r14, r13
.next:
    lea     rbx, [rbp + 1]
    jmp     .line
.scanned:
    xor     eax, eax
    test    r15d, r15d
    jz      .r
    mov     byte [rel g_md_token], 0
    mov     eax, 2
    test    r14, r14
    jz      .r
    cmp     r14, TOKEN_MAX
    ja      .r
    xor     ecx, ecx
.pr:
    movzx   edx, byte [r13 + rcx]
    sub     edx, 0x21
    cmp     edx, 0x7E - 0x21
    ja      .r
    inc     rcx
    cmp     rcx, r14
    jb      .pr
    lea     rdi, [rel g_md_token]
    mov     rsi, r13
    mov     rdx, r14
    call    k_memcpy
    mov     byte [rax], 0
    mov     eax, 1
.r: add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
s_auto:         db "auto", 0
s_off:          db "off", 0
s_aws:          db "aws", 0
s_azure:        db "azure", 0
s_gcp:          db "gcp", 0
s_n_ena:        db "ena", 0
s_n_netvsc:     db "netvsc", 0
s_n_gvnic:      db "gvnic", 0
s_empty:        db 0
s_c_none:       db "?", 0
s_c_aws:        db "AWS", 0
s_c_azure:      db "Azure", 0
s_c_gcp:        db "Google Cloud", 0
s_w_none:       db "no HTTP answer", 0
s_w_status:     db "HTTP status ", 0
s_w_big:        db "answer larger than 256 KiB", 0
s_w_b64:        db "user data not base64", 0
s_w_arp:        db "no ARP answer from the next hop", 0
s_key:          db "TIE_TOKEN="
s_allow:        db "TIE_ALLOW_UNPROTECTED_MEMORY="
s_tcp_cap:      db "TIE_TCP_PEER_CONNS="
s_tcp_off:      db "TIE_ALLOW_UNPROTECTED_TCP="
s_http1:        db "HTTP/1."
s_h_len:        db "content-length:", 0
s_h_te:         db "transfer-encoding:", 0
s_chunked:      db "chunked", 0
s_crlf:         db `\r\n`, 0
s_close:        db `Connection: close\r\n\r\n`, 0
s_aws_put:      db `PUT /latest/api/token HTTP/1.1\r\nHost: 169.254.169.254\r\n`
                db `X-aws-ec2-metadata-token-ttl-seconds: 60\r\nContent-Length: 0\r\n`
                db `Connection: close\r\n\r\n`, 0
s_aws_get:      db `GET /latest/user-data HTTP/1.1\r\nHost: 169.254.169.254\r\n`, 0
s_aws_hdr:      db "X-aws-ec2-metadata-token: ", 0
s_az_get:       db `GET /metadata/instance/compute/userData?api-version=2021-01-01&format=text HTTP/1.1\r\n`
                db `Host: 169.254.169.254\r\nMetadata: true\r\nConnection: close\r\n\r\n`, 0
s_gcp_get:      db `GET /computeMetadata/v1/instance/attributes/user-data HTTP/1.1\r\n`
                db `Host: metadata.google.internal\r\nMetadata-Flavor: Google\r\nConnection: close\r\n\r\n`, 0

section .data
align 8
cloud_text:     dq s_c_none, s_c_aws, s_c_azure, s_c_gcp
why_text:       dq s_w_none, s_w_status, s_w_big, s_w_b64, s_w_arp

section .bss
alignb 8
global g_md_tcp_cap, g_md_tcp_off
g_md_tcp_cap:   resq 1                  ; TIE_TCP_PEER_CONNS (md_tcp)
g_md_tcp_off:   resq 1                  ; TIE_ALLOW_UNPROTECTED_TCP (md_tcp)
g_md_cloud:     resq 1
g_md_ip:        resq 1                  ; raw, as net.asm keeps addresses
g_md_port:      resq 1                  ; network order
g_md_lport:     resq 1                  ; our port, network order; 0: none
g_md_arp_ip:    resq 1                  ; asked for by ARP, 0 when not asking
g_md_mac_ok:    resq 1
g_md_mac:       resq 1
g_md_state:     resq 1
g_md_iss:       resq 1
g_md_snd_nxt:   resq 1
g_md_rcv_nxt:   resq 1
g_md_acked:     resq 1                  ; the request is acknowledged
g_md_buf:       resq 1                  ; BUF_SIZE bytes for the answer
g_md_len:       resq 1
g_md_big:       resq 1
g_md_why:       resq 1                  ; index into why_text
g_md_status:    resq 1                  ; last HTTP status that was not used
g_md_v1:        resq 1                  ; AWS answered without an IMDSv2 session
g_md_rlen:      resq 1
g_md_req:       resb REQ_MAX
g_md_sess:      resb SESS_MAX + 8       ; AWS session token
g_md_token:     resb TOKEN_MAX + 8
