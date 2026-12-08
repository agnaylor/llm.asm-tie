; ============================================================================
; tcp.asm -- TCP for a server: passive open only, a handful of connections.
;
; What is there: three-way handshake (MSS option), in-order receive into a
; per-connection buffer, cumulative ACKs, send buffer with retransmission
; (timeout with exponential backoff, go-back-N), peer window respected with
; a zero-window probe, FIN in both directions, RST in and out.
; What is not: out-of-order reassembly (such segments are dropped and
; re-ACKed), congestion control, window scaling, SACK, timestamps, delayed
; ACK, Nagle, urgent data, active open, simultaneous open.
;
; The application polls: it looks at T_RX / T_RX_LEN and the TF_* flags,
; queues bytes with tcp_write / tcp_send_all and ends with tcp_close or
; tcp_abort. A record is reused once the application has let go of it and
; the connection is finished. A record still in its handshake belongs to
; nobody yet: it is freed here when it dies. A SYN for a peer and port that
; have a record, and a SYN that finds every record in use, are handled in
; tcp_input. One peer address holds at most the TCP per-peer cap's records
; (16 by default, tcp_cap_parse); its next SYN, and its SYN cookie coming back, are dropped
; until one of them ends. A port of aarch64/baremetal/platform/tcp.s, rule
; for rule.
; ============================================================================

%include "bm.inc"

%define F_FIN           1
%define F_SYN           2
%define F_RST           4
%define F_PSH           8
%define F_ACK           16
%define RTO_NS          500000000
%define MAX_BACKOFF     8
%define SYN_RETRIES     4               ; SYN-ACK sent again after 0.5, 1, 2, 4 s; given up 8 s later
%define LATE_SYN        0x100000        ; a SYN this far or less behind T_RCV_NXT is a copy of the first
%define LINGER_NS       1000000000      ; a closed connection silent this long gives way to a new SYN
%define IP_TCP_HDR      40              ; segment size = g_nic_mtu less this
%define SEND_STALL_NS   10000000000     ; tcp_send_all waits this long in all for one peer's window
%define CLOSE_MAX_NS    10000000000     ; a closed connection has this long to take what is queued
%define SILENT_NS       5000000000      ; closed by us, peer silent this long: given up
%define COOKIE_SHIFT    36              ; a SYN cookie's time slot: 2^36 ns, 69 s; this one and the last are good
%define MSS_ENTRIES     6

extern siphash24, g_net_key
extern plat_alloc, plat_clock_ns, k_memcpy, inet_sum, ip_send, net_poll
extern g_net_tx, g_net_ip, g_nic_mtu, g_net_stat, g_power_at, power_late, g_cfg
extern k_strlen, k_streq, kputs, kputu, g_md_tcp_cap, g_md_tcp_off

section .text
global tcp_init, tcp_input, tcp_timers, tcp_write, tcp_send_all
global tcp_close, tcp_abort, tcp_flush, g_tcbs, g_tcp_port

; tcp_init() -> rax = 0; buffers for every connection record
tcp_init:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     qword [rel g_tcp_cap], TCP_PEER_MAX ; the per-peer cap from LLM.CFG; the
    mov     rbx, [rel g_cfg + CFG_PEERS] ; user data may change it (tcp_cap_note)
    test    rbx, rbx
    jz      .cap_off
    mov     rdi, rbx
    call    k_strlen
    mov     rsi, rax
    mov     rdi, rbx
    call    tcp_cap_parse
    cmp     rax, -1
    jne     .cap_ok
    KPUTS   `tcp: tcp_peer_conns= in LLM.CFG is not 1 to 32: the default is kept\n`
    jmp     .cap_off
.cap_ok:
    mov     [rel g_tcp_cap], rax
.cap_off:
    xor     eax, eax
    mov     rdi, [rel g_cfg + CFG_TCP_OFF]
    test    rdi, rdi
    jz      .cap_set
    lea     rsi, [rel s_tcp_one]
    call    k_streq
.cap_set:
    mov     [rel g_tcp_cap_off], rax
    call    tcp_cap_apply
    lea     rbx, [rel g_tcbs]
    xor     r12d, r12d
.l: mov     edi, TCP_RX_SIZE
    call    plat_alloc
    test    rax, rax
    jz      .fail
    mov     [rbx + T_RX], rax
    mov     edi, TCP_TX_SIZE
    call    plat_alloc
    test    rax, rax
    jz      .fail
    mov     [rbx + T_TX], rax
    add     rbx, T_SIZE
    inc     r12d
    cmp     r12d, TCP_MAX_CONN
    jb      .l
    xor     eax, eax
    jmp     .r
.fail:
    mov     eax, 1
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; pseudo_sum(edi = source raw address, esi = destination raw address,
; edx = TCP length) -> rax = the pseudo header's sum (protocol 6), not folded
pseudo_sum:
    mov     eax, edi
    and     eax, 0xFFFF
    shr     edi, 16
    add     eax, edi
    mov     ecx, esi
    and     ecx, 0xFFFF
    add     eax, ecx
    shr     esi, 16
    add     eax, esi
    add     eax, 0x0600
    xchg    dl, dh
    movzx   edx, dx
    add     eax, edx
    ret

; ----------------------------------------------------------------------------
; tcp_xmit(rdi = tcb, esi = flags, rdx = data, rcx = length, r8d = sequence)
; One segment with the current acknowledgement and window.
; ----------------------------------------------------------------------------
tcp_xmit:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12d, esi                   ; flags
    mov     r13, rcx                    ; data length
    lea     r14, [rel g_net_tx]
    add     r14, 34                     ; TCP header
    mov     ax, [rbx + T_LOCAL_PORT]
    mov     [r14], ax
    mov     ax, [rbx + T_PEER_PORT]
    mov     [r14 + 2], ax
    bswap   r8d
    mov     [r14 + 4], r8d
    mov     eax, [rbx + T_RCV_NXT]
    bswap   eax
    mov     [r14 + 8], eax
    mov     r15d, 20                    ; header length
    test    r12d, F_SYN
    jz      .hl
    mov     r15d, 24                    ; SYN carries the MSS option: kind 2, length 4,
    mov     rax, [rel g_nic_mtu]        ; the card's MTU less the two headers
    sub     eax, IP_TCP_HDR
    xchg    al, ah
    shl     eax, 16
    or      eax, 0x0402
    mov     [r14 + 20], eax
.hl:
    mov     eax, r15d
    shl     eax, 2                      ; data offset in the high nibble
    mov     [r14 + 12], al
    mov     [r14 + 13], r12b
    mov     eax, TCP_RX_SIZE            ; window: room left for the request
    sub     rax, [rbx + T_RX_LEN]
    mov     ecx, 0xFFFF
    cmp     rax, rcx
    cmovae  eax, ecx
    xchg    al, ah
    mov     [r14 + 14], ax
    mov     dword [r14 + 16], 0         ; checksum, urgent pointer
    test    r13, r13
    jz      .sum
    lea     rdi, [r14 + r15]
    mov     rsi, rdx
    mov     rdx, r13
    call    k_memcpy
.sum:
    add     r15, r13                    ; TCP length
    mov     edi, [rel g_net_ip]
    mov     esi, [rbx + T_PEER_IP]
    mov     edx, r15d
    call    pseudo_sum
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, rax
    call    inet_sum
    not     eax
    mov     [r14 + 16], ax
    lea     rdi, [rbx + T_MAC]
    mov     esi, [rbx + T_PEER_IP]
    mov     edx, 6
    mov     rcx, r15
    mov     r8d, [rel g_net_ip]
    call    ip_send
    and     dword [rbx + T_FLAGS], ~TF_ACK_NOW
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tcp_arm(rbx = tcb): (re)start the retransmission timer. Clobbers rax, rcx, rdx.
tcp_arm:
    sub     rsp, 8
    call    plat_clock_ns
    mov     ecx, [rbx + T_BACKOFF]
    cmp     ecx, 4
    jb      .s
    mov     ecx, 4
.s: mov     edx, RTO_NS
    shl     rdx, cl
    add     rax, rdx
    mov     [rbx + T_RTO_AT], rax
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; tcp_flush(rdi = tcb): send what the peer's window allows, then FIN if it is
; due, or a bare ACK if one is owed.
; ----------------------------------------------------------------------------
tcp_flush:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    cmp     dword [rbx + T_STATE], TS_OPEN
    jne     .ret
    test    dword [rbx + T_FLAGS], TF_DEAD
    jnz     .ret
.more:
    mov     r12, [rbx + T_TX_LEN]
    mov     r13d, [rbx + T_SENT]
    mov     r14, r12
    sub     r14, r13                    ; not yet sent
    jz      .held
    mov     eax, [rbx + T_SND_WND]
    sub     rax, r13                    ; window left
    jbe     .held
    cmp     r14, rax
    cmova   r14, rax
    mov     eax, [rbx + T_MSS]
    cmp     r14, rax
    cmova   r14, rax
    mov     r8d, [rbx + T_SND_UNA]
    add     r8d, r13d
    mov     rdi, rbx
    mov     esi, F_ACK | F_PSH
    mov     rdx, [rbx + T_TX]
    add     rdx, r13
    mov     rcx, r14
    call    tcp_xmit
    add     r13d, r14d
    mov     [rbx + T_SENT], r13d
    cmp     qword [rbx + T_RTO_AT], 0
    jne     .more
    call    tcp_arm
    jmp     .more
.held:                                  ; data held back by a closed window:
    cmp     r12, r13                    ; keep a timer running to probe it
    je      .fin
    cmp     qword [rbx + T_RTO_AT], 0
    jne     .fin
    call    tcp_arm
.fin:
    mov     eax, [rbx + T_FLAGS]
    mov     ecx, eax
    and     ecx, TF_FIN_QUEUED | TF_FIN_SENT
    cmp     ecx, TF_FIN_QUEUED
    jne     .ack
    cmp     r12, r13                    ; everything before it is out
    jne     .ack
    or      eax, TF_FIN_SENT
    mov     [rbx + T_FLAGS], eax
    mov     r8d, [rbx + T_SND_UNA]
    add     r8d, r13d
    mov     rdi, rbx
    mov     esi, F_ACK | F_FIN
    xor     ecx, ecx
    call    tcp_xmit
    cmp     qword [rbx + T_RTO_AT], 0
    jne     .ret
    call    tcp_arm
    jmp     .ret
.ack:
    test    eax, TF_ACK_NOW
    jz      .ret
    mov     r8d, [rbx + T_SND_UNA]
    add     r8d, r13d
    shr     eax, 2                      ; our FIN takes one number
    and     eax, 1
    add     r8d, eax
    mov     rdi, rbx
    mov     esi, F_ACK
    xor     ecx, ecx
    call    tcp_xmit
.ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tcp_kill(rbx = tcb): the connection is over; free the record if the
; application is done with it
tcp_kill:
    mov     eax, [rbx + T_FLAGS]
    or      eax, TF_DEAD
    mov     [rbx + T_FLAGS], eax
    mov     qword [rbx + T_RTO_AT], 0
    cmp     dword [rbx + T_STATE], TS_SYN_RCVD ; still in its handshake: the application
    je      .free                       ; never saw it and will not let go of it
    test    eax, TF_APP_DONE
    jz      .r
.free:
    mov     dword [rbx + T_STATE], TS_FREE
.r: ret

; ----------------------------------------------------------------------------
; tcp_isn(rdi = tcb, peer and ports filled in) -> eax = initial sequence
; number as RFC 6528 has it: a clock that ticks every 4 us plus SipHash-2-4
; of the local address, the peer's address and both ports under the ISN key
; (siphash.asm). As tcp.s on ARM.
; ----------------------------------------------------------------------------
tcp_isn:
    push    rbx
    sub     rsp, 16
    mov     eax, [rel g_net_ip]
    mov     [rsp], eax
    mov     eax, [rdi + T_PEER_IP]
    mov     [rsp + 4], eax
    mov     eax, [rdi + T_PEER_PORT]        ; and the local port
    mov     [rsp + 8], eax
    lea     rdi, [rel g_net_key]            ; the ISN key
    mov     rsi, rsp
    mov     edx, 12
    call    siphash24
    mov     rbx, rax
    call    plat_clock_ns
    xor     edx, edx
    mov     ecx, 4000
    div     rcx                             ; 4 us ticks
    add     eax, ebx
    add     rsp, 16
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; The TCP per-peer cap, as tcp.s on ARM: TIE_TCP_PEER_CONNS=N in the user
; data, else tcp_peer_conns=N in LLM.CFG, else TCP_PEER_MAX (16); N is 1 to
; 32. Off with TIE_ALLOW_UNPROTECTED_TCP=1, else allow_unprotected_tcp=1.
; ----------------------------------------------------------------------------

; tcp_cap_parse(rdi = text, rsi = length) -> rax = N (1..TCP_MAX_CONN), or -1.
; Clobbers rcx, rdx.
global tcp_cap_parse
tcp_cap_parse:
    lea     rcx, [rsi - 1]
    cmp     rcx, 1                      ; 1 or 2 characters
    ja      .bad
    xor     eax, eax
    xor     ecx, ecx
.d: movzx   edx, byte [rdi + rcx]
    sub     edx, '0'
    cmp     edx, 9
    ja      .bad
    imul    eax, eax, 10
    add     eax, edx
    inc     ecx
    cmp     rcx, rsi
    jb      .d
    test    eax, eax
    jz      .bad
    cmp     eax, TCP_MAX_CONN
    ja      .bad
    ret
.bad:
    mov     rax, -1
    ret

; tcp_cap_apply(): g_tcp_peer_max and the /readyz header from g_tcp_cap and
; g_tcp_cap_off. Clobbers rax, rcx, rdx, rsi, rdi.
tcp_cap_apply:
    mov     rax, [rel g_tcp_cap]
    mov     ecx, TCP_MAX_CONN + 1       ; off, or a cap of every record: more than
    cmp     rax, TCP_MAX_CONN           ; can be held (a peer holding all 32 still
    cmovae  rax, rcx                    ; gets a cookie, as without the cap)
    cmp     qword [rel g_tcp_cap_off], 0
    cmovne  rax, rcx
    mov     [rel g_tcp_peer_max], rax
    lea     rdi, [rel g_tcp_hdr]
    lea     rsi, [rel s_tcp_hdr]
.c: mov     al, [rsi]
    test    al, al
    jz      .v
    mov     [rdi], al
    inc     rsi
    inc     rdi
    jmp     .c
.v: cmp     qword [rel g_tcp_cap_off], 0
    je      .n
    mov     dword [rdi], 'off'          ; and the NUL
    ret
.n: mov     rax, [rel g_tcp_cap]
    cmp     eax, 10
    jb      .one
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    mov     [rdi], al
    inc     rdi
    mov     eax, edx
.one:
    add     al, '0'
    mov     [rdi], al
    mov     byte [rdi + 1], 0
    ret

; tcp_cap_note(): after the user data is read (metadata.asm, md_tcp): apply
; TIE_TCP_PEER_CONNS and TIE_ALLOW_UNPROTECTED_TCP, and say what is in force.
global tcp_cap_note
tcp_cap_note:
    sub     rsp, 8
    mov     rax, [rel g_md_tcp_cap]     ; N, -1 not a number, 0 no line
    test    rax, rax
    jle     .nc
    mov     [rel g_tcp_cap], rax
.nc:
    cmp     rax, -1
    jne     .no
    KPUTS   `tcp: TIE_TCP_PEER_CONNS in the user data is not 1 to 32: ignored\n`
.no:
    mov     rax, [rel g_md_tcp_off]     ; 1 off, 2 on, 0 no line
    test    rax, rax
    jz      .ap
    xor     ecx, ecx
    cmp     rax, 1
    sete    cl
    mov     [rel g_tcp_cap_off], rcx
.ap:
    call    tcp_cap_apply
    cmp     qword [rel g_tcp_cap_off], 0
    jne     .off
    KPUTS   "tcp: per-peer cap "
    mov     rdi, [rel g_tcp_cap]
    call    kputu
    KPUTS   ` connections per client address\n`
    jmp     .r
.off:
    KPUTS   `WARNING: TCP PER-PEER CAP OFF: TIE_ALLOW_UNPROTECTED_TCP is set; one client address\n`
    KPUTS   `can hold every connection. /readyz reports it.\n`
.r: add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; tcp_peer_full(edi = peer address, raw) -> rax = 1 if that peer holds
; its share (g_tcp_peer_max, the per-peer cap) already: handshakes, and connections
; the application has not let go of. As tcp.s on ARM. Clobbers rcx, rdx, rsi.
; ----------------------------------------------------------------------------
tcp_peer_full:
    lea     rsi, [rel g_tcbs]
    xor     ecx, ecx                    ; records looked at
    xor     edx, edx                    ; the peer's
.pf:
    cmp     dword [rsi + T_STATE], 0
    je      .pf_next
    cmp     [rsi + T_PEER_IP], edi
    jne     .pf_next
    test    dword [rsi + T_FLAGS], TF_APP_DONE
    jnz     .pf_next
    inc     edx
.pf_next:
    add     rsi, T_SIZE
    inc     ecx
    cmp     ecx, TCP_MAX_CONN
    jb      .pf
    xor     eax, eax
    cmp     rdx, [rel g_tcp_peer_max]
    setae   al
    ret

; ----------------------------------------------------------------------------
; tcp_take_record(edi = 1: any handshake may give way) -> rax = a free
; record, or 0. As tcp.s on ARM: when every record is in use, the oldest
; handshake whose SYN-ACK has gone unanswered once already (with edi = 1, for
; a peer whose cookie came back, any handshake), then the answered connection
; whose close has waited longest, if the peer has acknowledged everything or
; been silent for LINGER_NS, gives way. That one is reset.
; ----------------------------------------------------------------------------
tcp_take_record:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r14d, edi
    lea     rbx, [rel g_tcbs]
    xor     ecx, ecx
.free:
    cmp     dword [rbx + T_STATE], 0
    je      .got
    add     rbx, T_SIZE
    inc     ecx
    cmp     ecx, TCP_MAX_CONN
    jb      .free
    call    plat_clock_ns
    mov     r13, rax                    ; now
    xor     r12d, r12d                  ; candidate
    mov     r10, -1                     ; its T_SEEN_AT
    lea     rbx, [rel g_tcbs]
    xor     ecx, ecx
.hs:
    cmp     dword [rbx + T_STATE], TS_SYN_RCVD
    jne     .hs_n
    mov     eax, [rbx + T_BACKOFF]      ; not one whose first SYN-ACK is still on its way
    or      eax, r14d
    jz      .hs_n
    mov     rax, [rbx + T_SEEN_AT]
    cmp     rax, r10
    jae     .hs_n
    mov     r10, rax
    mov     r12, rbx
.hs_n:
    add     rbx, T_SIZE
    inc     ecx
    cmp     ecx, TCP_MAX_CONN
    jb      .hs
    test    r12, r12
    jnz     .evict
    lea     rbx, [rel g_tcbs]
    xor     ecx, ecx
.cl:
    mov     edx, [rbx + T_FLAGS]
    test    edx, TF_APP_DONE            ; the application still has it
    jz      .cl_n
    mov     rax, [rbx + T_SEEN_AT]
    test    edx, TF_FIN_ACKED           ; everything acknowledged
    jnz     .cl_c
    mov     r11, r13
    sub     r11, rax
    cmp     r11, LINGER_NS
    jb      .cl_n
.cl_c:
    cmp     rax, r10
    jae     .cl_n
    mov     r10, rax
    mov     r12, rbx
.cl_n:
    add     rbx, T_SIZE
    inc     ecx
    cmp     ecx, TCP_MAX_CONN
    jb      .cl
    xor     eax, eax
    test    r12, r12
    jz      .r
.evict:
    NSTAT   NS_TCP_EVICTED
    mov     rbx, r12
    mov     rdi, rbx
    call    tcp_reset                   ; (says nothing for a handshake)
    mov     dword [rbx + T_STATE], TS_FREE
.got:
    mov     rax, rbx
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tcp_syn_mss(rdi = TCP header, rsi = its length) -> eax = the MSS option of a
; SYN (536 if absent), no more than our own network carries, at least 64
tcp_syn_mss:
    mov     r9d, 536
    lea     rdx, [rdi + rsi]
    lea     rsi, [rdi + 20]
.opt:
    cmp     rsi, rdx
    jae     .opt_done
    movzx   eax, byte [rsi]
    test    eax, eax
    jz      .opt_done                   ; end of options
    cmp     eax, 1
    jne     .opt_len
    inc     rsi
    jmp     .opt
.opt_len:
    lea     rcx, [rsi + 2]
    cmp     rcx, rdx
    ja      .opt_done
    movzx   ecx, byte [rsi + 1]
    cmp     ecx, 2
    jb      .opt_done
    cmp     eax, 2
    jne     .opt_next
    cmp     ecx, 4
    jne     .opt_next
    lea     r8, [rsi + 4]               ; the option lies inside the header
    cmp     r8, rdx
    ja      .opt_done
    movzx   r9d, word [rsi + 2]
    rol     r9w, 8
.opt_next:
    add     rsi, rcx
    jmp     .opt
.opt_done:
    mov     rax, [rel g_nic_mtu]        ; and no more than our own network carries
    sub     eax, IP_TCP_HDR
    cmp     r9d, eax
    cmova   r9d, eax
    cmp     r9d, 64
    jae     .r
    mov     r9d, 64
.r: mov     eax, r9d
    ret

; tcp_cookie(edi = peer address, esi = both ports as on the wire, edx = the
; SYN's sequence number, rcx = time slot) -> eax = 24 bits of SipHash-2-4 of
; those and our address under the cookie key (siphash.asm)
tcp_cookie:
    sub     rsp, 40
    mov     eax, [rel g_net_ip]
    mov     [rsp], eax
    mov     [rsp + 4], edi
    mov     [rsp + 8], esi
    mov     [rsp + 12], edx
    mov     [rsp + 16], rcx
    lea     rdi, [rel g_net_key + 16]   ; the cookie key
    mov     rsi, rsp
    mov     edx, 24
    call    siphash24
    and     eax, 0xFFFFFF
    add     rsp, 40
    ret

; ----------------------------------------------------------------------------
; tcp_input(rdi = frame, rsi = IP header, rdx = TCP header, rcx = TCP length)
; ----------------------------------------------------------------------------
%define TI_HLEN         0               ; locals: header length
%define TI_FLAGS        8
%define TI_SEQ          16
%define TI_ACK          24
%define TI_DLEN         32              ; data length
%define TI_NOW          40
%define TI_NEW          48              ; new bytes taken
%define TI_FRAME        56
tcp_input:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 72
    mov     [rsp + TI_FRAME], rdi
    mov     r13, rsi                    ; IP header
    mov     r14, rdx                    ; TCP header
    mov     r15, rcx                    ; TCP length
    cmp     r15, 20
    jb      .ret
    mov     edi, [r13 + 12]             ; checksum over the pseudo header and the segment
    mov     esi, [r13 + 16]
    mov     edx, r15d
    call    pseudo_sum
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, rax
    call    inet_sum
    cmp     eax, 0xFFFF
    je      .sum_ok
    NSTAT   NS_TCP_SUM
    jmp     .ret
.sum_ok:
    movzx   eax, byte [r14 + 12]
    shr     eax, 4
    shl     eax, 2                      ; header length
    cmp     eax, 20
    jb      .ret
    cmp     rax, r15
    ja      .ret
    mov     [rsp + TI_HLEN], rax
    mov     rcx, r15
    sub     rcx, rax
    mov     [rsp + TI_DLEN], rcx        ; data length
    movzx   eax, byte [r14 + 13]
    mov     [rsp + TI_FLAGS], rax
    mov     eax, [r14 + 4]
    bswap   eax
    mov     [rsp + TI_SEQ], rax
    mov     eax, [r14 + 8]
    bswap   eax
    mov     [rsp + TI_ACK], rax
    ; find the connection
    lea     rbx, [rel g_tcbs]
    xor     ecx, ecx
    mov     edx, [r13 + 12]
    mov     r8d, [r14]                  ; both ports, as on the wire
.find:
    cmp     dword [rbx + T_STATE], 0
    je      .fnext
    cmp     [rbx + T_PEER_IP], edx
    jne     .fnext
    cmp     [rbx + T_PEER_PORT], r8d    ; peer port, local port
    je      .have
.fnext:
    add     rbx, T_SIZE
    inc     ecx
    cmp     ecx, TCP_MAX_CONN
    jb      .find
    ; ---- no connection ----
    mov     eax, [rsp + TI_FLAGS]
    test    eax, F_RST                  ; RST: nothing to say
    jnz     .ret
    and     eax, F_SYN | F_ACK
    cmp     eax, F_ACK
    je      .cookie_ack                 ; the end of a handshake answered with a cookie?
    cmp     eax, F_SYN
    jne     .refuse
    cmp     qword [rel g_power_at], 0   ; stopping: no new connections
    jne     .refuse
    mov     ax, [r14 + 2]
    cmp     ax, [rel g_tcp_port]
    jne     .refuse
    NSTAT   NS_TCP_SYN
    mov     edi, [r13 + 12]
    call    tcp_peer_full
    test    eax, eax
    jnz     .peer_full
    xor     edi, edi
    call    tcp_take_record
    test    rax, rax
    jz      .cookie_syn                 ; table full: answer with a cookie
    mov     rbx, rax
.new:                                   ; rbx = the record this SYN gets
    NSTAT   NS_TCP_ACCEPT
    mov     r9, [rbx + T_RX]            ; keep the buffers
    mov     r10, [rbx + T_TX]
    mov     rdi, rbx
    xor     eax, eax
    mov     ecx, T_SIZE / 8
    rep     stosq
    mov     [rbx + T_RX], r9
    mov     [rbx + T_TX], r10
    mov     dword [rbx + T_STATE], TS_SYN_RCVD
    mov     eax, [r13 + 12]
    mov     [rbx + T_PEER_IP], eax
    mov     eax, [r14]
    mov     [rbx + T_PEER_PORT], eax    ; and T_LOCAL_PORT
    mov     rcx, [rsp + TI_FRAME]
    mov     eax, [rcx + 6]
    mov     [rbx + T_MAC], eax
    mov     ax, [rcx + 10]
    mov     [rbx + T_MAC + 4], ax
    mov     eax, [rsp + TI_SEQ]
    inc     eax
    mov     [rbx + T_RCV_NXT], eax
    movzx   eax, word [r14 + 14]
    xchg    al, ah
    mov     [rbx + T_SND_WND], eax
    mov     rdi, r14
    mov     rsi, [rsp + TI_HLEN]
    call    tcp_syn_mss
    mov     [rbx + T_MSS], eax
    mov     rdi, rbx
    call    tcp_isn
    mov     [rbx + T_SND_UNA], eax
    call    plat_clock_ns
    mov     [rbx + T_SEEN_AT], rax
.synack:
    mov     rdi, rbx
    mov     esi, F_SYN | F_ACK
    xor     ecx, ecx
    mov     r8d, [rbx + T_SND_UNA]
    call    tcp_xmit
    call    tcp_arm
    jmp     .ret
    ; ---- SYN cookies: as tcp.s on ARM ----
.cookie_syn:
    NSTAT   NS_TCP_FULL
    NSTAT   NS_TCP_COOKIE_SENT
    mov     rdi, r14
    mov     rsi, [rsp + TI_HLEN]
    call    tcp_syn_mss
    lea     rcx, [rel mss_table]        ; the largest entry it allows
    mov     edx, MSS_ENTRIES - 1
.cs_e:
    test    edx, edx
    jz      .cs_got
    movzx   r8d, word [rcx + rdx * 2]
    cmp     r8d, eax
    jbe     .cs_got
    dec     edx
    jmp     .cs_e
.cs_got:
    mov     [rsp + TI_NEW], rdx         ; (TI_NEW and TI_NOW as scratch here)
    call    plat_clock_ns
    shr     rax, COOKIE_SHIFT           ; the time slot
    mov     [rsp + TI_NOW], rax
    mov     edi, [r13 + 12]
    mov     esi, [r14]
    mov     edx, [rsp + TI_SEQ]
    mov     rcx, rax
    call    tcp_cookie
    mov     rcx, [rsp + TI_NOW]
    and     ecx, 31
    shl     ecx, 3
    or      ecx, [rsp + TI_NEW]
    shl     eax, 8
    or      eax, ecx                    ; the cookie
    mov     r12d, eax
    lea     rbx, [rel g_tcp_scratch]    ; a throwaway record for tcp_xmit
    mov     eax, [r13 + 12]
    mov     [rbx + T_PEER_IP], eax
    mov     eax, [r14]
    mov     [rbx + T_PEER_PORT], eax
    mov     rcx, [rsp + TI_FRAME]
    mov     eax, [rcx + 6]
    mov     [rbx + T_MAC], eax
    mov     ax, [rcx + 10]
    mov     [rbx + T_MAC + 4], ax
    mov     eax, [rsp + TI_SEQ]
    inc     eax
    mov     [rbx + T_RCV_NXT], eax
    mov     qword [rbx + T_RX_LEN], 0   ; the whole window
    mov     rdi, rbx
    mov     esi, F_SYN | F_ACK
    xor     ecx, ecx
    mov     r8d, r12d
    call    tcp_xmit
    jmp     .ret
.cookie_ack:                            ; an ACK for no connection
    cmp     qword [rel g_power_at], 0
    jne     .refuse
    mov     ax, [r14 + 2]
    cmp     ax, [rel g_tcp_port]
    jne     .refuse
    mov     r12d, [rsp + TI_ACK]
    dec     r12d                        ; the cookie
    mov     eax, r12d
    and     eax, 7
    cmp     eax, MSS_ENTRIES
    jae     .refuse
    call    plat_clock_ns
    shr     rax, COOKIE_SHIFT
    mov     ecx, r12d
    shr     ecx, 3
    and     ecx, 31
    mov     rdx, rax
    sub     rdx, rcx
    and     edx, 31                     ; slots since it was made
    cmp     edx, 1
    ja      .refuse                     ; this slot or the one before only
    sub     rax, rdx
    mov     rcx, rax
    mov     edi, [r13 + 12]
    mov     esi, [r14]
    mov     edx, [rsp + TI_SEQ]
    dec     edx                         ; the SYN's sequence number
    call    tcp_cookie
    mov     ecx, r12d
    shr     ecx, 8
    cmp     eax, ecx
    jne     .ca_other
    mov     edi, [r13 + 12]             ; a good cookie, but not past the peer's share
    call    tcp_peer_full
    test    eax, eax
    jnz     .peer_full
    xor     edi, edi                    ; not a handshake whose SYN-ACK is still on
    call    tcp_take_record             ; its way: that peer's ACK would get RST
    test    rax, rax
    jnz     .ca_rec
    jmp     .ca_wait                    ; still full: the peer sends again
.ca_other:                              ; not made with this sequence number: as tcp.s
    cmp     qword [rsp + TI_DLEN], 0    ; on ARM, a bare ACK is a stray (RST); a segment
    jne     .ca_wait                    ; with data or FIN may be a cookie peer's later
    test    dword [rsp + TI_FLAGS], F_FIN   ; one, dropped until the client sends again
    jz      .refuse                     ; from the first byte
.ca_wait:
    NSTAT   NS_TCP_COOKIE_WAIT
    jmp     .ret
.ca_rec:
    mov     rbx, rax
    NSTAT   NS_TCP_COOKIE_OK
    NSTAT   NS_TCP_ACCEPT
    mov     r9, [rbx + T_RX]            ; keep the buffers
    mov     r10, [rbx + T_TX]
    mov     rdi, rbx
    xor     eax, eax
    mov     ecx, T_SIZE / 8
    rep     stosq
    mov     [rbx + T_RX], r9
    mov     [rbx + T_TX], r10
    mov     dword [rbx + T_STATE], TS_OPEN
    mov     eax, [r13 + 12]
    mov     [rbx + T_PEER_IP], eax
    mov     eax, [r14]
    mov     [rbx + T_PEER_PORT], eax    ; and T_LOCAL_PORT
    mov     rcx, [rsp + TI_FRAME]
    mov     eax, [rcx + 6]
    mov     [rbx + T_MAC], eax
    mov     ax, [rcx + 10]
    mov     [rbx + T_MAC + 4], ax
    mov     eax, [rsp + TI_SEQ]
    mov     [rbx + T_RCV_NXT], eax
    mov     eax, [rsp + TI_ACK]
    mov     [rbx + T_SND_UNA], eax      ; our SYN is acknowledged
    movzx   eax, word [r14 + 14]
    xchg    al, ah
    mov     [rbx + T_SND_WND], eax
    mov     eax, r12d
    and     eax, 7
    lea     rcx, [rel mss_table]
    movzx   eax, word [rcx + rax * 2]
    mov     rcx, [rel g_nic_mtu]        ; no more than our own network carries
    sub     ecx, IP_TCP_HDR
    cmp     eax, ecx
    cmova   eax, ecx
    mov     [rbx + T_MSS], eax
    call    plat_clock_ns
    mov     [rbx + T_SEEN_AT], rax
    jmp     .open                       ; and the segment itself (data, FIN)
.peer_full:                             ; the peer has its share: dropped, it may
    NSTAT   NS_TCP_PEER_FULL            ; send again once one of its connections ends
    jmp     .ret
.refuse:                                ; RST for a segment nobody owns
    NSTAT   NS_TCP_NOCONN
    lea     rbx, [rel g_tcp_scratch]    ; a throwaway record for tcp_xmit
    mov     eax, [r13 + 12]
    mov     [rbx + T_PEER_IP], eax
    mov     eax, [r14]
    mov     [rbx + T_PEER_PORT], eax
    mov     rcx, [rsp + TI_FRAME]
    mov     eax, [rcx + 6]
    mov     [rbx + T_MAC], eax
    mov     ax, [rcx + 10]
    mov     [rbx + T_MAC + 4], ax
    mov     qword [rbx + T_RX_LEN], TCP_RX_SIZE ; window 0
    test    qword [rsp + TI_FLAGS], F_ACK
    jz      .refuse_noack
    mov     dword [rbx + T_RCV_NXT], 0
    mov     rdi, rbx
    mov     esi, F_RST
    xor     ecx, ecx
    mov     r8d, [rsp + TI_ACK]         ; sequence = their acknowledgement
    call    tcp_xmit
    jmp     .ret
.refuse_noack:
    mov     eax, [rsp + TI_SEQ]
    add     eax, [rsp + TI_DLEN]
    mov     ecx, [rsp + TI_FLAGS]
    mov     edx, ecx
    shr     edx, 1                      ; SYN counts
    and     edx, 1
    add     eax, edx
    and     ecx, 1                      ; FIN counts
    add     eax, ecx
    mov     [rbx + T_RCV_NXT], eax
    mov     rdi, rbx
    mov     esi, F_RST | F_ACK
    xor     ecx, ecx
    xor     r8d, r8d
    call    tcp_xmit
    jmp     .ret
    ; ---- segment for a known connection (rbx) ----
.have:
    test    qword [rsp + TI_FLAGS], F_RST
    jz      .not_rst
    mov     eax, [rsp + TI_SEQ]         ; only if it is in sequence
    cmp     eax, [rbx + T_RCV_NXT]
    je      .rst_in
    NSTAT   NS_TCP_RST_STRAY
    jmp     .ret
.rst_in:
    NSTAT   NS_TCP_RST_IN
    call    tcp_kill
    jmp     .ret
.not_rst:
    test    qword [rsp + TI_FLAGS], F_SYN
    jz      .seen
    ; ---- SYN from a peer and port we have a record for ----
    NSTAT   NS_TCP_SYN
    mov     eax, [rbx + T_RCV_NXT]
    sub     eax, [rsp + TI_SEQ]         ; how far behind what we expect
    cmp     dword [rbx + T_STATE], TS_SYN_RCVD
    jne     .syn_open
    cmp     eax, 1
    jne     .syn_other
    NSTAT   NS_TCP_SYN_AGAIN            ; the same SYN: answer again, but keep
    mov     rdi, rbx                    ; the record's age and timer, so a peer
    mov     esi, F_SYN | F_ACK          ; sending its SYN again and again cannot
    xor     ecx, ecx                    ; keep a half-open record from giving way
    mov     r8d, [rbx + T_SND_UNA]
    call    tcp_xmit
    jmp     .ret
.syn_other:
    cmp     qword [rel g_power_at], 0   ; another one: the peer started over,
    jne     .ret                        ; and so do we
    NSTAT   NS_TCP_REUSED
    jmp     .new
.syn_open:
    dec     eax
    cmp     eax, LATE_SYN
    jb      .syn_in_use                 ; a late copy of the SYN that opened this one
    test    dword [rbx + T_FLAGS], TF_APP_DONE
    jz      .syn_in_use                 ; the application is still working on it
    ; The peer has forgotten the connection we answered and are closing (its
    ; last segments were lost, or it reset and that was lost) and uses the
    ; port again: the record goes to the new connection.
    cmp     qword [rel g_power_at], 0
    jne     .ret
    NSTAT   NS_TCP_REUSED
    jmp     .new
.syn_in_use:
    test    dword [rbx + T_FLAGS], TF_DEAD
    jnz     .ret                        ; dead, about to be let go: the client's retry
    NSTAT   NS_TCP_SYN_OPEN             ; in use: say where the old connection stands;
    jmp     .ack_now                    ; a peer that forgot it answers with RST
.seen:
    call    plat_clock_ns
    mov     [rbx + T_SEEN_AT], rax
    cmp     dword [rbx + T_STATE], TS_SYN_RCVD
    jne     .open
    test    qword [rsp + TI_FLAGS], F_ACK
    jz      .ret
    mov     eax, [rbx + T_SND_UNA]
    inc     eax
    cmp     [rsp + TI_ACK], eax
    jne     .refuse                     ; acknowledges a SYN-ACK we never sent: RST
    mov     [rbx + T_SND_UNA], eax      ; our SYN is acknowledged
    mov     dword [rbx + T_STATE], TS_OPEN
    mov     qword [rbx + T_RTO_AT], 0
    mov     dword [rbx + T_BACKOFF], 0
.open:
    test    dword [rbx + T_FLAGS], TF_DEAD
    jnz     .ret                        ; dead: ignore
    ; ---- acknowledgement ----
    test    qword [rsp + TI_FLAGS], F_ACK
    jz      .data
    movzx   eax, word [r14 + 14]
    xchg    al, ah
    mov     [rbx + T_SND_WND], eax
    mov     eax, [rsp + TI_ACK]
    sub     eax, [rbx + T_SND_UNA]      ; newly acknowledged
    jz      .data
    mov     r10d, eax
    mov     r11, [rbx + T_TX_LEN]
    mov     edx, [rbx + T_FLAGS]
    mov     ecx, edx
    shr     ecx, 2                      ; FIN sent: one more number
    and     ecx, 1
    add     rcx, r11
    cmp     r10, rcx
    ja      .data                       ; acknowledges nothing we sent
    cmp     r10, r11
    jbe     .acked
    or      edx, TF_FIN_ACKED
    mov     [rbx + T_FLAGS], edx
    mov     r10, r11                    ; data part
.acked:
    mov     eax, [rsp + TI_ACK]
    mov     [rbx + T_SND_UNA], eax
    sub     r11, r10
    mov     [rbx + T_TX_LEN], r11
    mov     eax, [rbx + T_SENT]
    sub     eax, r10d
    jae     .sent
    xor     eax, eax
.sent:
    mov     [rbx + T_SENT], eax
    mov     dword [rbx + T_BACKOFF], 0
    test    r11, r11
    jz      .dropped
    mov     rdi, [rbx + T_TX]           ; drop the acknowledged bytes
    lea     rsi, [rdi + r10]
    mov     rdx, r11
    call    k_memcpy
.dropped:
    mov     qword [rbx + T_RTO_AT], 0
    mov     edx, [rbx + T_FLAGS]
    and     edx, TF_FIN_SENT | TF_FIN_ACKED
    cmp     edx, TF_FIN_SENT            ; a FIN in flight
    je      .rearm
    cmp     dword [rbx + T_SENT], 0
    je      .data                       ; nothing in flight
.rearm:
    call    tcp_arm
    ; ---- data ----
.data:
    mov     r10, [rsp + TI_DLEN]
    test    r10, r10
    jz      .fin
    mov     eax, [rbx + T_RCV_NXT]
    sub     eax, [rsp + TI_SEQ]         ; bytes of this segment we already have
    cmp     rax, r10
    jae     .ack_now                    ; old data, or a gap before it
    mov     rbp, rax
    sub     r10, rax                    ; new bytes
    mov     r11, [rbx + T_RX_LEN]
    mov     ecx, TCP_RX_SIZE
    sub     rcx, r11                    ; room
    cmp     r10, rcx
    cmova   r10, rcx
    mov     [rsp + TI_NEW], r10
    mov     rdi, [rbx + T_RX]
    add     rdi, r11
    mov     rsi, r14
    add     rsi, [rsp + TI_HLEN]
    add     rsi, rbp
    mov     rdx, r10
    call    k_memcpy
    mov     rax, [rsp + TI_NEW]
    add     [rbx + T_RX_LEN], rax
    add     [rbx + T_RCV_NXT], eax
.fin:
    test    qword [rsp + TI_FLAGS], F_FIN
    jz      .ack0
    mov     eax, [rsp + TI_SEQ]
    add     eax, [rsp + TI_DLEN]        ; FIN's sequence number
    cmp     eax, [rbx + T_RCV_NXT]
    jne     .ack_now
    inc     dword [rbx + T_RCV_NXT]
    or      dword [rbx + T_FLAGS], TF_FIN_RCVD
    jmp     .ack_now
.ack0:
    cmp     qword [rsp + TI_DLEN], 0
    je      .out
.ack_now:
    or      dword [rbx + T_FLAGS], TF_ACK_NOW
.out:
    mov     rdi, rbx
    call    tcp_flush
    ; both directions closed and the application is done: free the record
    mov     eax, [rbx + T_FLAGS]
    and     eax, TF_FIN_RCVD | TF_FIN_ACKED | TF_APP_DONE
    cmp     eax, TF_FIN_RCVD | TF_FIN_ACKED | TF_APP_DONE
    jne     .ret
    mov     dword [rbx + T_STATE], TS_FREE
.ret:
    add     rsp, 72
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; tcp_timers(): retransmission, lingering closes, idle connections
; ----------------------------------------------------------------------------
tcp_timers:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    call    plat_clock_ns
    mov     r12, rax                    ; now
    lea     rbx, [rel g_tcbs]
    xor     r13d, r13d
.l: mov     r14d, [rbx + T_STATE]
    test    r14d, r14d
    jz      .next
    mov     r15d, [rbx + T_FLAGS]
    test    r15d, TF_DEAD
    jnz     .dead
    ; the peer has been silent too long
    test    r15d, TF_APP_DONE           ; (the application times out its own waits)
    jz      .rto
    mov     rax, r12
    sub     rax, [rbx + T_SEEN_AT]
    mov     rcx, SILENT_NS              ; closed by us, peer silent for 5 s
    cmp     rax, rcx
    jae     .give_up
    mov     rax, [rbx + T_CLOSED_AT]    ; or still not done CLOSE_MAX_NS after the
    test    rax, rax                    ; close, however often it acknowledges
    jz      .rto
    mov     rcx, r12
    sub     rcx, rax
    mov     rax, CLOSE_MAX_NS
    cmp     rcx, rax
    jb      .rto
.give_up:
    NSTAT   NS_TCP_GIVEN_UP
    mov     rdi, rbx
    call    tcp_reset
    jmp     .next
.rto:
    mov     rax, [rbx + T_RTO_AT]
    test    rax, rax
    jz      .next
    cmp     r12, rax
    jb      .next
    mov     eax, [rbx + T_BACKOFF]
    inc     eax
    mov     [rbx + T_BACKOFF], eax
    cmp     eax, MAX_BACKOFF
    ja      .give_up
    cmp     r14d, TS_SYN_RCVD
    jne     .back
    cmp     eax, SYN_RETRIES
    ja      .give_up
    NSTAT   NS_TCP_SYNACK_AGAIN
    mov     rdi, rbx
    mov     esi, F_SYN | F_ACK
    xor     ecx, ecx
    mov     r8d, [rbx + T_SND_UNA]
    call    tcp_xmit
    call    tcp_arm
    jmp     .next
.back:                                  ; go back to the first unacknowledged byte
    NSTAT   NS_TCP_RESENT
    mov     dword [rbx + T_SENT], 0
    test    r15d, TF_FIN_ACKED
    jnz     .wnd
    and     r15d, ~TF_FIN_SENT
    mov     [rbx + T_FLAGS], r15d
.wnd:
    cmp     dword [rbx + T_SND_WND], 0
    jne     .resend
    mov     dword [rbx + T_SND_WND], 1  ; zero window: probe with one byte
.resend:
    mov     qword [rbx + T_RTO_AT], 0
    mov     rdi, rbx
    call    tcp_flush
    cmp     qword [rbx + T_RTO_AT], 0
    jne     .next
    cmp     qword [rbx + T_TX_LEN], 0
    je      .next
    call    tcp_arm
    jmp     .next
.dead:
    test    r15d, TF_APP_DONE
    jz      .next
    mov     dword [rbx + T_STATE], TS_FREE
.next:
    add     rbx, T_SIZE
    inc     r13d
    cmp     r13d, TCP_MAX_CONN
    jb      .l
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tcp_reset(rdi = tcb): send RST and mark the connection dead
tcp_reset:
    push    rbx
    mov     rbx, rdi
    cmp     dword [rbx + T_STATE], TS_OPEN
    jne     .kill
    test    dword [rbx + T_FLAGS], TF_DEAD
    jnz     .kill
    mov     r8d, [rbx + T_SND_UNA]
    add     r8d, [rbx + T_SENT]
    mov     esi, F_RST | F_ACK
    xor     ecx, ecx
    call    tcp_xmit
.kill:
    call    tcp_kill
    pop     rbx
    ret

; tcp_abort(rdi = tcb): reset the connection; the application is done with it
tcp_abort:
    or      dword [rdi + T_FLAGS], TF_APP_DONE
    jmp     tcp_reset

; tcp_close(rdi = tcb): send what is queued, then FIN; the application is done
tcp_close:
    mov     eax, [rdi + T_FLAGS]
    or      eax, TF_FIN_QUEUED | TF_APP_DONE
    mov     [rdi + T_FLAGS], eax
    test    eax, TF_DEAD
    jz      .live
    mov     dword [rdi + T_STATE], TS_FREE ; already dead: free it now
    ret
.live:
    push    rbx
    mov     rbx, rdi
    call    plat_clock_ns
    mov     [rbx + T_CLOSED_AT], rax
    mov     [rbx + T_SEEN_AT], rax      ; the peer's silence counts from here: a
    mov     rdi, rbx                    ; request that waited its turn was quiet
    pop     rbx
    jmp     tcp_flush

; tcp_write(rdi = tcb, rsi = data, rdx = length) -> rax = bytes queued (maybe 0)
tcp_write:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     rax, [rbx + T_TX_LEN]
    mov     ecx, TCP_TX_SIZE
    sub     rcx, rax
    cmp     rdx, rcx
    cmova   rdx, rcx
    mov     r12, rdx
    test    r12, r12
    jz      .r
    mov     rdi, [rbx + T_TX]
    add     rdi, rax
    call    k_memcpy                    ; rsi, rdx as given
    add     [rbx + T_TX_LEN], r12
    mov     rdi, rbx
    call    tcp_flush
.r: mov     rax, r12
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; tcp_send_all(rdi = tcb, rsi = data, rdx = length) -> rax = 0, or 1 if the
; connection died or a stop request is overdue. Polls the network while the
; send buffer is full; a peer that has kept it full for SEND_STALL_NS in all
; is reset.
tcp_send_all:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    xor     r14d, r14d                  ; time of the last look while waiting
.l: test    dword [rbx + T_FLAGS], TF_DEAD
    jnz     .fail
    test    r13, r13
    jz      .ok
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    call    tcp_write
    add     r12, rax
    sub     r13, rax
    jz      .ok
    ; The send buffer is full and everything else waits with us. A peer gets
    ; SEND_STALL_NS of that over the life of its connection, however it
    ; spends them (a window it opens a byte at a time counts too).
    call    plat_clock_ns
    test    r14, r14
    jz      .poll
    mov     rcx, rax
    sub     rcx, r14
    add     rcx, [rbx + T_STALL_NS]
    mov     [rbx + T_STALL_NS], rcx
    mov     rdx, SEND_STALL_NS
    cmp     rcx, rdx
    jb      .poll
    NSTAT   NS_TCP_GIVEN_UP
    mov     rdi, rbx
    call    tcp_reset
    jmp     .fail
.poll:
    mov     r14, rax
    call    net_poll
    call    power_late                  ; stopping and the client stalls
    test    rax, rax
    jz      .l
.fail:
    mov     eax, 1
    jmp     .r
.ok:
    xor     eax, eax
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
align 2
mss_table:      dw 536, 1220, 1360, 1440, 1460, 8960    ; the MSS a cookie can say
s_tcp_hdr:      db `\r\nX-TIE-TCP-Peer-Cap: `, 0
s_tcp_one:      db "1", 0

section .bss
alignb 16
g_tcp_port:     resq 1                  ; listen port, network byte order
g_tcp_scratch:  resb T_SIZE
g_tcbs:         resb TCP_MAX_CONN * T_SIZE
g_tcp_peer_max: resq 1                  ; records per peer, the cap in force
g_tcp_cap:      resq 1                  ; its size, 1..TCP_MAX_CONN
global g_tcp_cap_off, g_tcp_hdr
g_tcp_cap_off:  resq 1                  ; 1: no cap
g_tcp_hdr:      resb 40                 ; extra header of /readyz
