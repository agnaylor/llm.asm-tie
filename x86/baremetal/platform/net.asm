; ============================================================================
; net.asm -- Ethernet, ARP, IPv4, ICMP echo, UDP and a DHCP client.
;
; Polled from the boot core (net_poll); no interrupts, one frame at a time in
; two static buffers. IPv4 addresses are kept as the 32-bit word read from
; the packet ("raw": first byte in the low bits). Replies go to the Ethernet
; address the request came from, so no ARP cache is needed: this host only
; answers (ARP requests, pings) and the one thing it starts itself, DHCP, is
; broadcast; TCP segments for our address go to tcp.asm, ARP replies and the
; segments of its own connection to the metadata client (metadata.asm). The
; counterpart of aarch64/baremetal/platform/net.s.
; Not done: IP fragments (dropped), IP options on output, UDP checksums on
; input, IPv6.
; ============================================================================

%include "bm.inc"

%define ETH_HDR         14
%define TX_IP           14              ; offsets in g_net_tx
%define TX_L4           34
%define DHCP_INIT       0
%define DHCP_SELECT     1
%define DHCP_REQUEST    2
%define DHCP_BOUND      3
%define DHCP_RENEW      4
%define DHCP_FIRST_NS   250000000
%define SEC_NS          1000000000

extern net_secret_init, net_rand
extern nic_init, nic_tx, nic_rx, g_nic_mac, g_nic_name, g_nic_trace, g_nic_sent, g_nic_rcvd
extern g_net_stat, g_cfg, kputs, kputu, kputc, k_atou, k_memcpy, k_memset
extern plat_clock_ns, boot_mark, tcp_init, tcp_input, tcp_timers
extern md_arp_input, md_tcp_input, g_md_lport, g_md_ip

section .text
global net_start, net_poll, ip_send, inet_sum, net_put_ip, parse_ip
global g_net_tx, g_net_ip, g_net_mask, g_net_gw

; ----------------------------------------------------------------------------
; net_start() -> rax = 0 when the card is up and an address is configured
; ----------------------------------------------------------------------------
net_start:
    push    rbx
    push    r12
    push    r13
    call    nic_init
    test    rax, rax
    jz      .card
    KPUTS   `net: no supported network card\n`
    jmp     .fail
.card:
    KPUTS   "net: "
    mov     rdi, [rel g_nic_name]
    call    kputs
    KPUTS   ", mac "
    xor     ebx, ebx
.mac:
    lea     rax, [rel g_nic_mac]
    movzx   edi, byte [rax + rbx]
    call    put_hex2
    inc     ebx
    cmp     ebx, 6
    jae     .mac_done
    mov     edi, ':'
    call    kputc
    jmp     .mac
.mac_done:
    KPUTS   `\n`
    call    net_secret_init             ; keys for ISNs, cookies, ids (siphash.asm)
    call    net_rand
    mov     [rel g_dhcp_xid], eax
    mov     edi, BOOT_NIC
    call    boot_mark
    call    tcp_init
    test    rax, rax
    jnz     .fail
    lea     rbx, [rel g_cfg]
    mov     rdi, [rbx + CFG_IP]
    test    rdi, rdi
    jz      .dhcp
    call    parse_ip                    ; a.b.c.d/len
    mov     [rel g_net_ip], eax
    mov     r12d, 24
    cmp     byte [rdx], '/'
    jne     .len
    lea     rdi, [rdx + 1]
    call    k_atou
    mov     r12d, eax
.len:
    xor     eax, eax                    ; mask of r12 leading ones, network order
    test    r12d, r12d
    jz      .mask
    mov     ecx, 32
    sub     ecx, r12d
    mov     eax, -1
    shl     eax, cl
    bswap   eax
.mask:
    mov     [rel g_net_mask], eax
    mov     rdi, [rbx + CFG_GW]
    test    rdi, rdi
    jz      .up
    call    parse_ip
    mov     [rel g_net_gw], eax
    jmp     .up
.dhcp:
    mov     qword [rel g_dhcp_state], DHCP_SELECT
    mov     edi, 1
    call    dhcp_send
    call    plat_clock_ns
    mov     r12, rax
    mov     qword [rel g_dhcp_wait], DHCP_FIRST_NS ; a DISCOVER nobody answers is sent
    add     rax, DHCP_FIRST_NS          ; again after 0.25, 0.5, 1, then every 2 s
    mov     [rel g_dhcp_at], rax
    mov     rax, 20 * SEC_NS
    add     r12, rax                    ; give up after 20 s
.wait:
    call    net_poll
    cmp     qword [rel g_dhcp_state], DHCP_BOUND
    je      .up
    call    plat_clock_ns
    cmp     rax, r12
    jb      .wait
    KPUTS   "net: no DHCP answer in 20 s; frames sent "
    mov     rdi, [rel g_nic_sent]
    call    kputu
    KPUTS   ", received "
    mov     rdi, [rel g_nic_rcvd]
    call    kputu
    KPUTS   `\n`
    jmp     .fail
.up:
    mov     edi, BOOT_DHCP
    call    boot_mark
    KPUTS   "net: address "
    mov     edi, [rel g_net_ip]
    call    net_put_ip
    KPUTS   " mask "
    mov     edi, [rel g_net_mask]
    call    net_put_ip
    KPUTS   " gateway "
    mov     edi, [rel g_net_gw]
    call    net_put_ip
    cmp     qword [rel g_dhcp_sent], 1
    jbe     .said
    KPUTS   " (the DHCP server answered DISCOVER number "
    mov     rdi, [rel g_dhcp_sent]
    call    kputu
    KPUTS   ")"
.said:
    KPUTS   `\n`
    xor     eax, eax
    jmp     .ret
.fail:
    mov     eax, 1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; parse_ip(rdi = "a.b.c.d...") -> eax = raw address, rdx = first unparsed byte
parse_ip:
    push    rbx
    push    r12
    sub     rsp, 8
    xor     ebx, ebx                    ; address
    xor     r12d, r12d                  ; shift
.l: call    k_atou
    movzx   eax, al
    mov     ecx, r12d
    shl     eax, cl
    or      ebx, eax
    add     r12d, 8
    cmp     byte [rdx], '.'
    jne     .e
    cmp     r12d, 32
    jae     .e
    lea     rdi, [rdx + 1]
    jmp     .l
.e: mov     eax, ebx
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; net_put_ip(edi = raw address): print dotted decimal
net_put_ip:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    xor     r12d, r12d
.l: mov     ecx, r12d
    mov     edi, ebx
    shr     edi, cl
    movzx   edi, dil
    call    kputu
    add     r12d, 8
    cmp     r12d, 32
    jae     .e
    mov     edi, '.'
    call    kputc
    jmp     .l
.e: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; put_hex2(edi = byte)
put_hex2:
    push    rbx
    mov     ebx, edi
    shr     edi, 4
    call    .d
    mov     edi, ebx
    and     edi, 15
    call    .d
    pop     rbx
    ret
.d: lea     eax, [rdi + '0']
    cmp     edi, 10
    jb      .p
    lea     eax, [rdi + 'a' - 10]
.p: mov     edi, eax
    jmp     kputc

; ----------------------------------------------------------------------------
; net_poll(): take up to 32 waiting frames through the stack, then run timers
; ----------------------------------------------------------------------------
net_poll:
    push    rbx
    ; how long since the last look: a stall of this loop (the engine, the
    ; console, anything that waits) shows here and nowhere else
    call    plat_clock_ns
    mov     rcx, [rel g_poll_at]
    mov     [rel g_poll_at], rax
    test    rcx, rcx
    jz      .rx
    sub     rax, rcx
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    cmp     rax, [rel g_net_stat + 8 * NS_POLL_GAP_MS]
    jbe     .gap
    mov     [rel g_net_stat + 8 * NS_POLL_GAP_MS], rax
.gap:
    cmp     rax, 1000
    jb      .rx
    NSTAT   NS_POLL_GAPS
.rx:
    mov     ebx, 32
.l: lea     rdi, [rel g_net_rx]
    call    nic_rx
    test    rax, rax
    jz      .timers
    lea     rdi, [rel g_net_rx]
    mov     rsi, rax
    call    eth_input
    dec     ebx
    jnz     .l
.timers:
    mov     eax, 32
    sub     eax, ebx
    cmp     rax, [rel g_net_stat + 8 * NS_RX_BURST]
    jbe     .burst
    mov     [rel g_net_stat + 8 * NS_RX_BURST], rax
.burst:
    call    tcp_timers
    call    dhcp_timer
    pop     rbx
    ret

; inet_sum(rdi = data, rsi = length, rdx = initial sum) -> rax = 16-bit one's
; complement sum (not inverted), in the byte order of the data.
inet_sum:
    mov     rax, rdx
.l: cmp     rsi, 2
    jb      .odd
    movzx   ecx, word [rdi]
    add     rax, rcx
    add     rdi, 2
    sub     rsi, 2
    jmp     .l
.odd:
    test    rsi, rsi
    jz      .fold
    movzx   ecx, byte [rdi]
    add     rax, rcx
.fold:
    mov     rcx, rax
    shr     rcx, 16
    jz      .r
    and     eax, 0xFFFF
    add     rax, rcx
    jmp     .fold
.r: ret

; ----------------------------------------------------------------------------
; eth_input(rdi = frame, rsi = length)
; ----------------------------------------------------------------------------
eth_input:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    mov     rbx, rdi                    ; frame
    mov     r12, rsi                    ; length
    cmp     r12, ETH_HDR + 20
    jb      .drop
    movzx   eax, word [rbx + 12]
    cmp     eax, 0x0008                 ; IPv4
    je      .ip
    cmp     eax, 0x0608                 ; ARP
    jne     .drop
    ; ---- ARP: answer requests for our address ----
    cmp     r12, 42
    jb      .drop
    cmp     word [rbx + 20], 0x0200     ; reply: the metadata client asked
    jne     .arp_req
    mov     rdi, rbx
    call    md_arp_input
    jmp     .drop
.arp_req:
    cmp     word [rbx + 20], 0x0100     ; request
    jne     .drop
    mov     r13d, [rel g_net_ip]
    test    r13d, r13d
    jz      .drop
    cmp     [rbx + 38], r13d            ; target address
    jne     .drop
    lea     r14, [rel g_net_tx]
    mov     eax, [rbx + 6]              ; requester's MAC -> destination
    mov     cx, [rbx + 10]
    mov     [r14], eax
    mov     [r14 + 4], cx
    mov     [r14 + 32], eax             ; and target hardware address
    mov     [r14 + 36], cx
    mov     eax, [rel g_nic_mac]
    mov     cx, [rel g_nic_mac + 4]
    mov     [r14 + 6], eax
    mov     [r14 + 10], cx
    mov     [r14 + 22], eax             ; sender hardware address
    mov     [r14 + 26], cx
    mov     word [r14 + 12], 0x0608
    mov     rax, 0x0200040600080100     ; ethernet, IPv4, 6, 4, reply
    mov     [r14 + 14], rax
    mov     [r14 + 28], r13d            ; sender address: ours
    mov     eax, [rbx + 28]
    mov     [r14 + 38], eax             ; target address: the requester
    lea     rdi, [r14 + 42]
    xor     esi, esi
    mov     edx, 18
    call    k_memset                    ; pad to the 60-byte minimum
    mov     rdi, r14
    mov     esi, 60
    call    nic_tx
    jmp     .drop
    ; ---- IPv4 ----
.ip:
    lea     r13, [rbx + ETH_HDR]        ; IP header
    lea     r14, [r12 - ETH_HDR]        ; bytes available
    movzx   eax, byte [r13]
    mov     ecx, eax
    shr     ecx, 4
    cmp     ecx, 4
    jne     .drop
    and     eax, 15
    shl     eax, 2
    mov     r15d, eax                   ; header length
    cmp     r15d, 20
    jb      .drop
    movzx   ebp, word [r13 + 2]
    rol     bp, 8                       ; total length
    cmp     ebp, r15d
    jb      .drop
    cmp     rbp, r14
    ja      .drop
    test    word [r13 + 6], 0xFF3F      ; more-fragments or an offset
    jnz     .drop
    mov     rdi, r13
    mov     rsi, r15
    xor     edx, edx
    call    inet_sum
    cmp     eax, 0xFFFF
    je      .sum_ok
    NSTAT   NS_IP_SUM
    jmp     .drop
.sum_ok:
    mov     ecx, [rel g_net_ip]
    mov     eax, [r13 + 16]             ; destination
    test    ecx, ecx
    jz      .for_us                     ; no address yet: DHCP replies
    cmp     eax, ecx
    je      .for_us
    cmp     eax, -1                     ; limited broadcast
    jne     .drop
.for_us:
    lea     r14, [r13 + r15]            ; payload
    sub     ebp, r15d                   ; payload length
    movzx   eax, byte [r13 + 9]
    cmp     eax, 17
    je      .udp
    cmp     eax, 6
    je      .tcp
    cmp     eax, 1
    jne     .drop
    ; ---- ICMP echo request -> reply ----
    mov     ecx, [rel g_net_ip]
    test    ecx, ecx
    jz      .drop
    cmp     [r13 + 16], ecx             ; sent to us, not to everyone
    jne     .drop
    cmp     ebp, 8
    jb      .drop
    cmp     ebp, 1400
    ja      .drop
    cmp     byte [r14], 8
    jne     .drop
    lea     r15, [rel g_net_tx]
    lea     rdi, [r15 + TX_L4]
    mov     rsi, r14
    mov     edx, ebp
    call    k_memcpy
    mov     dword [r15 + TX_L4], 0      ; type 0, code 0, checksum 0
    lea     rdi, [r15 + TX_L4]
    mov     esi, ebp
    xor     edx, edx
    call    inet_sum
    not     eax
    mov     [r15 + TX_L4 + 2], ax
    lea     rdi, [rbx + 6]
    mov     esi, [r13 + 12]
    mov     edx, 1
    mov     ecx, ebp
    mov     r8d, [rel g_net_ip]
    call    ip_send
    jmp     .drop
.udp:
    cmp     ebp, 8
    jb      .drop
    cmp     word [r14 + 2], 0x4400      ; port 68: DHCP client
    jne     .drop
    lea     rdi, [r14 + 8]
    lea     esi, [rbp - 8]
    call    dhcp_input
    jmp     .drop
.tcp:
    mov     ecx, [rel g_net_ip]
    test    ecx, ecx
    jz      .drop
    cmp     [r13 + 16], ecx             ; broadcasts get no TCP answer
    jne     .drop
    mov     eax, [rel g_md_lport]       ; the metadata client's connection
    test    eax, eax
    jz      .tcp_srv
    cmp     ebp, 4
    jb      .drop
    cmp     [r14 + 2], ax
    jne     .tcp_srv
    mov     eax, [rel g_md_ip]
    cmp     [r13 + 12], eax
    jne     .tcp_srv
    mov     rdi, r13
    mov     rsi, r14
    mov     edx, ebp
    call    md_tcp_input
    jmp     .drop
.tcp_srv:
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, r14
    mov     ecx, ebp
    call    tcp_input
.drop:
    add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; ip_send(rdi = destination MAC, esi = destination address, edx = protocol,
;         rcx = payload length, r8d = source address)
; The payload is already at g_net_tx + 34. -> rax = 0 if queued
; ----------------------------------------------------------------------------
ip_send:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_net_tx]
    lea     r12, [rcx + TX_L4]          ; frame length
    mov     eax, [rdi]
    mov     [rbx], eax
    mov     ax, [rdi + 4]
    mov     [rbx + 4], ax
    mov     eax, [rel g_nic_mac]
    mov     [rbx + 6], eax
    mov     ax, [rel g_nic_mac + 4]
    mov     [rbx + 10], ax
    mov     word [rbx + 12], 0x0008
    mov     word [rbx + 14], 0x0045     ; version 4, 20-byte header, TOS 0
    lea     eax, [rcx + 20]
    xchg    al, ah
    mov     [rbx + 16], ax
    inc     dword [rel g_ip_id]
    mov     eax, [rel g_ip_id]
    xchg    al, ah
    mov     [rbx + 18], ax
    mov     word [rbx + 20], 0x0040     ; don't fragment
    mov     byte [rbx + 22], 64         ; TTL
    mov     [rbx + 23], dl
    mov     word [rbx + 24], 0
    mov     [rbx + 26], r8d
    mov     [rbx + 30], esi
    lea     rdi, [rbx + TX_IP]
    mov     esi, 20
    xor     edx, edx
    call    inet_sum
    not     eax
    mov     [rbx + 24], ax
    cmp     r12, 60
    jae     .send
    lea     rdi, [rbx + r12]
    xor     esi, esi
    mov     edx, 60
    sub     rdx, r12
    call    k_memset
    mov     r12d, 60
.send:
    mov     rdi, rbx
    mov     rsi, r12
    call    nic_tx
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; DHCP client (RFC 2131): DISCOVER -> OFFER -> REQUEST -> ACK, renewal at half
; the lease by a broadcast REQUEST. dhcp_send(edi = 1 DISCOVER, 3 REQUEST)
; An answer counts only with our transaction id, our card's address in
; chaddr and a server identifier; an ACK or NAK only from the server whose
; OFFER was taken (as net.s on ARM).
; ----------------------------------------------------------------------------
dhcp_send:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    cmp     r12d, 1
    jne     .t
    inc     qword [rel g_dhcp_sent]
.t: cmp     qword [rel g_nic_trace], 0
    je      .build
    KPUTS   "dhcp: sending message type "
    mov     edi, r12d
    call    kputu
    KPUTS   `\n`
.build:
    lea     rbx, [rel g_net_tx]
    lea     rdi, [rbx + TX_L4]
    xor     esi, esi
    mov     edx, 308
    call    k_memset
    lea     r13, [rbx + TX_L4]          ; UDP header
    mov     dword [r13], 0x43004400     ; ports 68 -> 67
    mov     word [r13 + 4], 0x3401      ; length 308
    add     r13, 8                      ; BOOTP
    mov     dword [r13], 0x00060101     ; request, ethernet, 6
    mov     eax, [rel g_dhcp_xid]
    mov     [r13 + 4], eax
    mov     word [r13 + 10], 0x0080     ; answer by broadcast
    mov     r8, [rel g_dhcp_state]
    cmp     r8, DHCP_RENEW
    jne     .chaddr
    mov     eax, [rel g_net_ip]
    mov     [r13 + 12], eax             ; ciaddr
.chaddr:
    mov     eax, [rel g_nic_mac]
    mov     [r13 + 28], eax
    mov     ax, [rel g_nic_mac + 4]
    mov     [r13 + 32], ax
    mov     dword [r13 + 236], 0x63538263 ; magic cookie
    lea     rcx, [r13 + 240]
    mov     byte [rcx], 53
    mov     byte [rcx + 1], 1
    mov     [rcx + 2], r12b
    add     rcx, 3
    cmp     r12d, 3
    jne     .params
    cmp     r8, DHCP_RENEW
    je      .params
    mov     word [rcx], 0x0432          ; requested address (50), 4 bytes
    mov     eax, [rel g_dhcp_offer]
    mov     [rcx + 2], eax
    mov     word [rcx + 6], 0x0436      ; server identifier (54), 4 bytes
    mov     eax, [rel g_dhcp_server]
    mov     [rcx + 8], eax
    add     rcx, 12
.params:
    mov     dword [rcx], 0x03010337     ; parameter list: mask, router,
    mov     byte [rcx + 4], 51          ;                 lease time
    mov     byte [rcx + 5], 255
    lea     rdi, [rel mac_bcast]
    mov     esi, -1
    mov     edx, 17
    mov     ecx, 308
    xor     r8d, r8d
    cmp     qword [rel g_dhcp_state], DHCP_RENEW
    jne     .send
    mov     r8d, [rel g_net_ip]
.send:
    call    ip_send
    pop     r13
    pop     r12
    pop     rbx
    ret

; dhcp_input(rdi = BOOTP message, rsi = length)
dhcp_input:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 24
    mov     rbx, rdi
    lea     r12, [rdi + rsi]            ; end
    cmp     rsi, 244
    jb      .ret
    cmp     byte [rbx], 2
    jne     .ret
    mov     eax, [rbx + 4]
    cmp     eax, [rel g_dhcp_xid]
    jne     .ret
    mov     eax, [rel g_nic_mac]        ; chaddr: our card's address, or the
    cmp     [rbx + 28], eax             ; answer is someone else's
    jne     .ret
    mov     ax, [rel g_nic_mac + 4]
    cmp     [rbx + 32], ax
    jne     .ret
    cmp     dword [rbx + 236], 0x63538263
    jne     .ret
    xor     r13d, r13d                  ; message type
    xor     r14d, r14d                  ; mask
    xor     r15d, r15d                  ; router
    xor     ebp, ebp                    ; lease seconds
    mov     dword [rsp], 0              ; server
    lea     rsi, [rbx + 240]
.opt:
    cmp     rsi, r12
    jae     .opts_done
    movzx   eax, byte [rsi]
    inc     rsi
    test    eax, eax
    jz      .opt                        ; pad
    cmp     eax, 255
    je      .opts_done
    cmp     rsi, r12
    jae     .opts_done
    movzx   ecx, byte [rsi]             ; length
    inc     rsi
    lea     rdx, [rsi + rcx]
    cmp     rdx, r12
    ja      .opts_done
    cmp     eax, 53
    jne     .o4
    movzx   r13d, byte [rsi]
.o4:
    cmp     ecx, 4
    jb      .onext
    mov     r8d, [rsi]
    cmp     eax, 1
    cmove   r14d, r8d
    cmp     eax, 3
    cmove   r15d, r8d
    cmp     eax, 54
    jne     .o51
    mov     [rsp], r8d
.o51:
    cmp     eax, 51
    jne     .onext
    bswap   r8d
    mov     ebp, r8d
.onext:
    mov     rsi, rdx
    jmp     .opt
.opts_done:
    cmp     qword [rel g_nic_trace], 0
    je      .act
    KPUTS   "dhcp: message type "
    mov     edi, r13d
    call    kputu
    KPUTS   " for "
    mov     edi, [rbx + 16]
    call    net_put_ip
    KPUTS   " from server "
    mov     edi, [rsp]
    call    net_put_ip
    KPUTS   `\n`
.act:
    cmp     dword [rsp], 0              ; no server identifier: not a DHCP server's
    je      .ret
    mov     rax, [rel g_dhcp_state]
    cmp     r13d, 2                     ; OFFER
    jne     .ack
    cmp     rax, DHCP_SELECT
    jne     .ret
    mov     eax, [rbx + 16]             ; yiaddr
    mov     [rel g_dhcp_offer], eax
    mov     eax, [rsp]
    mov     [rel g_dhcp_server], eax
    mov     qword [rel g_dhcp_state], DHCP_REQUEST
    mov     edi, 3
    call    dhcp_send
    jmp     .retimer
.ack:
    mov     ecx, [rsp]                  ; ACK and NAK: only from the server
    cmp     ecx, [rel g_dhcp_server]    ; whose offer we took
    jne     .ret
    cmp     r13d, 5                     ; ACK
    jne     .nak
    cmp     rax, DHCP_REQUEST
    je      .bind
    cmp     rax, DHCP_RENEW
    jne     .ret
.bind:
    mov     eax, [rbx + 16]
    mov     [rel g_net_ip], eax
    test    r14d, r14d
    jz      .gw
    mov     [rel g_net_mask], r14d
.gw:
    test    r15d, r15d
    jz      .bound
    mov     [rel g_net_gw], r15d
.bound:
    mov     qword [rel g_dhcp_state], DHCP_BOUND
    test    ebp, ebp
    jnz     .lease
    mov     ebp, 3600
.lease:
    call    plat_clock_ns
    imul    rcx, rbp, SEC_NS / 2        ; renew at half the lease
    add     rax, rcx
    mov     [rel g_dhcp_at], rax
    jmp     .ret
.nak:
    cmp     r13d, 6                     ; NAK: start over
    jne     .ret
    cmp     rax, DHCP_REQUEST
    je      .over
    cmp     rax, DHCP_RENEW
    jne     .ret
.over:
    mov     qword [rel g_dhcp_state], DHCP_SELECT
    mov     edi, 1
    call    dhcp_send
.retimer:
    call    plat_clock_ns
    add     rax, 2 * SEC_NS
    mov     [rel g_dhcp_at], rax
.ret:
    add     rsp, 24
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; dhcp_timer(): retransmit while negotiating, renew when the lease is half gone
dhcp_timer:
    push    rbx
    cmp     qword [rel g_dhcp_state], DHCP_INIT
    je      .r
    call    plat_clock_ns
    cmp     rax, [rel g_dhcp_at]
    jb      .r
    mov     rbx, rax
    add     rax, 2 * SEC_NS
    mov     [rel g_dhcp_at], rax
    mov     rax, [rel g_dhcp_state]
    cmp     rax, DHCP_BOUND
    jne     .renewing
    mov     qword [rel g_dhcp_state], DHCP_RENEW
    mov     edi, 3
    call    dhcp_send
    jmp     .r
.renewing:
    cmp     rax, DHCP_RENEW
    jne     .discover
    mov     edi, 3
    call    dhcp_send
    jmp     .r
.discover:                              ; no offer or no ACK: discover again,
    mov     rax, [rel g_dhcp_wait]      ; at a doubling interval up to 2 s
    test    rax, rax
    jz      .select
    shl     rax, 1
    mov     rcx, 2 * SEC_NS
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel g_dhcp_wait], rax
    add     rax, rbx
    mov     [rel g_dhcp_at], rax
.select:
    mov     qword [rel g_dhcp_state], DHCP_SELECT
    mov     edi, 1
    call    dhcp_send
.r: pop     rbx
    ret

section .rodata
mac_bcast:      db 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF

section .bss
alignb 16
g_net_ip:       resq 1
g_net_mask:     resq 1
g_net_gw:       resq 1
g_ip_id:        resq 1
g_dhcp_state:   resq 1
g_dhcp_xid:     resq 1
g_poll_at:      resq 1                  ; net_poll: when it last looked (ns)
g_dhcp_offer:   resq 1
g_dhcp_server:  resq 1
g_dhcp_at:      resq 1
g_dhcp_wait:    resq 1                  ; interval before the next DISCOVER
g_dhcp_sent:    resq 1                  ; DISCOVERs sent
alignb 16
g_net_rx:       resb NIC_MTU_BUF
g_net_tx:       resb NIC_MTU_BUF
