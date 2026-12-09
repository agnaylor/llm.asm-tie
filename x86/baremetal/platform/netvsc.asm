; ============================================================================
; netvsc.asm -- Hyper-V synthetic network card (the NIC of an Azure VM): NVSP
; and RNDIS over a VMBus channel, polled.
;
; A port of aarch64/baremetal/platform/netvsc.s, which carries the references
; ([linux] drivers/net/hyperv/) and the description of the three layers
; (VMBus channel, NVSP messages and shared buffers, RNDIS): the same bring-up,
; buffers, send sections and messages. The accelerated path (SR-IOV virtual
; function, Mellanox or MANA) is not used, as on ARM.
; ============================================================================

%include "bm.inc"
%include "hv.inc"

%define RING_PAGES      64              ; per direction, header page included
%define RECV_BYTES      2 * 1048576
%define SEND_BYTES      512 * 1024
%define MAX_SECTIONS    128
%define PKT_BUF         4096            ; largest VMBus packet looked at
%define RN_MAX          256             ; largest RNDIS answer kept
%define FRAME_MAX       1514
%define TIMEOUT_NS      5000000000
; NVSP message types
%define NVSP_INIT               1
%define NVSP_NDIS_VER           100
%define NVSP_RECV_BUF           101
%define NVSP_SEND_BUF           104
%define NVSP_RNDIS_PKT          107
%define NVSP_RNDIS_PKT_DONE     108
%define NVSP_NDIS_CONFIG        125
%define NVSP_VF_ASSOCIATION     128
%define NVSP_SIZE               40
%define RECV_BUF_ID             0xCAFE
; g_nv (the channel record first)
%define NV_RECV         CH_SIZE         ; receive buffer
%define NV_SEND         CH_SIZE + 8     ; send buffer
%define NV_SECT_SIZE    CH_SIZE + 16
%define NV_NSECT        CH_SIZE + 24
%define NV_FREE         CH_SIZE + 32    ; 128 bits: free sections
%define NV_CTL          CH_SIZE + 48    ; page for RNDIS control messages
%define NV_CUR          CH_SIZE + 56    ; 1: a transfer-page packet is being read
%define NV_RANGE        CH_SIZE + 64    ; its next range
%define NV_NRANGE       CH_SIZE + 72
%define NV_TRANS        CH_SIZE + 80    ; its transaction id
%define NV_WAIT         CH_SIZE + 88    ; transaction id of the NVSP request in flight
%define NV_GOT          CH_SIZE + 96    ; 1: its completion is in g_nv_resp
%define NV_RN_GOT       CH_SIZE + 104   ; type of the RNDIS completion in g_nv_rn
%define NV_SEQ          CH_SIZE + 112
%define NV_VER          CH_SIZE + 120
%define NV_VF           CH_SIZE + 128
%define NV_NSTATUS      CH_SIZE + 136   ; status indications reported
%define NV_SIZE         CH_SIZE + 144

extern vmbus_init, vmbus_find, vmbus_open, vmbus_gpadl, vmbus_write, vmbus_peek, vmbus_next
extern plat_alloc, plat_clock_ns, k_memcpy, k_memset, kputs, kputu, kputx
%ifdef BM_CVM
extern hv_alloc_shared, g_cvm_low               ; buffers the host reads and writes
%define NV_ALLOC hv_alloc_shared
%else
%define NV_ALLOC plat_alloc
%endif

section .text
global netvsc_probe, netvsc_tx, netvsc_rx, netvsc_mac

; nv_pkt(rdi = payload, rsi = transaction id, edx = flags, rcx = payload
; length, r8d = packet type) -> rax = 0 written, 1 the ring is full
nv_pkt:
    sub     rsp, 24
    mov     [rsp], r8w
    mov     word [rsp + 2], 2           ; payload at 16 bytes
    lea     rax, [rcx + 16 + 7]
    shr     rax, 3
    mov     [rsp + 4], ax
    mov     [rsp + 6], dx
    mov     [rsp + 8], rsi
    mov     r8, rcx
    mov     rcx, rdi
    lea     rdi, [rel g_nv]
    mov     rsi, rsp
    mov     edx, 16
    call    vmbus_write
    add     rsp, 24
    ret

; nv_msg(edi = NVSP message type) -> rax = g_nv_msg, zeroed, with that type
nv_msg:
    push    rbx
    mov     ebx, edi
    lea     rdi, [rel g_nv_msg]
    xor     esi, esi
    mov     edx, NVSP_SIZE
    call    k_memset
    lea     rax, [rel g_nv_msg]
    mov     [rax], ebx
    pop     rbx
    ret

; nv_request(edi = 1 if the host answers): send g_nv_msg -> rax = 0 sent
; and, if asked for, the answer is in g_nv_resp
nv_request:
    ENTER   0
    mov     r12d, edi
    lea     rbx, [rel g_nv]
    mov     r13, [rbx + NV_SEQ]
    inc     r13
    and     r13d, 0xFFFF
    mov     [rbx + NV_SEQ], r13
    mov     rax, 0x4E5600000000
    or      r13, rax
    mov     qword [rbx + NV_GOT], 0
    mov     qword [rbx + NV_WAIT], 0
    test    r12d, r12d
    jz      .s
    mov     [rbx + NV_WAIT], r13
.s: lea     rdi, [rel g_nv_msg]
    mov     rsi, r13
    mov     edx, r12d                   ; completion requested
    mov     ecx, NVSP_SIZE
    mov     r8d, PKT_INBAND
    call    nv_pkt
    test    rax, rax
    jnz     .fail
    test    r12d, r12d
    jz      .ok
    call    plat_clock_ns
    mov     r14, rax
.l: xor     edi, edi
    call    nv_poll
    cmp     qword [rbx + NV_GOT], 0
    jne     .ok
    call    plat_clock_ns
    sub     rax, r14
    mov     rcx, TIMEOUT_NS
    cmp     rax, rcx
    jb      .l
    jmp     .fail
.ok:
    xor     eax, eax
    jmp     .r
.fail:
    mov     qword [rbx + NV_WAIT], 0
    mov     eax, 1
.r: LEAVE   0

; nv_rndis_req(rdi = length of the RNDIS message in the control page,
; esi = type of the completion) -> rax = 0 and the completion in g_nv_rn.
; [linux] vmbus_sendpacket_pagebuffer: {u16 type 9, u16 dataoffset8,
; u16 length8, u16 flags, u64 transaction id, u32 reserved, u32 rangecount,
; {u32 len, u32 offset, u64 pfn}}, then the NVSP message; SEND_RNDIS_PKT with
; channel_type 1 (control) and no send-buffer section.
nv_rndis_req:
    ENTER   48
    mov     r12, rdi
    mov     r13d, esi
    lea     rbx, [rel g_nv]
    mov     word [rsp], PKT_GPA_DIRECT
    mov     word [rsp + 2], 5           ; descriptor of 40 bytes
    mov     word [rsp + 4], 10          ; 40 + 40 bytes
    mov     word [rsp + 6], 1           ; completion requested
    mov     rax, [rbx + NV_SEQ]
    inc     rax
    and     eax, 0xFFFF
    mov     [rbx + NV_SEQ], rax
    mov     rcx, 0x435400000000
    or      rax, rcx
    mov     [rsp + 8], rax
    mov     dword [rsp + 16], 0         ; reserved
    mov     dword [rsp + 20], 1         ; one range
    mov     [rsp + 24], r12d            ; length
    mov     dword [rsp + 28], 0         ; offset in the page
    mov     rax, [rbx + NV_CTL]
%ifdef BM_CVM
    and     rax, [rel g_cvm_low]        ; the GPA, not its shared alias
%endif
    shr     rax, 12
    mov     [rsp + 32], rax
    mov     edi, NVSP_RNDIS_PKT
    call    nv_msg
    mov     dword [rax + 4], 1          ; control channel
    mov     dword [rax + 8], -1         ; no section
    mov     rcx, rax
    mov     r8d, NVSP_SIZE
    mov     qword [rbx + NV_RN_GOT], 0
    mov     rdi, rbx
    mov     rsi, rsp
    mov     edx, 40
    call    vmbus_write
    test    rax, rax
    jnz     .fail
    call    plat_clock_ns
    mov     r14, rax
.l: xor     edi, edi
    call    nv_poll
    cmp     [rbx + NV_RN_GOT], r13d
    je      .ok
    call    plat_clock_ns
    sub     rax, r14
    mov     rcx, TIMEOUT_NS
    cmp     rax, rcx
    jb      .l
.fail:
    mov     eax, 1
    jmp     .r
.ok:
    xor     eax, eax
.r: LEAVE   48

; nv_rndis_in(rdi = RNDIS message in the receive buffer, rsi = its range's
; length, rdx = frame buffer or 0) -> rax = length of the frame copied, or 0.
; Every field is read once: the host can rewrite the buffer at any time.
nv_rndis_in:
    ENTER   0
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    cmp     r13, 8
    jb      .zero
    mov     ebx, [r12]                  ; type
    mov     ebp, [r12 + 4]              ; message length
    cmp     rbp, r13
    ja      .zero
    cmp     rbp, 8
    jb      .zero
    cmp     ebx, 1
    jne     .status
    cmp     rbp, 44
    jb      .zero
    mov     eax, [r12 + 8]              ; data offset (from byte 8)
    add     rax, 8
    mov     r15d, [r12 + 12]            ; data length
    lea     rcx, [rax + r15]
    cmp     rcx, rbp
    ja      .zero
    test    r15, r15
    jz      .zero
    cmp     r15, NIC_MTU_BUF
    ja      .zero
    test    r14, r14
    jz      .zero
    mov     rdi, r14
    lea     rsi, [r12 + rax]
    mov     rdx, r15
    call    k_memcpy
    mov     rax, r15
    jmp     .r
.status:
    cmp     ebx, 7                      ; status indication {u32 status, ..}: say
    jne     .comp                       ; what the link does (the first few)
    cmp     rbp, 12
    jb      .zero
    lea     r15, [rel g_nv]
    mov     rax, [r15 + NV_NSTATUS]
    cmp     rax, 8
    jae     .zero
    inc     rax
    mov     [r15 + NV_NSTATUS], rax
    mov     r13d, [r12 + 8]
    KPUTS   "netvsc: status indication 0x"
    mov     edi, r13d
    call    kputx
    cmp     r13d, 0x4001000B
    jne     .s1
    KPUTS   " (media connect)"
.s1:
    cmp     r13d, 0x4001000C
    jne     .s2
    KPUTS   " (media disconnect)"
.s2:
    KPUTS   `\n`
    jmp     .zero
.comp:
    test    ebx, ebx                    ; a completion: keep it for nv_rndis_req
    jns     .zero
    lea     rdi, [rel g_nv_rn]
    xor     esi, esi
    mov     edx, RN_MAX
    call    k_memset
    mov     rdx, rbp
    cmp     rdx, RN_MAX
    jb      .c
    mov     edx, RN_MAX
.c: lea     rdi, [rel g_nv_rn]
    mov     rsi, r12
    call    k_memcpy
    lea     rax, [rel g_nv]
    mov     [rax + NV_RN_GOT], rbx
.zero:
    xor     eax, eax
.r: LEAVE   0

; nv_comp(rdi = bytes of the packet in g_nv_pkt): a completion from the host.
; For the NVSP request in flight its message is the answer; for a sent frame
; the transaction id names the send-buffer section, which is free again.
nv_comp:
    ENTER   0
    mov     r12, rdi
    lea     rbx, [rel g_nv]
    lea     r13, [rel g_nv_pkt]
    mov     r14, [r13 + 8]              ; transaction id
    mov     rax, [rbx + NV_WAIT]
    test    rax, rax
    jz      .sect
    cmp     r14, rax
    jne     .sect
    movzx   r15d, word [r13 + 2]
    shl     r15, 3                      ; where the message starts
    lea     rax, [r15 + 4]
    cmp     rax, r12
    ja      .r
    lea     rdi, [rel g_nv_resp]
    xor     esi, esi
    mov     edx, NVSP_SIZE
    call    k_memset
    mov     rdx, r12
    sub     rdx, r15
    cmp     rdx, NVSP_SIZE
    jb      .c
    mov     edx, NVSP_SIZE
.c: lea     rdi, [rel g_nv_resp]
    lea     rsi, [r13 + r15]
    call    k_memcpy
    mov     qword [rbx + NV_GOT], 1
    mov     qword [rbx + NV_WAIT], 0
    jmp     .r
.sect:
    mov     rax, r14
    shr     rax, 32
    cmp     eax, 0x5458
    jne     .r
    mov     eax, r14d
    cmp     rax, [rbx + NV_NSECT]
    jae     .r
    bts     qword [rbx + NV_FREE], rax
.r: LEAVE   0

; ----------------------------------------------------------------------------
; nv_poll(rdi = frame buffer, or 0 to drop frames) -> rax = length of a
; received frame, 0 when the ring from the host holds nothing more.
; [linux] netvsc_receive: a transfer-page packet is {descriptor 16,
; u16 xfer_pageset_id, u8 sender_owns_set, u8 reserved, u32 range_cnt,
; {u32 byte_count, u32 byte_offset}[]}, then an NVSP SEND_RNDIS_PKT message;
; each range is one RNDIS message in the receive buffer. The packet stays in
; the ring until every range has been taken and its completion {u32 type
; SEND_RNDIS_PKT_COMPLETE, u32 status 1} is written, which happens with the
; last frame of the packet, or later if the ring to the host is full.
; ----------------------------------------------------------------------------
nv_poll:
    ENTER   0
    mov     r12, rdi
    lea     rbx, [rel g_nv]
    lea     r13, [rel g_nv_pkt]
.loop:
    cmp     qword [rbx + NV_CUR], 0
    je      .peek
    mov     r14, [rbx + NV_RANGE]
    cmp     r14, [rbx + NV_NRANGE]
    jae     .done
    lea     rax, [r14 + 1]
    mov     [rbx + NV_RANGE], rax
    mov     r15d, [r13 + 24 + r14 * 8]  ; byte count
    mov     ebp, [r13 + 28 + r14 * 8]   ; byte offset
    lea     rax, [r15 + rbp]
    cmp     rax, RECV_BYTES
    ja      .loop
    mov     rdi, [rbx + NV_RECV]
    add     rdi, rbp
    mov     rsi, r15
    mov     rdx, r12
    call    nv_rndis_in
    test    rax, rax
    jz      .loop
    mov     r14, rax
    call    nv_finish                   ; the frame is copied: if it was the
    mov     rax, r14                    ; last one, the transfer is done
    jmp     .ret
.done:
    call    nv_finish
    test    rax, rax
    jnz     .none                       ; no room for the completion yet
    jmp     .loop
.peek:
    mov     rdi, rbx
    mov     rsi, r13
    mov     edx, PKT_BUF
    call    vmbus_peek
    test    rax, rax
    jz      .none
    mov     r15, rax                    ; bytes of it in the buffer
    cmp     r15, PKT_BUF
    jb      .p
    mov     r15d, PKT_BUF
.p: movzx   r14d, word [r13]            ; type
    movzx   ebp, word [r13 + 2]
    shl     rbp, 3                      ; where the payload starts
    cmp     r14d, PKT_XFER_PAGES
    je      .xfer
    cmp     r14d, PKT_INBAND
    je      .inband
    cmp     r14d, PKT_COMP
    jne     .skip
    mov     rdi, r15
    call    nv_comp
.skip:
    mov     rdi, rbx
    call    vmbus_next
    jmp     .loop
.xfer:
    mov     rax, [r13 + 8]
    mov     [rbx + NV_TRANS], rax
    xor     ecx, ecx                    ; ranges to take
    cmp     r15, 24
    jb      .x1
    cmp     word [r13 + 16], RECV_BUF_ID
    jne     .x1
    mov     eax, [r13 + 20]
    lea     rdx, [rax * 8 + 24]
    cmp     rdx, r15
    ja      .x1
    lea     rdx, [rbp + 4]
    cmp     rdx, r15
    ja      .x1
    cmp     dword [r13 + rbp], NVSP_RNDIS_PKT
    jne     .x1
    mov     ecx, eax
.x1:
    mov     [rbx + NV_NRANGE], rcx
    mov     qword [rbx + NV_RANGE], 0
    mov     qword [rbx + NV_CUR], 1
    jmp     .loop
.inband:
    lea     rax, [rbp + 12]
    cmp     rax, r15
    ja      .skip
    cmp     dword [r13 + rbp], NVSP_VF_ASSOCIATION
    jne     .skip
    mov     eax, [r13 + rbp + 4]        ; allocated
    mov     rcx, [rbx + NV_VF]
    mov     [rbx + NV_VF], rax
    cmp     rax, rcx
    je      .skip
    test    rax, rax
    jz      .skip
    KPUTS   `netvsc: the host has a VF for this interface; staying on the synthetic path\n`
    jmp     .skip
.none:
    xor     eax, eax
.ret:
    LEAVE   0

; nv_finish() -> rax = 0 when no transfer-page packet is being read (any
; more): one whose ranges have all been taken is completed and released.
; 1: ranges are left, or the ring to the host has no room for the completion.
nv_finish:
    push    rbx
    lea     rbx, [rel g_nv]
    cmp     qword [rbx + NV_CUR], 0
    je      .zero
    mov     rax, [rbx + NV_RANGE]
    cmp     rax, [rbx + NV_NRANGE]
    jb      .one
    mov     edi, NVSP_RNDIS_PKT_DONE
    call    nv_msg
    mov     dword [rax + 4], 1          ; NVSP_STAT_SUCCESS
    mov     rdi, rax
    mov     rsi, [rbx + NV_TRANS]
    xor     edx, edx
    mov     ecx, 8
    mov     r8d, PKT_COMP
    call    nv_pkt
    test    rax, rax
    jnz     .one
    mov     rdi, rbx
    call    vmbus_next
    mov     qword [rbx + NV_CUR], 0
.zero:
    xor     eax, eax
    pop     rbx
    ret
.one:
    mov     eax, 1
    pop     rbx
    ret

; netvsc_rx(rdi = buffer) -> rax = frame length, 0 if none
netvsc_rx:
    jmp     nv_poll

; nv_section() -> rax = a free send-buffer section, now taken, or -1
nv_section:
    lea     rcx, [rel g_nv + NV_FREE]
    mov     rax, [rcx]
    test    rax, rax
    jnz     .lo
    mov     rax, [rcx + 8]
    test    rax, rax
    jz      .none
    bsf     rdx, rax
    btr     rax, rdx
    mov     [rcx + 8], rax
    lea     rax, [rdx + 64]
    ret
.lo:
    bsf     rdx, rax
    btr     rax, rdx
    mov     [rcx], rax
    mov     rax, rdx
    ret
.none:
    mov     rax, -1
    ret

; nv_reap(): take completions that head the ring from the host (they free
; sections), up to the first packet of another kind
nv_reap:
    push    rbx
    lea     rbx, [rel g_nv]
    call    nv_finish
    test    rax, rax
    jnz     .r
.l: mov     rdi, rbx
    lea     rsi, [rel g_nv_pkt]
    mov     edx, PKT_BUF
    call    vmbus_peek
    test    rax, rax
    jz      .r
    cmp     word [rel g_nv_pkt], PKT_COMP
    jne     .r
    cmp     rax, PKT_BUF
    jb      .c
    mov     eax, PKT_BUF
.c: mov     rdi, rax
    call    nv_comp
    mov     rdi, rbx
    call    vmbus_next
    jmp     .l
.r: pop     rbx
    ret

; ----------------------------------------------------------------------------
; netvsc_tx(rdi = frame, rsi = length) -> rax = 0 queued, 1 dropped (no free
; section, or no room in the ring). The frame is copied into a send-buffer
; section behind an RNDIS PACKET header and padded to 60 bytes; NVSP
; SEND_RNDIS_PKT {u32 channel_type 0, u32 section index, u32 section size}
; goes in band with a completion requested.
; ----------------------------------------------------------------------------
netvsc_tx:
    ENTER   0
    mov     r12, rdi
    mov     r13, rsi
    lea     rbx, [rel g_nv]
    cmp     r13, FRAME_MAX
    ja      .drop
    cmp     r13, 14
    jb      .drop
    mov     r14, r13                    ; length on the wire
    cmp     r14, 60
    jae     .l
    mov     r14d, 60
.l: lea     rax, [r14 + 44]
    cmp     rax, [rbx + NV_SECT_SIZE]
    ja      .drop
    call    nv_section
    test    rax, rax
    jns     .have
    call    nv_reap
    call    nv_section
    test    rax, rax
    js      .drop
.have:
    mov     r15, rax
    mov     rbp, r15
    imul    rbp, [rbx + NV_SECT_SIZE]
    add     rbp, [rbx + NV_SEND]
    mov     dword [rbp], 1              ; RNDIS_MSG_PACKET
    lea     eax, [r14 + 44]
    mov     [rbp + 4], eax
    mov     dword [rbp + 8], 36         ; data follows the header
    mov     [rbp + 12], r14d
    xor     eax, eax
    mov     [rbp + 16], rax
    mov     [rbp + 24], rax
    mov     [rbp + 32], rax
    mov     [rbp + 40], eax
    lea     rdi, [rbp + 44]
    mov     rsi, r12
    mov     rdx, r13
    call    k_memcpy
    mov     rdx, r14
    sub     rdx, r13
    jz      .msg
    lea     rdi, [rbp + 44]
    add     rdi, r13
    xor     esi, esi
    call    k_memset
.msg:
    mov     edi, NVSP_RNDIS_PKT
    call    nv_msg
    mov     dword [rax + 4], 0          ; data channel
    mov     [rax + 8], r15d             ; section
    lea     ecx, [r14 + 44]
    mov     [rax + 12], ecx
    mov     rdi, rax
    mov     rsi, 0x545800000000
    or      rsi, r15
    mov     edx, 1
    mov     ecx, NVSP_SIZE
    mov     r8d, PKT_INBAND
    call    nv_pkt
    test    rax, rax
    jz      .r
    bts     qword [rbx + NV_FREE], r15  ; not sent: the section is free
.drop:
    mov     eax, 1
.r: LEAVE   0

; ----------------------------------------------------------------------------
; netvsc_probe() -> rax = 0 up, 1 no such card (not on Hyper-V, or no network
; channel), 2 found but not started
; ----------------------------------------------------------------------------
netvsc_probe:
    ENTER   32
    call    vmbus_init
    test    rax, rax
    jnz     .no
    lea     rdi, [rel nv_guid]
    call    vmbus_find
    test    rax, rax
    jnz     .found
    KPUTS   `netvsc: the host offers no network channel\n`
    jmp     .no
.found:
    mov     r12, rax                    ; offer
    lea     rbx, [rel g_nv]
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, RING_PAGES
    mov     ecx, RING_PAGES
    call    vmbus_open
    test    rax, rax
    jz      .opened
    lea     rdi, [rel s_e_open]
    jmp     .fail

    ; ---- NVSP version: INIT {u32 min, u32 max}, answer {u32 negotiated,
    ; u32 max_mdl_chain_len, u32 status 1} ----
.opened:
    lea     r13, [rel nv_versions]
    lea     r14, [rel g_nv_resp]
.ver:
    mov     ebp, [r13]
    add     r13, 4
    test    ebp, ebp
    jnz     .init
    lea     rdi, [rel s_e_ver]
    jmp     .fail
.init:
    mov     edi, NVSP_INIT
    call    nv_msg
    mov     [rax + 4], ebp
    mov     [rax + 8], ebp
    mov     edi, 1
    call    nv_request
    test    rax, rax
    jz      .iok
    lea     rdi, [rel s_e_init]
    jmp     .fail
.iok:
    cmp     dword [r14 + 12], 1
    jne     .ver
    mov     [rbx + NV_VER], rbp
    ; SEND_NDIS_CONFIG {u32 mtu, u32 reserved, u64 capabilities}: 802.1Q
    ; as Linux and FreeBSD set it, SR-IOV left clear. Not for version 1.
    cmp     ebp, 2
    je      .ndisver
    mov     edi, NVSP_NDIS_CONFIG
    call    nv_msg
    mov     dword [rax + 4], FRAME_MAX
    mov     dword [rax + 12], 1 << 3
    xor     edi, edi
    call    nv_request
    test    rax, rax
    jnz     .send
    ; SEND_NDIS_VER {u32 major, u32 minor}: 6.30 from NVSP 5, else 6.1
.ndisver:
    mov     edi, NVSP_NDIS_VER
    call    nv_msg
    mov     dword [rax + 4], 6
    mov     ecx, 1
    mov     edx, 30
    cmp     ebp, 0x40000
    cmova   ecx, edx
    mov     [rax + 8], ecx
    xor     edi, edi
    call    nv_request
    test    rax, rax
    jnz     .send

    ; ---- receive buffer: {u32 gpadl, u16 id}; answer {u32 status,
    ; u32 num_sections, {u32 offset, u32 sub_alloc_size,
    ; u32 num_sub_allocs, u32 end_offset}} ----
    mov     edi, RECV_BYTES
    call    NV_ALLOC
    test    rax, rax
    jz      .mem
    mov     [rbx + NV_RECV], rax
    mov     rsi, rax
    mov     rdi, r12
    mov     edx, RECV_BYTES
    call    vmbus_gpadl
    test    eax, eax
    jz      .gpadl
    mov     r15d, eax
    mov     edi, NVSP_RECV_BUF
    call    nv_msg
    mov     [rax + 4], r15d
    mov     word [rax + 8], RECV_BUF_ID
    mov     edi, 1
    call    nv_request
    test    rax, rax
    jnz     .buf
    cmp     dword [r14 + 4], 1
    jne     .buf
    mov     eax, [r14 + 16]             ; for the console line
    mov     [rsp], rax
    mov     eax, [r14 + 20]
    mov     [rsp + 8], rax

    ; ---- send buffer: {u32 gpadl, u16 id 0}; answer {u32 status,
    ; u32 section_size} ----
    mov     edi, SEND_BYTES
    call    NV_ALLOC
    test    rax, rax
    jz      .mem
    mov     [rbx + NV_SEND], rax
    mov     rsi, rax
    mov     rdi, r12
    mov     edx, SEND_BYTES
    call    vmbus_gpadl
    test    eax, eax
    jz      .gpadl
    mov     r15d, eax
    mov     edi, NVSP_SEND_BUF
    call    nv_msg
    mov     [rax + 4], r15d
    mov     edi, 1
    call    nv_request
    test    rax, rax
    jnz     .buf
    cmp     dword [r14 + 4], 1
    jne     .buf
    mov     ecx, [r14 + 8]              ; section size
    cmp     ecx, FRAME_MAX + 44
    jb      .buf
    cmp     ecx, SEND_BYTES
    ja      .buf
    mov     [rsp + 16], rcx
    mov     [rbx + NV_SECT_SIZE], rcx
    mov     eax, SEND_BYTES
    xor     edx, edx
    div     rcx
    cmp     rax, MAX_SECTIONS
    jb      .ns
    mov     eax, MAX_SECTIONS
.ns:
    mov     [rbx + NV_NSECT], rax
    mov     rcx, rax                    ; sections 0 .. n-1 are free
    mov     rdx, -1
    xor     esi, esi
    cmp     rcx, 64
    jb      .lt
    sub     rcx, 64
    mov     rsi, -1
    cmp     rcx, 64
    jae     .bm
    shl     rsi, cl
    not     rsi
    jmp     .bm
.lt:
    shl     rdx, cl
    not     rdx
.bm:
    mov     [rbx + NV_FREE], rdx
    mov     [rbx + NV_FREE + 8], rsi

    ; ---- RNDIS: every message is {u32 type, u32 length, u32 request id,
    ; ...}; a completion repeats the id and has a status of 0 ----
    mov     edi, 4096
    call    NV_ALLOC
    test    rax, rax
    jz      .mem
    mov     [rbx + NV_CTL], rax
    mov     r15, rax
    lea     r13, [rel g_nv_rn]
    ; INITIALIZE {id, major 1, minor 0, max transfer size}
    mov     dword [r15], 2
    mov     dword [r15 + 4], 24
    mov     dword [r15 + 8], 1
    mov     dword [r15 + 12], 1
    mov     dword [r15 + 16], 0
    mov     dword [r15 + 20], 0x4000
    mov     edi, 24
    mov     esi, 0x80000002
    call    nv_rndis_req
    test    rax, rax
    jnz     .rndis
    cmp     dword [r13 + 12], 0
    jne     .rndis
    ; QUERY {id, oid, info_buflen 0, info_buf_offset 20, 0}: the
    ; permanent address; answer {id, status, info_buflen, info_buf_offset}
    mov     dword [r15], 4
    mov     dword [r15 + 4], 28
    mov     dword [r15 + 8], 2
    mov     dword [r15 + 12], 0x01010101
    mov     dword [r15 + 16], 0
    mov     dword [r15 + 20], 20
    mov     dword [r15 + 24], 0
    mov     edi, 28
    mov     esi, 0x80000004
    call    nv_rndis_req
    test    rax, rax
    jnz     .rndis
    cmp     dword [r13 + 12], 0
    jne     .rndis
    mov     eax, [r13 + 16]             ; length, offset from byte 8
    mov     ecx, [r13 + 20]
    cmp     eax, 6
    jb      .rndis
    add     rcx, 8
    lea     rdx, [rcx + 6]
    cmp     rdx, RN_MAX
    ja      .rndis
    mov     eax, [r13 + rcx]
    mov     dx, [r13 + rcx + 4]
    lea     rsi, [rel netvsc_mac]
    mov     [rsi], eax
    mov     [rsi + 4], dx
    ; SET {id, oid, info_buflen 4, info_buf_offset 20, 0, value}: the
    ; packet filter: directed | all multicast | broadcast
    mov     dword [r15], 5
    mov     dword [r15 + 4], 32
    mov     dword [r15 + 8], 3
    mov     dword [r15 + 12], 0x0001010E
    mov     dword [r15 + 16], 4
    mov     dword [r15 + 20], 20
    mov     dword [r15 + 24], 0
    mov     dword [r15 + 28], 0xD
    mov     edi, 32
    mov     esi, 0x80000005
    call    nv_rndis_req
    test    rax, rax
    jnz     .rndis
    cmp     dword [r13 + 12], 0
    jne     .rndis
    ; QUERY of the media state (0: connected), for the console line only
    mov     dword [r15], 4
    mov     dword [r15 + 4], 28
    mov     dword [r15 + 8], 4
    mov     dword [r15 + 12], 0x00010114
    mov     dword [r15 + 16], 0
    mov     dword [r15 + 20], 20
    mov     dword [r15 + 24], 0
    mov     edi, 28
    mov     esi, 0x80000004
    call    nv_rndis_req
    mov     qword [rsp + 24], 2         ; 2: not answered
    test    rax, rax
    jnz     .say
    cmp     dword [r13 + 12], 0
    jne     .say
    mov     eax, [r13 + 16]
    mov     ecx, [r13 + 20]
    cmp     eax, 4
    jb      .say
    add     rcx, 8
    lea     rdx, [rcx + 4]
    cmp     rdx, RN_MAX
    ja      .say
    xor     eax, eax
    cmp     dword [r13 + rcx], 0
    setne   al
    mov     [rsp + 24], rax
.say:
    KPUTS   "netvsc: up, nvsp "
    mov     edi, ebp
    shr     edi, 16
    call    kputu
    KPUTS   "."
    movzx   edi, bp
    call    kputu
    KPUTS   ", receive "
    mov     rdi, [rsp + 8]
    call    kputu
    KPUTS   " x "
    mov     rdi, [rsp]
    call    kputu
    KPUTS   ", send "
    mov     rdi, [rbx + NV_NSECT]
    call    kputu
    KPUTS   " x "
    mov     rdi, [rsp + 16]
    call    kputu
    mov     rax, [rsp + 24]
    test    rax, rax
    jz      .mc
    cmp     rax, 1
    jne     .nl
    KPUTS   ", media disconnected"
    jmp     .nl
.mc:
    KPUTS   ", media connected"
.nl:
    KPUTS   `\n`
    xor     eax, eax
    jmp     .r
.send:
    lea     rdi, [rel s_e_send]
    jmp     .fail
.mem:
    lea     rdi, [rel s_e_mem]
    jmp     .fail
.gpadl:
    lea     rdi, [rel s_e_gpadl]
    jmp     .fail
.buf:
    lea     rdi, [rel s_e_buf]
    jmp     .fail
.rndis:
    lea     rdi, [rel s_e_rndis]
.fail:
    mov     r12, rdi
    KPUTS   "netvsc: "
    mov     rdi, r12
    call    kputs
    KPUTS   `\n`
    mov     eax, 2
    jmp     .r
.no:
    mov     eax, 1
.r: LEAVE   32

section .rodata
align 4
nv_versions:    dd 0x60001, 0x60000, 0x50000, 0x40000, 0x30002, 2, 0
; interface type f8615163-df3e-46c5-913f-f2d2f965ed0e ([linux] HV_NIC_GUID)
nv_guid:        db 0x63, 0x51, 0x61, 0xf8, 0x3e, 0xdf, 0xc5, 0x46
                db 0x91, 0x3f, 0xf2, 0xd2, 0xf9, 0x65, 0xed, 0x0e
s_e_open:       db "the channel did not open", 0
s_e_ver:        db "the host accepts none of the NVSP versions", 0
s_e_init:       db "no answer to NVSP INIT", 0
s_e_send:       db "the ring to the host is full", 0
s_e_mem:        db "no memory", 0
s_e_gpadl:      db "the host did not take a buffer's page list", 0
s_e_buf:        db "the host refused the receive or send buffer", 0
s_e_rndis:      db "RNDIS initialization failed", 0

section .bss
alignb 8
g_nv:           resb NV_SIZE
netvsc_mac:     resq 1
g_nv_msg:       resb NVSP_SIZE
g_nv_resp:      resb NVSP_SIZE
g_nv_rn:        resb RN_MAX
g_nv_pkt:       resb PKT_BUF
