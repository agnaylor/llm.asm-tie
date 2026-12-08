; ============================================================================
; hv_ic.asm -- the Hyper-V shutdown channel: how a stop or restart request
; reaches a Hyper-V (Azure) guest. A generation 2 VM has no ACPI power
; button; the host sends a message on a small VMBus channel and the guest
; answers it.
;
; A port of aarch64/baremetal/platform/hv_ic.s, which carries the references
; ([linux] drivers/hv/hv_util.c, channel_mgmt.c) and the message layouts:
; NEGOTIATE answered with framework 3.0 (else 1.0) and message 3.2, 3.1, 3.0
; or 1.0; SHUTDOWN flags 0 and 1 ask for power-off, 2 and 3 for a restart.
; ============================================================================

%include "bm.inc"
%include "hv.inc"

%define IC_RING_PAGES   4
%define IC_BUF          4096
%define IC_HDR          28
%define HV_E_FAIL       0x80004005

extern vmbus_init, vmbus_find, vmbus_open, vmbus_write, vmbus_peek, vmbus_next

section .text
global hv_ic_init, hv_ic_poll

; hv_ic_init() -> rax = 0 when the shutdown channel is open
hv_ic_init:
    sub     rsp, 8
    call    vmbus_init
    test    rax, rax
    jnz     .no
    lea     rdi, [rel ic_guid]
    call    vmbus_find
    test    rax, rax
    jz      .no
    mov     rsi, rax
    lea     rdi, [rel g_ic]
    mov     edx, IC_RING_PAGES
    mov     ecx, IC_RING_PAGES
    call    vmbus_open
    test    rax, rax
    jnz     .no
    mov     qword [rel g_ic_open], 1
    xor     eax, eax
    add     rsp, 8
    ret
.no:
    mov     eax, 1
    add     rsp, 8
    ret

; ic_pick(rdi = versions offered, rsi = how many, rdx = versions wanted, best
; first, ending in 0; each a u32 {u16 major, u16 minor}) -> eax = the first
; wanted one that is offered, or 0
ic_pick:
.w: mov     eax, [rdx]
    add     rdx, 4
    test    eax, eax
    jz      .r
    xor     ecx, ecx
.o: cmp     rcx, rsi
    jae     .w
    cmp     [rdi + rcx * 4], eax
    je      .r
    inc     rcx
    jmp     .o
.r: ret

; hv_ic_poll() -> rax = 0 nothing asked, 1 power off, 2 restart. Answers
; whatever the host has sent.
hv_ic_poll:
    ENTER   32
    xor     ebp, ebp                    ; result
    cmp     qword [rel g_ic_open], 0
    je      .ret
    lea     r12, [rel g_ic]
    lea     r13, [rel g_ic_buf]
    mov     r15d, 4                     ; packets per call
.next:
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, IC_BUF
    call    vmbus_peek
    test    rax, rax
    jz      .ret
    mov     r14, rax
    cmp     word [r13], PKT_INBAND
    jne     .drop
    cmp     r14, IC_BUF
    ja      .drop
    movzx   ebx, word [r13 + 2]
    shl     rbx, 3                      ; where the message starts
    cmp     rbx, 16
    jb      .drop
    mov     rax, [r13 + 8]              ; the request's transaction id
    mov     [rsp + 24], rax
    lea     rax, [rbx + IC_HDR]
    cmp     rax, r14
    ja      .drop
    sub     r14, rbx                    ; its length
    add     rbx, r13                    ; the message
    movzx   eax, word [rbx + 12]        ; icmsgtype
    test    eax, eax
    jz      .nego
    cmp     eax, 3
    jne     .bad
    cmp     r14, IC_HDR + 12
    jb      .bad
    mov     eax, [rbx + IC_HDR + 8]     ; flags
    cmp     eax, 3
    ja      .bad
    mov     dword [rbx + 20], 0         ; status: accepted
    mov     ecx, 1
    cmp     eax, 2
    jb      .f
    mov     ecx, 2
.f: test    rbp, rbp                    ; the first request counts
    jnz     .send
    mov     rbp, rcx
    jmp     .send
.nego:
    cmp     r14, IC_HDR + 16
    jb      .bad
    movzx   eax, word [rbx + IC_HDR]    ; framework versions
    movzx   ecx, word [rbx + IC_HDR + 2] ; message versions
    lea     rdx, [rax + rcx]
    shl     rdx, 2
    add     rdx, IC_HDR + 8
    cmp     rdx, r14
    ja      .bad
    mov     [rsp], rax
    mov     [rsp + 8], rcx
    lea     rdi, [rbx + IC_HDR + 8]
    mov     rsi, rax
    lea     rdx, [rel ic_fw]
    call    ic_pick
    mov     [rsp + 16], eax
    mov     rax, [rsp]
    lea     rdi, [rbx + IC_HDR + 8 + rax * 4]
    mov     rsi, [rsp + 8]
    lea     rdx, [rel ic_sd]
    call    ic_pick
    mov     ecx, [rsp + 16]
    mov     word [rbx + 18], 0x10       ; icmsgsize
    xor     edx, edx                    ; 1: both found
    test    ecx, ecx
    jz      .nb
    test    eax, eax
    setnz   dl
.nb:
    mov     [rbx + IC_HDR], dx
    mov     [rbx + IC_HDR + 2], dx
    mov     [rbx + IC_HDR + 8], ecx
    mov     [rbx + IC_HDR + 12], eax
    jmp     .send
.bad:
    mov     dword [rbx + 20], HV_E_FAIL
.send:
    mov     byte [rbx + 25], 5          ; transaction | response
    lea     rsi, [rbx - 16]             ; the descriptor of the answer in front
    mov     word [rsi], PKT_INBAND
    mov     word [rsi + 2], 2
    lea     rax, [r14 + 16 + 7]
    shr     rax, 3
    mov     [rsi + 4], ax
    mov     word [rsi + 6], 0
    mov     rax, [rsp + 24]
    mov     [rsi + 8], rax
    mov     rdi, r12
    mov     edx, 16
    mov     rcx, rbx
    mov     r8, r14
    call    vmbus_write
.drop:
    mov     rdi, r12
    call    vmbus_next
    dec     r15d
    jnz     .next
.ret:
    mov     rax, rbp
    LEAVE   32

section .rodata
align 4
; interface type 0e0b6031-5213-4934-818b-38d90ced39db ([linux] HV_SHUTDOWN_GUID)
ic_guid:        db 0x31, 0x60, 0x0b, 0x0e, 0x13, 0x52, 0x34, 0x49
                db 0x81, 0x8b, 0x38, 0xd9, 0x0c, 0xed, 0x39, 0xdb
ic_fw:          dd 0x00000003, 0x00000001, 0         ; 3.0, 1.0 (major in the low half)
ic_sd:          dd 0x00020003, 0x00010003, 0x00000003, 0x00000001, 0

section .bss
alignb 8
g_ic_open:      resq 1
g_ic:           resb CH_SIZE
g_ic_buf:       resb IC_BUF
