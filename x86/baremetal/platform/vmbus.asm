; ============================================================================
; vmbus.asm -- Hyper-V guest basics and VMBus, the bus that carries a Hyper-V
; (Azure) guest's synthetic devices. Polled: no interrupt is taken.
;
; A port of aarch64/baremetal/platform/vmbus.s, which carries the references
; ([linux] drivers/hv/, include/linux/hyperv.h; [tlfs]) and the notes on the
; ring buffers and channel messages: the same INITIATE_CONTACT, offers,
; GPADL, OPENCHANNEL and ring code, the same messages. On x86-64:
;
; Detection  CPUID: the hypervisor bit, "Microsoft Hv" at leaf 0x40000000,
;            and in leaf 0x40000003 the VP index, SynIC and hypercall MSRs.
;            KVM can show the same leaves to a Windows guest; its own
;            signature at leaf 0x40000100 says it is not Hyper-V.
; Registers  MSRs instead of HvGet/SetVpRegisters ([linux]
;            asm/hyperv-tlfs.h): guest OS id 0x40000000, hypercall page
;            0x40000001, VP index 0x40000002, SCONTROL 0x40000080, SIEFP
;            0x40000082, SIMP 0x40000083, EOM 0x40000084, SINT2 0x40000092.
;            The host version is CPUID leaf 0x40000002.
; Hypercall  through the hypercall page (hv_call.asm).
; SynIC      SINT2 is unmasked with a vector, as Linux sets it. Interrupts
;            stay off on every core (IF = 0), so the interrupt it raises
;            stays pending in the local APIC and is never taken; the message
;            slot is read, cleared, and EOM written, as on ARM. (ARM asks
;            for polling mode first; on x86 a refused MSR value is a #GP, so
;            the plain setting is used from the start.)
; ============================================================================

%include "bm.inc"
%include "hv.inc"

%define HVCALL_POST_MESSAGE     0x5C
%define HVCALL_SIGNAL_EVENT     0x5D
%define HV_FAST                 (1 << 16)
%define MSR_GUEST_OS_ID         0x40000000
%define MSR_HYPERCALL           0x40000001
%define MSR_VP_INDEX            0x40000002
%define MSR_SCONTROL            0x40000080
%define MSR_SIEFP               0x40000082
%define MSR_SIMP                0x40000083
%define MSR_EOM                 0x40000084
%define MSR_SINT2               0x40000092
%define HV_VECTOR               0xF3            ; [linux] HYPERVISOR_CALLBACK_VECTOR
; channel messages
%define MSG_OFFER               1
%define MSG_RESCIND             2
%define MSG_REQUESTOFFERS       3
%define MSG_ALLOFFERS           4
%define MSG_OPEN                5
%define MSG_OPEN_RESULT         6
%define MSG_GPADL_HEADER        8
%define MSG_GPADL_BODY          9
%define MSG_GPADL_CREATED       10
%define MSG_INITIATE            14
%define MSG_VERSION_RESPONSE    15
%define MSG_BYTES               240
%define MAX_OFFERS              32
%define FIRST_GPADL             0xE1E10
; g_hv
%define HV_STATE        0               ; 0 not tried, 1 connected, 2 failed
%define HV_VP           8               ; this core's virtual processor index
%define HV_SIMP         16              ; message page
%define HV_POST         24              ; input page of HvPostMessage
%define HV_INT          32              ; interrupt page (protocols before 5.0)
%define HV_MON          40              ; two monitor pages
%define HV_CONN         48              ; connection id for HvPostMessage
%define HV_VER          56
%define HV_GPADL        64              ; next GPADL handle
%define HV_NOFFER       72
%define HV_TRACE        80
%define HV_SIZE         88

extern hv_hvc, hv_hypercall_page, plat_alloc, plat_clock_ns, k_memcpy, k_memset, k_memeq
extern kputs, kputu, kputx, cfg_num, g_cfg
%ifdef BM_CVM
; an isolated guest (cvm.asm): SynIC registers, HvPostMessage and
; HvSignalEvent through the GHCB page, shared memory at GPA + vTOM
extern cvm_init, cvm_ghcb_msr, cvm_hvcall, cvm_share, cvm_alias, g_cvm_on, g_cvm_low
%endif

section .text
global hv_detect, hv_delay, vmbus_init, vmbus_find, vmbus_gpadl, vmbus_open
global vmbus_write, vmbus_peek, vmbus_next
%ifdef BM_CVM
global hv_alloc_shared

; hv_alloc_shared(rdi = bytes) -> rax = memory the host reads and writes,
; zeroed, or 0: cvm_share's shared alias in an isolated guest, else plat_alloc
hv_alloc_shared:
    cmp     qword [rel g_cvm_on], 0
    jne     cvm_share
    jmp     plat_alloc

; hv_synic(edi = MSR) -> rax = 1 for a SynIC register the hypervisor holds
; in an isolated guest (SCONTROL .. SINT15)
hv_synic:
    xor     eax, eax
    cmp     qword [rel g_cvm_on], 0
    je      .r
    lea     ecx, [rdi - MSR_SCONTROL]
    cmp     ecx, 0x1F
    ja      .r
    inc     eax
.r: ret
%endif

; hv_detect() -> rax = 1 on Hyper-V
hv_detect:
    mov     rax, [rel g_hv_on]
    test    rax, rax
    jnz     .have
    push    rbx
    mov     r8d, 2
    mov     eax, 1
    cpuid
    bt      ecx, 31                     ; a hypervisor
    jnc     .set
    mov     eax, 0x40000000
    cpuid
    cmp     ebx, 'Micr'
    jne     .set
    cmp     ecx, 'osof'
    jne     .set
    cmp     edx, 't Hv'
    jne     .set
    cmp     eax, 0x40000005
    jb      .set
    mov     eax, 0x40000003
    cpuid
    and     eax, (1 << 1) | (1 << 2) | (1 << 5)
    cmp     eax, (1 << 1) | (1 << 2) | (1 << 5)
    jne     .set
    mov     eax, 0x40000100
    cpuid
    cmp     ebx, 'KVMK'
    je      .set
    mov     r8d, 1
.set:
    mov     [rel g_hv_on], r8
    mov     rax, r8
    pop     rbx
.have:
    cmp     rax, 1
    sete    al
    movzx   eax, al
    ret

; hv_wrmsr(edi = MSR, rsi = value); hv_rdmsr(edi = MSR) -> rax
hv_wrmsr:
%ifdef BM_CVM
    call    hv_synic
    test    eax, eax
    jz      .native
    push    rdi
    push    rsi
    sub     rsp, 8
    mov     edx, 1
    call    cvm_ghcb_msr
    add     rsp, 8
    pop     rsi
    pop     rdi
    lea     eax, [rdi - 0x40000090]     ; a SINT: natively too, with the proxy
    cmp     eax, 15                     ; bit ([linux] hv_set_non_nested_msr)
    ja      .done
    bts     rsi, 20
.native:
%endif
    mov     ecx, edi
    mov     rax, rsi
    mov     rdx, rsi
    shr     rdx, 32
    wrmsr
%ifdef BM_CVM
.done:
%endif
    ret
hv_rdmsr:
%ifdef BM_CVM
    call    hv_synic
    test    eax, eax
    jz      .native
    xor     esi, esi
    xor     edx, edx
    jmp     cvm_ghcb_msr
.native:
%endif
    mov     ecx, edi
    rdmsr
    shl     rdx, 32
    or      rax, rdx
    ret

%ifdef BM_CVM
; hv_overlay(edi = MSR_SIMP or MSR_SIEFP) -> rax = the page at its shared
; alias, now enabled in the hypervisor's SynIC, or 0. The hypervisor names
; the page (its GPA, the vTOM bit masked as [linux] does); if it names none,
; a host-visible page of ours is given, without vTOM.
hv_overlay:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    call    hv_rdmsr
    mov     r12, rax
    mov     rdi, rax
    and     rdi, ~0xFFF
    and     rdi, [rel g_cvm_low]
    jz      .own
    call    cvm_alias
    test    rax, rax
    jz      .r
    mov     r13, rax
    mov     rsi, r12
    jmp     .w
.own:
    mov     edi, 4096
    call    cvm_share
    test    rax, rax
    jz      .r
    mov     r13, rax
    mov     rsi, rax
    and     rsi, [rel g_cvm_low]
    mov     rax, r12
    and     eax, 0xFFE
    or      rsi, rax
.w: or      rsi, 1
    push    rsi
    sub     rsp, 8
    KPUTS   "cvm: msr 0x"
    mov     edi, ebx
    call    kputx
    KPUTS   " read 0x"
    mov     rdi, r12
    call    kputx
    KPUTS   ", written 0x"
    mov     rdi, [rsp + 8]
    call    kputx
    KPUTS   `\n`
    add     rsp, 8
    pop     rsi
    mov     edi, ebx
    call    hv_wrmsr
    mov     rax, r13
.r: pop     r13
    pop     r12
    pop     rbx
    ret
%endif

; hv_delay(rdi = nanoseconds): busy wait
hv_delay:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    call    plat_clock_ns
    mov     r12, rax
.l: pause
    call    plat_clock_ns
    sub     rax, r12
    cmp     rax, rbx
    jb      .l
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; hv_post(rdi = channel message, rsi = length) -> rax = hypervisor status.
; [linux] vmbus_post_msg: "insufficient buffers / memory" and, except for
; INITIATE_CONTACT, "invalid connection id" mean "too fast": wait and retry.
hv_post:
    ENTER   0
    mov     r12, rdi
    mov     r13, rsi
    mov     r14d, 50000                 ; first wait, ns
    mov     r15d, 60                    ; tries
.l: mov     rbx, [rel g_hv + HV_POST]
    mov     eax, [rel g_hv + HV_CONN]
    mov     [rbx], eax                  ; connection id
    mov     dword [rbx + 4], 0
    mov     dword [rbx + 8], 1          ; message type
    mov     [rbx + 12], r13d            ; payload size
    lea     rdi, [rbx + 16]
    mov     rsi, r12
    mov     rdx, r13
    call    k_memcpy
%ifdef BM_CVM
    cmp     qword [rel g_cvm_on], 0     ; [linux] hv_post_message, through the
    je      .hvc                        ; GHCB: only the header and this payload
    mov     edi, HVCALL_POST_MESSAGE    ; (the rest of the page is zeroed there,
    mov     rsi, rbx                    ; nothing older reaches the host)
    lea     rdx, [r13 + 16]
    call    cvm_hvcall
    jmp     .st
.hvc:
%endif
    mov     edi, HVCALL_POST_MESSAGE
    mov     rsi, rbx
    xor     edx, edx
    call    hv_hvc
%ifdef BM_CVM
.st:
%endif
    movzx   ebp, ax
    test    ebp, ebp
    jz      .done
    cmp     ebp, 11
    je      .again
    cmp     ebp, 19
    je      .again
    cmp     ebp, 18
    jne     .done
    cmp     dword [r12], MSG_INITIATE
    je      .done
.again:
    dec     r15d
    jz      .done
    mov     rdi, r14
    call    hv_delay
    shl     r14, 1
    cmp     r14, 20000000
    jb      .l
    mov     r14d, 20000000
    jmp     .l
.done:
    mov     eax, ebp
    LEAVE   0

; hv_msg(rdi = buffer of MSG_BYTES) -> rax = 1 if a channel message was taken
; from the message slot (the buffer is zero behind its payload)
hv_msg:
    ENTER   0
    mov     r12, rdi
    mov     r13, [rel g_hv + HV_SIMP]
    add     r13, 2 * 256                ; slot of SINT2
    mov     ebx, [r13]                  ; message type, 0: empty
    test    ebx, ebx
    jz      .none
    movzx   r14d, byte [r13 + 4]        ; payload size
    cmp     r14d, MSG_BYTES
    jbe     .sz
    mov     r14d, MSG_BYTES
.sz:
    mov     rdi, r12
    xor     esi, esi
    mov     edx, MSG_BYTES
    call    k_memset
    mov     rdi, r12
    lea     rsi, [r13 + 16]
    mov     rdx, r14
    call    k_memcpy
    mov     dword [r13], 0
    mfence
    mov     edi, MSR_EOM
    xor     esi, esi
    call    hv_wrmsr
    cmp     ebx, 1                      ; a channel message
    jne     .none
    cmp     qword [rel g_hv + HV_TRACE], 0
    je      .yes
    KPUTS   "vmbus: message "
    mov     edi, [r12]
    call    kputu
    KPUTS   `\n`
.yes:
    mov     eax, 1
    jmp     .r
.none:
    xor     eax, eax
.r: LEAVE   0

; vmbus_wait(edi = message type, rsi = buffer, rdx = timeout in ns) -> rax = 0
; when that message is in the buffer. Offers that arrive meanwhile are kept,
; other messages dropped.
vmbus_wait:
    ENTER   0
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx
    call    plat_clock_ns
    mov     r15, rax
.l: mov     rdi, r13
    call    hv_msg
    test    rax, rax
    jz      .t
    mov     eax, [r13]
    cmp     eax, r12d
    je      .got
    cmp     eax, MSG_OFFER
    jne     .l
    mov     rdi, r13
    call    vmbus_offer
    jmp     .l
.t: pause
    call    plat_clock_ns
    sub     rax, r15
    cmp     rax, r14
    jb      .l
    mov     eax, 1
    jmp     .r
.got:
    xor     eax, eax
.r: LEAVE   0

; vmbus_offer(rdi = OFFERCHANNEL message): remember the channel. [linux]
; struct vmbus_channel_offer_channel: header 8; interface type GUID at 8,
; instance GUID at 24, sub_channel_index u16 at 180, child_relid u32 at 184,
; is_dedicated_interrupt bit 0 of the u16 at 190, connection_id u32 at 192.
vmbus_offer:
    ENTER   0
    mov     r12, rdi
    mov     rbx, [rel g_hv + HV_NOFFER]
    cmp     rbx, MAX_OFFERS
    jae     .r
    imul    r13, rbx, OF_SIZE
    lea     rax, [rel g_offers]
    add     r13, rax
    mov     rdi, r13
    lea     rsi, [r12 + 8]
    mov     edx, 32
    call    k_memcpy
    mov     eax, [r12 + 184]
    mov     [r13 + OF_RELID], eax
    mov     eax, [r12 + 192]
    mov     [r13 + OF_CONN], eax
    movzx   eax, word [r12 + 190]
    and     eax, 1
    mov     [r13 + OF_DEDICATED], eax
    movzx   eax, word [r12 + 180]
    mov     [r13 + OF_SUB], eax
    inc     rbx
    mov     [rel g_hv + HV_NOFFER], rbx
    cmp     qword [rel g_hv + HV_TRACE], 0
    je      .r
    KPUTS   "vmbus: channel "
    mov     edi, [r13 + OF_RELID]
    call    kputu
    KPUTS   " type "
    mov     rdi, [r13 + OF_TYPE]
    call    kputx
    KPUTS   " "
    mov     rdi, [r13 + OF_TYPE + 8]
    call    kputx
    KPUTS   " sub "
    mov     edi, [r13 + OF_SUB]
    call    kputu
    KPUTS   `\n`
.r: LEAVE   0

; ----------------------------------------------------------------------------
; vmbus_init() -> rax = 0 when the bus is connected and the offers are in
; g_offers. Runs once; later calls return the first result. Not on Hyper-V:
; 1, and nothing is printed.
; ----------------------------------------------------------------------------
vmbus_init:
    ENTER   0
    lea     rbx, [rel g_hv]
    mov     rax, [rbx + HV_STATE]
    test    rax, rax
    jnz     .ret
    mov     qword [rbx + HV_STATE], 2
    call    hv_detect
    test    rax, rax
    jz      .state
    lea     rax, [rel g_cfg]
    mov     rdi, [rax + CFG_TRACE]
    call    cfg_num
    mov     [rbx + HV_TRACE], rax
%ifdef BM_CVM
    call    cvm_init                    ; 0: not isolated, nothing changes
    test    rax, rax
    js      .state
%endif
    mov     qword [rbx + HV_GPADL], FIRST_GPADL
    mov     edi, 7 * 4096
    call    plat_alloc
    test    rax, rax
    jnz     .mem
    KPUTS   `hyperv: no memory\n`
    jmp     .state
.mem:
    mov     r12, rax
    mov     [rbx + HV_SIMP], rax
    lea     rcx, [rax + 2 * 4096]       ; (page 1: event flags)
    mov     [rbx + HV_POST], rcx
    lea     rcx, [rax + 3 * 4096]
    mov     [rbx + HV_INT], rcx
    lea     rcx, [rax + 4 * 4096]
    mov     [rbx + HV_MON], rcx         ; page 6: outgoing messages
    lea     rcx, [rax + 6 * 4096]
    mov     [rel g_vm_out], rcx

    ; guest OS id: open source, vendor field as Linux sets it, a version;
    ; then the hypercall page
    mov     edi, MSR_GUEST_OS_ID
    mov     rsi, 0x8100000606000000
    call    hv_wrmsr
%ifdef BM_CVM
    cmp     qword [rel g_cvm_on], 0     ; [linux] hyperv_init: with a paravisor
    je      .osid                       ; the hypervisor is told too (GHCB)
    mov     edi, MSR_GUEST_OS_ID
    mov     rsi, 0x8100000606000000
    mov     edx, 1
    call    cvm_ghcb_msr
.osid:
%endif
    mov     edi, MSR_HYPERCALL
    call    hv_rdmsr
    and     eax, 0xFFE                  ; reserved bits kept
    lea     rsi, [rel hv_hypercall_page]
    or      rsi, rax
    or      rsi, 1
    mov     edi, MSR_HYPERCALL
    call    hv_wrmsr
    mov     edi, MSR_HYPERCALL
    call    hv_rdmsr
    test    eax, 1
    jnz     .hc
    KPUTS   `hyperv: the hypercall page was not enabled\n`
    jmp     .state
.hc:
    mov     edi, MSR_VP_INDEX
    call    hv_rdmsr
    mov     eax, eax
    mov     [rbx + HV_VP], rax
    mov     eax, 0x40000002             ; build in eax, major.minor in ebx
    push    rbx
    cpuid
    mov     r13d, eax
    mov     r14d, ebx
    pop     rbx
    KPUTS   "hyperv: host "
    mov     edi, r14d
    shr     edi, 16
    call    kputu
    KPUTS   "."
    movzx   edi, r14w
    call    kputu
    KPUTS   "."
    mov     edi, r13d
    call    kputu
    KPUTS   ", vp "
    mov     rdi, [rbx + HV_VP]
    call    kputu

%ifdef BM_CVM
    ; isolated: monitor pages host-visible; the message and event pages the
    ; hypervisor's own ([linux] hv_synic_enable_regs with a paravisor)
    cmp     qword [rel g_cvm_on], 0
    je      .simp_own
    mov     edi, 2 * 4096
    call    cvm_share
    test    rax, rax
    jz      .cvm_mem
    mov     [rbx + HV_MON], rax
    mov     edi, MSR_SIMP
    call    hv_overlay
    test    rax, rax
    jz      .cvm_mem
    mov     [rbx + HV_SIMP], rax
    mov     edi, MSR_SIEFP
    call    hv_overlay
    test    rax, rax
    jnz     .sint
.cvm_mem:
    KPUTS   `\nhyperv: no shared memory for the SynIC pages\n`
    jmp     .state
.simp_own:
%endif
    mov     edi, MSR_SIMP
    call    hv_rdmsr
    and     eax, 0xFFE
    mov     rsi, r12
    or      rsi, rax
    or      rsi, 1
    mov     edi, MSR_SIMP
    call    hv_wrmsr
    mov     edi, MSR_SIEFP
    call    hv_rdmsr
    and     eax, 0xFFE
    lea     rsi, [r12 + 4096]
    or      rsi, rax
    or      rsi, 1
    mov     edi, MSR_SIEFP
    call    hv_wrmsr
%ifdef BM_CVM
.sint:
%endif
    mov     edi, MSR_SINT2              ; vector, unmasked, no auto EOI
    call    hv_rdmsr
    and     rax, ~0x300FF
    or      rax, HV_VECTOR
    mov     rsi, rax
    mov     edi, MSR_SINT2
    call    hv_wrmsr
    mov     edi, MSR_SCONTROL
    call    hv_rdmsr
    or      rax, 1
    mov     rsi, rax
    mov     edi, MSR_SCONTROL
    call    hv_wrmsr
    KPUTS   ", sint2 vector "
    mov     edi, HV_VECTOR
    call    kputu
    KPUTS   `\n`
%ifdef BM_CVM
    cmp     qword [rel g_cvm_on], 0     ; what the hypervisor's SynIC now holds
    je      .synic_done
    KPUTS   "cvm: synic scontrol 0x"
    mov     edi, MSR_SCONTROL
    call    hv_rdmsr
    mov     rdi, rax
    call    kputx
    KPUTS   " simp 0x"
    mov     edi, MSR_SIMP
    call    hv_rdmsr
    mov     rdi, rax
    call    kputx
    KPUTS   " siefp 0x"
    mov     edi, MSR_SIEFP
    call    hv_rdmsr
    mov     rdi, rax
    call    kputx
    KPUTS   " sint2 0x"
    mov     edi, MSR_SINT2
    call    hv_rdmsr
    mov     rdi, rax
    call    kputx
    KPUTS   `\n`
.synic_done:
%endif

    ; ---- INITIATE_CONTACT, newest version first ----------------------------
    ; [linux] struct vmbus_channel_initiate_contact: header 8, u32 version,
    ; u32 target_vcpu, {u8 msg_sint, u8 msg_vtl, ..} or u64 interrupt_page,
    ; u64 monitor_page1, u64 monitor_page2. From 5.0 on the message goes to
    ; connection 4 and the answer names the connection to use next.
    lea     r13, [rel vm_versions]
    mov     r14, [rel g_vm_out]
    lea     r15, [rel g_vm_in]
.ver:
    mov     ebp, [r13]
    add     r13, 4
    test    ebp, ebp
    jnz     .try
    KPUTS   `vmbus: the host accepts none of the protocol versions\n`
    jmp     .state
.try:
    mov     rdi, r14
    xor     esi, esi
    mov     edx, MSG_BYTES
    call    k_memset
    mov     dword [r14], MSG_INITIATE
    mov     [r14 + 8], ebp
    mov     rax, [rbx + HV_VP]
    mov     [r14 + 12], eax
    mov     eax, 2                      ; msg_sint 2, msg_vtl 0
    mov     ecx, 4
    mov     edx, ebp
    shr     edx, 16
    cmp     edx, 5
    jae     .v5
    mov     rax, [rbx + HV_INT]
    mov     ecx, 1
.v5:
    mov     [r14 + 16], rax
    mov     [rbx + HV_CONN], rcx
    mov     rax, [rbx + HV_MON]
    mov     [r14 + 24], rax
    add     rax, 4096
    mov     [r14 + 32], rax
    mov     rdi, r14
    mov     esi, 40
    call    hv_post
%ifdef BM_CVM
    cmp     qword [rel g_cvm_on], 0     ; trace: the hypervisor's answer
    je      .posted
    cmp     qword [rbx + HV_TRACE], 0
    je      .posted
    push    rax
    sub     rsp, 8
    KPUTS   "cvm: INITIATE_CONTACT 0x"
    mov     edi, ebp
    call    kputx
    KPUTS   " status 0x"
    mov     rdi, [rsp + 8]
    call    kputx
    KPUTS   `\n`
    add     rsp, 8
    pop     rax
.posted:
%endif
    test    eax, eax
    jnz     .ver                        ; (18: no such connection on this host)
    mov     edi, MSG_VERSION_RESPONSE
    mov     rsi, r15
    mov     rdx, 5000000000
    call    vmbus_wait
    test    rax, rax
    jz      .resp
    KPUTS   `vmbus: no answer to INITIATE_CONTACT\n`
    jmp     .state
.resp:
    cmp     byte [r15 + 8], 0           ; version_supported
    je      .ver
    mov     [rbx + HV_VER], rbp
    mov     edx, ebp
    shr     edx, 16
    cmp     edx, 5
    jb      .offers
    mov     eax, [r15 + 12]             ; msg_conn_id
    mov     [rbx + HV_CONN], rax

    ; ---- offers -------------------------------------------------------------
.offers:
    mov     rdi, r14
    xor     esi, esi
    mov     edx, MSG_BYTES
    call    k_memset
    mov     dword [r14], MSG_REQUESTOFFERS
    mov     rdi, r14
    mov     esi, 8
    call    hv_post
    test    eax, eax
    jnz     .nooffers
    mov     edi, MSG_ALLOFFERS
    mov     rsi, r15
    mov     rdx, 10000000000
    call    vmbus_wait
    test    rax, rax
    jz      .got
.nooffers:
    KPUTS   `vmbus: the offers did not arrive\n`
    jmp     .state
.got:
    KPUTS   "vmbus: version "
    mov     edi, ebp
    shr     edi, 16
    call    kputu
    KPUTS   "."
    movzx   edi, bp
    call    kputu
    KPUTS   ", "
    mov     rdi, [rbx + HV_NOFFER]
    call    kputu
    KPUTS   ` channels\n`
    mov     qword [rbx + HV_STATE], 1
.state:
    mov     rax, [rbx + HV_STATE]
.ret:
    dec     rax
    LEAVE   0

; vmbus_find(rdi = interface type GUID, 16 bytes) -> rax = offer (OF_*) of the
; first primary channel of that type, or 0
vmbus_find:
    ENTER   0
    mov     r12, rdi
    lea     rbx, [rel g_offers]
    mov     r13, [rel g_hv + HV_NOFFER]
.l: test    r13, r13
    jz      .none
    cmp     dword [rbx + OF_SUB], 0
    jne     .n
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, 16
    call    k_memeq
    test    rax, rax
    jnz     .found
.n: add     rbx, OF_SIZE
    dec     r13
    jmp     .l
.found:
    mov     rax, rbx
    jmp     .r
.none:
    xor     eax, eax
.r: LEAVE   0

; ----------------------------------------------------------------------------
; vmbus_gpadl(rdi = offer, rsi = buffer, rdx = bytes) -> rax = GPADL handle,
; or 0. Buffer and size are multiples of 4 KiB; at most 4096 pages.
; [linux] create_gpadl_header: GPADL_HEADER {header 8, u32 child_relid,
; u32 gpadl, u16 range_buflen = 8 + 8 * pages, u16 rangecount = 1,
; {u32 byte_count, u32 byte_offset = 0, u64 pfn[]}} carries the first 26
; frame numbers, each GPADL_BODY {header 8, u32 msgnumber, u32 gpadl,
; u64 pfn[]} 28 more. The host answers GPADL_CREATED {u32 child_relid,
; u32 gpadl, u32 creation_status}.
; ----------------------------------------------------------------------------
vmbus_gpadl:
    ENTER   16
    mov     r12, rdi
    mov     r13, rsi
%ifdef BM_CVM
    and     r13, [rel g_cvm_low]        ; the GPA, not its shared alias
%endif
    shr     r13, 12                     ; first frame number
    mov     r14, rdx
    shr     r14, 12                     ; pages
    mov     [rsp], rdx
    test    r14, r14
    jz      .fail
    cmp     r14, 4096
    ja      .fail
    mov     rbp, [rel g_hv + HV_GPADL]
    lea     rax, [rbp + 1]
    mov     [rel g_hv + HV_GPADL], rax
    mov     rbx, [rel g_vm_out]
    mov     rdi, rbx
    xor     esi, esi
    mov     edx, MSG_BYTES
    call    k_memset
    mov     dword [rbx], MSG_GPADL_HEADER
    mov     eax, [r12 + OF_RELID]
    mov     [rbx + 8], eax
    mov     [rbx + 12], ebp
    lea     eax, [r14 * 8 + 8]
    mov     [rbx + 16], ax
    mov     word [rbx + 18], 1
    mov     rax, [rsp]
    mov     [rbx + 20], eax
    mov     r15, r14
    cmp     r15, 26
    jb      .h
    mov     r15d, 26
.h: xor     ecx, ecx
.hl:
    cmp     rcx, r15
    jae     .hs
    lea     rax, [r13 + rcx]
    mov     [rbx + 28 + rcx * 8], rax
    inc     rcx
    jmp     .hl
.hs:
    mov     rdi, rbx
    lea     rsi, [r15 * 8 + 28]
    call    hv_post
    test    eax, eax
    jnz     .fail
    mov     [rsp + 8], r15              ; frame numbers sent
.body:
    mov     rax, [rsp + 8]
    cmp     rax, r14
    jae     .wait
    mov     r15, r14
    sub     r15, rax
    cmp     r15, 28
    jb      .b
    mov     r15d, 28
.b: mov     dword [rbx], MSG_GPADL_BODY
    mov     dword [rbx + 4], 0
    mov     dword [rbx + 8], 0
    mov     [rbx + 12], ebp
    xor     ecx, ecx
    mov     rdx, r13
    add     rdx, [rsp + 8]
.bl:
    cmp     rcx, r15
    jae     .bs
    lea     rax, [rdx + rcx]
    mov     [rbx + 16 + rcx * 8], rax
    inc     rcx
    jmp     .bl
.bs:
    mov     rdi, rbx
    lea     rsi, [r15 * 8 + 16]
    call    hv_post
    test    eax, eax
    jnz     .fail
    add     [rsp + 8], r15
    jmp     .body
.wait:
    lea     r15, [rel g_vm_in]
.w: mov     edi, MSG_GPADL_CREATED
    mov     rsi, r15
    mov     rdx, 10000000000
    call    vmbus_wait
    test    rax, rax
    jnz     .fail
    cmp     [r15 + 12], ebp
    jne     .w
    cmp     dword [r15 + 16], 0
    jne     .fail
    mov     eax, ebp
    jmp     .r
.fail:
    xor     eax, eax
.r: LEAVE   16

; ----------------------------------------------------------------------------
; vmbus_open(rdi = channel record (CH_*), rsi = offer, rdx = pages of the ring
; to the host, rcx = pages of the ring from the host; each count includes the
; header page) -> rax = 0 when the channel is open.
; [linux] __vmbus_open: one GPADL covers both rings, the outgoing one first;
; OPENCHANNEL {header 8, u32 child_relid, u32 openid, u32 ring GPADL,
; u32 target_vp, u32 downstream_ringbuffer_pageoffset = pages of the
; outgoing ring, 120 bytes of user data}; the host answers OPENCHANNEL_RESULT
; {u32 child_relid, u32 openid, u32 status}.
; ----------------------------------------------------------------------------
vmbus_open:
    ENTER   0
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    lea     rdi, [r14 + r15]
    shl     rdi, 12
%ifdef BM_CVM
    call    hv_alloc_shared
%else
    call    plat_alloc
%endif
    test    rax, rax
    jz      .fail
    mov     rbx, rax                    ; ring to the host
    mov     rbp, r14
    shl     rbp, 12
    add     rbp, rbx                    ; ring from the host
    mov     dword [rbx + 64], 1         ; feature bits: pending_send_sz understood
    mov     dword [rbp + 64], 1
    mov     dword [rbp + 8], 1          ; no interrupt wanted for incoming data
    mov     [r12 + CH_OUT], rbx
    lea     rax, [r14 - 1]
    shl     rax, 12
    mov     [r12 + CH_OUT_SIZE], rax
    mov     qword [r12 + CH_OUT_W], 0
    mov     [r12 + CH_IN], rbp
    lea     rax, [r15 - 1]
    shl     rax, 12
    mov     [r12 + CH_IN_SIZE], rax
    mov     qword [r12 + CH_IN_R], 0
    mov     qword [r12 + CH_CUR], 0
    mov     eax, [r13 + OF_RELID]
    mov     [r12 + CH_RELID], rax
    mov     eax, [r13 + OF_DEDICATED]
    mov     [r12 + CH_DEDICATED], rax
    mov     ecx, [r13 + OF_CONN]
    mov     edx, 2                      ; the shared event connection
    test    eax, eax
    cmovz   ecx, edx
%ifdef BM_CVM
    cmp     qword [rel g_cvm_on], 0     ; isolated: the interrupt page is not
    je      .sig                        ; the host's to read, so every channel
    mov     ecx, [r13 + OF_CONN]        ; signals its own connection id
.sig:                                   ; ([linux] vmbus_onoffer: sig_event)
%endif
    mov     [r12 + CH_SIG], rcx
    mov     rdi, r13
    mov     rsi, rbx
    lea     rdx, [r14 + r15]
    shl     rdx, 12
    call    vmbus_gpadl
    test    eax, eax
    jz      .fail
    mov     ebp, eax
    mov     rbx, [rel g_vm_out]
    mov     rdi, rbx
    xor     esi, esi
    mov     edx, MSG_BYTES
    call    k_memset
    mov     dword [rbx], MSG_OPEN
    mov     eax, [r13 + OF_RELID]
    mov     [rbx + 8], eax              ; child_relid
    mov     [rbx + 12], eax             ; openid
    mov     [rbx + 16], ebp
    mov     rax, [rel g_hv + HV_VP]
    mov     [rbx + 20], eax
    mov     [rbx + 24], r14d
    mov     rdi, rbx
    mov     esi, 148
    call    hv_post
    test    eax, eax
    jnz     .fail
    lea     rbx, [rel g_vm_in]
.w: mov     edi, MSG_OPEN_RESULT
    mov     rsi, rbx
    mov     rdx, 10000000000
    call    vmbus_wait
    test    rax, rax
    jnz     .fail
    mov     eax, [rbx + 8]
    cmp     eax, [r13 + OF_RELID]
    jne     .w
    cmp     dword [rbx + 16], 0
    jne     .fail
    xor     eax, eax
    jmp     .r
.fail:
    mov     eax, 1
.r: LEAVE   0

; vmbus_signal(rdi = channel): tell the host the ring to it has new data.
; [linux] vmbus_set_event: HvSignalEvent on the channel's connection id; a
; channel without a dedicated interrupt also sets its bit in the second half
; of the interrupt page.
vmbus_signal:
    sub     rsp, 8
    cmp     qword [rdi + CH_DEDICATED], 0
    jne     .sig
    mov     rax, [rdi + CH_RELID]
    mov     rcx, [rel g_hv + HV_INT]
    add     rcx, 2048
    mov     edx, eax
    shr     edx, 5
    lea     rcx, [rcx + rdx * 4]
    and     eax, 31
    lock bts dword [rcx], eax
.sig:
%ifdef BM_CVM
    cmp     qword [rel g_cvm_on], 0     ; [linux] vmbus_set_event: the 8-byte
    je      .fast                       ; input through the GHCB, not fast
    lea     rsi, [rdi + CH_SIG]
    mov     edi, HVCALL_SIGNAL_EVENT
    mov     edx, 8
    call    cvm_hvcall
    add     rsp, 8
    ret
.fast:
%endif
    mov     rsi, [rdi + CH_SIG]
    mov     edi, HVCALL_SIGNAL_EVENT | HV_FAST
    xor     edx, edx
    call    hv_hvc
    add     rsp, 8
    ret

; ring_put(rdi = data area, rsi = its size, rdx = offset, rcx = source,
; r8 = bytes) -> rdx = offset behind them. Clobbers rax, rcx, r8.
ring_put:
.l: test    r8, r8
    jz      .d
    mov     al, [rcx]
    inc     rcx
    mov     [rdi + rdx], al
    inc     rdx
    cmp     rdx, rsi
    jb      .n
    xor     edx, edx
.n: dec     r8
    jmp     .l
.d: ret
; ring_get(rdi = data area, rsi = its size, rdx = offset, rcx = destination,
; r8 = bytes) -> rdx = offset behind them. Clobbers rax, rcx, r8.
ring_get:
.l: test    r8, r8
    jz      .d
    mov     al, [rdi + rdx]
    mov     [rcx], al
    inc     rcx
    inc     rdx
    cmp     rdx, rsi
    jb      .n
    xor     edx, edx
.n: dec     r8
    jmp     .l
.d: ret

; ----------------------------------------------------------------------------
; vmbus_write(rdi = channel, rsi = first part, rdx = its length, rcx = second
; part, r8 = its length) -> rax = 0 written, 1 no room. The two parts are one
; packet: the caller has put the descriptor (with len8 = the padded total
; / 8) at the start of the first. [linux] hv_ringbuffer_write,
; hv_signal_on_write: the host is signalled when the ring was empty and it
; has not masked the signal.
; ----------------------------------------------------------------------------
vmbus_write:
    ENTER   32
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     rbp, r8
    mov     rbx, [r12 + CH_OUT]
    mov     r9, [r12 + CH_OUT_SIZE]
    mov     r10, [r12 + CH_OUT_W]
    mov     eax, [rbx + 4]              ; the host's read index
    cmp     rax, r9
    jae     .full
    mov     r11, rax                    ; free bytes
    sub     r11, r10
    cmp     rax, r10
    ja      .f
    add     r11, r9
.f: lea     rax, [r14 + rbp + 7]
    and     rax, -8
    mov     [rsp], rax                  ; the packet, padded
    lea     rcx, [rax + 8]
    cmp     r11, rcx
    jbe     .full
    mov     [rsp + 8], r10              ; the write index before
    lea     rdi, [rbx + 4096]
    mov     rsi, r9
    mov     rdx, r10
    mov     rcx, r13
    mov     r8, r14
    call    ring_put
    mov     rcx, r15
    mov     r8, rbp
    call    ring_put
    mov     qword [rsp + 16], 0
    lea     rcx, [rsp + 16]
    mov     r8, [rsp]
    sub     r8, r14
    sub     r8, rbp
    call    ring_put
    mov     rax, [rsp + 8]
    shl     rax, 32
    mov     [rsp + 16], rax
    lea     rcx, [rsp + 16]
    mov     r8d, 8
    call    ring_put
    mov     [rbx], edx                  ; (x86 stores stay in order)
    mov     [r12 + CH_OUT_W], rdx
    mfence
    cmp     dword [rbx + 8], 0          ; interrupt_mask
    jne     .ok
    mov     eax, [rbx + 4]
    cmp     eax, [rsp + 8]
    jne     .ok
    mov     rdi, r12
    call    vmbus_signal
.ok:
    xor     eax, eax
    jmp     .r
.full:
    mov     eax, 1
.r: LEAVE   32

; ----------------------------------------------------------------------------
; vmbus_peek(rdi = channel, rsi = buffer, rdx = its size, at least 16)
;   -> rax = length of the next packet from the host (descriptor included,
; trailer not), 0 if there is none. Up to the buffer's size of it is copied;
; the packet stays in the ring until vmbus_next.
; ----------------------------------------------------------------------------
vmbus_peek:
    ENTER   0
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     rbx, [r12 + CH_IN]
    mov     r15, [r12 + CH_IN_SIZE]
    mov     rdx, [r12 + CH_IN_R]
    mov     eax, [rbx]                  ; the host's write index
    cmp     rax, r15
    jae     .none
    mov     rbp, rax                    ; bytes waiting
    sub     rbp, rdx
    jae     .w
    add     rbp, r15
.w: cmp     rbp, 24
    jb      .none
    lea     rdi, [rbx + 4096]
    mov     rsi, r15
    mov     rcx, r13
    mov     r8d, 16
    call    ring_get
    movzx   eax, word [r13 + 4]
    shl     rax, 3
    cmp     rax, 16
    jb      .none
    lea     rcx, [rax + 8]
    cmp     rcx, rbp
    ja      .none
    mov     rbp, rax
    mov     r8, rax
    cmp     r8, r14
    jb      .m
    mov     r8, r14
.m: sub     r8, 16
    lea     rcx, [r13 + 16]
    call    ring_get
    mov     [r12 + CH_CUR], rbp
    mov     rax, rbp
    jmp     .r
.none:
    xor     eax, eax
.r: LEAVE   0

; vmbus_next(rdi = channel): done with the packet vmbus_peek returned.
; [linux] hv_pkt_iter_close: a host that waits for room (pending_send_sz)
; is signalled; here on every packet while it waits.
vmbus_next:
    mov     rax, [rdi + CH_CUR]
    test    rax, rax
    jz      .r
    add     rax, 8
    mov     rcx, [rdi + CH_IN_R]
    add     rcx, rax
    mov     rdx, [rdi + CH_IN_SIZE]
    cmp     rcx, rdx
    jb      .s
    sub     rcx, rdx
.s: mov     [rdi + CH_IN_R], rcx
    mov     qword [rdi + CH_CUR], 0
    mov     rax, [rdi + CH_IN]
    mov     [rax + 4], ecx
    mfence
    cmp     dword [rax + 12], 0
    jne     vmbus_signal
.r: ret

section .rodata
align 4
vm_versions:    dd 0x50003, 0x50002, 0x50001, 0x50000, 0x40000, 0x30000, 0

section .bss
alignb 8
g_hv_on:        resq 1                  ; 0 not looked, 1 Hyper-V, 2 not
g_hv:           resb HV_SIZE
g_vm_out:       resq 1                  ; page for outgoing channel messages
g_vm_in:        resb MSG_BYTES
g_offers:       resb MAX_OFFERS * OF_SIZE
