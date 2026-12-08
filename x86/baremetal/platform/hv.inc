; ============================================================================
; hv.inc -- records shared by vmbus.asm and the VMBus device drivers; the
; layouts of aarch64/baremetal/platform/hv.inc.
; ============================================================================

; --- an offered channel (vmbus_find) ---
%define OF_TYPE         0               ; interface type GUID
%define OF_INSTANCE     16              ; instance GUID
%define OF_RELID        32              ; the host's id of the channel
%define OF_CONN         36              ; connection id for HvSignalEvent
%define OF_DEDICATED    40              ; 1: the channel has its own connection id
%define OF_SUB          44              ; sub-channel index, 0 for a primary channel
%define OF_SIZE         48

; --- an open channel (vmbus_open) ---
%define CH_OUT          0               ; ring to the host: header page
%define CH_OUT_SIZE     8               ; bytes of its data area
%define CH_OUT_W        16              ; write index
%define CH_IN           24              ; ring from the host
%define CH_IN_SIZE      32
%define CH_IN_R         40              ; read index
%define CH_CUR          48              ; length of the packet vmbus_peek returned
%define CH_RELID        56
%define CH_SIG          64              ; connection id signalled
%define CH_DEDICATED    72
%define CH_SIZE         80

; --- VMBus packet types ---
%define PKT_INBAND      6
%define PKT_XFER_PAGES  7
%define PKT_GPA_DIRECT  9
%define PKT_COMP        11

; ENTER n / LEAVE n: save rbx, rbp, r12-r15 and keep n bytes of locals
; (n a multiple of 16) at [rsp]; rsp stays 16-byte aligned for calls
%macro  ENTER 1
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, %1 + 8
%endmacro
%macro  LEAVE 1
    add     rsp, %1 + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endmacro
