; ============================================================================
; hv_call.asm -- the one way vmbus.asm reaches the Hyper-V hypervisor, kept
; apart as on ARM (aarch64/baremetal/platform/hv_call.s).
;
; On x86-64 a hypercall is a call into the hypercall page, a page of guest
; memory the hypervisor fills with VMCALL or VMMCALL once its address is in
; the hypercall MSR ([tlfs] "Hypercall Interface"; [linux]
; arch/x86/hyperv/hv_init.c, asm/mshyperv.h): rcx = the hypercall control
; word, rdx = the input page's guest physical address (or, for a fast call,
; the first 8 bytes of input), r8 = the output page (or the next 8 bytes).
; The status comes back in rax. The page is one of the image's own code
; pages (below), so it is executable in the image's page tables; what the
; hypervisor puts there replaces the zeros it holds in the file.
; ============================================================================

%include "bm.inc"

section .text
global hv_hvc, hv_hypercall_page

; hv_hvc(rdi = control, rsi = input address or fast input, rdx = output
; address or fast input) -> rax = status. Clobbers rcx, rdx, rsi, r8-r11.
hv_hvc:
    mov     rcx, rdi
    mov     r8, rdx
    mov     rdx, rsi
    lea     rax, [rel hv_hypercall_page]
    sub     rsp, 8
    call    rax
    add     rsp, 8
    ret

section .text.hvpage progbits alloc exec nowrite align=4096
hv_hypercall_page:
    times 4096 db 0
