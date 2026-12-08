; ============================================================================
; power.asm -- the stop request of the machine's owner (the "power button").
; The x86 counterpart of aarch64/baremetal/platform/power.s.
;
; A cloud stop or a monitor's system_powerdown reaches an x86 ACPI guest as
; the fixed-hardware power button: PWRBTN_STS (bit 8) of the PM1 status
; register in the PM1a event block the FADT names, set only while PWRBTN_EN
; (bit 8 of the enable register, the block's second half) is on. The sleep
; button is the same pair at bit 9. Both are written 1 to clear. The FADT's
; PWR_BUTTON / SLP_BUTTON flags say when a button is a control-method device
; instead (an AML Notify, which this image cannot see): then that button is
; not watched. No interrupt is taken: power_poll() reads the status at most
; every POLL_NS from the loops that already poll the network card and the
; console. LLM.CFG:
;
;   power=off | pm1:HEXPORT     instead of the FADT's PM1a event block
;   sleep_button=off|reboot|ignore   what the sleep button does (default off)
;   stop_ms=N    how long a request in flight may keep running after the
;                request (default 2000)
;
; In server mode Ctrl-D on the serial console asks for a stop too (an x86
; addition: the boot test and an owner at the console use it; the console
; prompt reads the console itself and takes Ctrl-D as its end). After a request the TCP
; layer refuses new connections, the request in flight ends (cut short at
; stop_ms), and power_off() powers off or resets through plat_exit.
; On Hyper-V (Azure) the stop and restart requests come on the host's
; shutdown channel (hv_ic.asm), as on ARM: a generation 2 VM has no power
; button (its FADT marks the buttons control-method devices). Without power=,
; a machine whose fixed buttons cannot be watched tries that channel; a
; restart request ends in a reset.
; ============================================================================

%include "bm.inc"

%define POLL_NS         5000000
%define DEF_STOP_MS     2000
%define LATE_NS         1000000000
%define PWRBTN          0x0100
%define SLPBTN          0x0200
%define FADT_PWR_BUTTON (1 << 4)
%define FADT_SLP_BUTTON (1 << 5)
%define KIND_PM1        1
%define KIND_HV         2
%define WHY_BUTTON      1               ; g_power_why
%define WHY_SLEEP       2
%define WHY_HTTP_OFF    3
%define WHY_HTTP_RESET  4
%define WHY_HV_OFF      5
%define WHY_HV_RESET    6
%define WHY_CONSOLE     7

extern plat_clock_ns, plat_exit, con_getc, k_atou, k_atox, kputs, kputu, kputx
extern ob_s, ob_u, acpi_find, g_cfg, hv_detect, hv_ic_init, hv_ic_poll

section .text
global power_init, power_poll, power_request, power_expired, power_late, power_off
global power_json, g_power_at, g_power_cut, g_power_console

; power_init(): find the stop signal source and arm it
power_init:
    push    rbx
    push    r12
    push    r13
    mov     eax, DEF_STOP_MS
    mov     rdi, [rel g_cfg + CFG_STOP_MS]
    test    rdi, rdi
    jz      .grace
    call    k_atou
.grace:
    imul    rax, rax, 1000000
    mov     [rel g_power_grace], rax
    xor     r13d, r13d                  ; sleep button: 0 power off, 1 reboot, 2 ignore
    mov     rax, [rel g_cfg + CFG_SLEEP]
    test    rax, rax
    jz      .sleep_set
    cmp     byte [rax], 'r'
    jne     .sleep_ign
    mov     r13d, 1
.sleep_ign:
    cmp     byte [rax], 'i'
    jne     .sleep_set
    mov     r13d, 2
.sleep_set:
    mov     [rel g_sleep_reset], r13
    mov     ebx, PWRBTN | SLPBTN        ; buttons to watch
    mov     rax, [rel g_cfg + CFG_POWER]
    test    rax, rax
    jz      .fadt
    cmp     byte [rax], 'o'
    je      .off
    cmp     dword [rax], 'pm1:'
    jne     .bad
    lea     rdi, [rax + 4]
    call    k_atox
    mov     r12d, eax
    test    r12d, r12d
    jz      .bad
    jmp     .arm
.fadt:
    mov     edi, 'FACP'
    call    acpi_find
    test    rax, rax
    jz      .none
    mov     r12d, [rax + 56]            ; PM1a_EVT_BLK
    cmp     dword [rax + 4], 160
    jb      .flags
    test    r12d, r12d
    jnz     .flags
    cmp     byte [rax + 148], 1         ; X_PM1a_EVT_BLK in system I/O space
    jne     .flags
    mov     r12d, [rax + 152]
.flags:
    test    r12d, r12d
    jz      .none
    mov     ecx, [rax + 112]            ; FADT flags
    test    ecx, FADT_PWR_BUTTON        ; control-method buttons: not watched
    jz      .fs
    and     ebx, ~PWRBTN
.fs:
    test    ecx, FADT_SLP_BUTTON
    jz      .arm
    and     ebx, ~SLPBTN
.arm:
    cmp     r13d, 2
    jne     .armed
    and     ebx, ~SLPBTN
.armed:
    test    ebx, ebx
    jz      .none_btn
    mov     edx, r12d                   ; clear what is pending, then enable
    mov     eax, ebx
    out     dx, ax
    add     edx, 2
    in      ax, dx
    cmp     ax, 0xFFFF                  ; nothing decodes the port
    je      .absent
    or      eax, ebx
    out     dx, ax
    in      ax, dx
    and     eax, ebx
    cmp     eax, ebx
    jne     .absent
    mov     [rel g_power_base], r12
    mov     [rel g_power_mask], rbx
    mov     qword [rel g_power_kind], KIND_PM1
    KPUTS   "power: ACPI fixed "
    test    ebx, PWRBTN
    jz      .s1
    KPUTS   "power button"
    test    ebx, SLPBTN
    jz      .s2
    KPUTS   " and "
.s1:
    test    ebx, SLPBTN
    jz      .s2
    KPUTS   "sleep button"
    lea     rdi, [rel s_sleep_off]
    lea     rax, [rel s_sleep_reboot]
    cmp     r13d, 1
    cmove   rdi, rax
    call    kputs
.s2:
    KPUTS   ", PM1 event block at port 0x"
    mov     edi, r12d
    call    kputx
    KPUTS   `\n`
    jmp     .ret
.absent:
    call    power_hv
    test    eax, eax
    jz      .ret
    KPUTS   "power: no PM1 event block at port 0x"
    mov     edi, r12d
    call    kputx
    KPUTS   `; the stop signal is not watched\n`
    jmp     .ret
.none_btn:
    call    power_hv
    test    eax, eax
    jz      .ret
    KPUTS   `power: the buttons are control-method devices (FADT); the stop signal is not watched\n`
    jmp     .ret
.none:
    call    power_hv
    test    eax, eax
    jz      .ret
    KPUTS   `power: no PM1 event block in the FADT; the stop signal is not watched\n`
    jmp     .ret
.bad:
    KPUTS   `power: power= is off or pm1:HEXPORT; the stop signal is not watched\n`
    jmp     .ret
.off:
    KPUTS   `power: off (LLM.CFG); the stop signal is not watched\n`
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; power_hv() -> rax = 0 when Hyper-V's shutdown channel is open and
; is now the stop signal; tried where the ACPI fixed buttons cannot be watched
; (Azure's FADT marks its buttons control-method devices)
power_hv:
    sub     rsp, 8
    call    hv_detect
    test    rax, rax
    jz      .no
    call    hv_ic_init
    test    rax, rax
    jnz     .no
    mov     qword [rel g_power_kind], KIND_HV
    KPUTS   `power: Hyper-V shutdown channel\n`
    xor     eax, eax
    add     rsp, 8
    ret
.no:
    mov     eax, 1
    add     rsp, 8
    ret

; power_poll() -> rax = 1 once a stop has been requested. Looks at the
; buttons and the console at most every POLL_NS.
power_poll:
    cmp     qword [rel g_power_at], 0
    jne     .yes
    sub     rsp, 8
    call    plat_clock_ns
    mov     rcx, rax
    sub     rcx, [rel g_power_last]
    cmp     rcx, POLL_NS
    jb      .no
    mov     [rel g_power_last], rax
    cmp     qword [rel g_power_kind], KIND_HV
    jne     .pm1
    call    hv_ic_poll                  ; 1: shutdown, 2: restart
    test    rax, rax
    jz      .console
    lea     edi, [rax + WHY_HV_OFF - 1]
    jmp     .hit
.pm1:
    cmp     qword [rel g_power_kind], KIND_PM1
    jne     .console
    mov     rdx, [rel g_power_base]
    in      ax, dx
    and     eax, [rel g_power_mask]
    jz      .console
    out     dx, ax                      ; write 1 to clear
    mov     edi, WHY_BUTTON             ; both at once: the power button
    test    eax, PWRBTN
    jnz     .hit
    mov     edi, WHY_SLEEP
    jmp     .hit
.console:
    cmp     qword [rel g_power_console], 0 ; (the console prompt reads it itself)
    je      .no
    call    con_getc
    cmp     rax, 4                      ; Ctrl-D
    jne     .no
    mov     edi, WHY_CONSOLE
.hit:
    call    power_hit
    add     rsp, 8
.yes:
    mov     eax, 1
    ret
.no:
    add     rsp, 8
    xor     eax, eax
    ret

; power_hit(edi = WHY_*): note the request and what will be done about it
power_hit:
    push    rbx
    mov     ebx, edi
    mov     [rel g_power_why], rbx
    xor     eax, eax                    ; reset instead of power off?
    cmp     ebx, WHY_HTTP_RESET
    sete    al
    cmp     ebx, WHY_HV_RESET
    jne     .s
    mov     eax, 1
.s:
    cmp     ebx, WHY_SLEEP
    jne     .r
    mov     rax, [rel g_sleep_reset]
.r: mov     [rel g_power_reset], rax
    call    plat_clock_ns
    or      rax, 1
    mov     [rel g_power_at], rax
    KPUTS   "power: "
    lea     rax, [rel why_names]
    mov     rdi, [rax + rbx * 8]
    call    kputs
    cmp     qword [rel g_power_reset], 0
    jne     .reboot
    KPUTS   `: stop requested\n`
    pop     rbx
    ret
.reboot:
    KPUTS   `: reboot requested\n`
    pop     rbx
    ret

; power_request(edi = 0: power off, 1: reboot): asked for by software (HTTP)
power_request:
    cmp     qword [rel g_power_at], 0
    jne     .r
    test    edi, edi
    mov     edi, WHY_HTTP_OFF
    jz      power_hit
    mov     edi, WHY_HTTP_RESET
    jmp     power_hit
.r: ret

; power_json(): append {"source":..,..} to the HTTP body buffer (http.asm ob_*):
; the source, and the request if there has been one
power_json:
    sub     rsp, 8
    lea     rdi, [rel s_j_src]
    call    ob_s
    lea     rdi, [rel s_k_none]
    lea     rax, [rel s_k_hv]
    cmp     qword [rel g_power_kind], KIND_HV
    cmove   rdi, rax
    cmp     qword [rel g_power_kind], KIND_PM1
    jne     .src
    lea     rdi, [rel s_k_pm1]
.src:
    call    ob_s
    lea     rdi, [rel s_j_q]
    call    ob_s
    cmp     qword [rel g_power_kind], KIND_PM1
    jne     .stop
    lea     rdi, [rel s_j_addr]
    call    ob_s
    mov     rdi, [rel g_power_base]
    call    ob_u
    lea     rdi, [rel s_j_pwr]
    call    ob_s
    lea     rdi, [rel s_false]
    test    qword [rel g_power_mask], PWRBTN
    jz      .p
    lea     rdi, [rel s_true]
.p: call    ob_s
    lea     rdi, [rel s_j_slp]
    call    ob_s
    lea     rdi, [rel s_false]
    test    qword [rel g_power_mask], SLPBTN
    jz      .sl
    lea     rdi, [rel s_true]
.sl:
    call    ob_s
.stop:
    lea     rdi, [rel s_j_stop]
    call    ob_s
    mov     rax, [rel g_power_grace]
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    mov     rdi, rax
    call    ob_u
    lea     rdi, [rel s_j_req]
    call    ob_s
    lea     rax, [rel why_names]
    mov     rcx, [rel g_power_why]
    mov     rdi, [rax + rcx * 8]
    call    ob_s
    lea     rdi, [rel s_j_act]
    call    ob_s
    lea     rdi, [rel s_a_none]
    cmp     qword [rel g_power_at], 0
    je      .a
    lea     rdi, [rel s_a_off]
    cmp     qword [rel g_power_reset], 0
    je      .a
    lea     rdi, [rel s_a_reset]
.a: call    ob_s
    lea     rdi, [rel s_j_end]
    call    ob_s
    add     rsp, 8
    ret

; power_expired() -> rax = 1 if a stop was requested more than stop_ms ago
power_expired:
    cmp     qword [rel g_power_at], 0
    je      .no
    sub     rsp, 8
    call    plat_clock_ns
    add     rsp, 8
    sub     rax, [rel g_power_at]
    cmp     rax, [rel g_power_grace]
    setae   al
    movzx   eax, al
    ret
.no:
    xor     eax, eax
    ret

; power_late() -> rax = 1 if a stop was requested more than stop_ms + LATE_NS
; ago: a send that still waits for its client gives up
power_late:
    sub     rsp, 8
    call    power_poll
    test    rax, rax
    jz      .r
    call    plat_clock_ns
    sub     rax, [rel g_power_at]
    mov     rcx, [rel g_power_grace]
    add     rcx, LATE_NS
    cmp     rax, rcx
    setae   al
    movzx   eax, al
.r: add     rsp, 8
    ret

; power_off(): power off, or reset for a reboot request, through plat_exit
; (onexit= is overridden: a stop request means off). Does not return.
power_off:
    and     rsp, -16
    lea     rax, [rel s_reboot]
    lea     rcx, [rel s_poweroff]
    cmp     qword [rel g_power_reset], 0
    cmove   rax, rcx
    mov     [rel g_cfg + CFG_ONEXIT], rax
    cmp     qword [rel g_power_reset], 0
    jne     .reset
    KPUTS   `power: off\n`
    jmp     .x
.reset:
    KPUTS   `power: reset\n`
.x: xor     edi, edi
    call    plat_exit

section .rodata
s_poweroff:     db "poweroff", 0
s_reboot:       db "reboot", 0
s_sleep_off:    db " (power off)", 0
s_sleep_reboot: db " (reboot)", 0
s_k_none:       db "none", 0
s_k_pm1:        db "pm1", 0
s_k_hv:         db "hyperv", 0
s_w_hv_off:     db "Hyper-V shutdown", 0
s_w_hv_reset:   db "Hyper-V restart", 0
s_w_none:       db "none", 0
s_w_button:     db "power button", 0
s_w_sleep:      db "sleep button", 0
s_w_http:       db "HTTP", 0
s_w_console:    db "console", 0
s_a_none:       db "none", 0
s_a_off:        db "poweroff", 0
s_a_reset:      db "reset", 0
s_true:         db "true", 0
s_false:        db "false", 0
s_j_src:        db `{"source":"`, 0
s_j_q:          db `"`, 0
s_j_addr:       db `,"address":`, 0
s_j_pwr:        db `,"power_button":`, 0
s_j_slp:        db `,"sleep_button":`, 0
s_j_stop:       db `,"stop_ms":`, 0
s_j_req:        db `,"request":"`, 0
s_j_act:        db `","action":"`, 0
s_j_end:        db `"}`, 0

section .data
align 8
why_names:      dq s_w_none, s_w_button, s_w_sleep, s_w_http, s_w_http, s_w_hv_off, s_w_hv_reset, s_w_console

section .bss
alignb 8
g_power_kind:   resq 1
g_power_base:   resq 1                  ; PM1a event block (I/O port)
g_power_mask:   resq 1                  ; PWRBTN / SLPBTN watched
g_sleep_reset:  resq 1                  ; sleep_button=: 0 off, 1 reboot, 2 ignore
g_power_why:    resq 1                  ; WHY_* of the request
g_power_reset:  resq 1                  ; 1: reset instead of power off
g_power_last:   resq 1                  ; last look (ns)
g_power_grace:  resq 1                  ; stop_ms in ns
g_power_at:     resq 1                  ; when the stop was requested (0: not)
g_power_cut:    resq 1                  ; 1: the stop cut a generation short
g_power_console: resq 1                 ; 1: Ctrl-D on the console is a stop request (server mode)
