; ============================================================================
; cvmprobe.asm -- what an Azure confidential VM (SEV-SNP, paravisor) shows a
; guest with no OS. Built only into the probe image (make
; baremetal-image-x86-probe, BM_CVMPROBE); never part of a release image.
;
; cvm_probe_efi (before ExitBootServices, firmware console):
;   CPUID: hypervisor leaves, isolation config (paravisor, isolation type,
;   shared GPA boundary = vTOM), virtualization stack properties
;   (Confidential VMBus), SEV leaf
;   EFI_TCG2_PROTOCOL: GetCapability, GetEventLog (size, event count),
;   SubmitCommand (PCR_Read 15, ReadPublic of the AK, NV_ReadPublic of the
;   report, user data and AK certificate indexes), HashLogExtendEvent of a
;   1 GiB buffer into PCR 15, timed, then PCR_Read 15 again
; cvm_probe_late (after ExitBootServices, platform console):
;   the GHCB MSR, the SynIC MSRs as read natively, the vTPM's CRB registers
;   and one TPM2_GetRandom through them, SEV_STATUS, then the SynIC writes
;   vmbus.asm does, one line each, so a fault names the register
; Hashing here is the firmware's (TCG2) and the vTPM's; none in this file.
; ============================================================================

%include "bm.inc"

%define ST_BOOT         96
%define BS_ALLOC_PAGES  40
%define BS_FREE_PAGES   48
%define BS_LOCATE_PROT  320

%define TCG2_GETCAP     0
%define TCG2_GETLOG     8
%define TCG2_HASHLOG    16
%define TCG2_SUBMIT     24
%define TCG2_BANKS      32

%define HASH_LEN        0x40000000      ; 1 GiB
%define HASH_MIN        0x1000000       ; give up below 16 MiB
%define RSP_MAX         4096
%define CRB_BASE        0xFED40000

extern efi_puts, efi_puthex, efi_putu, g_efi_systab, g_tsc_stall_hz
extern kputs, kputx, kputu, plat_map_mmio, plat_alloc, g_map_top

; EPUTS "text": a literal on the firmware console
%macro  EPUTS 1+
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    lea     rdi, [rel %%s]
    call    efi_puts
%endmacro
%macro  EHEX 1
    mov     rdi, %1
    call    efi_puthex
%endmacro
%macro  EDEC 1
    mov     rdi, %1
    call    efi_putu
%endmacro
%macro  KHEX 1
    mov     rdi, %1
    call    kputx
%endmacro

section .text
global cvm_probe_efi, cvm_probe_late

; ----------------------------------------------------------------------------
; cvm_probe_efi(): Microsoft ABI calls into the firmware; boot services up
; ----------------------------------------------------------------------------
cvm_probe_efi:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 88                     ; shadow space + stack arguments
    EPUTS   `cvm: probe, before ExitBootServices\n`

    lea     r12, [rel cpuid_leaves]
.cl:
    mov     edi, [r12]
    test    edi, edi
    jz      .decode
    call    ecpuid
    add     r12, 4
    jmp     .cl

.decode:
    mov     eax, 0x40000003
    xor     ecx, ecx
    cpuid
    EPUTS   "cvm: HV_ISOLATION (0x40000003 ebx bit 22) "
    shr     ebx, 22
    and     ebx, 1
    EDEC    rbx
    mov     eax, 0x4000000C
    xor     ecx, ecx
    cpuid
    mov     r13d, eax
    mov     r14d, ebx
    EPUTS   `\ncvm: paravisor `
    mov     edi, r13d
    and     edi, 1
    call    efi_putu
    EPUTS   ", isolation type "
    mov     edi, r14d
    and     edi, 15
    call    efi_putu
    EPUTS   " (1 VBS, 2 SNP, 3 TDX), shared GPA boundary active "
    mov     edi, r14d
    shr     edi, 5
    and     edi, 1
    call    efi_putu
    EPUTS   ", bits "
    mov     r15d, r14d
    shr     r15d, 6
    and     r15d, 63
    EDEC    r15
    EPUTS   ", vTOM "
    mov     ecx, r15d
    mov     edi, 1
    shl     rdi, cl
    call    efi_puthex
    mov     eax, 0x40000081
    xor     ecx, ecx
    cpuid
    mov     r13d, eax
    mov     eax, 0x40000082
    xor     ecx, ecx
    cpuid
    mov     r14d, eax
    EPUTS   `\ncvm: virt stack interface "VS#1" `
    xor     edi, edi
    cmp     r13d, 0x31235356
    sete    dil
    call    efi_putu
    EPUTS   ", Confidential VMBus (0x40000082 eax bit 3) "
    mov     edi, r14d
    shr     edi, 3
    and     edi, 1
    call    efi_putu
    EPUTS   `\n`

    ; ---- EFI_TCG2_PROTOCOL ----
    mov     r12, [rel g_efi_systab]
    mov     r12, [r12 + ST_BOOT]
    lea     rcx, [rel guid_tcg2]
    xor     edx, edx
    lea     r8, [rel g_tcg2]
    call    [r12 + BS_LOCATE_PROT]
    mov     rbx, rax
    EPUTS   "cvm: tcg2 LocateProtocol "
    EHEX    rbx
    EPUTS   `\n`
    test    rbx, rbx
    js      .done
    mov     r13, [rel g_tcg2]

    mov     byte [rel g_cap], 30        ; EFI_TCG2_BOOT_SERVICE_CAPABILITY, packed
    mov     rcx, r13
    lea     rdx, [rel g_cap]
    call    [r13 + TCG2_GETCAP]
    mov     rbx, rax
    EPUTS   "cvm: tcg2 GetCapability "
    EHEX    rbx
    EPUTS   " size "
    movzx   edi, byte [rel g_cap]
    call    efi_putu
    EPUTS   " version "
    movzx   edi, word [rel g_cap + 3]
    call    efi_puthex
    EPUTS   " hash algs "
    mov     edi, [rel g_cap + 5]
    call    efi_puthex
    EPUTS   " logs "
    mov     edi, [rel g_cap + 9]
    call    efi_puthex
    EPUTS   " present "
    movzx   edi, byte [rel g_cap + 13]
    call    efi_putu
    EPUTS   `\ncvm: tcg2 max command `
    movzx   edi, word [rel g_cap + 14]
    call    efi_putu
    EPUTS   " max response "
    movzx   edi, word [rel g_cap + 16]
    call    efi_putu
    EPUTS   " manufacturer "
    mov     edi, [rel g_cap + 18]
    call    efi_puthex
    EPUTS   " banks "
    mov     edi, [rel g_cap + 22]
    call    efi_putu
    EPUTS   " active "
    mov     edi, [rel g_cap + 26]
    call    efi_puthex
    EPUTS   `\ncvm: tcg2 capability bytes `   ; the layout differs by protocol version
    lea     rdi, [rel g_cap]
    mov     esi, 32
    call    hexstr
    mov     rdi, rax
    call    efi_puts
    mov     dword [rel g_banks], 0
    mov     rcx, r13
    lea     rdx, [rel g_banks]
    call    [r13 + TCG2_BANKS]
    mov     rbx, rax
    EPUTS   `\ncvm: tcg2 GetActivePcrBanks `
    EHEX    rbx
    EPUTS   " banks "
    mov     edi, [rel g_banks]
    call    efi_puthex
    EPUTS   `\n`

    ; GetEventLog(TCG_2 crypto-agile format)
    mov     rcx, r13
    mov     edx, 2
    lea     r8, [rel g_log_loc]
    lea     r9, [rel g_log_last]
    lea     rax, [rel g_log_trunc]
    mov     [rsp + 32], rax
    call    [r13 + TCG2_GETLOG]
    mov     rbx, rax
    EPUTS   "cvm: tcg2 GetEventLog "
    EHEX    rbx
    EPUTS   " at "
    EHEX    [rel g_log_loc]
    EPUTS   " last "
    EHEX    [rel g_log_last]
    EPUTS   " truncated "
    movzx   edi, byte [rel g_log_trunc]
    call    efi_putu
    test    rbx, rbx
    js      .log_done
    mov     rdi, [rel g_log_loc]
    test    rdi, rdi
    jz      .log_done
    mov     rsi, [rel g_log_last]
    call    log_walk                    ; rax = events, rdx = bytes
    mov     r14, rdx
    mov     r15, rax
    EPUTS   " events "
    EDEC    r15
    EPUTS   " bytes "
    EDEC    r14
.log_done:
    EPUTS   `\n`

    lea     rdi, [rel cmd_pcrread]
    call    tpm_pcr15
    lea     rdi, [rel cmd_readpub_ak]
    mov     esi, 14
    call    esubmit
    EPUTS   "cvm: tpm ReadPublic 0x81000003 (AK) "
    call    erc
    EPUTS   " public size "
    movzx   eax, word [rel g_rsp + 10]
    xchg    al, ah
    mov     edi, eax
    call    efi_putu
    EPUTS   " type "
    movzx   eax, word [rel g_rsp + 12]
    xchg    al, ah
    mov     edi, eax
    call    efi_puthex
    EPUTS   `\n`
    lea     rdi, [rel cmd_nvpub_report]
    call    tpm_nvpub
    lea     rdi, [rel cmd_nvpub_ud]
    call    tpm_nvpub
    lea     rdi, [rel cmd_nvpub_akcert]
    call    tpm_nvpub

    ; ---- HashLogExtendEvent of a large buffer into PCR 15, timed ----
    mov     r14, HASH_LEN
.halloc:
    xor     ecx, ecx                    ; AllocateAnyPages
    mov     edx, 2                      ; EfiLoaderData
    mov     r8, r14
    shr     r8, 12
    lea     r9, [rel g_hbuf]
    call    [r12 + BS_ALLOC_PAGES]
    test    rax, rax
    jns     .hgot
    mov     rbx, rax
    EPUTS   "cvm: no memory for "
    EHEX    r14
    EPUTS   " bytes: "
    EHEX    rbx
    EPUTS   `\n`
    jmp     .hsmaller
.hgot:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r15, rax
    mov     rcx, r13
    xor     edx, edx                    ; flags
    mov     r8, [rel g_hbuf]
    mov     r9, r14
    lea     rax, [rel g_event]
    mov     [rsp + 32], rax
    call    [r13 + TCG2_HASHLOG]
    mov     rbx, rax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r15
    mov     r15, rax
    EPUTS   "cvm: tcg2 HashLogExtendEvent PCR 15, "
    EHEX    r14
    EPUTS   " bytes: "
    EHEX    rbx
    EPUTS   ", "
    EDEC    r15
    EPUTS   " TSC ticks"
    mov     rcx, [rel g_tsc_stall_hz]
    test    rcx, rcx
    jz      .hfree
    mov     rax, r15
    mov     edx, 1000
    mul     rdx
    div     rcx
    mov     rbp, rax                    ; ms
    EPUTS   ", "
    EDEC    rbp
    EPUTS   " ms"
    test    rbp, rbp
    jz      .hfree
    mov     rax, r14
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    xor     edx, edx
    div     rbp
    mov     r15, rax                    ; MB/s
    EPUTS   ", "
    EDEC    r15
    EPUTS   " MB/s"
.hfree:
    EPUTS   `\n`
    mov     rcx, [rel g_hbuf]
    mov     rdx, r14
    shr     rdx, 12
    call    [r12 + BS_FREE_PAGES]
    test    rbx, rbx
    jns     .hdone
.hsmaller:
    shr     r14, 2
    cmp     r14, HASH_MIN
    jae     .halloc
.hdone:
    lea     rdi, [rel cmd_pcrread]
    call    tpm_pcr15
.done:
    EPUTS   `cvm: probe, before ExitBootServices: done\n`
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ecpuid(edi = leaf): "cvm: cpuid LEAF eax ebx ecx edx"
ecpuid:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12d, edi
    mov     eax, edi
    xor     ecx, ecx
    cpuid
    mov     [rel g_cpuid], eax
    mov     [rel g_cpuid + 4], ebx
    mov     [rel g_cpuid + 8], ecx
    mov     [rel g_cpuid + 12], edx
    EPUTS   "cvm: cpuid "
    mov     edi, r12d
    call    efi_puthex
    xor     ebx, ebx
.l: EPUTS   " "
    lea     rax, [rel g_cpuid]
    mov     edi, [rax + rbx * 4]
    call    efi_puthex
    inc     ebx
    cmp     ebx, 4
    jb      .l
    EPUTS   `\n`
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; log_walk(rdi = first event, rsi = last event) -> rax = events, rdx = bytes
; through the end of the last one. The first event is a TCG_PCR_EVENT (SHA-1
; layout, the spec id event), the rest TCG_PCR_EVENT2.
log_walk:
    push    rbx
    mov     rbx, rdi
    mov     eax, [rdi + 28]             ; TCG_PCR_EVENT: 32-byte header + data
    lea     r8, [rdi + 32 + rax]
    mov     r9d, 1
    cmp     rsi, rdi
    je      .end1
.n: cmp     r8, rsi
    ja      .end
    mov     ecx, [r8 + 8]               ; digest count
    lea     r10, [r8 + 12]
.d: test    ecx, ecx
    jz      .ev
    movzx   eax, word [r10]
    add     r10, 2
    mov     edx, 20
    cmp     eax, 0x0004
    je      .a
    mov     edx, 32
    cmp     eax, 0x000B
    je      .a
    cmp     eax, 0x0012
    je      .a
    mov     edx, 48
    cmp     eax, 0x000C
    je      .a
    mov     edx, 64
    cmp     eax, 0x000D
    je      .a
    jmp     .end                        ; unknown algorithm: stop counting
.a: add     r10, rdx
    dec     ecx
    jmp     .d
.ev:
    mov     eax, [r10]
    lea     r8, [r10 + 4 + rax]
    inc     r9d
    jmp     .n
.end1:
.end:
    mov     eax, r9d
    mov     rdx, r8
    sub     rdx, rbx
    pop     rbx
    ret

; esubmit(rdi = command, esi = bytes) -> rax = EFI status; response in g_rsp
esubmit:
    push    rbx
    sub     rsp, 48
    lea     rbx, [rel g_rsp]
    mov     dword [rbx + 2], 0
    mov     dword [rbx + 6], 0xFFFFFFFF
    mov     rax, [rel g_tcg2]
    mov     rcx, rax
    mov     edx, esi
    mov     r8, rdi
    mov     r9d, RSP_MAX
    mov     [rsp + 32], rbx
    call    [rax + TCG2_SUBMIT]
    mov     [rel g_sub_status], rax
    add     rsp, 48
    pop     rbx
    ret

; erc(): "status S rc R len L" of the last esubmit
erc:
    sub     rsp, 8
    EPUTS   "status "
    EHEX    [rel g_sub_status]
    EPUTS   " rc "
    mov     edi, [rel g_rsp + 6]
    bswap   edi
    call    efi_puthex
    EPUTS   " len "
    mov     edi, [rel g_rsp + 2]
    bswap   edi
    call    efi_putu
    add     rsp, 8
    ret

; tpm_pcr15(rdi = PCR_Read command): "cvm: tpm PCR_Read 15 ... sha256 HEX"
tpm_pcr15:
    sub     rsp, 8
    mov     esi, 20
    call    esubmit
    EPUTS   "cvm: tpm PCR_Read sha256:15 "
    call    erc
    mov     eax, [rel g_rsp + 6]
    test    eax, eax
    jnz     .r
    EPUTS   " value "
    lea     rdi, [rel g_rsp + 30]
    mov     esi, 32
    call    hexstr
    mov     rdi, rax
    call    efi_puts
.r: EPUTS   `\n`
    add     rsp, 8
    ret

; tpm_nvpub(rdi = NV_ReadPublic command): index, attributes, data size
tpm_nvpub:
    push    rbx
    mov     rbx, rdi
    mov     esi, 14
    call    esubmit
    EPUTS   "cvm: tpm NV_ReadPublic "
    mov     edi, [rbx + 10]
    bswap   edi
    call    efi_puthex
    EPUTS   " "
    call    erc
    mov     eax, [rel g_rsp + 6]
    test    eax, eax
    jnz     .r
    EPUTS   " attributes "
    mov     edi, [rel g_rsp + 18]
    bswap   edi
    call    efi_puthex
    EPUTS   " data size "
    movzx   eax, word [rel g_rsp + 22]  ; authPolicy size
    xchg    al, ah
    lea     rcx, [rel g_rsp + 24]
    movzx   eax, word [rcx + rax]
    xchg    al, ah
    mov     edi, eax
    call    efi_putu
.r: EPUTS   `\n`
    pop     rbx
    ret

; hexstr(rdi = bytes, esi = count <= 64) -> rax = g_hex, NUL-terminated
hexstr:
    lea     rax, [rel g_hex]
    mov     rdx, rax
    lea     r9, [rel hexdig]
.l: test    esi, esi
    jz      .e
    movzx   ecx, byte [rdi]
    mov     r8d, ecx
    shr     r8d, 4
    movzx   r8d, byte [r9 + r8]
    mov     [rdx], r8b
    and     ecx, 15
    movzx   ecx, byte [r9 + rcx]
    mov     [rdx + 1], cl
    add     rdx, 2
    inc     rdi
    dec     esi
    jmp     .l
.e: mov     byte [rdx], 0
    ret

; ----------------------------------------------------------------------------
; cvm_probe_late(): System V; boot services gone, our page tables, platform
; console. Called before the network starts.
; ----------------------------------------------------------------------------
cvm_probe_late:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    KPUTS   `cvm: probe, after ExitBootServices\n`

    mov     ecx, 0xC0010130             ; GHCB MSR
    rdmsr
    shl     rdx, 32
    or      rax, rdx
    mov     rbx, rax
    KPUTS   "cvm: GHCB MSR "
    KHEX    rbx
    KPUTS   `\n`

    ; guest OS id as vmbus.asm writes it, then the SynIC registers as read natively
    mov     ecx, 0x40000000
    mov     eax, 0x06000000
    mov     edx, 0x81000006
    wrmsr
    lea     r12, [rel synic_msrs]
.ms:
    mov     ebx, [r12]
    test    ebx, ebx
    jz      .crb
    KPUTS   "cvm: msr "
    KHEX    rbx
    KPUTS   " = "
    mov     ecx, ebx
    rdmsr
    shl     rdx, 32
    or      rax, rdx
    KHEX    rax
    KPUTS   `\n`
    add     r12, 4
    jmp     .ms

    ; ---- the vTPM's CRB interface ----
.crb:
    mov     edi, CRB_BASE
    mov     esi, 0x1000
    call    plat_map_mmio
    mov     r12d, CRB_BASE
    xor     ebx, ebx
.cr:
    test    ebx, 15
    jnz     .cr1
    KPUTS   "cvm: crb +"
    KHEX    rbx
    KPUTS   ":"
.cr1:
    KPUTS   " "
    mov     edi, [r12 + rbx]
    call    kputx
    add     ebx, 4
    test    ebx, 15
    jnz     .cr2
    KPUTS   `\n`
.cr2:
    cmp     ebx, 0x70
    jb      .cr
    KPUTS   `\n`
    mov     eax, [r12 + 0x5C]           ; command buffer
    mov     edx, [r12 + 0x60]
    shl     rdx, 32
    or      rax, rdx
    mov     r13, rax
    mov     eax, [r12 + 0x68]           ; response buffer
    mov     edx, [r12 + 0x6C]
    shl     rdx, 32
    or      rax, rdx
    mov     r14, rax
    KPUTS   "cvm: crb command buffer "
    KHEX    r13
    KPUTS   " response buffer "
    KHEX    r14
    KPUTS   `\n`
    test    r13, r13
    jz      .sev
    test    r14, r14
    jz      .sev
    cmp     r13, [rel g_map_top]
    jae     .sev
    cmp     r14, [rel g_map_top]
    jae     .sev
    mov     dword [r12 + 0x08], 1       ; LOC_CTRL: request locality 0
    mov     dword [r12 + 0x40], 1       ; CTRL_REQ: cmdReady
    mov     ecx, 10000000
.rdy:
    test    dword [r12 + 0x40], 1
    jz      .rdy1
    pause
    dec     ecx
    jnz     .rdy
.rdy1:
    KPUTS   "cvm: crb after cmdReady: LOC_STATE "
    mov     edi, [r12]
    call    kputx
    KPUTS   " CTRL_REQ "
    mov     edi, [r12 + 0x40]
    call    kputx
    KPUTS   " CTRL_STS "
    mov     edi, [r12 + 0x44]
    call    kputx
    KPUTS   `\n`
    ; TPM2_GetRandom(8) through our own polling
    lea     rsi, [rel cmd_getrandom]
    mov     rax, [rsi]
    mov     [r13], rax
    mov     eax, [rsi + 8]
    mov     [r13 + 8], eax
    mov     dword [r14 + 6], 0xFFFFFFFF
    mfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r15, rax
    mov     dword [r12 + 0x4C], 1       ; CTRL_START
    mov     ecx, 200000000
.st:
    test    dword [r12 + 0x4C], 1
    jz      .st1
    pause
    dec     ecx
    jnz     .st
.st1:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r15
    mov     r15, rax
    KPUTS   "cvm: crb GetRandom: CTRL_START "
    mov     edi, [r12 + 0x4C]
    call    kputx
    KPUTS   " CTRL_STS "
    mov     edi, [r12 + 0x44]
    call    kputx
    KPUTS   " ticks "
    mov     rdi, r15
    call    kputu
    KPUTS   " rc "
    mov     edi, [r14 + 6]
    bswap   edi
    call    kputx
    KPUTS   " response "
    mov     rdi, r14
    mov     esi, 20
    call    hexstr
    mov     rdi, rax
    call    kputs
    KPUTS   `\n`

.sev:
    KPUTS   "cvm: SEV_STATUS MSR "
    mov     ecx, 0xC0010131
    rdmsr
    shl     rdx, 32
    or      rax, rdx
    KHEX    rax
    KPUTS   `\n`

    ; ---- the SynIC writes, one line each: a fault names the register ----
    KPUTS   "cvm: wrmsr SIMP = read value | enable (base as supplied) ..."
    mov     ecx, 0x40000083
    rdmsr
    or      eax, 1
    mov     ecx, 0x40000083
    wrmsr
    KPUTS   " ok, now "
    mov     ecx, 0x40000083
    rdmsr
    shl     rdx, 32
    or      rax, rdx
    KHEX    rax
    KPUTS   `\n`
    mov     edi, 2 * 4096
    call    plat_alloc
    mov     r15, rax
    KPUTS   "cvm: wrmsr SIMP = our page "
    KHEX    r15
    KPUTS   " ..."
    mov     ecx, 0x40000083
    rdmsr
    and     eax, 0xFFE
    or      rax, r15
    or      eax, 1
    mov     rdx, rax
    shr     rdx, 32
    mov     ecx, 0x40000083
    wrmsr
    KPUTS   ` ok\ncvm: wrmsr SIEFP = our page ...`
    mov     ecx, 0x40000082
    rdmsr
    and     eax, 0xFFE
    lea     rcx, [r15 + 4096]
    or      rax, rcx
    or      eax, 1
    mov     rdx, rax
    shr     rdx, 32
    mov     ecx, 0x40000082
    wrmsr
    KPUTS   ` ok\ncvm: wrmsr SINT2 = vector 243, unmasked ...`
    mov     ecx, 0x40000092
    rdmsr
    and     eax, ~0x300FF
    or      eax, 243
    mov     ecx, 0x40000092
    wrmsr
    KPUTS   ` ok\ncvm: wrmsr SCONTROL |= enable ...`
    mov     ecx, 0x40000080
    rdmsr
    or      eax, 1
    mov     ecx, 0x40000080
    wrmsr
    KPUTS   ` ok\ncvm: probe, after ExitBootServices: done\n`
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
align 4
cpuid_leaves:
    dd      0x40000000, 0x40000001, 0x40000003, 0x40000004, 0x40000005
    dd      0x4000000C, 0x40000080, 0x40000081, 0x40000082, 0x8000001F, 0
synic_msrs:                             ; SCONTROL, SVERSION, SIEFP, SIMP, SINT2, hypercall
    dd      0x40000080, 0x40000081, 0x40000082, 0x40000083, 0x40000092, 0x40000001, 0
guid_tcg2:                              ; EFI_TCG2_PROTOCOL 607f766c-7455-42be-930b-e4d76db2720f
    dd      0x607f766c
    dw      0x7455, 0x42be
    db      0x93, 0x0b, 0xe4, 0xd7, 0x6d, 0xb2, 0x72, 0x0f
hexdig: db      "0123456789abcdef"
; TPM 2.0 commands, big-endian: tag 0x8001 (no sessions), size, command code
cmd_pcrread:                            ; PCR_Read, sha256 bank, PCR 15
    db      0x80, 0x01, 0, 0, 0, 20, 0, 0, 0x01, 0x7E, 0, 0, 0, 1, 0x00, 0x0B, 3, 0x00, 0x80, 0x00
cmd_readpub_ak:                         ; ReadPublic 0x81000003
    db      0x80, 0x01, 0, 0, 0, 14, 0, 0, 0x01, 0x73, 0x81, 0x00, 0x00, 0x03
cmd_nvpub_report:                       ; NV_ReadPublic 0x01400001 (HCL report)
    db      0x80, 0x01, 0, 0, 0, 14, 0, 0, 0x01, 0x69, 0x01, 0x40, 0x00, 0x01
cmd_nvpub_ud:                           ; NV_ReadPublic 0x01400002 (report data)
    db      0x80, 0x01, 0, 0, 0, 14, 0, 0, 0x01, 0x69, 0x01, 0x40, 0x00, 0x02
cmd_nvpub_akcert:                       ; NV_ReadPublic 0x01C101D0 (AK certificate)
    db      0x80, 0x01, 0, 0, 0, 14, 0, 0, 0x01, 0x69, 0x01, 0xC1, 0x01, 0xD0
cmd_getrandom:                          ; GetRandom, 8 bytes
    db      0x80, 0x01, 0, 0, 0, 12, 0, 0, 0x01, 0x7B, 0, 8
; EFI_TCG2_EVENT, packed: Size, Header {HeaderSize 14, HeaderVersion 1,
; PCRIndex 15, EventType EV_IPL}, event data
g_event:
    dd      g_event_end - g_event
    dd      14
    dw      1
    dd      15
    dd      0x0D
    db      "tie-cvm-probe", 0
g_event_end:

section .bss
alignb 16
g_rsp:          resb RSP_MAX
g_cap:          resb 64
g_cpuid:        resd 4
g_hex:          resb 160
g_tcg2:         resq 1
g_log_loc:      resq 1
g_log_last:     resq 1
g_log_trunc:    resq 1
g_hbuf:         resq 1
g_sub_status:   resq 1
g_banks:        resq 1
