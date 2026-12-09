; ============================================================================
; attest.asm -- attestation on an Azure confidential VM (AMD SEV-SNP with a
; paravisor). Built only into the confidential VM image (BM_CVM, make
; baremetal-image-x86-cvm); release images do not have it.
;
; Before ExitBootServices (EFI_TCG2_PROTOCOL, the firmware's):
;   attest_efi_cfg    LLM.CFG as read, before cfg_parse changes it
;   attest_efi_files  \LICENSES\BUILD.JSON (the build manifest) and the model
;                     as loaded, then a copy of the TCG event log
; Each is one HashLogExtendEvent into PCR 15 (EV_IPL, "tie:config",
; "tie:manifest", "tie:model"): the firmware hashes the bytes and extends
; every active bank with the digest, PCR = H(PCR || H(data)), the container
; path's rule (server/internal/attest), so the SHA-256 digests in the log
; are the files' SHA-256 and replay from zero gives PCR 15. A file that is
; not there is measured as zero bytes (the digest of nothing) and marked
; absent. The bytes the engine runs on are the bytes that were hashed: the
; engine takes the model whole from that buffer (LOAD_WHOLE).
;
; After ExitBootServices (the vTPM's CRB interface, our own driver):
;   attest_http       GET /v1/attestation?nonce=HEX (16 to 64 bytes): the
;                     container path's evidence (tie.attestation/v1) with
;                     kind "baremetal" and the event log.
; The TPM commands use a password session with empty auth and nothing else:
; the vTPM is inside the encrypted boundary (the paravisor, VMPL0), so its
; traffic needs no HMAC or parameter encryption. The nonce is hashed by the
; vTPM (TPM2_Hash), as the container path does it with Go's SHA-256:
; quote qualifyingData = SHA-256(nonce), NV 0x01400002 (report data, defined
; here as the container does) = SHA-256(nonce) || 32 zeros, then NV
; 0x01400001 (the HCL report, which the paravisor regenerates with that
; report data when it is read from offset 0).
;
; No hashing or signing code here: the firmware and the vTPM do all of it.
; Everything the vTPM returns is copied out of its response buffer once,
; with its size read once and checked, and parsed from the copy.
; ============================================================================

%include "bm.inc"

%define ST_BOOT         96
%define BS_ALLOC_PAGES  40
%define BS_LOCATE_PROT  320
%define F_CLOSE         16
%define F_READ          32
%define F_GETPOS        48
%define F_SETPOS        56
%define TCG2_GETLOG     8
%define TCG2_HASHLOG    16

%define ATT_PCR         15
%define EV_IPL          0x0D
%define BUILD_MAX       1048576         ; a build manifest is a few KiB
%define LOG_MAX         0x400000        ; event log copy, at most

%define CRB_BASE        0xFED40000
%define CRB_LOC_STATE   0x00
%define CRB_LOC_CTRL    0x08
%define CRB_CTRL_REQ    0x40
%define CRB_CTRL_STS    0x44
%define CRB_CTRL_START  0x4C
%define CRB_CMD_SIZE    0x58
%define CRB_CMD_LO      0x5C
%define CRB_CMD_HI      0x60
%define CRB_RSP_SIZE    0x64
%define CRB_RSP_PA      0x68
%define TPM_BUF         4096
%define TPM_TIMEOUT_NS  20000000000     ; 20 s per command

%define AK_HANDLE       0x81000003
%define NV_REPORT       0x01400001
%define NV_USERDATA     0x01400002
%define NV_AKCERT       0x01C101D0
%define RH_OWNER        0x40000001
%define RH_NULL         0x40000007
%define RS_PW           0x40000009
%define NV_CHUNK        512
%define HCL_MAX         8192
%define AKCERT_MAX      4096
%define AKPUB_MAX       1024
%define QUOTE_MAX       2048

extern efi_puts, efi_puthex, efi_putu, efi_open, g_efi_systab, g_payload, g_payload_len
extern g_tsc_stall_hz, g_cfg, g_map_top
extern kputs, kputx, kputu, plat_map_mmio, plat_clock_ns, k_strlen
extern g_ob, ob_s, ob_c, ob_u, ob_json

; EPUTS "text": a literal on the firmware console
%macro  EPUTS 1+
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    lea     rdi, [rel %%s]
    call    efi_puts
%endmacro

; OBS "text": a literal into the answer
%macro  OBS 1+
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    lea     rdi, [rel %%s]
    call    ob_s
%endmacro

; an EFI_TCG2_EVENT, packed: Size, Header {HeaderSize 14, HeaderVersion 1,
; PCRIndex, EventType}, the event data
%macro  TCGEV 2
%1:     dd      %%e - %1
        dd      14
        dw      1
        dd      ATT_PCR
        dd      EV_IPL
        db      %2
%%e:
%endmacro

section .text
global attest_efi_cfg, attest_efi_files, attest_http

; ----------------------------------------------------------------------------
; Before ExitBootServices. Called from efi.asm (System V here; the firmware
; calls are Microsoft ABI).
; ----------------------------------------------------------------------------

; tcg2_locate() -> rax = EFI_TCG2_PROTOCOL, or 0 (said once)
tcg2_locate:
    sub     rsp, 40
    mov     rax, [rel g_tcg2]
    cmp     qword [rel g_att_tried], 0
    jne     .r
    mov     qword [rel g_att_tried], 1
    lea     rcx, [rel guid_tcg2]
    xor     edx, edx
    lea     r8, [rel g_tcg2]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_LOCATE_PROT]
    test    rax, rax
    jns     .ok
    mov     qword [rel g_tcg2], 0
    EPUTS   `attest: no TCG2 protocol: nothing measured\n`
.ok:
    mov     rax, [rel g_tcg2]
.r: add     rsp, 40
    ret

; measure(rdi = bytes, rsi = length, rdx = EFI_TCG2_EVENT): one
; HashLogExtendEvent into PCR 15; a failure is said and remembered
measure:
    sub     rsp, 56
    mov     rax, [rel g_tcg2]
    mov     rcx, rax
    mov     r8, rdi
    test    rsi, rsi
    jnz     .a
    lea     r8, [rel g_att_dummy]       ; zero bytes at a valid address
.a: mov     r9, rsi
    mov     [rsp + 32], rdx
    xor     edx, edx                    ; flags
    call    [rax + TCG2_HASHLOG]
    test    rax, rax
    jns     .r
    mov     [rsp + 40], rax
    EPUTS   "attest: HashLogExtendEvent failed: "
    mov     rdi, [rsp + 40]
    call    efi_puthex
    EPUTS   `\n`
    mov     qword [rel g_att_fail], 1
.r: add     rsp, 56
    ret

; attest_efi_cfg(rdi = LLM.CFG bytes, rsi = length)
attest_efi_cfg:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 48
    mov     rbx, rdi
    mov     r12, rsi
    call    tcg2_locate
    test    rax, rax
    jz      .r
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [rel ev_config]
    call    measure
    mov     qword [rel g_att_cfg_done], 1
.r: add     rsp, 48
    pop     r13
    pop     r12
    pop     rbx
    ret

; attest_efi_files(): the manifest and the model, then the event log
attest_efi_files:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    call    tcg2_locate
    test    rax, rax
    jz      .done
    cmp     qword [rel g_att_cfg_done], 0
    jne     .man
    mov     qword [rel g_att_cfg_absent], 1 ; no LLM.CFG: zero bytes
    lea     rdi, [rel g_att_dummy]
    xor     esi, esi
    lea     rdx, [rel ev_config]
    call    measure
.man:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r15, rax
    lea     rdi, [rel s_build_file]
    call    efi_open
    test    rax, rax
    jz      .noman
    mov     r12, rax
    mov     rcx, r12                    ; size: seek to the end, read the position
    mov     rdx, -1
    call    [r12 + F_SETPOS]
    mov     rcx, r12
    lea     rdx, [rsp + 40]
    call    [r12 + F_GETPOS]
    mov     r13, [rsp + 40]
    mov     rcx, r12
    xor     edx, edx
    call    [r12 + F_SETPOS]
    cmp     r13, BUILD_MAX
    ja      .mfail
    xor     ecx, ecx                    ; AllocateAnyPages
    mov     edx, 2                      ; EfiLoaderData: kept after ExitBootServices
    lea     r8, [r13 + 0x1000]
    shr     r8, 12
    lea     r9, [rsp + 40]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_ALLOC_PAGES]
    test    rax, rax
    js      .mfail
    mov     r14, [rsp + 40]
    xor     ebx, ebx
.rd:
    cmp     rbx, r13
    jae     .rdok
    mov     rax, r13
    sub     rax, rbx
    mov     [rsp + 40], rax
    mov     rcx, r12
    lea     rdx, [rsp + 40]
    lea     r8, [r14 + rbx]
    call    [r12 + F_READ]
    test    rax, rax
    js      .mfail
    mov     rax, [rsp + 40]
    test    rax, rax
    jz      .mfail
    add     rbx, rax
    jmp     .rd
.rdok:
    mov     [rel g_att_build], r14
    mov     [rel g_att_build_len], r13
    mov     rcx, r12
    call    [r12 + F_CLOSE]
    mov     rdi, r14
    mov     rsi, r13
    jmp     .mmeas
.mfail:
    EPUTS   `attest: cannot read the build manifest\n`
    mov     qword [rel g_att_fail], 1
    mov     rcx, r12
    call    [r12 + F_CLOSE]
.noman:
    mov     qword [rel g_att_build_absent], 1
    lea     rdi, [rel g_att_dummy]
    xor     esi, esi
.mmeas:
    lea     rdx, [rel ev_manifest]
    call    measure
    mov     rdi, [rel g_payload]        ; the model, as the engine will take it
    mov     rsi, [rel g_payload_len]
    test    rdi, rdi
    jnz     .mod
    mov     qword [rel g_att_model_absent], 1
    lea     rdi, [rel g_att_dummy]
    xor     esi, esi
.mod:
    lea     rdx, [rel ev_model]
    call    measure
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r15
    mov     r15, rax
    call    log_copy
    EPUTS   "attest: PCR 15: config, manifest"
    cmp     qword [rel g_att_build_absent], 0
    je      .s1
    EPUTS   " (absent)"
.s1:
    EPUTS   ", model "
    mov     rdi, [rel g_payload_len]
    call    efi_putu
    EPUTS   " bytes, in "
    mov     rax, r15
    mov     rcx, [rel g_tsc_stall_hz]
    test    rcx, rcx
    jz      .s2
    mov     edx, 1000
    mul     rdx
    div     rcx
.s2:
    mov     rdi, rax
    call    efi_putu
    EPUTS   " ms; event log "
    mov     rdi, [rel g_att_log_events]
    call    efi_putu
    EPUTS   " events, "
    mov     rdi, [rel g_att_log_len]
    call    efi_putu
    EPUTS   " bytes, PCR 15 events "
    mov     rdi, [rel g_att_ndig]
    call    efi_putu
    EPUTS   `\n`
.done:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; log_copy(): GetEventLog (TCG 2.0 format), copied into memory that stays
; ours; the SHA-256 digests of the PCR 15 EV_IPL events go to g_att_dig
log_copy:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 64
    mov     qword [rsp + 56], 0
    mov     rax, [rel g_tcg2]
    mov     rcx, rax
    mov     edx, 2                      ; EFI_TCG2_EVENT_LOG_FORMAT_TCG_2
    lea     r8, [rsp + 40]              ; location
    lea     r9, [rsp + 48]              ; last entry
    lea     r10, [rsp + 56]             ; truncated
    mov     [rsp + 32], r10
    call    [rax + TCG2_GETLOG]
    test    rax, rax
    js      .fail
    mov     r13, [rsp + 40]
    test    r13, r13
    jz      .fail
    movzx   eax, byte [rsp + 56]
    mov     [rel g_att_log_trunc], rax
    mov     rdi, r13
    mov     rsi, [rsp + 48]
    call    log_walk
    mov     [rel g_att_log_events], rax
    mov     r12, rdx
    test    r12, r12
    jz      .fail
    cmp     r12, LOG_MAX
    ja      .fail
    xor     ecx, ecx
    mov     edx, 2
    lea     r8, [r12 + 0xFFF]
    shr     r8, 12
    lea     r9, [rsp + 40]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_ALLOC_PAGES]
    test    rax, rax
    js      .fail
    mov     rdi, [rsp + 40]
    mov     [rel g_att_log], rdi
    mov     [rel g_att_log_len], r12
    mov     rsi, r13
    mov     rcx, r12
    rep     movsb
    jmp     .r
.fail:
    EPUTS   `attest: no event log\n`
    mov     qword [rel g_att_fail], 1
.r: add     rsp, 64
    pop     r13
    pop     r12
    pop     rbx
    ret

; log_walk(rdi = first event, rsi = last event) -> rax = events, rdx = bytes
; through the end of the last one. The first event is a TCG_PCR_EVENT (the
; spec id event, SHA-1 layout), the rest TCG_PCR_EVENT2. The firmware's log,
; read before ExitBootServices.
log_walk:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     qword [rel g_att_ndig], 0
    mov     eax, [rdi + 28]             ; TCG_PCR_EVENT: 32-byte header + data
    lea     r8, [rdi + 32 + rax]
    mov     r9d, 1
    cmp     rsi, rdi
    je      .end
.n: cmp     r8, rsi
    ja      .end
    xor     r11d, r11d                  ; 1: a PCR 15 EV_IPL event
    cmp     dword [r8], ATT_PCR
    jne     .np
    cmp     dword [r8 + 4], EV_IPL
    jne     .np
    mov     r11d, 1
.np:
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
    je      .sha256
    cmp     eax, 0x0012
    je      .a
    mov     edx, 48
    cmp     eax, 0x000C
    je      .a
    mov     edx, 64
    cmp     eax, 0x000D
    je      .a
    jmp     .end                        ; unknown algorithm: stop here
.sha256:
    test    r11d, r11d
    jz      .a
    mov     r12, [rel g_att_ndig]
    cmp     r12, 3
    jae     .a
    shl     r12, 5
    lea     rax, [rel g_att_dig]
    add     r12, rax
    mov     rax, [r10]
    mov     [r12], rax
    mov     rax, [r10 + 8]
    mov     [r12 + 8], rax
    mov     rax, [r10 + 16]
    mov     [r12 + 16], rax
    mov     rax, [r10 + 24]
    mov     [r12 + 24], rax
    inc     qword [rel g_att_ndig]
.a: add     r10, rdx
    dec     ecx
    jmp     .d
.ev:
    mov     eax, [r10]
    lea     r8, [r10 + 4 + rax]
    inc     r9d
    jmp     .n
.end:
    mov     eax, r9d
    mov     rdx, r8
    sub     rdx, rbx
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; After ExitBootServices: the vTPM through its CRB interface. Boot core only
; (the HTTP loop).
; ----------------------------------------------------------------------------

; crb_open() -> rax = 0, or -1: the command and response buffers the CRB
; registers name (Azure: the firmware's, which stay usable), locality 0
crb_open:
    xor     eax, eax
    cmp     qword [rel g_crb_ok], 0
    jne     .r
    push    rbx
    mov     edi, CRB_BASE
    mov     esi, 0x1000
    call    plat_map_mmio
    mov     ebx, CRB_BASE
    mov     eax, [rbx + CRB_CMD_LO]
    mov     edx, [rbx + CRB_CMD_HI]
    shl     rdx, 32
    or      rax, rdx
    mov     ecx, [rbx + CRB_CMD_SIZE]
    mov     rdi, rax
    mov     esi, ecx
    call    crb_buf_ok
    test    rax, rax
    jz      .bad
    mov     [rel g_crb_cmd], rdi
    mov     [rel g_crb_cmdsz], rsi
    mov     rdi, [rbx + CRB_RSP_PA]
    mov     esi, [rbx + CRB_RSP_SIZE]
    call    crb_buf_ok
    test    rax, rax
    jz      .bad
    mov     [rel g_crb_rsp], rdi
    mov     [rel g_crb_rspsz], rsi
    mov     dword [rbx + CRB_LOC_CTRL], 1 ; request locality 0
    mov     qword [rel g_crb_ok], 1
    xor     eax, eax
    pop     rbx
    ret
.bad:
    KPUTS   `attest: the vTPM's CRB buffers are not usable\n`
    mov     rax, -1
    pop     rbx
.r: ret

; crb_buf_ok(rdi = address, rsi = size) -> rax = 1 if [address, +size) is
; inside the CRB page or the identity map and size is 1 KiB or more;
; rsi = min(size, TPM_BUF). Keeps rdi.
crb_buf_ok:
    xor     eax, eax
    cmp     rsi, 1024
    jb      .r
    mov     ecx, TPM_BUF
    cmp     rsi, rcx
    cmova   rsi, rcx
    lea     rdx, [rdi + rsi]
    mov     ecx, CRB_BASE
    cmp     rdi, rcx
    jb      .map
    add     ecx, 0x1000
    cmp     rdx, rcx
    jbe     .y
.map:
    test    rdi, rdi
    jz      .r
    cmp     rdx, [rel g_map_top]
    ja      .r
.y: mov     eax, 1
.r: ret

; crb_cmd(rdi = command, rsi = length) -> rax = the TPM response code, or -1
; (no answer, or a malformed one). The response is copied to g_att_rsp,
; g_att_rsplen bytes.
crb_cmd:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    call    crb_open
    test    rax, rax
    jnz     .fail
    cmp     r13, [rel g_crb_cmdsz]
    ja      .fail
    mov     ebx, CRB_BASE
    mov     dword [rbx + CRB_CTRL_REQ], 1 ; cmdReady
    call    plat_clock_ns
    mov     r14, rax
.rdy:
    test    dword [rbx + CRB_CTRL_REQ], 1
    jz      .go
    pause
    call    plat_clock_ns
    sub     rax, r14
    mov     rcx, TPM_TIMEOUT_NS
    cmp     rax, rcx
    jb      .rdy
    jmp     .tmo
.go:
    mov     rdi, [rel g_crb_cmd]
    mov     rsi, r12
    mov     rcx, r13
    rep     movsb
    mfence
    mov     dword [rbx + CRB_CTRL_START], 1
    call    plat_clock_ns
    mov     r14, rax
.poll:
    test    dword [rbx + CRB_CTRL_START], 1
    jz      .done
    pause
    call    plat_clock_ns
    sub     rax, r14
    mov     rcx, TPM_TIMEOUT_NS
    cmp     rax, rcx
    jb      .poll
.tmo:
    KPUTS   `attest: the vTPM did not answer\n`
    jmp     .fail
.done:
    test    dword [rbx + CRB_CTRL_STS], 1 ; tpmSts: fatal error
    jnz     .fail
    mov     rsi, [rel g_crb_rsp]
    mov     eax, [rsi + 2]              ; responseSize, read once
    bswap   eax
    cmp     eax, 10
    jb      .fail
    cmp     rax, [rel g_crb_rspsz]
    ja      .fail
    mov     [rel g_att_rsplen], rax
    lea     rdi, [rel g_att_rsp]
    mov     rcx, rax
    rep     movsb
    mov     eax, [rel g_att_rsp + 6]
    bswap   eax
    jmp     .r
.fail:
    mov     rax, -1
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---- command builder: g_cb is the next byte of g_att_cmd. Each clobbers
; rax, rcx, rdx only. ----
cb_u8:
    mov     rax, [rel g_cb]
    mov     [rax], dil
    inc     rax
    mov     [rel g_cb], rax
    ret
cb_u16:
    mov     rax, [rel g_cb]
    mov     edx, edi
    xchg    dl, dh
    mov     [rax], dx
    add     rax, 2
    mov     [rel g_cb], rax
    ret
cb_u32:
    mov     rax, [rel g_cb]
    mov     edx, edi
    bswap   edx
    mov     [rax], edx
    add     rax, 4
    mov     [rel g_cb], rax
    ret
; cb_mem(rdi = bytes, rsi = length): clobbers rsi, rdi too
cb_mem:
    mov     rcx, rsi
    mov     rsi, rdi
    mov     rdi, [rel g_cb]
    rep     movsb
    mov     [rel g_cb], rdi
    ret
; cb_start(edi = tag, esi = command code)
cb_start:
    push    rsi
    lea     rax, [rel g_att_cmd]
    mov     [rel g_cb], rax
    call    cb_u16
    xor     edi, edi
    call    cb_u32                      ; size, patched by cb_send
    pop     rdi
    jmp     cb_u32
; cb_pw(): the authorization area with one password session, empty auth
cb_pw:
    mov     edi, 9
    call    cb_u32
    mov     edi, RS_PW
    call    cb_u32
    xor     edi, edi
    call    cb_u16                      ; nonce
    xor     edi, edi
    call    cb_u8                       ; attributes
    xor     edi, edi
    jmp     cb_u16                      ; hmac (the password): empty
; cb_send() -> rax = response code, or -1
cb_send:
    lea     rdi, [rel g_att_cmd]
    mov     rsi, [rel g_cb]
    sub     rsi, rdi
    mov     eax, esi
    bswap   eax
    mov     [rdi + 2], eax
    jmp     crb_cmd

; rsp_u16(edi = offset) -> eax, rsp_u32(edi = offset) -> eax: big-endian
; fields of the copied response; the caller checks the bounds
rsp_u16:
    lea     rax, [rel g_att_rsp]
    movzx   eax, word [rax + rdi]
    xchg    al, ah
    ret
rsp_u32:
    lea     rax, [rel g_att_rsp]
    mov     eax, [rax + rdi]
    bswap   eax
    ret

; tpm_nv_size(edi = index) -> rax = response code (0: rdx = the data size)
tpm_nv_size:
    push    rbx
    mov     ebx, edi
    mov     edi, 0x8001
    mov     esi, 0x169                  ; NV_ReadPublic
    call    cb_start
    mov     edi, ebx
    call    cb_u32
    call    cb_send
    test    rax, rax
    jnz     .r
    cmp     qword [rel g_att_rsplen], 24
    jb      .bad
    mov     edi, 22                     ; authPolicy size
    call    rsp_u16
    lea     ebx, [rax + 24]             ; dataSize offset
    lea     eax, [rbx + 2]
    cmp     rax, [rel g_att_rsplen]
    ja      .bad
    mov     edi, ebx
    call    rsp_u16
    mov     edx, eax
    xor     eax, eax
    jmp     .r
.bad:
    mov     rax, -1
.r: pop     rbx
    ret

; tpm_nv_read(edi = index, esi = auth handle, rdx = destination, rcx = bytes)
; -> rax = response code
tpm_nv_read:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     ebx, edi
    mov     r12d, esi
    mov     r13, rdx
    mov     r14, rcx
    xor     r15d, r15d                  ; offset
.l: cmp     r15, r14
    jae     .ok
    mov     edi, 0x8002
    mov     esi, 0x14E                  ; NV_Read
    call    cb_start
    mov     edi, r12d
    call    cb_u32
    mov     edi, ebx
    call    cb_u32
    call    cb_pw
    mov     rdi, r14
    sub     rdi, r15
    mov     eax, NV_CHUNK
    cmp     rdi, rax
    cmova   rdi, rax
    mov     [rsp], rdi                  ; this chunk's size
    call    cb_u16                      ; size
    mov     edi, r15d
    call    cb_u16                      ; offset
    call    cb_send
    test    rax, rax
    jnz     .r
    mov     edi, 14
    call    rsp_u16                     ; the data's size
    cmp     rax, [rsp]
    jne     .bad
    lea     rcx, [rax + 16]
    cmp     rcx, [rel g_att_rsplen]
    ja      .bad
    lea     rdi, [r13 + r15]
    lea     rsi, [rel g_att_rsp + 16]
    mov     rcx, rax
    add     r15, rax
    rep     movsb
    jmp     .l
.bad:
    mov     rax, -1
    jmp     .r
.ok:
    xor     eax, eax
.r: add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tpm_readpub_ak() -> rax = response code; the AK's public area (TPMT_PUBLIC)
; in g_att_akpub, g_att_akpub_len bytes
tpm_readpub_ak:
    mov     edi, 0x8001
    mov     esi, 0x173                  ; ReadPublic
    call    cb_start
    mov     edi, AK_HANDLE
    call    cb_u32
    call    cb_send
    test    rax, rax
    jnz     .r
    mov     edi, 10
    call    rsp_u16
    cmp     eax, AKPUB_MAX
    ja      .bad
    lea     ecx, [rax + 12]
    cmp     rcx, [rel g_att_rsplen]
    ja      .bad
    mov     [rel g_att_akpub_len], rax
    mov     rcx, rax
    lea     rdi, [rel g_att_akpub]
    lea     rsi, [rel g_att_rsp + 12]
    rep     movsb
    xor     eax, eax
    ret
.bad:
    mov     rax, -1
.r: ret

; tpm_hash(rdi = bytes, rsi = length <= 1024) -> rax = response code; the
; SHA-256 in g_att_ud, followed by 32 zeros (the HCL report data)
tpm_hash:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     edi, 0x8001
    mov     esi, 0x17D                  ; Hash
    call    cb_start
    mov     edi, r12d
    call    cb_u16
    mov     rdi, rbx
    mov     rsi, r12
    call    cb_mem
    mov     edi, 0x000B                 ; TPM_ALG_SHA256
    call    cb_u16
    mov     edi, RH_NULL
    call    cb_u32
    call    cb_send
    test    rax, rax
    jnz     .r
    cmp     qword [rel g_att_rsplen], 44
    jb      .bad
    mov     edi, 10
    call    rsp_u16
    cmp     eax, 32
    jne     .bad
    lea     rdi, [rel g_att_ud]
    lea     rsi, [rel g_att_rsp + 12]
    mov     ecx, 32
    rep     movsb
    xor     eax, eax
    mov     ecx, 32
    rep     stosb
    jmp     .r
.bad:
    mov     rax, -1
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; tpm_userdata() -> rax = response code: NV 0x01400002 defined if it is
; not there (owner auth; attributes as the container path's), then written
; with g_att_ud through its own auth
tpm_userdata:
    mov     edi, NV_USERDATA
    call    tpm_nv_size
    test    rax, rax
    jz      .write
    mov     edi, 0x8002
    mov     esi, 0x12A                  ; NV_DefineSpace
    call    cb_start
    mov     edi, RH_OWNER
    call    cb_u32
    call    cb_pw
    xor     edi, edi
    call    cb_u16                      ; auth: empty
    mov     edi, 14
    call    cb_u16                      ; TPM2B_NV_PUBLIC size
    mov     edi, NV_USERDATA
    call    cb_u32
    mov     edi, 0x000B                 ; nameAlg SHA-256
    call    cb_u16
    mov     edi, 0x02060006             ; OWNERWRITE AUTHWRITE OWNERREAD AUTHREAD NO_DA, ordinary
    call    cb_u32
    xor     edi, edi
    call    cb_u16                      ; authPolicy: empty
    mov     edi, 64
    call    cb_u16                      ; dataSize
    call    cb_send
    test    rax, rax
    jnz     .r
.write:
    mov     edi, 0x8002
    mov     esi, 0x137                  ; NV_Write
    call    cb_start
    mov     edi, NV_USERDATA
    call    cb_u32
    mov     edi, NV_USERDATA
    call    cb_u32
    call    cb_pw
    mov     edi, 64
    call    cb_u16
    lea     rdi, [rel g_att_ud]
    mov     esi, 64
    call    cb_mem
    xor     edi, edi
    call    cb_u16                      ; offset
    call    cb_send
.r: ret

; tpm_pcrs(rdi = 3-byte selection, rsi = count, rdx = destination) -> rax =
; response code; the SHA-256 values, in PCR order
tpm_pcrs:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     edi, 0x8001
    mov     esi, 0x17E                  ; PCR_Read
    call    cb_start
    mov     edi, 1
    call    cb_u32
    mov     edi, 0x000B
    call    cb_u16
    mov     edi, 3
    call    cb_u8
    mov     rdi, rbx
    mov     esi, 3
    call    cb_mem
    call    cb_send
    test    rax, rax
    jnz     .r
    mov     rax, r12                    ; 28 + count * 34 bytes
    imul    rax, rax, 34
    add     rax, 28
    cmp     rax, [rel g_att_rsplen]
    ja      .bad
    mov     edi, 14
    call    rsp_u32
    cmp     eax, 1
    jne     .bad
    mov     edi, 18
    call    rsp_u16
    cmp     eax, 0x000B
    jne     .bad
    lea     rax, [rel g_att_rsp]
    cmp     byte [rax + 20], 3
    jne     .bad
    mov     ecx, [rax + 21]             ; the selection given back: all of it
    xor     ecx, [rbx]
    and     ecx, 0xFFFFFF
    jnz     .bad
    mov     edi, 24
    call    rsp_u32
    cmp     rax, r12
    jne     .bad
    xor     ecx, ecx
.d: cmp     rcx, r12
    jae     .ok
    imul    rdi, rcx, 34
    add     edi, 30                     ; digest i: size at 28 + 34 i, value after it
    push    rcx
    push    rdi
    sub     edi, 2
    call    rsp_u16
    pop     rsi
    pop     rcx
    cmp     eax, 32
    jne     .bad
    lea     rax, [rel g_att_rsp]
    add     rsi, rax
    mov     rdi, rcx
    shl     rdi, 5
    add     rdi, r13
    push    rcx
    mov     ecx, 32
    rep     movsb
    pop     rcx
    inc     rcx
    jmp     .d
.bad:
    mov     rax, -1
    jmp     .r
.ok:
    xor     eax, eax
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; tpm_quote() -> rax = response code; TPMS_ATTEST in g_att_quote and
; TPMT_SIGNATURE in g_att_sig. qualifyingData: g_att_ud's SHA-256(nonce).
; PCRs 0-7 and 15, SHA-256; the AK's own scheme.
tpm_quote:
    mov     edi, 0x8002
    mov     esi, 0x158                  ; Quote
    call    cb_start
    mov     edi, AK_HANDLE
    call    cb_u32
    call    cb_pw
    mov     edi, 32
    call    cb_u16
    lea     rdi, [rel g_att_ud]
    mov     esi, 32
    call    cb_mem
    mov     edi, 0x0010                 ; TPM_ALG_NULL
    call    cb_u16
    mov     edi, 1
    call    cb_u32
    mov     edi, 0x000B
    call    cb_u16
    mov     edi, 3
    call    cb_u8
    lea     rdi, [rel sel_quote]
    mov     esi, 3
    call    cb_mem
    call    cb_send
    test    rax, rax
    jnz     .r
    cmp     qword [rel g_att_rsplen], 16
    jb      .bad
    mov     edi, 10
    call    rsp_u32                     ; parameterSize
    lea     r8, [rax + 14]              ; end of the parameters
    cmp     r8, [rel g_att_rsplen]
    ja      .bad
    mov     edi, 14
    call    rsp_u16                     ; quoted: TPM2B_ATTEST
    cmp     eax, QUOTE_MAX
    ja      .bad
    lea     r9, [rax + 16]              ; signature start
    cmp     r9, r8
    ja      .bad
    mov     [rel g_att_quote_len], rax
    lea     rdi, [rel g_att_quote]
    lea     rsi, [rel g_att_rsp + 16]
    mov     rcx, rax
    rep     movsb
    mov     rcx, r8
    sub     rcx, r9
    cmp     rcx, QUOTE_MAX
    ja      .bad
    mov     [rel g_att_sig_len], rcx
    lea     rdi, [rel g_att_sig]
    lea     rsi, [rel g_att_rsp]
    add     rsi, r9
    rep     movsb
    xor     eax, eax
    ret
.bad:
    mov     rax, -1
.r: ret

; ---- answer helpers ----

; ob_hex(rdi = bytes, rsi = length): lower-case hex
ob_hex:
    mov     rdx, [rel g_ob]
    lea     r8, [rel hexdig]
.l: test    rsi, rsi
    jz      .e
    movzx   eax, byte [rdi]
    mov     ecx, eax
    shr     eax, 4
    and     ecx, 15
    mov     al, [r8 + rax]
    mov     cl, [r8 + rcx]
    mov     [rdx], al
    mov     [rdx + 1], cl
    add     rdx, 2
    inc     rdi
    dec     rsi
    jmp     .l
.e: mov     [rel g_ob], rdx
    ret

; ob_b64(rdi = bytes, rsi = length): standard base64 with padding, in quotes
; (Go's encoding/json for []byte)
ob_b64:
    push    rbx
    mov     rdx, [rel g_ob]
    mov     byte [rdx], '"'
    inc     rdx
    lea     r8, [rel b64dig]
.l: cmp     rsi, 3
    jb      .tail
    movzx   eax, byte [rdi]
    shl     eax, 8
    mov     al, [rdi + 1]
    shl     eax, 8
    mov     al, [rdi + 2]
    call    .quad
    add     rdi, 3
    sub     rsi, 3
    jmp     .l
.tail:
    test    rsi, rsi
    jz      .end
    movzx   eax, byte [rdi]
    shl     eax, 16
    cmp     rsi, 2
    jb      .one
    movzx   ecx, byte [rdi + 1]
    shl     ecx, 8
    or      eax, ecx
    call    .quad
    mov     byte [rdx - 1], '='
    jmp     .end
.one:
    call    .quad
    mov     word [rdx - 2], '=='
.end:
    mov     byte [rdx], '"'
    inc     rdx
    mov     [rel g_ob], rdx
    pop     rbx
    ret
.quad:                                  ; eax = 24 bits -> 4 characters at rdx
    mov     ebx, eax
    shr     ebx, 18
    and     ebx, 63
    mov     cl, [r8 + rbx]
    mov     [rdx], cl
    mov     ebx, eax
    shr     ebx, 12
    and     ebx, 63
    mov     cl, [r8 + rbx]
    mov     [rdx + 1], cl
    mov     ebx, eax
    shr     ebx, 6
    and     ebx, 63
    mov     cl, [r8 + rbx]
    mov     [rdx + 2], cl
    mov     ebx, eax
    and     ebx, 63
    mov     cl, [r8 + rbx]
    mov     [rdx + 3], cl
    add     rdx, 4
    ret

; ob_event(rdi = name, rsi = path, rdx = digest index, rcx = absent)
ob_event:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    OBS     `{"name":"`
    mov     rdi, rbx
    call    ob_s
    OBS     `","path":`
    mov     rdi, r12
    call    k_strlen
    mov     rdi, r12
    mov     rsi, rax
    call    ob_json
    OBS     `,"sha256":"`
    mov     rdi, r13
    shl     rdi, 5
    lea     rax, [rel g_att_dig]
    add     rdi, rax
    mov     esi, 32
    call    ob_hex
    OBS     `"`
    test    r14, r14
    jz      .e
    OBS     `,"absent":true`
.e: OBS     `}`
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ob_pcr(edi = index, rsi = 32-byte value)
ob_pcr:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    mov     r12, rsi
    OBS     `"`
    mov     edi, ebx
    call    ob_u
    OBS     `":"`
    mov     rdi, r12
    mov     esi, 32
    call    ob_hex
    OBS     `"`
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; parse_nonce(rdi = request, rsi = header length) -> rax = nonce bytes in
; g_att_nonce (16 to 64), or 0: "nonce=HEX" in the request line's query
parse_nonce:
    xor     ecx, ecx
.q: cmp     rcx, rsi                    ; the '?' of the request line
    jae     .no
    movzx   eax, byte [rdi + rcx]
    cmp     eax, `\r`
    je      .no
    cmp     eax, `\n`
    je      .no
    inc     rcx
    cmp     eax, '?'
    jne     .q
.par:                                   ; rcx: start of a parameter
    lea     rax, [rcx + 6]
    cmp     rax, rsi
    jae     .no
    cmp     dword [rdi + rcx], 'nonc'
    jne     .skip
    cmp     word [rdi + rcx + 4], 'e='
    jne     .skip
    add     rcx, 6
    xor     r8d, r8d                    ; bytes
.h: lea     rax, [rcx + 1]
    cmp     rax, rsi
    jae     .no
    movzx   eax, byte [rdi + rcx]
    call    .nib
    js      .end
    mov     edx, eax
    movzx   eax, byte [rdi + rcx + 1]
    call    .nib
    js      .no                         ; an odd digit count
    shl     edx, 4
    or      eax, edx
    cmp     r8, 64
    jae     .no
    lea     rdx, [rel g_att_nonce]
    mov     [rdx + r8], al
    inc     r8
    add     rcx, 2
    jmp     .h
.end:
    movzx   eax, byte [rdi + rcx]
    cmp     eax, ' '
    je      .len
    cmp     eax, '&'
    jne     .no
.len:
    cmp     r8, 16
    jb      .no
    mov     rax, r8
    ret
.skip:                                  ; to the next '&', or the end
    cmp     rcx, rsi
    jae     .no
    movzx   eax, byte [rdi + rcx]
    inc     rcx
    cmp     eax, '&'
    je      .par
    cmp     eax, ' '
    jne     .skip
.no:
    xor     eax, eax
    ret
.nib:                                   ; eax = hex digit -> 0..15, or -1 (SF)
    cmp     eax, '0'
    jb      .nn
    cmp     eax, '9'
    jbe     .nd
    or      eax, 0x20
    cmp     eax, 'a'
    jb      .nn
    cmp     eax, 'f'
    ja      .nn
    sub     eax, 'a' - 10
    test    eax, eax
    ret
.nd:
    sub     eax, '0'
    test    eax, eax
    ret
.nn:
    mov     eax, -1
    test    eax, eax
    ret

; tpm_say(rdi = step, rax = response code): "attest: STEP: rc RC"
tpm_say:
    push    rax
    push    rdi
    KPUTS   "attest: "
    pop     rdi
    call    kputs
    KPUTS   ": rc "
    pop     rdi
    call    kputx
    KPUTS   `\n`
    ret

; ----------------------------------------------------------------------------
; attest_http(rdi = request, rsi = header length) -> eax = HTTP status: 200
; with the evidence at g_ob (ob_reset done by the caller), or an error with
; rdx = code, rcx = message (nothing written)
; ----------------------------------------------------------------------------
attest_http:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    cmp     qword [rel g_att_ndig], 3   ; measured before ExitBootServices
    jb      .off
    cmp     qword [rel g_att_fail], 0
    jne     .off
    call    parse_nonce
    test    rax, rax
    jz      .badnonce
    mov     r12, rax                    ; nonce length
    lea     rdi, [rel g_att_nonce]
    mov     rsi, r12
    call    tpm_hash
    lea     rdi, [rel s_st_hash]
    test    rax, rax
    jnz     .tpmfail
    call    tpm_readpub_ak
    lea     rdi, [rel s_st_ak]
    test    rax, rax
    jnz     .tpmfail
    ; AK certificate (informational): index auth, else owner
    mov     qword [rel g_att_akcert_len], 0
    mov     edi, NV_AKCERT
    call    tpm_nv_size
    test    rax, rax
    jnz     .nocert
    cmp     edx, AKCERT_MAX
    ja      .nocert
    mov     ebx, edx
    mov     edi, NV_AKCERT
    mov     esi, NV_AKCERT
    lea     rdx, [rel g_att_akcert]
    mov     ecx, ebx
    call    tpm_nv_read
    test    rax, rax
    jz      .cert
    mov     edi, NV_AKCERT
    mov     esi, RH_OWNER
    lea     rdx, [rel g_att_akcert]
    mov     ecx, ebx
    call    tpm_nv_read
    test    rax, rax
    jnz     .nocert
.cert:
    mov     [rel g_att_akcert_len], rbx
.nocert:
    ; the HCL report, refreshed with SHA-256(nonce): Azure's, if it is there
    mov     qword [rel g_att_hcl_len], 0
    mov     qword [rel g_att_ud_err], 0
    mov     edi, NV_REPORT
    call    tpm_nv_size
    test    rax, rax
    jnz     .nohcl
    cmp     edx, HCL_MAX
    ja      .nohcl
    mov     r13d, edx
    call    tpm_userdata
    test    rax, rax
    jz      .udok
    mov     [rel g_att_ud_err], rax
    lea     rdi, [rel s_st_ud]
    call    tpm_say
.udok:
    mov     edi, NV_REPORT
    mov     esi, RH_OWNER
    lea     rdx, [rel g_att_hcl]
    mov     ecx, r13d
    call    tpm_nv_read
    test    rax, rax
    jz      .hclok
    mov     edi, NV_REPORT
    mov     esi, NV_REPORT
    lea     rdx, [rel g_att_hcl]
    mov     ecx, r13d
    call    tpm_nv_read
    lea     rdi, [rel s_st_hcl]
    test    rax, rax
    jnz     .tpmfail
.hclok:
    mov     [rel g_att_hcl_len], r13
.nohcl:
    lea     rdi, [rel sel_0_7]
    mov     esi, 8
    lea     rdx, [rel g_att_pcrs]
    call    tpm_pcrs
    lea     rdi, [rel s_st_pcr]
    test    rax, rax
    jnz     .tpmfail
    lea     rdi, [rel sel_15]
    mov     esi, 1
    lea     rdx, [rel g_att_pcrs + 8 * 32]
    call    tpm_pcrs
    lea     rdi, [rel s_st_pcr]
    test    rax, rax
    jnz     .tpmfail
    call    tpm_quote
    lea     rdi, [rel s_st_quote]
    test    rax, rax
    jnz     .tpmfail

    ; ---- the evidence ----
    OBS     `{"schema":"tie.attestation/v1","kind":"baremetal","nonce":"`
    lea     rdi, [rel g_att_nonce]
    mov     rsi, r12
    call    ob_hex
    OBS     `","arch":"amd64","pcr":15,"pcr_base":"`
    lea     rdi, [rel g_att_zero]
    mov     esi, 32
    call    ob_hex
    OBS     `","events":[`
    lea     rdi, [rel s_n_config]
    lea     rsi, [rel s_p_config]
    xor     edx, edx
    mov     rcx, [rel g_att_cfg_absent]
    call    ob_event
    OBS     `,`
    lea     rdi, [rel s_n_manifest]
    lea     rsi, [rel s_p_manifest]
    mov     edx, 1
    mov     rcx, [rel g_att_build_absent]
    call    ob_event
    OBS     `,`
    lea     rdi, [rel s_n_model]
    mov     rsi, [rel g_cfg + CFG_MODEL]
    test    rsi, rsi
    jnz     .mp
    lea     rsi, [rel s_empty]
.mp:
    mov     edx, 2
    mov     rcx, [rel g_att_model_absent]
    call    ob_event
    OBS     `],"pcrs":{`
    xor     ebx, ebx
.p: mov     edi, ebx
    mov     rsi, rbx
    shl     rsi, 5
    lea     rax, [rel g_att_pcrs]
    add     rsi, rax
    call    ob_pcr
    OBS     `,`
    inc     ebx
    cmp     ebx, 8
    jb      .p
    mov     edi, 15
    lea     rsi, [rel g_att_pcrs + 8 * 32]
    call    ob_pcr
    OBS     `},"quote":{"attest":`
    lea     rdi, [rel g_att_quote]
    mov     rsi, [rel g_att_quote_len]
    call    ob_b64
    OBS     `,"signature":`
    lea     rdi, [rel g_att_sig]
    mov     rsi, [rel g_att_sig_len]
    call    ob_b64
    OBS     `},"ak":{"public":`
    lea     rdi, [rel g_att_akpub]
    mov     rsi, [rel g_att_akpub_len]
    call    ob_b64
    OBS     `,"handle":"0x81000003"`
    mov     rsi, [rel g_att_akcert_len]
    test    rsi, rsi
    jz      .akend
    lea     rdi, [rel g_att_akcert]
    call    der_len                     ; the index is larger than the certificate
    mov     rsi, rax
    push    rsi
    push    rsi
    OBS     `,"cert":`
    pop     rsi
    pop     rsi
    lea     rdi, [rel g_att_akcert]
    call    ob_b64
.akend:
    OBS     `}`
    cmp     qword [rel g_att_hcl_len], 0
    je      .noplat
    OBS     `,"platform":{"type":"azure-sev-snp","hcl_report":`
    lea     rdi, [rel g_att_hcl]
    mov     rsi, [rel g_att_hcl_len]
    call    ob_b64
    cmp     qword [rel g_att_ud_err], 0
    jne     .uderr
    OBS     `,"user_data":"`
    lea     rdi, [rel g_att_ud]
    mov     esi, 64
    call    ob_hex
    OBS     `"}`
    jmp     .noplat
.uderr:
    OBS     `,"user_data_error":"the vTPM refused NV 0x01400002"}`
.noplat:
    mov     rsi, [rel g_att_build_len]
    test    rsi, rsi
    jz      .nobuild
    OBS     `,"build":`
    mov     rdi, [rel g_att_build]
    mov     rsi, [rel g_att_build_len]
    call    ob_b64
.nobuild:
    OBS     `,"event_log":`
    mov     rdi, [rel g_att_log]
    mov     rsi, [rel g_att_log_len]
    call    ob_b64
    OBS     `}\n`
    mov     eax, 200
    jmp     .r

.tpmfail:
    call    tpm_say
    mov     eax, 500
    lea     rdx, [rel s_c_failed]
    lea     rcx, [rel s_m_failed]
    jmp     .r
.badnonce:
    mov     eax, 400
    lea     rdx, [rel s_c_nonce]
    lea     rcx, [rel s_m_nonce]
    jmp     .r
.off:
    mov     eax, 404
    lea     rdx, [rel s_c_notfound]
    lea     rcx, [rel s_m_off]
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; der_len(rdi = DER, rsi = bytes available) -> rax = the first element's
; length (rsi if it does not parse or does not fit)
der_len:
    mov     rax, rsi
    cmp     rsi, 4
    jb      .r
    cmp     byte [rdi], 0x30
    jne     .r
    movzx   ecx, byte [rdi + 1]
    cmp     ecx, 0x80
    jb      .short
    cmp     ecx, 0x81
    je      .one
    cmp     ecx, 0x82
    jne     .r
    movzx   ecx, word [rdi + 2]
    xchg    cl, ch
    add     ecx, 4
    jmp     .fit
.one:
    movzx   ecx, byte [rdi + 2]
    add     ecx, 3
    jmp     .fit
.short:
    add     ecx, 2
.fit:
    cmp     rcx, rsi
    ja      .r
    mov     rax, rcx
.r: ret

section .rodata
align 8
guid_tcg2:                              ; EFI_TCG2_PROTOCOL 607f766c-7455-42be-930b-e4d76db2720f
    dd      0x607f766c
    dw      0x7455, 0x42be
    db      0x93, 0x0b, 0xe4, 0xd7, 0x6d, 0xb2, 0x72, 0x0f
TCGEV   ev_config, "tie:config"
TCGEV   ev_manifest, "tie:manifest"
TCGEV   ev_model, "tie:model"
sel_0_7:        db 0xFF, 0x00, 0x00
sel_15:         db 0x00, 0x80, 0x00
sel_quote:      db 0xFF, 0x80, 0x00
hexdig:         db "0123456789abcdef"
b64dig:         db "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
s_build_file:   db "LICENSES\BUILD.JSON", 0
s_n_config:     db "config", 0
s_n_manifest:   db "manifest", 0
s_n_model:      db "model", 0
s_p_config:     db "LLM.CFG", 0
s_p_manifest:   db "LICENSES/BUILD.JSON", 0
s_empty:        db 0
s_st_hash:      db "TPM2_Hash", 0
s_st_ak:        db "ReadPublic 0x81000003", 0
s_st_ud:        db "NV 0x01400002 (report data)", 0
s_st_hcl:       db "NV_Read 0x01400001 (HCL report)", 0
s_st_pcr:       db "PCR_Read", 0
s_st_quote:     db "Quote", 0
s_c_failed:     db "attestation_failed", 0
s_m_failed:     db "the TPM did not produce evidence", 0
s_c_nonce:      db "invalid_nonce", 0
s_m_nonce:      db "nonce must be 16 to 64 bytes in hex", 0
s_c_notfound:   db "not_found", 0
s_m_off:        db "attestation is off: nothing was measured at boot", 0

section .bss
alignb 16
g_tcg2:             resq 1
g_att_tried:        resq 1
g_att_fail:         resq 1
g_att_cfg_done:     resq 1
g_att_cfg_absent:   resq 1
g_att_build:        resq 1
g_att_build_len:    resq 1
g_att_build_absent: resq 1
g_att_model_absent: resq 1
g_att_log:          resq 1
g_att_log_len:      resq 1
g_att_log_events:   resq 1
g_att_log_trunc:    resq 1
g_att_ndig:         resq 1
g_att_dig:          resb 3 * 32
g_att_dummy:        resq 1
g_crb_ok:           resq 1
g_crb_cmd:          resq 1
g_crb_cmdsz:        resq 1
g_crb_rsp:          resq 1
g_crb_rspsz:        resq 1
g_cb:               resq 1
g_att_rsplen:       resq 1
g_att_akpub_len:    resq 1
g_att_akcert_len:   resq 1
g_att_hcl_len:      resq 1
g_att_ud_err:       resq 1
g_att_quote_len:    resq 1
g_att_sig_len:      resq 1
g_att_nonce:        resb 64
g_att_ud:           resb 64
g_att_zero:         resb 32
g_att_pcrs:         resb 9 * 32
alignb 16
g_att_cmd:          resb TPM_BUF
g_att_rsp:          resb TPM_BUF
g_att_akpub:        resb AKPUB_MAX
g_att_akcert:       resb AKCERT_MAX
g_att_hcl:          resb HCL_MAX
g_att_quote:        resb QUOTE_MAX
g_att_sig:          resb QUOTE_MAX
