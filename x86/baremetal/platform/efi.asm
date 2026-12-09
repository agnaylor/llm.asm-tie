; ============================================================================
; efi.asm -- UEFI application entry (boot services phase), x86-64.
;
; efi_entry(ImageHandle = rcx, SystemTable = rdx), UEFI (Microsoft) ABI:
;   1. apply the image's own R_X86_64_RELATIVE relocations
;   2. read \LLM.CFG from the boot volume (Loaded Image -> Simple File
;      System), so no disk driver is needed
;   3. find the ACPI RSDP and the cores (MADT)
;   4. the payload file LLM.CFG names: engine_load reads the byte ranges it
;      asks for (efi_file_read) into memory it asks for (efi_load_alloc); if
;      the engine leaves the file alone, read all of it into memory
;   5. one page below 1 MiB for the other cores' start code (smp.asm), the
;      TSC measured against the firmware's Stall() (clock.asm cross-check),
;      the wall-clock time
;   6. GetMemoryMap + ExitBootServices, then jump to kernel_main
; Same sequence as aarch64/baremetal/platform/efi.s. Nothing here knows what
; the payload file contains: byte ranges only.
; ============================================================================

%include "bm.inc"

; EFI_SYSTEM_TABLE
%define ST_CONOUT       64
%define ST_RUNTIME      88
%define ST_BOOT         96
%define ST_NTABLES      104
%define ST_TABLES       112
; EFI_BOOT_SERVICES
%define BS_ALLOC_PAGES  40
%define BS_FREE_PAGES   48
%define BS_GET_MMAP     56
%define BS_HANDLE_PROT  152
%define BS_EXIT_BS      232
%define BS_STALL        248
%define BS_WATCHDOG     256
%define BS_LOCATE_PROT  320
; EFI_FILE_PROTOCOL
%define F_OPEN          8
%define F_CLOSE         16
%define F_READ          32
%define F_GETPOS        48
%define F_SETPOS        56
%define READ_CHUNK      0x800000        ; 8 MiB per Read call
%define MMAP_BUF_SIZE   65536
%define STALL_US        20000           ; TSC against Stall(): 20 ms

extern _image_base, _rela, _erela
extern cfg_parse, cfg_defaults, g_cfg, g_rsdp
extern cpu_discover, plat_ncpus, env_fill, engine_load
extern boot_mark, g_boot_t0, g_boot_load_tsc, kernel_main
extern g_tsc_stall_hz, g_tramp_page

section .text
global efi_entry, efi_file_read, efi_load_alloc, efi_load_free
global g_efi_image, g_efi_systab, g_payload, g_payload_len, g_epoch_base, g_epoch_tsc
global g_mmap_buf, g_mmap_size, g_mmap_desc_size, g_load
%ifdef BM_CVMPROBE
global efi_puts, efi_puthex, efi_putu
extern cvm_probe_efi
%endif
%ifdef BM_CVM
global efi_puts, efi_puthex, efi_putu, efi_open
extern attest_efi_cfg, attest_efi_files
%endif

efi_entry:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    rsi
    push    rdi
    push    r12
    push    r13
    push    r14
    push    r15
    and     rsp, -16
    sub     rsp, 64                     ; shadow space + stack arguments

    ; ---- self-relocation: *(base + r_offset) = base + r_addend ----
    lea     r8, [rel _image_base]
    lea     r9, [rel _rela]
    lea     r10, [rel _erela]
.rel:
    cmp     r9, r10
    jae     .rel_done
    mov     rax, [r9]                   ; r_offset
    mov     r11, [r9 + 16]              ; r_addend
    cmp     dword [r9 + 8], 8           ; R_X86_64_RELATIVE
    jne     .rel_next
    add     r11, r8
    mov     [r8 + rax], r11
.rel_next:
    add     r9, 24
    jmp     .rel
.rel_done:
    mov     [rel g_efi_image], rcx
    mov     [rel g_efi_systab], rdx
    rdtsc                               ; boot time is counted from here
    shl     rdx, 32
    or      rax, rdx
    mov     [rel g_boot_t0], rax
    mov     rbx, [rel g_efi_systab]
    mov     r12, [rbx + ST_BOOT]

    lea     rdi, [rel s_banner]
    call    efi_puts

    ; no watchdog reset while a large file loads
    xor     ecx, ecx
    xor     edx, edx
    xor     r8d, r8d
    xor     r9d, r9d
    call    [r12 + BS_WATCHDOG]

    ; boot volume: image handle -> loaded image -> device -> file system
    mov     rcx, [rel g_efi_image]
    lea     rdx, [rel guid_loaded_image]
    lea     r8, [rel g_tmp]
    call    [r12 + BS_HANDLE_PROT]
    test    rax, rax
    js      .no_volume
    mov     rax, [rel g_tmp]
    mov     rcx, [rax + 24]             ; DeviceHandle
    lea     rdx, [rel guid_sfs]
    lea     r8, [rel g_tmp]
    call    [r12 + BS_HANDLE_PROT]
    test    rax, rax
    js      .no_volume
    mov     rcx, [rel g_tmp]
    lea     rdx, [rel g_efi_root]
    call    [rcx + 8]                   ; OpenVolume
    test    rax, rax
    js      .no_volume

    ; ---- configuration file (optional) ----
    lea     rdi, [rel s_cfg_name]
    call    efi_open
    test    rax, rax
    jz      .cfg_done
    mov     r13, rax
    mov     qword [rel g_tmp], CFG_BUF_SIZE - 1
    mov     rcx, r13
    lea     rdx, [rel g_tmp]
    lea     r8, [rel g_cfg_buf]
    call    [r13 + F_READ]
    mov     r14, [rel g_tmp]
    test    rax, rax
    jns     .cfg_read
    xor     r14d, r14d
.cfg_read:
    mov     rcx, r13
    call    [r13 + F_CLOSE]
%ifdef BM_CVM
    lea     rdi, [rel g_cfg_buf]        ; measured as read (cfg_parse changes it)
    mov     rsi, r14
    call    attest_efi_cfg
%endif
    lea     rdi, [rel g_cfg_buf]
    mov     rsi, r14
    call    cfg_parse
.cfg_done:
    call    cfg_defaults

    ; ---- ACPI RSDP from the configuration tables (2.0, else 1.0) ----
    lea     rdi, [rel guid_acpi20]
    call    efi_config_table
    test    rax, rax
    jnz     .rsdp
    lea     rdi, [rel guid_acpi10]
    call    efi_config_table
.rsdp:
    mov     [rel g_rsdp], rax
    call    cpu_discover                ; core count, for the engine's load step

    ; ---- payload file: the engine's load step reads what it needs through
    ; efi_file_read; an engine that does not gets the whole file in memory ----
    lea     rax, [rel g_cfg]
    mov     r13, [rax + CFG_MODEL]
    lea     rdi, [rel s_loading]
    call    efi_puts
    mov     rdi, r13
    call    efi_puts
    xor     r14d, r14d                  ; size
    mov     rdi, r13
    call    efi_open
    mov     r15, rax                    ; file
    mov     [rel g_efi_model], rax
    test    rax, rax
    jnz     .size
    lea     rdi, [rel s_no_payload]     ; the engine decides if it needs one
    call    efi_puts
    jmp     .have_size
.size:
    mov     rcx, r15                    ; seek to the end, read the position, seek back
    mov     rdx, -1
    call    [r15 + F_SETPOS]
    mov     rcx, r15
    lea     rdx, [rel g_tmp]
    call    [r15 + F_GETPOS]
    mov     r14, [rel g_tmp]
    mov     rcx, r15
    xor     edx, edx
    call    [r15 + F_SETPOS]
    test    r14, r14
    jz      .no_model
.have_size:
    mov     [rel g_load + LOAD_FILE], r14
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [rel g_boot_load_tsc], rax
    call    env_fill                    ; main.asm: what LLM.CFG says
    mov     r13, rax                    ; env
    mov     [r13 + ENV_FILE_SIZE], r14
    lea     rax, [rel efi_file_read]
    mov     [r13 + ENV_READ], rax
    lea     rax, [rel efi_load_alloc]
    mov     [r13 + ENV_ALLOC], rax
    lea     rax, [rel efi_load_free]
    mov     [r13 + ENV_FREE], rax
    mov     qword [r13 + ENV_ERRMSG], 0
    mov     rdi, r13
    call    engine_load
    test    rax, rax
    jz      .load_ok
    jns     .load_whole
    mov     qword [rel g_load + LOAD_FAILED], 1 ; said again on the platform's console
    lea     rdi, [rel s_nl]
    call    efi_puts
    mov     rdi, [r13 + ENV_ERRMSG]
    test    rdi, rdi
    jz      .load_ok
    call    efi_puts
    jmp     .load_close
.load_whole:
    test    r15, r15                    ; no file: nothing to read
    jz      .payload_done
    xor     ecx, ecx                    ; AllocateAnyPages
    mov     edx, 2                      ; EfiLoaderData
    lea     r8, [r14 + 0xFFF]
    shr     r8, 12
    lea     r9, [rel g_tmp]
    call    [r12 + BS_ALLOC_PAGES]
    test    rax, rax
    js      .no_mem
    xor     edi, edi
    mov     rsi, r14
    mov     rdx, [rel g_tmp]
    call    efi_file_read
    test    rax, rax
    jnz     .no_model
    mov     rax, [rel g_tmp]
    mov     [rel g_payload], rax
    mov     [rel g_payload_len], r14
.load_ok:
    lea     rdi, [rel s_nl]
    call    efi_puts
.load_close:
    test    r15, r15
    jz      .load_mark
    mov     rcx, r15
    call    [r15 + F_CLOSE]
    mov     qword [rel g_efi_model], 0
.load_mark:
    mov     edi, BOOT_MODEL
    call    boot_mark
.payload_done:

    ; ---- one page below 1 MiB for the other cores' start code ----
    mov     qword [rel g_tmp], 0x9F000  ; highest address of the page
    mov     ecx, 1                      ; AllocateMaxAddress
    mov     edx, 2                      ; EfiLoaderData
    mov     r8d, 1
    lea     r9, [rel g_tmp]
    call    [r12 + BS_ALLOC_PAGES]
    test    rax, rax
    js      .no_low
    mov     rax, [rel g_tmp]
    mov     [rel g_tramp_page], rax
    jmp     .stall
.no_low:
    lea     rdi, [rel s_no_low]
    call    efi_puts
.stall:
    ; ---- the TSC against the firmware's Stall(), a cross-check of clock.asm ----
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r13, rax
    mov     ecx, STALL_US
    call    [r12 + BS_STALL]
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r13
    imul    rax, rax, 1000000 / STALL_US
    mov     [rel g_tsc_stall_hz], rax

    ; ---- does the firmware offer a network stack? (reported only) ----
    lea     rdi, [rel s_fw_net]
    call    efi_puts
    lea     rdi, [rel guid_snp]
    call    efi_has
    lea     rdi, [rel s_fw_tcp]
    call    efi_puts
    lea     rdi, [rel guid_tcp4_sb]
    call    efi_has
    lea     rdi, [rel s_nl]
    call    efi_puts

    ; ---- wall clock (RuntimeServices->GetTime), best effort ----
    mov     rax, [rbx + ST_RUNTIME]
    lea     rcx, [rel g_efi_time]
    xor     edx, edx
    call    [rax + 24]
    test    rax, rax
    js      .no_time
    lea     rdi, [rel g_efi_time]
    call    efi_time_to_unix
    mov     [rel g_epoch_base], rax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [rel g_epoch_tsc], rax
.no_time:
    ; ---- what the ACPI tables say, while the firmware console still works ----
    call    efi_acpi_report
%ifdef BM_CVMPROBE
    call    cvm_probe_efi
%endif
%ifdef BM_CVM
    call    attest_efi_files            ; the manifest, the model, the event log
%endif

    lea     rdi, [rel s_exit_bs]
    call    efi_puts

    ; ---- memory map + ExitBootServices (retry once on a stale key) ----
    mov     r13d, 2
.map:
    mov     qword [rel g_mmap_size], MMAP_BUF_SIZE
    lea     rcx, [rel g_mmap_size]
    lea     rdx, [rel g_mmap_buf]
    lea     r8, [rel g_tmp]             ; map key
    lea     r9, [rel g_mmap_desc_size]
    lea     rax, [rel g_tmp2]           ; descriptor version
    mov     [rsp + 32], rax
    call    [r12 + BS_GET_MMAP]
    test    rax, rax
    js      .no_map
    mov     rcx, [rel g_efi_image]
    mov     rdx, [rel g_tmp]
    call    [r12 + BS_EXIT_BS]
    test    rax, rax
    jns     .exited
    dec     r13d
    jnz     .map
    jmp     .no_map
.exited:
    mov     edi, BOOT_EBS
    call    boot_mark
    jmp     kernel_main                 ; boot services are gone

.no_volume:
    lea     rdi, [rel s_err_volume]
    jmp     .fail
.no_model:
    lea     rdi, [rel s_err_model]
    jmp     .fail
.no_mem:
    lea     rdi, [rel s_err_mem]
    jmp     .fail
.no_map:
    lea     rdi, [rel s_err_map]
.fail:
    call    efi_puts
    mov     rax, 0x8000000000000001     ; EFI_LOAD_ERROR
    lea     rsp, [rbp - 56]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rdi
    pop     rsi
    pop     rbx
    pop     rbp
    ret

; ----------------------------------------------------------------------------
; efi_config_table(rdi = GUID) -> rax = the table's pointer, or 0
; ----------------------------------------------------------------------------
efi_config_table:
    mov     rax, [rel g_efi_systab]
    mov     rcx, [rax + ST_NTABLES]
    mov     rdx, [rax + ST_TABLES]
    mov     r8, [rdi]
    mov     r9, [rdi + 8]
.l: test    rcx, rcx
    jz      .none
    cmp     [rdx], r8
    jne     .n
    cmp     [rdx + 8], r9
    jne     .n
    mov     rax, [rdx + 16]
    ret
.n: add     rdx, 24
    dec     rcx
    jmp     .l
.none:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; The platform's side of the engine's load step (ENV_READ, ENV_ALLOC,
; ENV_FREE), System V ABI: byte ranges of the payload file through the
; firmware's file protocol, and memory that stays the engine's after
; ExitBootServices (EfiLoaderData). Valid during engine_load.
;
; efi_file_read(rdi = offset, rsi = length, rdx = destination) -> 0, or -1
; ----------------------------------------------------------------------------
efi_file_read:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; shadow space; rsp 16-aligned
    mov     r12, rsi                    ; left
    mov     r13, rdx                    ; destination
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r14, rax                    ; start
    mov     rbx, [rel g_efi_model]
    test    rbx, rbx
    jz      .fail
    mov     rcx, rbx
    mov     rdx, rdi
    call    [rbx + F_SETPOS]
    test    rax, rax
    js      .fail
.chunk:
    test    r12, r12
    jz      .ok
    mov     rax, READ_CHUNK
    cmp     r12, rax
    cmovb   rax, r12
    mov     [rel g_rd_len], rax
    mov     rcx, rbx
    lea     rdx, [rel g_rd_len]
    mov     r8, r13
    call    [rbx + F_READ]
    test    rax, rax
    js      .fail
    mov     rax, [rel g_rd_len]
    test    rax, rax
    jz      .fail                       ; the file ends early
    add     r13, rax
    sub     r12, rax
    mov     rcx, [rel g_load + LOAD_READ]
    lea     rdx, [rcx + rax]
    mov     [rel g_load + LOAD_READ], rdx
    xor     rcx, rdx                    ; a dot per READ_CHUNK bytes read
    shr     rcx, 23
    jz      .chunk
    lea     rdi, [rel s_dot]
    call    efi_puts
    jmp     .chunk
.ok:
    xor     r15d, r15d
    jmp     .done
.fail:
    mov     r15, -1
.done:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r14
    add     [rel g_load + LOAD_TICKS], rax
    mov     rax, r15
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; efi_load_alloc(rdi = bytes, rsi = flags, unused) -> rax = memory or 0. Not zeroed.
efi_load_alloc:
    push    rbx
    sub     rsp, 48
    lea     rbx, [rdi + 0xFFF]
    shr     rbx, 12                     ; pages
    xor     ecx, ecx                    ; AllocateAnyPages
    mov     edx, 2                      ; EfiLoaderData
    mov     r8, rbx
    lea     r9, [rsp + 40]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_ALLOC_PAGES]
    test    rax, rax
    js      .no
    shl     rbx, 12
    add     [rel g_load + LOAD_MEM], rbx
    mov     rax, [rsp + 40]
    jmp     .r
.no:
    xor     eax, eax
.r: add     rsp, 48
    pop     rbx
    ret

; efi_load_free(rdi = block, rsi = bytes)
efi_load_free:
    sub     rsp, 40
    lea     rdx, [rsi + 0xFFF]
    shr     rdx, 12
    mov     rax, rdx
    shl     rax, 12
    sub     [rel g_load + LOAD_MEM], rax
    mov     rcx, rdi
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_FREE_PAGES]
    add     rsp, 40
    ret

; ----------------------------------------------------------------------------
; efi_puts(rdi = NUL-terminated ASCII): ConOut->OutputString, "\n" as CR LF.
; Preserves rbx, rbp, r12-r15.
; ----------------------------------------------------------------------------
efi_puts:
    push    rbx
    push    r12
    sub     rsp, 200                    ; 32 shadow + 160 bytes of UTF-16 + pad
    mov     rbx, rdi
.chunk:
    lea     r12, [rsp + 32]
    xor     ecx, ecx
.c: movzx   eax, byte [rbx]
    test    eax, eax
    jz      .flush
    cmp     ecx, 76
    jae     .flush
    inc     rbx
    cmp     eax, 10
    jne     .s
    mov     word [r12 + rcx * 2], 13
    inc     ecx
.s: mov     [r12 + rcx * 2], ax
    inc     ecx
    jmp     .c
.flush:
    mov     word [r12 + rcx * 2], 0
    test    ecx, ecx
    jz      .done
    mov     rax, [rel g_efi_systab]
    mov     rcx, [rax + ST_CONOUT]
    mov     rdx, r12
    call    [rcx + 8]                   ; OutputString
    jmp     .chunk
.done:
    add     rsp, 200
    pop     r12
    pop     rbx
    ret

; efi_puthex(rdi = value): "0x" and the significant hex digits
efi_puthex:
    sub     rsp, 40
    mov     word [rsp], '0x'
    lea     rsi, [rsp + 2]
    mov     ecx, 60
    xor     r8d, r8d                    ; a digit has been written
.l: mov     rax, rdi
    shr     rax, cl
    and     eax, 15
    or      r8d, eax
    jnz     .d
    test    ecx, ecx
    jnz     .n
.d: lea     edx, [rax + '0']
    cmp     eax, 10
    jb      .s
    lea     edx, [rax + 'a' - 10]
.s: mov     [rsi], dl
    inc     rsi
.n: sub     ecx, 4
    jns     .l
    mov     byte [rsi], 0
    mov     rdi, rsp
    call    efi_puts
    add     rsp, 40
    ret

; efi_putu(rdi = value): decimal
efi_putu:
    sub     rsp, 40
    lea     rsi, [rsp + 31]
    mov     byte [rsi], 0
    mov     rax, rdi
    mov     ecx, 10
.l: xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .l
    mov     rdi, rsi
    call    efi_puts
    add     rsp, 40
    ret

; efi_has(rdi = protocol GUID): print "yes" or "no" (LocateProtocol)
efi_has:
    sub     rsp, 56
    mov     rcx, rdi
    xor     edx, edx
    lea     r8, [rsp + 40]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_LOCATE_PROT]
    lea     rdi, [rel s_yes]
    test    rax, rax
    jns     .p
    lea     rdi, [rel s_no]
.p: call    efi_puts
    add     rsp, 56
    ret

; efi_open(rdi = ASCII file name in the volume root) -> rax = file or 0
efi_open:
    sub     rsp, 312                    ; 32 shadow + args + 8 handle + 256 name
    lea     rdx, [rsp + 48]             ; UTF-16 "\name"
    mov     word [rdx], '\'
    add     rdx, 2
    xor     ecx, ecx
.l: movzx   eax, byte [rdi]
    inc     rdi
    mov     [rdx], ax
    add     rdx, 2
    test    eax, eax
    jz      .open
    inc     ecx
    cmp     ecx, 120
    jb      .l
    mov     word [rdx], 0
.open:
    mov     rcx, [rel g_efi_root]
    lea     rdx, [rsp + 40]             ; NewHandle
    lea     r8, [rsp + 48]              ; FileName
    mov     r9d, 1                      ; EFI_FILE_MODE_READ
    mov     qword [rsp + 32], 0         ; Attributes
    call    [rcx + F_OPEN]
    test    rax, rax
    js      .no
    mov     rax, [rsp + 40]
    jmp     .r
.no:
    xor     eax, eax
.r: add     rsp, 312
    ret

; ----------------------------------------------------------------------------
; efi_acpi_report(): MADT, HPET, FADT PM timer, SPCR, MCFG as the tables
; give them, printed through the firmware's console.
; ----------------------------------------------------------------------------
efi_acpi_report:
    push    rbx
    lea     rdi, [rel s_acpi]
    call    efi_puts
    mov     rdi, [rel g_rsdp]
    call    efi_puthex
    lea     rdi, [rel s_cpus]
    call    efi_puts
    call    plat_ncpus
    mov     rdi, rax
    call    efi_putu
    mov     edi, 'HPET'
    call    acpi_find
    test    rax, rax
    jz      .fadt
    mov     rbx, rax
    lea     rdi, [rel s_hpet]
    call    efi_puts
    mov     rdi, [rbx + 44]
    call    efi_puthex
.fadt:
    mov     edi, 'FACP'
    call    acpi_find
    test    rax, rax
    jz      .spcr
    mov     rbx, rax
    lea     rdi, [rel s_pmt]
    call    efi_puts
    mov     edi, [rbx + 76]             ; PM_TMR_BLK
    call    efi_puthex
.spcr:
    mov     edi, 'SPCR'
    call    acpi_find
    test    rax, rax
    jz      .mcfg
    mov     rbx, rax
    lea     rdi, [rel s_spcr]
    call    efi_puts
    movzx   edi, byte [rbx + 36]
    call    efi_puthex
    lea     rdi, [rel s_space]
    call    efi_puts
    movzx   edi, byte [rbx + 40]
    call    efi_puthex
    lea     rdi, [rel s_addr]
    call    efi_puts
    mov     rdi, [rbx + 44]
    call    efi_puthex
.mcfg:
    mov     edi, 'MCFG'
    call    acpi_find
    test    rax, rax
    jz      .end
    mov     rbx, rax
    lea     rdi, [rel s_mcfg]
    call    efi_puts
    mov     rdi, [rbx + 44]
    call    efi_puthex
.end:
    lea     rdi, [rel s_nl]
    call    efi_puts
    pop     rbx
    ret

extern acpi_find

; ----------------------------------------------------------------------------
; efi_time_to_unix(rdi = EFI_TIME*) -> rax = seconds since 1970 (UTC assumed
; when the time zone is unspecified). Days-from-civil algorithm.
; ----------------------------------------------------------------------------
efi_time_to_unix:
    movzx   eax, word [rdi]             ; year
    movzx   ecx, byte [rdi + 2]         ; month
    movzx   r8d, byte [rdi + 3]         ; day
    cmp     ecx, 2
    ja      .y
    dec     eax                         ; y -= (m <= 2)
.y: xor     edx, edx
    mov     r9d, 400
    div     r9d                         ; eax = era, edx = yoe
    mov     r10d, eax
    mov     r11d, edx
    lea     eax, [rcx + 9]
    cmp     ecx, 2
    jbe     .m
    lea     eax, [rcx - 3]
.m: imul    eax, eax, 153
    add     eax, 2
    xor     edx, edx
    mov     r9d, 5
    div     r9d
    lea     r8d, [rax + r8 - 1]         ; doy
    imul    eax, r11d, 365
    mov     ecx, r11d
    shr     ecx, 2
    add     eax, ecx
    mov     ecx, eax
    mov     eax, r11d
    xor     edx, edx
    mov     r9d, 100
    div     r9d
    sub     ecx, eax
    add     ecx, r8d                    ; doe
    imul    rax, r10, 146097
    add     rax, rcx
    sub     rax, 719468                 ; days since 1970-01-01
    imul    rax, rax, 86400
    movzx   ecx, byte [rdi + 4]
    imul    ecx, ecx, 3600
    add     rax, rcx
    movzx   ecx, byte [rdi + 5]
    imul    ecx, ecx, 60
    add     rax, rcx
    movzx   ecx, byte [rdi + 6]
    add     rax, rcx
    ret

; An empty writable section at the head of the constants' output section
; (link.ld): it makes that section writable as far as ld's -z text check is
; concerned, since the constants carry R_X86_64_RELATIVE relocations that
; efi_entry applies before mmu.asm maps them read-only.
section .wconst write noexec

section .rodata
align 8
guid_loaded_image:
    dd      0x5B1B31A1
    dw      0x9562, 0x11D2
    db      0x8E, 0x3F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B
guid_sfs:
    dd      0x964E5B22
    dw      0x6459, 0x11D2
    db      0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B
guid_acpi20:
    dd      0x8868E871
    dw      0xE4F1, 0x11D3
    db      0xBC, 0x22, 0x00, 0x80, 0xC7, 0x3C, 0x88, 0x81
guid_acpi10:
    dd      0xEB9D2D30
    dw      0x2D88, 0x11D3
    db      0x9A, 0x16, 0x00, 0x90, 0x27, 0x3F, 0xC1, 0x4D
guid_snp:                               ; EFI_SIMPLE_NETWORK_PROTOCOL
    dd      0xA19832B9
    dw      0xAC25, 0x11D3
    db      0x9A, 0x2D, 0x00, 0x90, 0x27, 0x3F, 0xC1, 0x4D
guid_tcp4_sb:                           ; EFI_TCP4_SERVICE_BINDING_PROTOCOL
    dd      0x00720665
    dw      0x67EB, 0x4A99
    db      0xBA, 0xF7, 0xD3, 0xC3, 0x3A, 0x1C, 0x7C, 0xC9
s_banner:       db 10, "llm.asm bare metal (UEFI, x86-64)", 10, 0
s_cfg_name:     db "LLM.CFG", 0
s_loading:      db "loading ", 0
s_dot:          db ".", 0
s_no_payload:   db ": not found", 10, 0
s_nl:           db 10, 0
s_no_low:       db "warning: no page below 1 MiB: one core only", 10, 0
s_fw_net:       db "firmware network protocols present: SNP ", 0
s_fw_tcp:       db ", TCP4 ", 0
s_yes:          db "yes", 0
s_no:           db "no", 0
s_acpi:         db "acpi: RSDP ", 0
s_cpus:         db ", MADT cpus ", 0
s_hpet:         db ", HPET ", 0
s_pmt:          db ", PM timer port ", 0
s_spcr:         db ", SPCR type ", 0
s_space:        db " space ", 0
s_addr:         db " address ", 0
s_mcfg:         db ", MCFG ecam ", 0
s_exit_bs:      db "leaving boot services", 10, 0
s_err_volume:   db "error: cannot open the boot volume", 10, 0
s_err_model:    db 10, "error: cannot read the payload file", 10, 0
s_err_mem:      db 10, "error: not enough memory for the payload file", 10, 0
s_err_map:      db "error: ExitBootServices failed", 10, 0

section .bss
alignb 16
g_efi_image:    resq 1
g_efi_systab:   resq 1
g_efi_root:     resq 1
g_efi_model:    resq 1                  ; payload file, while it is open
g_payload:      resq 1
g_payload_len:  resq 1
g_load:         resb LOAD_SIZE          ; the load step's figures (bm.inc)
g_epoch_base:   resq 1
g_epoch_tsc:    resq 1
g_mmap_size:    resq 1
g_mmap_desc_size: resq 1
g_tmp:          resq 1
g_tmp2:         resq 1
g_rd_len:       resq 1
g_efi_time:     resb 16
g_cfg_buf:      resb CFG_BUF_SIZE
alignb 16
g_mmap_buf:     resb MMAP_BUF_SIZE
