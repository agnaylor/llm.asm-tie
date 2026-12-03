; ============================================================================
; ena.asm -- Amazon ENA network card (AWS Nitro x86), polled, one TX and one
; RX queue, no interrupts, no offloads, 1500-byte MTU.
;
; A port of aarch64/baremetal/platform/ena.s, which carries the references
; (Linux ena_regs_defs.h, ena_admin_defs.h, ena_eth_io_defs.h; iPXE's ena.c)
; and the bring-up notes from the first Graviton runs. Same bring-up order,
; same TX queue ladder (LLQ 32 -> LLQ 256 -> host memory 32 -> host 256),
; same messages. Differences on x86:
;   - no SMMU: x86 instances expose no IOMMU to the guest. BAR placement as
;     on ARM (pci_bar_fix): a c7i's firmware leaves the ENA BARs at 0 too;
;   - the LLQ BAR is mapped write-combining (plat_map_wc, PAT entry 1) when
;     it can be, as Linux maps it; uncacheable otherwise, which works but is
;     slower. ena_mmio.asm fences the entry before the doorbell;
;   - x86 DMA is cache-coherent and stores are not reordered with stores, so
;     the ARM "dmb ish" pairs around descriptor writes need nothing here.
;
; All register access goes through ena_rd32 / ena_wr32 / ena_llq_put
; (ena_mmio.asm), which the off-hardware test replaces with a device model
; (tests/ena_mock.asm, driven by aarch64/baremetal/tests/ena_test.py).
; ============================================================================

%include "bm.inc"

; [regs]
%define R_VERSION       0x00
%define R_CTRL_VERSION  0x04
%define R_CAPS          0x08
%define R_AQ_BASE_LO    0x10
%define R_AQ_BASE_HI    0x14
%define R_AQ_CAPS       0x18
%define R_ACQ_BASE_LO   0x20
%define R_ACQ_BASE_HI   0x24
%define R_ACQ_CAPS      0x28
%define R_AQ_DB         0x2C
%define R_AENQ_CAPS     0x34
%define R_AENQ_BASE_LO  0x38
%define R_AENQ_BASE_HI  0x3C
%define R_INTR_MASK     0x4C
%define R_DEV_CTL       0x54
%define R_DEV_STS       0x58
%define STS_RESET_IN_PROGRESS 0x8
; [admin] opcodes and feature ids
%define OP_CREATE_SQ    1
%define OP_CREATE_CQ    3
%define OP_DESTROY_CQ   4
%define OP_GET_FEATURE  8
%define OP_SET_FEATURE  9
%define FEAT_DEVICE_ATTRIBUTES 1
%define FEAT_MAX_QUEUES_NUM 2
%define FEAT_LLQ        4
%define FEAT_MAX_QUEUES_EXT 7
%define FEAT_AENQ_CONFIG 26
%define FEAT_HOST_ATTR  28
%define SQ_TX           0x20
%define SQ_RX           0x40
%define POLICY_HOST     0x0101
%define POLICY_DEVICE   0x0103
%define OS_TYPE         5
%define DRIVER_VERSION  2
%define SPEC_2_0        0x0200
; [io] flag byte (byte 3) of a submission descriptor, byte 3 of a completion
%define D_PHASE         0x01
%define D_FIRST         0x04
%define D_LAST          0x08
%define D_CPL           0x10
%define D_META          0x80
; sizes
%define AQ_COUNT        2
%define TX_COUNT        32
%define TX_MAX          256
%define RX_COUNT        128
%define BUF_SIZE        2048
%define LLQ_INLINE      96
%define ADMIN_WAIT_NS   5000000000
%define RESET_WAIT_NS   5000000000

; driver state (g_ena), the layout of ena.s
%define E_AQ            0
%define E_ACQ           8
%define E_AQ_PROD       16
%define E_ACQ_CONS      24
%define E_ACQ_PHASE     32
%define E_FEATURES      40
%define E_LLQ           48
%define E_TX_SQ         56
%define E_TX_CQ         64
%define E_TX_DB         72
%define E_TX_PROD       80
%define E_TX_CONS       88
%define E_TX_SQ_PHASE   96
%define E_TX_CQ_PHASE   104
%define E_TX_CQ_MASK    112
%define E_TX_FILL       120
%define E_TX_BUFS       128
%define E_RX_SQ         136
%define E_RX_CQ         144
%define E_RX_DB         152
%define E_RX_PROD       160
%define E_RX_CONS       168
%define E_RX_SQ_PHASE   176
%define E_RX_CQ_PHASE   184
%define E_RX_CQ_MASK    192
%define E_RX_FILL       200
%define E_RX_BUFS       208
%define E_TX_N          216
%define E_TX_IDS        224             ; TX_MAX bytes
%define E_RX_IDS        480             ; RX_COUNT * 2 bytes
%define E_SIZE          736

extern ena_rd32, ena_wr32, ena_llq_put, g_ena_regs, g_ena_mem
extern pci_find, pci_bdf, pci_enable, pci_bar_fix, pci_bar_size, plat_map_mmio, plat_map_wc
extern plat_alloc, plat_clock_ns, plat_ncpus, k_memcpy, k_memset
extern kputs, kputx, kputc, g_nic_trace

section .text
global ena_probe, ena_start, ena_tx, ena_rx, ena_mac, g_ena

; TRACE "text", value: when trace=1, print "ena: text <hex>"
%macro  TRACE 2
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    mov     rsi, %2
    lea     rdi, [rel %%s]
    call    ena_trace
%endmacro
; FAIL "text", value: always printed, then leave ena_start with 1
%macro  FAIL 2
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    mov     rsi, %2
    lea     rdi, [rel %%s]
    jmp     ena_start.fail
%endmacro

ena_trace:
    cmp     qword [rel g_nic_trace], 0
    jne     ena_say
    ret
; ena_say(rdi = text, rsi = value): "ena: text 0x..."
ena_say:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    lea     rdi, [rel s_ena]
    call    kputs
    mov     rdi, rbx
    call    kputs
    lea     rdi, [rel s_sp]
    call    kputs
    mov     rdi, r12
    call    kputx
    lea     rdi, [rel s_nl]
    call    kputs
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; ena_probe(): NIC interface entry. -> 0 if an ENA function is up, 1 if
; there is none, 2 if one was found and could not be started (the reason is
; on the console).
; ----------------------------------------------------------------------------
ena_probe:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     edi, 0x1D0F
    lea     rsi, [rel ena_ids]
    call    pci_find
    test    rax, rax
    jnz     .found
    mov     eax, 1
    jmp     .ret
.found:
    mov     rbx, rax                    ; configuration page
    mov     rdi, rbx
    call    pci_bdf
    mov     r12, rax
    lea     rdi, [rel s_found]
    mov     rsi, r12
    call    ena_say
    mov     esi, [rbx]
    TRACE   "vendor/device", rsi
    mov     rdi, rbx                    ; sizes first: sizing turns decoding off for a moment
    xor     esi, esi
    call    pci_bar_size
    mov     r14, rax                    ; register BAR size
    mov     rdi, rbx
    mov     esi, 2
    call    pci_bar_size
    mov     r15, rax                    ; memory BAR size
    mov     rdi, rbx
    call    pci_enable
    mov     rdi, rbx                    ; register BAR (BAR 0), placed if the firmware did not
    xor     esi, esi
    xor     edx, edx
    call    pci_bar_fix
    mov     r13, rax
    mov     rdi, rbx                    ; on-device memory BAR (BAR 2), for LLQ
    mov     esi, 2
    mov     edx, 1
    call    pci_bar_fix
    mov     rbx, rax
    lea     rdi, [rel s_regs]
    mov     rsi, r13
    call    ena_say
    lea     rdi, [rel s_mem]
    mov     rsi, rbx
    call    ena_say
    TRACE   "register BAR size", r14
    TRACE   "memory BAR size", r15
    test    r13, r13
    jnz     .regs
    lea     rdi, [rel s_nobar]
    xor     esi, esi
    call    ena_say
    mov     eax, 2
    jmp     .ret
.regs:
    mov     rdi, r13
    mov     rsi, r14
    call    plat_map_mmio
    test    rbx, rbx
    jz      .start
    test    r15, r15
    jz      .nomem_bar
    mov     rdi, rbx
    mov     rsi, r15
    call    plat_map_mmio
    mov     rdi, rbx
    mov     rsi, r15
    call    plat_map_wc
    TRACE   "memory BAR write-combining (0 = yes)", rax
    jmp     .start
.nomem_bar:
    xor     ebx, ebx                    ; no size: no LLQ
.start:
    mov     rdi, r13
    mov     rsi, rbx
    mov     rdx, r12
    call    ena_start
    test    rax, rax
    jz      .ret
    mov     eax, 2
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Admin queue. A command is 64 bytes, a completion 64 bytes: header
; {u8 id, u8, u8 opcode, u8 flags} / {u8 id, u8, u8 status, u8 flags, ...}.
; Bit 0 of each flags byte is the phase bit that marks a slot as written.
;
; ena_cmd_new() -> rax = next command slot, zeroed after the header, id set.
; rbx = g_ena in all of these. Clobbers rcx, rdx.
; ----------------------------------------------------------------------------
ena_cmd_new:
    mov     rcx, [rbx + E_AQ_PROD]
    mov     rdx, rcx
    and     edx, AQ_COUNT - 1
    shl     rdx, 6
    mov     rax, [rbx + E_AQ]
    add     rax, rdx
    mov     [rax], cl                   ; command id = producer count
    mov     byte [rax + 1], 0
    mov     byte [rax + 2], 0
    mov     dword [rax + 4], 0
    xor     edx, edx
    mov     [rax + 8], rdx
    mov     [rax + 16], rdx
    mov     [rax + 24], rdx
    mov     [rax + 32], rdx
    mov     [rax + 40], rdx
    mov     [rax + 48], rdx
    mov     [rax + 56], rdx
    inc     rcx
    mov     [rbx + E_AQ_PROD], rcx
    ret

; ena_cmd_run(rdi = command) -> rax = completion, or 0 (reason printed)
ena_cmd_run:
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     rax, [rbx + E_ACQ_CONS]
    and     eax, AQ_COUNT - 1
    shl     rax, 6
    mov     r13, [rbx + E_ACQ]
    add     r13, rax                    ; where the answer will appear
    xor     byte [r12 + 3], D_PHASE     ; hand the slot to the device
    cmp     qword [rel g_nic_trace], 0
    je      .db
    lea     rdi, [rel s_d_cmd]
    mov     rsi, r12
    call    ena_dump
.db:
    mov     edi, R_AQ_DB
    mov     esi, [rbx + E_AQ_PROD]
    call    ena_wr32
    call    plat_clock_ns
    mov     r14, ADMIN_WAIT_NS
    add     r14, rax
.wait:
    movzx   eax, byte [r13 + 3]
    xor     rax, [rbx + E_ACQ_PHASE]
    test    eax, 1
    jz      .got
    pause
    call    plat_clock_ns
    cmp     rax, r14
    jb      .wait
    mov     edi, R_DEV_STS
    call    ena_rd32
    mov     esi, eax
    lea     rdi, [rel s_admin_to]
    call    ena_say
    xor     eax, eax
    jmp     .ret
.got:
    mov     rax, [rbx + E_ACQ_CONS]
    inc     rax
    mov     [rbx + E_ACQ_CONS], rax
    test    eax, AQ_COUNT - 1
    jnz     .traced
    xor     qword [rbx + E_ACQ_PHASE], 1
.traced:
    cmp     qword [rel g_nic_trace], 0
    je      .check
    lea     rdi, [rel s_d_rsp]
    mov     rsi, r13
    call    ena_dump
.check:
    mov     al, [r13]
    cmp     al, [r12]
    jne     .bad
    cmp     byte [r13 + 2], 0
    jne     .bad
    mov     rax, r13
    jmp     .ret
.bad:
    movzx   esi, byte [r13 + 2]         ; status: 1 no resources, 2 bad opcode,
    lea     rdi, [rel s_admin_bad]      ; 3 unsupported opcode, 4 malformed, 5 illegal
    call    ena_say                     ; parameter, 6 unknown, 7 busy
    cmp     qword [rel g_nic_trace], 0
    jne     .zero                       ; (already dumped when tracing)
    lea     rdi, [rel s_d_cmd]
    mov     rsi, r12
    call    ena_dump
    lea     rdi, [rel s_d_rsp]
    mov     rsi, r13
    call    ena_dump
.zero:
    xor     eax, eax
.ret:
    pop     r14
    pop     r13
    pop     r12
    ret

; ena_dump(rdi = label, rsi = 64 bytes): "ena: label" and the bytes in hex,
; 32 per line, in memory order
ena_dump:
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    lea     rdi, [rel s_ena]
    call    kputs
    mov     rdi, r12
    call    kputs
    xor     r14d, r14d
.l: test    r14d, 31
    jnz     .b
    lea     rdi, [rel s_nl_indent]
    call    kputs
.b: movzx   r12d, byte [r13 + r14]
    mov     edi, r12d
    shr     edi, 4
    call    .hex
    mov     edi, r12d
    and     edi, 15
    call    .hex
    inc     r14d
    cmp     r14d, 64
    jb      .l
    lea     rdi, [rel s_nl]
    call    kputs
    pop     r14
    pop     r13
    pop     r12
    ret
.hex:                                   ; (stack: one return address deeper)
    lea     eax, [rdi + '0']
    cmp     edi, 10
    jb      .hc
    lea     eax, [rdi + 'a' - 10]
.hc:
    mov     edi, eax
    sub     rsp, 8
    call    kputc
    add     rsp, 8
    ret

; ena_wait_reset(edi = wanted value of the reset-in-progress bit) -> rax = 0,
; or 1 after RESET_WAIT_NS
ena_wait_reset:
    push    r12
    push    r13
    sub     rsp, 8
    mov     r12d, edi
    call    plat_clock_ns
    mov     r13, RESET_WAIT_NS
    add     r13, rax
.l: mov     edi, R_DEV_STS
    call    ena_rd32
    and     eax, STS_RESET_IN_PROGRESS
    cmp     eax, r12d
    je      .ok
    pause
    call    plat_clock_ns
    cmp     rax, r13
    jb      .l
    mov     eax, 1
    jmp     .ret
.ok:
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r13
    pop     r12
    ret

; ena_page(rdi = bytes) -> rax = zeroed, page-aligned block or 0
%define ena_page plat_alloc

; ----------------------------------------------------------------------------
; ena_start(rdi = register BAR, rsi = memory BAR or 0, rdx = PCI bus/dev/fn)
;   -> rax = 0 when the card can send and receive, 1 otherwise (reason printed)
;
; rbx = g_ena, r13 = memory BAR; locals: [rsp] bus/dev/fn, [rsp + 8] TX rung,
; [rsp + 16] LLQ configured / in use
; ----------------------------------------------------------------------------
%define L_BDF           0
%define L_RUNG          8
%define L_LLQ           16
ena_start:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    lea     rbx, [rel g_ena]
    mov     r12, rdi
    mov     r13, rsi
    mov     [rsp + L_BDF], rdx
    mov     rdi, rbx
    xor     esi, esi
    mov     edx, E_SIZE
    call    k_memset
    mov     [rel g_ena_regs], r12
    mov     [rel g_ena_mem], r13
    mov     edi, R_VERSION
    call    ena_rd32
    TRACE   "version register", rax
    mov     edi, R_CTRL_VERSION
    call    ena_rd32
    TRACE   "controller version", rax
    mov     edi, R_CAPS
    call    ena_rd32
    TRACE   "capabilities", rax
    mov     edi, R_DEV_STS
    call    ena_rd32
    TRACE   "device status", rax

    ; ---- reset: set the bit, wait for "in progress", clear, wait for done ----
    mov     edi, R_DEV_CTL
    mov     esi, 1
    call    ena_wr32
    mov     edi, STS_RESET_IN_PROGRESS
    call    ena_wait_reset
    test    rax, rax
    jz      .reset1
    mov     edi, R_DEV_STS
    call    ena_rd32
    FAIL    "FAILED: reset did not start, device status", rax
.reset1:
    mov     edi, R_DEV_CTL
    xor     esi, esi
    call    ena_wr32
    xor     edi, edi
    call    ena_wait_reset
    test    rax, rax
    jz      .reset2
    mov     edi, R_DEV_STS
    call    ena_rd32
    FAIL    "FAILED: reset did not finish, device status", rax
.reset2:
    mov     edi, R_DEV_STS
    call    ena_rd32
    TRACE   "reset done, device status", rax

    ; ---- admin queues ----
    mov     edi, 4096
    call    ena_page
    test    rax, rax
    jz      .nomem
    mov     [rbx + E_ACQ], rax
    mov     r14, rax
    mov     edi, 4096
    call    ena_page
    test    rax, rax
    jz      .nomem
    mov     [rbx + E_AQ], rax
    mov     r15, rax
    mov     qword [rbx + E_ACQ_PHASE], 1
    mov     edi, R_ACQ_BASE_LO
    mov     esi, r14d
    call    ena_wr32
    mov     edi, R_ACQ_BASE_HI
    mov     rsi, r14
    shr     rsi, 32
    call    ena_wr32
    mov     edi, R_ACQ_CAPS
    mov     esi, (64 << 16) | AQ_COUNT
    call    ena_wr32
    mov     edi, R_AQ_BASE_LO
    mov     esi, r15d
    call    ena_wr32
    mov     edi, R_AQ_BASE_HI
    mov     rsi, r15
    shr     rsi, 32
    call    ena_wr32
    mov     edi, R_AQ_CAPS
    mov     esi, (64 << 16) | AQ_COUNT
    call    ena_wr32
    mov     edi, R_INTR_MASK            ; admin completions are polled
    mov     esi, 1
    call    ena_wr32
    TRACE   "admin queue", r15
    TRACE   "admin completion queue", r14

    ; ---- async event queue: present, every group disabled ----
    mov     edi, 4096
    call    ena_page
    test    rax, rax
    jz      .nomem
    mov     r14, rax
    mov     edi, R_AENQ_BASE_LO
    mov     esi, r14d
    call    ena_wr32
    mov     edi, R_AENQ_BASE_HI
    mov     rsi, r14
    shr     rsi, 32
    call    ena_wr32
    mov     edi, R_AENQ_CAPS
    mov     esi, (64 << 16) | AQ_COUNT
    call    ena_wr32
    call    ena_cmd_new                 ; SET_FEATURE AENQ_CONFIG, enabled groups = 0
    mov     byte [rax + 2], OP_SET_FEATURE
    mov     byte [rax + 17], FEAT_AENQ_CONFIG
    mov     rdi, rax
    call    ena_cmd_run
    test    rax, rax
    jnz     .host_info
    FAIL    "FAILED: disabling async events", 0

    ; ---- host info ([admin] ena_admin_host_info) ----
.host_info:
    mov     edi, 4096
    call    ena_page
    test    rax, rax
    jz      .nomem
    mov     r14, rax
    mov     dword [r14 + 0], OS_TYPE    ; os_type
    lea     rdi, [r14 + 4]              ; os_dist_str[128]
    lea     rsi, [rel s_host_name]
    mov     edx, 16
    call    k_memcpy
    mov     dword [r14 + 172], DRIVER_VERSION
    mov     word [r14 + 184], SPEC_2_0
    mov     rax, [rsp + L_BDF]
    mov     [r14 + 186], ax             ; bdf
    call    plat_ncpus
    mov     [r14 + 188], ax             ; num_cpus
    call    ena_cmd_new                 ; SET_FEATURE HOST_ATTR_CONFIG
    mov     byte [rax + 2], OP_SET_FEATURE
    mov     byte [rax + 17], FEAT_HOST_ATTR
    mov     [rax + 20], r14             ; os_info_ba
    mov     rdi, rax
    call    ena_cmd_run
    test    rax, rax
    jnz     .attrs
    FAIL    "FAILED: host attributes", 0

    ; ---- device attributes: MAC, feature bits ----
.attrs:
    call    ena_cmd_new
    mov     byte [rax + 2], OP_GET_FEATURE
    mov     byte [rax + 17], FEAT_DEVICE_ATTRIBUTES
    mov     rdi, rax
    call    ena_cmd_run
    test    rax, rax
    jnz     .attrs_got
    FAIL    "FAILED: device attributes", 0
.attrs_got:
    mov     r14, rax
    mov     eax, [r14 + 16]             ; supported_features
    mov     [rbx + E_FEATURES], rax
    mov     eax, [r14 + 32]             ; mac_addr
    mov     [rel ena_mac], eax
    mov     ax, [r14 + 36]
    mov     [rel ena_mac + 4], ax
    TRACE   "supported features", [rbx + E_FEATURES]
    mov     eax, [r14 + 40]
    TRACE   "maximum MTU", rax
    mov     eax, [r14 + 12]
    TRACE   "device version", rax

    ; ---- queue limits: asked for and printed, not acted on (the ladder
    ; below finds a size that works). MAX_QUEUES_EXT needs feature_version 1
    ; in the command; older devices have MAX_QUEUES_NUM.
    call    ena_cmd_new
    mov     byte [rax + 2], OP_GET_FEATURE
    mov     byte [rax + 17], FEAT_MAX_QUEUES_NUM
    bt      qword [rbx + E_FEATURES], FEAT_MAX_QUEUES_EXT
    jnc     .limits
    mov     byte [rax + 17], FEAT_MAX_QUEUES_EXT
    mov     byte [rax + 18], 1          ; feature_version
.limits:
    mov     rdi, rax
    call    ena_cmd_run
    test    rax, rax
    jz      .llq
    mov     r14, rax
    TRACE   "queue limits: TX SQ / TX CQ count (ext layout)", [r14 + 12]
    TRACE   "queue limits: max TX SQ / TX CQ depth (ext layout)", [r14 + 28]
    TRACE   "queue limits: max RX SQ / RX CQ depth (ext layout)", [r14 + 36]

    ; ---- low-latency TX queue, if offered ----
.llq:
    test    r13, r13
    jz      .host
    bt      qword [rbx + E_FEATURES], FEAT_LLQ
    jnc     .host
    call    ena_cmd_new
    mov     byte [rax + 2], OP_GET_FEATURE
    mov     byte [rax + 17], FEAT_LLQ
    mov     rdi, rax
    call    ena_cmd_run
    test    rax, rax
    jz      .host
    mov     r14, rax                    ; ena_admin_feature_llq_desc at +8
    TRACE   "LLQ queues / depth", [r14 + 8]
    TRACE   "LLQ header location / entry size (supported, enabled)", [r14 + 16]
    TRACE   "LLQ descriptors before header / stride (supported, enabled)", [r14 + 24]
    mov     eax, [r14 + 36]
    TRACE   "LLQ acceleration flags, max burst", rax
    cmp     dword [r14 + 8], 0          ; max_llq_num
    je      .host
    test    word [r14 + 16], 1          ; header location: inline
    jz      .host
    test    word [r14 + 20], 1          ; entry size: 128 bytes
    jz      .host
    test    word [r14 + 24], 2          ; descriptors before header: 2
    jz      .host
    movzx   r15d, word [r14 + 28]       ; stride: lowest supported option
    mov     eax, r15d
    neg     eax
    and     r15d, eax
    movzx   ebp, word [r14 + 36]        ; acceleration modes: enable what is supported
    call    ena_cmd_new
    mov     byte [rax + 2], OP_SET_FEATURE
    mov     byte [rax + 17], FEAT_LLQ
    mov     word [rax + 20 + 10], 1     ; header_location_ctrl_enabled = inline
    mov     word [rax + 20 + 14], 1     ; entry_size_ctrl_enabled = 128
    mov     word [rax + 20 + 18], 2     ; desc_num_before_header_enabled = 2
    mov     [rax + 20 + 22], r15w       ; descriptors_stride_ctrl_enabled
    mov     [rax + 20 + 28], bp         ; accel_mode enabled_flags
    mov     rdi, rax
    call    ena_cmd_run
    test    rax, rax
    jz      .host
    mov     qword [rsp + L_LLQ], 1      ; LLQ configured
    jmp     .queues
.host:
    mov     qword [rsp + L_LLQ], 0
.queues:
    TRACE   "TX queue in device memory (LLQ)", [rsp + L_LLQ]

    ; ---- TX queue pair: the ladder ----
    mov     edi, 4096                   ; completion queue: up to 256 entries of 8 bytes
    call    ena_page
    test    rax, rax
    jz      .nomem
    mov     [rbx + E_TX_CQ], rax
    mov     edi, 4096                   ; host-mode descriptors (256 * 16), or the LLQ bounce entry
    call    ena_page
    test    rax, rax
    jz      .nomem
    mov     [rbx + E_TX_SQ], rax
    mov     edi, TX_MAX * BUF_SIZE
    call    ena_page
    test    rax, rax
    jz      .nomem
    mov     [rbx + E_TX_BUFS], rax
    mov     qword [rsp + L_RUNG], 0
.rung:
    cmp     qword [rsp + L_RUNG], 4
    jb      .rung_try
    FAIL    "FAILED: create TX queue: no placement / size was accepted", 0
.rung_try:
    mov     r14d, TX_COUNT              ; rungs 0, 2: 32 entries; 1, 3: 256
    test    qword [rsp + L_RUNG], 1
    jz      .rung_llq
    mov     r14d, TX_MAX
.rung_llq:
    mov     r15, [rsp + L_RUNG]         ; rungs 0, 1: LLQ; 2, 3: host memory
    shr     r15, 1
    xor     r15, 1                      ; 1 = LLQ
    cmp     qword [rsp + L_LLQ], 0
    jne     .rung_go
    test    r15, r15
    jnz     .rung_next                  ; no LLQ configured: skip its rungs
.rung_go:
    TRACE   "TX queue attempt: LLQ", r15
    TRACE   "TX queue attempt: entries", r14
    mov     edi, 2                      ; entry size in 32-bit words
    mov     rsi, [rbx + E_TX_CQ]
    mov     edx, r14d
    call    ena_create_cq
    test    rax, rax
    jz      .rung_next
    movzx   r12d, word [rax + 8]        ; cq_idx
    movzx   ecx, word [rax + 10]        ; cq_actual_depth
    lea     edx, [rcx - 1]
    mov     [rbx + E_TX_CQ_MASK], rdx
    cmp     ecx, r14d
    cmova   ecx, r14d
    mov     [rbx + E_TX_FILL], rcx
    mov     edi, SQ_TX
    xor     esi, esi                    ; no host address for an LLQ
    mov     edx, POLICY_DEVICE
    test    r15, r15
    jnz     .sq
    mov     rsi, [rbx + E_TX_SQ]
    mov     edx, POLICY_HOST
.sq:
    mov     ecx, r12d
    mov     r8d, r14d
    call    ena_create_sq
    test    rax, rax
    jnz     .tx_made
    call    ena_cmd_new                 ; give the completion queue back
    mov     byte [rax + 2], OP_DESTROY_CQ
    mov     [rax + 4], r12w
    mov     rdi, rax
    call    ena_cmd_run
.rung_next:
    inc     qword [rsp + L_RUNG]
    jmp     .rung
.tx_made:
    mov     ecx, [rax + 12]             ; sq_doorbell_offset
    mov     [rbx + E_TX_DB], rcx
    mov     [rbx + E_TX_N], r14
    mov     [rsp + L_LLQ], r15          ; what is in use
    test    r15, r15
    jz      .tx_ids
    mov     ecx, [rax + 16]             ; llq_descriptors_offset
    add     rcx, r13
    mov     [rbx + E_LLQ], rcx
.tx_ids:
    mov     qword [rbx + E_TX_CQ_PHASE], 1
    mov     qword [rbx + E_TX_SQ_PHASE], 1
    xor     ecx, ecx
.ti:
    mov     [rbx + E_TX_IDS + rcx], cl
    inc     ecx
    cmp     ecx, r14d
    jb      .ti
    TRACE   "TX queue created: entries", r14
    TRACE   "TX queue created: LLQ", [rsp + L_LLQ]

    ; ---- RX completion queue, RX submission queue ----
    mov     edi, 4096                   ; 128 entries of 16 bytes
    call    ena_page
    test    rax, rax
    jz      .nomem
    mov     [rbx + E_RX_CQ], rax
    mov     rsi, rax
    mov     edi, 4
    mov     edx, RX_COUNT
    call    ena_create_cq
    test    rax, rax
    jnz     .rx_cq
    FAIL    "FAILED: create RX completion queue", 0
.rx_cq:
    movzx   r12d, word [rax + 8]
    movzx   ecx, word [rax + 10]
    lea     edx, [rcx - 1]
    mov     [rbx + E_RX_CQ_MASK], rdx
    mov     edx, RX_COUNT
    cmp     ecx, edx
    cmova   ecx, edx
    mov     [rbx + E_RX_FILL], rcx
    mov     qword [rbx + E_RX_CQ_PHASE], 1
    mov     qword [rbx + E_RX_SQ_PHASE], 1
    mov     edi, 4096
    call    ena_page
    test    rax, rax
    jz      .nomem
    mov     [rbx + E_RX_SQ], rax
    mov     rsi, rax
    mov     edi, SQ_RX
    mov     edx, POLICY_HOST
    mov     ecx, r12d
    mov     r8d, RX_COUNT
    call    ena_create_sq
    test    rax, rax
    jnz     .rx_sq
    FAIL    "FAILED: create RX queue", 0
.rx_sq:
    mov     ecx, [rax + 12]
    mov     [rbx + E_RX_DB], rcx
    mov     edi, RX_COUNT * BUF_SIZE
    call    ena_page
    test    rax, rax
    jz      .nomem
    mov     [rbx + E_RX_BUFS], rax
    xor     ecx, ecx
.ri:
    mov     [rbx + E_RX_IDS + rcx * 2], cx
    inc     ecx
    cmp     ecx, RX_COUNT
    jb      .ri
    call    ena_refill
    ; self-check summary, always printed
    lea     rdi, [rel s_up]
    mov     rsi, [rbx + E_FEATURES]
    call    ena_say
    lea     rdi, [rel s_llq]
    mov     rsi, [rsp + L_LLQ]
    call    ena_say
    lea     rdi, [rel s_txn]
    mov     rsi, [rbx + E_TX_N]
    call    ena_say
    mov     edi, R_DEV_STS
    call    ena_rd32
    mov     esi, eax
    lea     rdi, [rel s_sts]
    call    ena_say
    xor     eax, eax
    jmp     .ret
.nomem:
    lea     rdi, [rel s_nomem]
    xor     esi, esi
.fail:
    call    ena_say
    mov     eax, 1
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ena_create_cq(edi = entry size in 32-bit words, rsi = memory, edx = entries)
;   -> rax = completion or 0. [admin] ena_admin_aq_create_cq_cmd:
;   +4 cq_caps_1 (bit 5: interrupt mode), +5 cq_caps_2 (entry size in words),
;   +6 u16 cq_depth, +8 u32 msix_vector, +12 cq_ba
ena_create_cq:
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    mov     r13, rsi
    mov     r14d, edx
    call    ena_cmd_new
    mov     byte [rax + 2], OP_CREATE_CQ
    mov     [rax + 5], r12b
    mov     [rax + 6], r14w
    mov     dword [rax + 8], -1         ; no MSI-X vector
    mov     [rax + 12], r13
    mov     rdi, rax
    call    ena_cmd_run
    pop     r14
    pop     r13
    pop     r12
    ret

; ena_create_sq(edi = direction, rsi = memory or 0, edx = policy, ecx = cq id,
;               r8d = entries) -> rax = completion or 0.
;   [admin] ena_admin_aq_create_sq_cmd: +4 sq_identity, +6 sq_caps_2,
;   +7 sq_caps_3, +8 u16 cq_idx, +10 u16 sq_depth, +12 sq_ba
ena_create_sq:
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     r12d, edi
    mov     r13, rsi
    mov     r14d, edx
    mov     r15d, ecx
    mov     ebp, r8d
    call    ena_cmd_new
    mov     byte [rax + 2], OP_CREATE_SQ
    mov     [rax + 4], r12b
    mov     [rax + 6], r14w
    mov     [rax + 8], r15w
    mov     [rax + 10], bp
    mov     [rax + 12], r13
    mov     rdi, rax
    call    ena_cmd_run
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; ena_refill: hand free receive buffers to the device.
; [io] ena_eth_io_rx_desc: u16 length, u8, u8 ctrl, u16 req_id, u16,
; u32 buff_addr_lo, u16 buff_addr_hi, u16. rbx = g_ena.
; ----------------------------------------------------------------------------
ena_refill:
    xor     r11d, r11d                  ; descriptors written
.l: mov     r8, [rbx + E_RX_PROD]
    mov     rax, r8
    sub     rax, [rbx + E_RX_CONS]
    cmp     rax, [rbx + E_RX_FILL]
    jae     .db
    mov     r9, r8
    and     r9d, RX_COUNT - 1           ; slot
    movzx   ecx, word [rbx + E_RX_IDS + r9 * 2]     ; buffer id
    mov     r10, r9
    shl     r10, 4
    add     r10, [rbx + E_RX_SQ]
    mov     rdx, rcx
    shl     rdx, 11
    add     rdx, [rbx + E_RX_BUFS]
    mov     word [r10 + 0], BUF_SIZE
    mov     byte [r10 + 2], 0
    mov     [r10 + 4], cx
    mov     word [r10 + 6], 0
    mov     [r10 + 8], edx
    shr     rdx, 32
    mov     [r10 + 12], edx
    mov     rax, [rbx + E_RX_SQ_PHASE]
    or      eax, D_FIRST | D_LAST | D_CPL
    mov     [r10 + 3], al               ; flag byte last
    inc     r8
    mov     [rbx + E_RX_PROD], r8
    test    r8d, RX_COUNT - 1
    jnz     .n
    xor     qword [rbx + E_RX_SQ_PHASE], 1
.n: inc     r11d
    jmp     .l
.db:
    test    r11d, r11d
    jz      .r
    sub     rsp, 8
    mov     rdi, [rbx + E_RX_DB]
    mov     rsi, [rbx + E_RX_PROD]
    call    ena_wr32
    add     rsp, 8
.r: ret

; ----------------------------------------------------------------------------
; ena_rx(rdi = buffer) -> rax = frame length, 0 if none.
; [io] ena_eth_io_rx_cdesc_base: u32 status (bit 24 phase, 26 first, 27 last),
; u16 length, u16 req_id, ... (16 bytes)
; ----------------------------------------------------------------------------
ena_rx:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel g_ena]
    mov     r12, rdi
    xor     r13d, r13d                  ; length
    mov     r8, [rbx + E_RX_CONS]
    cmp     r8, [rbx + E_RX_PROD]
    je      .ret
    mov     r9, [rbx + E_RX_CQ_MASK]
    mov     r10, r8
    and     r10, r9                     ; completion slot
    mov     r11, r10
    shl     r11, 4
    add     r11, [rbx + E_RX_CQ]
    movzx   eax, byte [r11 + 3]
    mov     edx, eax
    xor     rdx, [rbx + E_RX_CQ_PHASE]
    test    edx, 1
    jnz     .ret                        ; not written yet
    inc     r8
    mov     [rbx + E_RX_CONS], r8
    test    r8, r9
    jnz     .id
    xor     qword [rbx + E_RX_CQ_PHASE], 1
.id:
    movzx   ecx, word [r11 + 6]         ; buffer id
    and     ecx, RX_COUNT - 1
    and     r10d, RX_COUNT - 1
    mov     [rbx + E_RX_IDS + r10 * 2], cx  ; the id is free again
    movzx   r13d, word [r11 + 4]        ; length
    and     eax, D_FIRST | D_LAST       ; a frame in one buffer only
    cmp     eax, D_FIRST | D_LAST
    jne     .drop
    cmp     r13d, BUF_SIZE
    ja      .drop
    mov     rdi, r12
    mov     rsi, rcx
    shl     rsi, 11
    add     rsi, [rbx + E_RX_BUFS]
    mov     rdx, r13
    call    k_memcpy
    jmp     .refill
.drop:
    xor     r13d, r13d                  ; split or oversized: dropped
.refill:
    call    ena_refill
.ret:
    mov     rax, r13
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; ena_tx(rdi = frame, rsi = length) -> rax = 0 queued, 1 dropped (queue full).
; [io] ena_eth_io_tx_desc: u32 len_ctrl (15:0 length, 24 phase, 26 first,
; 27 last, 28 completion wanted), u32 meta_ctrl (4 DF, 31:22 request id),
; u32 buff_addr_lo, u32 (15:0 buff_addr_hi, 31:24 header_length).
; Host mode: one descriptor. LLQ: a 128-byte entry {meta descriptor,
; descriptor, first 96 bytes of the frame} written to device memory; the
; descriptor covers what is left of the frame.
;
; rbx = g_ena, r12 = frame, r13 = length, r14 = producer count, r15 = slot,
; rbp = buffer id; locals: [rsp] buffer, [rsp + 8] phase
; ----------------------------------------------------------------------------
ena_tx:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    lea     rbx, [rel g_ena]
    mov     r12, rdi
    mov     r13, rsi
    cmp     r13, BUF_SIZE
    ja      .drop
    call    ena_tx_done
    mov     r14, [rbx + E_TX_PROD]
    mov     rax, r14
    sub     rax, [rbx + E_TX_CONS]
    cmp     rax, [rbx + E_TX_FILL]
    jae     .drop
    mov     r15, [rbx + E_TX_N]
    dec     r15
    and     r15, r14                    ; slot
    movzx   ebp, byte [rbx + E_TX_IDS + r15]    ; buffer id
    mov     rdi, rbp
    shl     rdi, 11
    add     rdi, [rbx + E_TX_BUFS]
    mov     [rsp], rdi
    mov     rsi, r12
    mov     rdx, r13
    call    k_memcpy
    mov     rax, [rbx + E_TX_SQ_PHASE]
    mov     [rsp + 8], rax
    cmp     qword [rbx + E_LLQ], 0
    jne     .llq
    mov     rdi, r15                    ; host memory: descriptor in the ring
    shl     rdi, 4
    add     rdi, [rbx + E_TX_SQ]
    mov     rsi, [rsp]
    mov     rdx, r13
    mov     ecx, D_FIRST | D_LAST | D_CPL
    or      ecx, [rsp + 8]
    mov     r8d, ebp
    xor     r9d, r9d
    call    ena_tx_desc
    jmp     .ring
.llq:
    mov     r12, [rbx + E_TX_SQ]        ; the entry is built here, then copied out
    xor     eax, eax
    mov     [r12], rax                  ; meta descriptor: no information
    mov     [r12 + 8], rax
    mov     byte [r12 + 2], D_META
    mov     eax, D_FIRST
    or      eax, [rsp + 8]
    mov     [r12 + 3], al
    mov     eax, LLQ_INLINE
    cmp     r13, rax
    cmovb   rax, r13
    mov     [rsp + 16], rax             ; bytes carried in the entry
    lea     rdi, [r12 + 32]
    mov     rsi, [rsp]
    mov     rdx, rax
    call    k_memcpy
    lea     rdi, [r12 + 16]
    mov     rsi, [rsp]
    add     rsi, [rsp + 16]
    mov     rdx, r13
    sub     rdx, [rsp + 16]
    mov     ecx, D_LAST | D_CPL
    or      ecx, [rsp + 8]
    mov     r8d, ebp
    mov     r9, [rsp + 16]
    call    ena_tx_desc
    mov     rdi, r15                    ; entry in device memory
    shl     rdi, 7
    add     rdi, [rbx + E_LLQ]
    mov     rsi, r12
    call    ena_llq_put
.ring:
    inc     r14
    mov     [rbx + E_TX_PROD], r14
    mov     rax, [rbx + E_TX_N]
    dec     rax
    test    r14, rax
    jnz     .db
    xor     qword [rbx + E_TX_SQ_PHASE], 1
.db:
    mov     rdi, [rbx + E_TX_DB]
    mov     rsi, r14
    call    ena_wr32
    xor     eax, eax
    jmp     .ret
.drop:
    mov     eax, 1
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ena_tx_desc(rdi = descriptor, rsi = data address, rdx = length, ecx = flag
; byte, r8d = request id, r9d = header_length). The flag byte is written last.
ena_tx_desc:
    mov     [rdi + 0], dx
    mov     byte [rdi + 2], 0
    mov     eax, r8d
    shl     eax, 22                     ; req_id_lo
    or      eax, 1 << 4                 ; DF, as the stack sets it in every IPv4 header
    mov     [rdi + 4], eax
    mov     [rdi + 8], esi
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0xFFFF
    shl     r9d, 24
    or      eax, r9d
    mov     [rdi + 12], eax
    mov     [rdi + 3], cl
    ret

; ena_tx_done: collect TX completions ([io] ena_eth_io_tx_cdesc: u16 req_id,
; u8 status, u8 flags (bit 0 phase), u16 sub_qid, u16 sq_head_idx).
; rbx = g_ena. Clobbers rax, rcx, rdx, r8-r11.
ena_tx_done:
.l: mov     r8, [rbx + E_TX_CONS]
    cmp     r8, [rbx + E_TX_PROD]
    je      .r
    mov     r9, [rbx + E_TX_CQ_MASK]
    mov     r10, r8
    and     r10, r9
    mov     r11, r10
    shl     r11, 3
    add     r11, [rbx + E_TX_CQ]
    movzx   eax, byte [r11 + 3]
    xor     rax, [rbx + E_TX_CQ_PHASE]
    test    eax, 1
    jnz     .r
    inc     r8
    mov     [rbx + E_TX_CONS], r8
    test    r8, r9
    jnz     .id
    xor     qword [rbx + E_TX_CQ_PHASE], 1
.id:
    movzx   eax, word [r11]             ; request id = buffer id
    mov     rcx, [rbx + E_TX_N]
    dec     rcx
    and     eax, ecx
    and     r10, rcx
    mov     [rbx + E_TX_IDS + r10], al
    jmp     .l
.r: ret

section .rodata
align 2
ena_ids:        dw 0xEC20, 0xEC21, 0    ; ENA VF, ENA VF with LLQ
s_ena:          db "ena: ", 0
s_sp:           db " ", 0
s_nl:           db 10, 0
s_found:        db "PCI function (bus/dev/fn)", 0
s_regs:         db "register BAR", 0
s_mem:          db "memory BAR (LLQ)", 0
s_nobar:        db "FAILED: no register BAR and no bridge window to place it in", 0
s_admin_to:     db "FAILED: admin command timed out, device status", 0
s_admin_bad:    db "admin command refused, status", 0
s_nomem:        db "FAILED: out of memory", 0
s_up:           db "up, link assumed up (no link query without events), features", 0
s_llq:          db "TX in device memory (LLQ)", 0
s_txn:          db "TX ring entries", 0
s_d_cmd:        db "admin command", 0
s_d_rsp:        db "admin completion", 0
s_nl_indent:    db 10, "  ", 0
s_sts:          db "device status", 0
s_host_name:    db "llm.asm", 0, 0, 0, 0, 0, 0, 0, 0, 0

section .bss
alignb 16
ena_mac:        resb 8
g_ena:          resb E_SIZE
