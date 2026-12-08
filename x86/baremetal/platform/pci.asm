; ============================================================================
; pci.asm -- PCI configuration space through ECAM (the ACPI MCFG table),
; the first segment only. A function's configuration space is a 4 KiB page
; of the ECAM window, so a function is named by the address of that page.
; The window lies in the PCI hole below 4 GiB on q35 (0xE0000000) and is
; mapped uncacheable by mmu.asm; plat_map_mmio covers one placed higher.
; The counterpart of aarch64/baremetal/platform/pci.s, with its BAR placement
; (pci_bar_fix): the firmware of an EC2 x86 instance, like Graviton's, leaves
; the ENA function's BARs at 0 behind a bridge whose windows it did set.
; A machine without an MCFG table (the i440FX-style machine of Google Cloud's
; x86 VMs, for one) has configuration through ports 0xCF8 / 0xCFC only. Then
; bus 0 is read through the ports into pages of RAM laid out as an ECAM
; window (pci_shadow), so a function is still named by the address of its
; page and read the same way; pci_enable and pci_enable_io write the command
; register through the ports as well. Writes elsewhere (the BAR placement of
; pci_bar_fix and pci_bar_size, for ENA, which comes with an MCFG table) reach
; only the copy.
; ============================================================================

%include "bm.inc"

extern acpi_find, plat_map_mmio, plat_alloc, kputs, kputu, kputx

section .text
global pci_find, pci_bar, pci_bar_size, pci_bar_fix, pci_enable, pci_enable_io, pci_bar_io
global pci_bdf, pci_dump

; pci_ecam() -> rax = ECAM base, or 0. Clobbers rcx, rdx, rsi, rdi, r8, r9.
pci_ecam:
    mov     rax, [rel g_pci_ecam]
    test    rax, rax
    jnz     .r
    mov     edi, 'MCFG'
    call    acpi_find
    test    rax, rax
    jz      pci_shadow
    cmp     dword [rax + 4], 60
    jb      .none
    movzx   ecx, byte [rax + 54]        ; first bus
    movzx   edx, byte [rax + 55]        ; last bus
    mov     r8, [rax + 44]              ; base of segment 0
    ; more entries with the same base and segment widen the bus range: an
    ; EC2 x86 instance splits segment 0 in two (buses 1-0x23, 0x24-0x2a, the
    ; ENA function on bus 0x27)
    mov     r9d, [rax + 4]
    add     r9, rax                     ; end of the table
    lea     rsi, [rax + 60]
.more:
    lea     rdi, [rsi + 16]
    cmp     rdi, r9
    ja      .ranged
    cmp     [rsi], r8                   ; same base
    jne     .next
    cmp     word [rsi + 8], 0           ; segment 0
    jne     .next
    movzx   edi, byte [rsi + 10]
    cmp     edi, ecx
    cmovb   ecx, edi
    movzx   edi, byte [rsi + 11]
    cmp     edi, edx
    cmova   edx, edi
.next:
    add     rsi, 16
    jmp     .more
.ranged:
    mov     rax, r8
    mov     [rel g_pci_bus0], rcx
    mov     [rel g_pci_busn], rdx
    mov     [rel g_pci_ecam], rax
    push    rax
    sub     rdx, rcx
    inc     rdx
    shl     rdx, 20                     ; 1 MiB per bus
    mov     rsi, rdx
    shl     rcx, 20
    lea     rdi, [rax + rcx]
    call    plat_map_mmio
    pop     rax
    lea     rcx, [rel g_pci_bus0]
    mov     rcx, [rcx]
    shl     rcx, 20
    add     rax, rcx                    ; first bus's page
    mov     [rel g_pci_ecam], rax
.r: ret
.none:
    xor     eax, eax
    ret

; pci_shadow() -> rax = the first page of a copy of bus 0's configuration
; spaces read through ports 0xCF8 / 0xCFC (256 functions, 256 bytes each in
; a 4 KiB page; absent functions read all ones), or 0 if nothing answers
; there (no host bridge at 0:0.0) or there is no memory for it. Once.
pci_shadow:
    cmp     qword [rel g_pci_tried], 0
    jne     .none
    mov     qword [rel g_pci_tried], 1
    mov     eax, 0x80000000
    mov     edx, 0xCF8
    out     dx, eax
    mov     edx, 0xCFC
    in      eax, dx
    cmp     ax, 0xFFFF
    je      .none
    push    rbx
    mov     edi, 256 * 4096
    call    plat_alloc
    test    rax, rax
    jz      .nomem
    mov     rbx, rax
    xor     esi, esi                    ; devfn << 8 | register
.d: mov     eax, esi
    or      eax, 0x80000000
    mov     edx, 0xCF8
    out     dx, eax
    mov     edx, 0xCFC
    in      eax, dx
    mov     ecx, esi
    shr     ecx, 8
    shl     rcx, 12                     ; the function's page
    movzx   edx, sil
    add     rcx, rdx
    mov     [rbx + rcx], eax
    add     esi, 4
    cmp     esi, 0x10000
    jb      .d
    mov     qword [rel g_pci_bus0], 0
    mov     qword [rel g_pci_busn], 0
    mov     qword [rel g_pci_ports], 1
    mov     [rel g_pci_ecam], rbx
    mov     rax, rbx
    pop     rbx
    ret
.nomem:
    pop     rbx
.none:
    xor     eax, eax
    ret

; pci_cmd_out(rdi = function's page): the command register of the copy
; written to the function through the ports (no MCFG). Clobbers rax, rdx.
pci_cmd_out:
    cmp     qword [rel g_pci_ports], 0
    je      .r
    mov     rax, rdi
    sub     rax, [rel g_pci_ecam]
    shr     rax, 12                     ; devfn on bus 0
    shl     eax, 8
    or      eax, 0x80000004
    mov     edx, 0xCF8
    out     dx, eax
    mov     ax, [rdi + 4]
    mov     edx, 0xCFC
    out     dx, ax
.r: ret

; pci_next(rdi = function's page, or 0 to start) -> rax = the next function
; that exists, or 0. Skips functions 1..7 of single-function devices.
pci_next:
    push    rbx
    mov     rbx, rdi
    call    pci_ecam
    test    rax, rax
    jz      .r
    mov     r9, rax
    mov     r11, [rel g_pci_busn]
    sub     r11, [rel g_pci_bus0]
    inc     r11
    shl     r11, 8                      ; functions in the window
    xor     r10d, r10d                  ; function index (bus << 8 | devfn)
    test    rbx, rbx
    jz      .look
    mov     r10, rbx
    sub     r10, r9
    shr     r10, 12
    test    r10d, 7
    jnz     .inc
    test    byte [rbx + 0x0E], 0x80     ; multi-function
    jnz     .inc
    add     r10, 7
.inc:
    inc     r10
.look:
    cmp     r10, r11
    jae     .none
    mov     rax, r10
    shl     rax, 12
    add     rax, r9
    cmp     word [rax], 0xFFFF
    jne     .r
    test    r10d, 7                     ; no function 0: no device
    jnz     .inc
    add     r10, 7
    jmp     .inc
.none:
    xor     eax, eax
.r: pop     rbx
    ret

; pci_find(edi = vendor, rsi = 0-terminated list of 16-bit device ids) ->
; rax = function's page, or 0
pci_find:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    mov     r13, rsi
    xor     ebx, ebx
.next:
    mov     rdi, rbx
    call    pci_next
    test    rax, rax
    jz      .r
    mov     rbx, rax
    movzx   ecx, word [rax]
    cmp     ecx, r12d
    jne     .next
    movzx   ecx, word [rax + 2]
    mov     rdx, r13
.id:
    movzx   r8d, word [rdx]
    test    r8d, r8d
    jz      .next
    cmp     r8d, ecx
    je      .r
    add     rdx, 2
    jmp     .id
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; pci_bdf(rdi = function's page) -> rax = bus << 8 | device << 3 | function
pci_bdf:
    mov     rax, rdi
    sub     rax, [rel g_pci_ecam]
    shr     rax, 12
    mov     rcx, [rel g_pci_bus0]
    shl     rcx, 8
    add     rax, rcx
    ret

; pci_bar(rdi = function's page, esi = BAR index) -> rax = memory address the
; BAR holds (0 for an I/O BAR or an unassigned one). 64-bit BARs read whole.
pci_bar:
    lea     rcx, [rdi + 0x10 + rsi * 4]
    mov     edx, [rcx]
    xor     eax, eax
    test    edx, 1                      ; I/O space
    jnz     .r
    mov     eax, edx
    and     eax, 0xFFFFFFF0
    and     edx, 6
    cmp     edx, 4                      ; 64-bit
    jne     .r
    mov     edx, [rcx + 4]
    shl     rdx, 32
    or      rax, rdx
.r: ret

; pci_bar_size(rdi = function's page, esi = BAR index) -> rax = bytes the
; BAR decodes (0 for an I/O BAR or none). Memory decoding is off while the
; BAR is probed with all ones, then the BAR and the command register are put
; back. 64-bit BARs sized whole.
pci_bar_size:
    push    rbx
    push    r12
    lea     rbx, [rdi + 0x10 + rsi * 4]
    movzx   r12d, word [rdi + 4]
    mov     ecx, [rbx]
    xor     eax, eax
    test    ecx, 1                      ; I/O space
    jnz     .r
    mov     r8d, ecx                    ; original low half
    mov     edx, ecx
    and     edx, 6
    xor     r9d, r9d                    ; original high half
    mov     r10d, 0xFFFFFFFF            ; probed high half (32-bit BAR: all ones)
    mov     ax, r12w
    and     ax, ~2
    mov     [rdi + 4], ax               ; memory decoding off
    cmp     edx, 4
    jne     .lo
    mov     r9d, [rbx + 4]
    mov     dword [rbx + 4], 0xFFFFFFFF
    mov     r10d, [rbx + 4]
    mov     [rbx + 4], r9d
.lo:
    mov     dword [rbx], 0xFFFFFFFF
    mov     eax, [rbx]
    mov     [rbx], r8d
    mov     [rdi + 4], r12w             ; command register back
    and     eax, 0xFFFFFFF0
    cmp     edx, 4
    je      .wide
    test    eax, eax                    ; 32-bit BAR with nothing behind it
    jz      .r
.wide:
    shl     r10, 32
    or      rax, r10
    test    rax, rax
    jz      .r
    neg     rax                         ; size = ~mask + 1
.r: pop     r12
    pop     rbx
    ret

; pci_bridge_of(rdi = function's page) -> rax = the PCI-PCI bridge whose
; secondary bus the function sits on, or 0 (a root bus)
pci_bridge_of:
    push    rbx
    push    r12
    sub     rsp, 8
    call    pci_bdf
    shr     rax, 8
    mov     r12, rax                    ; our bus
    xor     ebx, ebx
.l: mov     rdi, rbx
    call    pci_next
    test    rax, rax
    jz      .r
    mov     rbx, rax
    mov     cl, [rax + 0x0E]
    and     cl, 0x7F
    cmp     cl, 1                       ; header type 1: bridge
    jne     .l
    movzx   ecx, byte [rax + 0x19]      ; secondary bus
    cmp     rcx, r12
    jne     .l
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; pci_bar_fix(rdi = function's page, esi = BAR index, edx = 1 for the
; bridge's prefetchable window, 0 for its memory window) -> rax = the BAR's
; address. A BAR the firmware left at 0 is set to the start of the parent
; bridge's window (the function must be alone behind that bridge, as an ENA
; function is), as on ARM. 0 if that cannot be done.
pci_bar_fix:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12d, esi
    mov     r13d, edx
    call    pci_bar
    test    rax, rax
    jnz     .r
    lea     r14, [rbx + 0x10 + r12 * 4] ; the BAR
    mov     r15d, [r14]                 ; its type bits
    test    r15d, 1
    jnz     .zero
    mov     dword [r14], 0xFFFFFFFF     ; implemented at all?
    mov     eax, [r14]
    mov     [r14], r15d
    and     eax, 0xFFFFFFF0
    jz      .zero
    mov     rdi, rbx
    call    pci_bridge_of
    test    rax, rax
    jz      .zero
    or      word [rax + 4], 6           ; bridge: memory + bus master
    test    r13d, r13d
    jnz     .pref
    movzx   ecx, word [rax + 0x20]      ; memory base
    and     ecx, 0xFFF0
    shl     rcx, 16
    jmp     .set
.pref:
    movzx   edx, word [rax + 0x24]      ; prefetchable base
    mov     ecx, edx
    and     ecx, 0xFFF0
    shl     rcx, 16
    and     edx, 0xF
    cmp     edx, 1                      ; 64-bit window
    jne     .set
    mov     edx, [rax + 0x28]
    shl     rdx, 32
    or      rcx, rdx
.set:
    test    rcx, rcx
    jz      .zero
    mov     [r14], ecx
    mov     eax, r15d
    and     eax, 6
    cmp     eax, 4                      ; 64-bit BAR
    jne     .done
    mov     rax, rcx
    shr     rax, 32
    mov     [r14 + 4], eax
.done:
    mov     rax, rcx
    jmp     .r
.zero:
    xor     eax, eax
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pci_enable(rdi = function's page): memory space, bus master, no INTx
pci_enable:
    or      word [rdi + 4], 0x406
    jmp     pci_cmd_out

; pci_enable_io(rdi = function's page): I/O space decoding on as well
pci_enable_io:
    or      word [rdi + 4], 0x407
    jmp     pci_cmd_out

; pci_bar_io(rdi = function's page, esi = BAR index) -> rax = the I/O port
; base an I/O BAR holds, or 0
pci_bar_io:
    mov     eax, [rdi + 0x10 + rsi * 4]
    test    eax, 1
    jz      .no
    and     eax, 0xFFFC
    ret
.no:
    xor     eax, eax
    ret

; pci_dump(): every function on the console (trace=1)
pci_dump:
    push    rbx
    call    pci_ecam
    test    rax, rax
    jnz     .have
    KPUTS   `pci: no MCFG table and nothing at ports 0xCF8 / 0xCFC: no configuration access\n`
    jmp     .r
.have:
    cmp     qword [rel g_pci_ports], 0
    je      .ecam
    KPUTS   "pci: no MCFG table; bus 0 through ports 0xCF8 / 0xCFC, copied to "
    jmp     .at
.ecam:
    KPUTS   "pci: ecam "
.at:
    mov     rdi, [rel g_pci_ecam]
    call    kputx
    KPUTS   " buses "
    mov     rdi, [rel g_pci_bus0]
    call    kputu
    KPUTS   "-"
    mov     rdi, [rel g_pci_busn]
    call    kputu
    KPUTS   `\n`
    xor     ebx, ebx
.l: mov     rdi, rbx
    call    pci_next
    test    rax, rax
    jz      .r
    mov     rbx, rax
    KPUTS   "pci: "
    mov     rdi, rbx
    call    pci_bdf
    mov     rdi, rax
    call    kputu
    KPUTS   " id "
    mov     edi, [rbx]
    call    kputx
    KPUTS   " class "
    mov     edi, [rbx + 8]
    call    kputx
    KPUTS   `\n`
    jmp     .l
.r: pop     rbx
    ret

section .bss
alignb 8
g_pci_ecam:     resq 1                  ; the first bus's configuration pages
g_pci_bus0:     resq 1
g_pci_busn:     resq 1
g_pci_ports:    resq 1                  ; 1: the pages are a copy read through ports 0xCF8 / 0xCFC
g_pci_tried:    resq 1
