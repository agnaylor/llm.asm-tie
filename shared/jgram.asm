; ============================================================================
; jgram.asm -- structured output: a JSON Schema subset compiled into a byte
; matcher, and the mask of the tokens that can continue what has been
; written (docs/STRUCTURED.md). The same code as aarch64/jgram.s, the same
; layouts and messages; scripts/jgram_ref.py is the reference both are
; tested against (scripts/test_jgram.py).
;
; Exported (System V):
;   jg_vocab(jv) -> 0, or -1: no memory     jv: offs, bytes, vocab, sample_n,
;                                             eos1, eos2, four excluded ids
;   jg_new() -> arena, or 0
;   jg_compile(arena, kind, src, n) -> 0, or -1 with the message at
;                                       arena + JG_ERR (NUL-terminated)
;   jg_reset(arena)
;   jg_mask(arena, out) -> can end    out: one bit per token id
;   jg_check(arena, id) -> 1 allowed  (the state is left as it was)
;   jg_accept(arena, id) -> 0, or 1: refused (the grammar is then dead)
;   jg_feed_bytes(arena, p, n) -> bytes accepted (test hook)
;   jg_can_finish(arena) -> 0 / 1
;   jg_maskbuf() -> a buffer for jg_mask's bits (made by jg_vocab)
; Nothing here makes a system call but mmap (jg_new, jg_vocab). Integer code
; only, and VEX-encoded 128-bit moves (every build that links it has AVX).
; ============================================================================

bits 64
default rel

%define SYS_mmap        9
%define JG_ARENA        0x100000
%define JG_ERR          1536

; limits (scripts/jgram_ref.py)
%define MAX_SCHEMA      16384
%define MAX_DOM_DEPTH   32
%define MAX_DEPTH       64
%define WS_INDENT       20      ; a gap: nothing, a space, or a newline and 20 spaces / tabs
%define MAX_PROPS       64
%define MAX_ENUM        1024
%define MAX_BRANCH      16
%define MAX_POS         64
%define MAX_TOKLEN      255
%define MAX_DEFS        128
%define MAX_RXDEPTH     32      ; pattern groups inside each other
%define MAX_PATTERNS    64      ; "pattern" and "format" in one schema
%define MAX_NEST        64      ; schemas inside each other, across "$ref"
%define MAX_PATH        136     ; 2 per schema level and a little room
%define MAX_DEFER       64
%define NUM_FRAC        6
%define NUM_INT         12
%define INT_DIG         18
%define NOLIMIT         0xFFFFFFFF

; arena header
%define H_ROOT          0
%define H_DEPTH         4
%define H_DONE          8
%define H_KIND          12
%define H_USED          16
%define H_DTOP          20
%define H_ANY           24
%define H_NDEF          28
%define H_NPATH         32
%define H_NDEFER        36
%define H_DEAD          40
%define H_PBASE         44
%define H_SP0           48
%define H_NEST          56      ; cs_compile calls open
%define H_RXDEP         60      ; pattern groups open
%define H_NPAT          64      ; patterns compiled
%define H_DEFER         1152
%define H_ERR           JG_ERR
%define H_ERRMAX        500
%define H_DEFS          2048
%define H_STACK         4096
%define H_LVL           6272
%define H_PATH          45056   ; MAX_PATH x {ptr (0: an index), length or index}
%define H_NODES         49152

; frame
%define F_NODE          0
%define F_ST            4
%define F_WS            6
%define F_A             8
%define F_B             12
%define F_C             16
%define F_D             24

; saved state
%define L_DEPTH         0
%define L_DONE          4
%define L_BASE          8
%define L_FR            16
%define L_SZ            144

; nodes
%define K_OBJ           1
%define K_ARR           2
%define K_STR           3
%define K_NUM           4
%define K_LIT           5
%define K_ANYOF         6
%define K_REF           7
%define N_KIND          0
%define N_FLAGS         1
%define N_CLS           2
%define O_N             4
%define O_REQ           8
%define O_KEYN          16
%define O_VALN          20
%define O_ENT           24
%define A_ITEM          4
%define A_MIN           8
%define A_MAX           12
%define S_MIN           4
%define S_MAX           8
%define S_RX            12
%define U_CAP           4
%define U_F             8
%define U_LO            16
%define U_HI            24
%define U_S             32
%define U_SZ            40
%define T_N             4
%define T_ENT           8
%define Y_N             4
%define Y_ENT           8
%define R_TGT           4
%define R_SZ            8
%define X_NPOS          0
%define X_NULL          4
%define X_FIRST         8
%define X_LAST          16
%define X_NONA          24
%define X_FOL           32
%define X_CLS           544
%define X_FT            1568    ; 16 x 16 qwords: the follow sets of each 4 positions' subsets
%define X_CB            3616    ; 128 qwords: the positions taking each ASCII byte
%define X_SZ            4640

%define C_OBJ           1
%define C_ARR           2
%define C_STR           4
%define C_NUM           8
%define C_TRUE          16
%define C_FALSE         32
%define C_NULL          64
%define C_ALL           127

%define R_OK            0
%define R_REJ           1
%define R_PDONE         2
%define R_PREDO         3
%define R_PUSH          4

%define JV_OFFS         0
%define JV_BYTES        8
%define JV_VOCAB        16
%define JV_SAMPLE       24
%define JV_EOS1         32
%define JV_EOS2         40
%define JV_EX           48

%define G_OFFS          0
%define G_BYTES         8
%define G_V             16
%define G_SAMPLE        24
%define G_EOS1          32
%define G_EOS2          40
%define G_ELIG          48
%define G_SAFE          56
%define G_CC            64
%define G_SRT           72
%define G_USRT          80
%define G_TMP           88
%define G_LCP           96
%define G_ULCP          104
%define G_GEND          112
%define G_UGEND         120
%define G_NE            128
%define G_UNE           136
%define G_READY         144
%define G_BITS          152
%define G_CUM           160             ; CUM_N bit sets: the safe tokens of at most 1 .. CUM_N characters
%define G_LONG          168             ; u32 ids: the safe tokens of more characters
%define G_NLONG         176
%define G_MAXCC         184             ; the most characters of a safe token
%define G_BSZ           192             ; bytes of a bit set
%define G_SZ            200
%define CUM_N           15

global jg_vocab
global jg_new
global jg_compile
global jg_reset
global jg_mask
global jg_check
global jg_accept
global jg_feed_bytes
global jg_can_finish
global jg_maskbuf

; jump to %2 if byte register %1 is JSON whitespace
%macro ISWS 2
    cmp     %1, ' '
    je      %2
    cmp     %1, 10
    je      %2
    cmp     %1, 9
    je      %2
    cmp     %1, 13
    je      %2
%endmacro

section .text

; ============================================================================
; Matcher. Internal convention: rbx = arena throughout.
; ============================================================================

; byte_class(edi = byte) -> eax: the class of a value's first byte, 0 if none
byte_class:
    mov     eax, C_OBJ
    cmp     edi, '{'
    je      .r
    mov     eax, C_ARR
    cmp     edi, '['
    je      .r
    mov     eax, C_STR
    cmp     edi, '"'
    je      .r
    mov     eax, C_NUM
    cmp     edi, '-'
    je      .r
    lea     ecx, [rdi - '0']
    cmp     ecx, 9
    jbe     .r
    mov     eax, C_TRUE
    cmp     edi, 't'
    je      .r
    mov     eax, C_FALSE
    cmp     edi, 'f'
    je      .r
    mov     eax, C_NULL
    cmp     edi, 'n'
    je      .r
    xor     eax, eax
.r: ret

; resolve(edi = node) -> eax: through references
resolve:
    mov     eax, edi
.l: cmp     byte [rbx + rax], K_REF
    jne     .r
    mov     eax, [rbx + rax + R_TGT]
    jmp     .l
.r: ret

; node_cls(edi = node) -> eax
node_cls:
    mov     eax, edi
.l: cmp     byte [rbx + rax + N_KIND], K_REF
    jne     .c
    mov     eax, [rbx + rax + R_TGT]
    test    eax, eax
    jnz     .l
    mov     eax, C_ALL
    ret
.c: movzx   eax, byte [rbx + rax + N_CLS]
    ret

; push(edi = node) -> eax = 0, or 1: too deep
push_node:
    call    resolve
    mov     ecx, [rbx + H_DEPTH]
    cmp     ecx, MAX_DEPTH
    jae     .full
    mov     edx, ecx
    shl     edx, 5
    lea     rdx, [rbx + rdx + H_STACK]
    xor     esi, esi
    mov     [rdx], rsi
    mov     [rdx + 8], rsi
    mov     [rdx + 16], rsi
    mov     [rdx + 24], rsi
    mov     [rdx + F_NODE], eax
    inc     ecx
    mov     [rbx + H_DEPTH], ecx
    xor     eax, eax
    ret
.full:
    mov     eax, 1
    ret

; child_done(): the top frame was popped; its parent moves on
child_done:
    mov     ecx, [rbx + H_DEPTH]
    test    ecx, ecx
    jnz     .p
    mov     dword [rbx + H_DONE], 1
    ret
.p: dec     ecx
    shl     ecx, 5
    lea     rdx, [rbx + rcx + H_STACK]
    mov     eax, [rdx + F_NODE]
    cmp     byte [rbx + rax], K_OBJ
    jne     .arr
    cmp     word [rdx + F_ST], 4
    jne     .key
    mov     word [rdx + F_ST], 5
    mov     eax, [rdx + F_B]
    inc     eax
    mov     [rdx + F_A], eax
    ret
.key:
    mov     word [rdx + F_ST], 3            ; 7: a generic object's key
    ret
.arr:
    mov     word [rdx + F_ST], 3
    inc     dword [rdx + F_A]
    ret

; feed1(edi = byte) -> eax = 1 accepted, 0 refused (the state may then be
; half changed: callers restore a saved state). Preserves rbx, rbp, r12-r15.
; r12d = byte, r13 = top frame, r14 = its node, r15d = node kind
feed1:
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    movzx   r12d, dil
    cmp     dword [rbx + H_DONE], 0
    jne     .rej
.loop:
    mov     eax, [rbx + H_DEPTH]
    dec     eax
    shl     eax, 5
    lea     r13, [rbx + rax + H_STACK]
    mov     eax, [r13 + F_NODE]
    lea     r14, [rbx + rax]
    movzx   r15d, byte [r14 + N_KIND]
    cmp     word [r13 + F_ST], 0
    jne     .step
    ISWS    r12d, .vws
    cmp     r15d, K_ANYOF
    jne     .step
    mov     edi, r12d
    call    byte_class
    test    eax, eax
    jz      .rej
    mov     ecx, [r14 + Y_N]
    lea     rdx, [r14 + Y_ENT]
.br:
    test    ecx, ecx
    jz      .rej
    test    [rdx + 4], eax
    jnz     .found
    add     rdx, 8
    dec     ecx
    jmp     .br
.found:
    mov     edi, [rdx]
    call    resolve
    mov     [r13 + F_NODE], eax
    jmp     .loop
.vws:
    call    ws_step
    test    eax, eax
    jnz     .acc
    jmp     .rej
.step:
    cmp     r15d, K_STR
    je      st_str
    cmp     r15d, K_OBJ
    je      st_obj
    cmp     r15d, K_NUM
    je      st_num
    cmp     r15d, K_ARR
    je      st_arr
    cmp     r15d, K_LIT
    je      st_lit
    jmp     .rej
.res:                                       ; eax = step result
    test    eax, eax
    jz      .acc
    cmp     eax, R_REJ
    je      .rej
    cmp     eax, R_PUSH
    je      .loop                           ; the child just pushed takes the byte
    mov     ebp, eax
    dec     dword [rbx + H_DEPTH]
    call    child_done
    cmp     ebp, R_PDONE
    je      .acc
    cmp     dword [rbx + H_DEPTH], 0
    je      .rej                            ; a byte after the root value
    jmp     .loop                           ; the parent takes the byte
.acc:
    mov     eax, 1
    jmp     .ret
.rej:
    xor     eax, eax
.ret:
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; the steps run inside feed1 (its registers and stack) and end at feed1.res
gap_ws:
    call    ws_step
    test    eax, eax
    jz      step_rej
step_ok:
    xor     eax, eax
    jmp     feed1.res
step_rej:
    mov     eax, R_REJ
    jmp     feed1.res
step_pdone:
    mov     eax, R_PDONE
    jmp     feed1.res
step_predo:
    mov     eax, R_PREDO
    jmp     feed1.res
step_push:
    mov     eax, R_PUSH
    jmp     feed1.res

; ---- object: st 0 '{'; 1 after '{'; 2 in a key (c = candidates, d =
; position in the key text); 3 before ':'; 4 a value runs (b = its
; property); 5 after it; 6 after ','; 7 a generic object's key runs.
; a = next property index ----
st_obj:
    movzx   eax, word [r13 + F_ST]
    test    eax, eax
    jnz     .s1
    cmp     r12d, '{'
    jne     step_rej
    mov     word [r13 + F_ST], 1
    mov     word [r13 + F_WS], 0
    jmp     step_ok
.s1:
    cmp     eax, 1
    je      .open
    cmp     eax, 6
    jne     .key
.open:
    ISWS    r12d, gap_ws
    cmp     r12d, '}'
    jne     .q
    cmp     eax, 1
    jne     .q
    mov     edi, [r13 + F_A]
    call    obj_can_close
    test    eax, eax
    jnz     step_pdone
    jmp     step_rej
.q: cmp     r12d, '"'
    jne     step_rej
    mov     word [r13 + F_WS], 0
    test    byte [r14 + N_FLAGS], 1
    jz      .named
    mov     word [r13 + F_ST], 7            ; generic: the quote opens the key's string
    mov     edi, [r14 + O_KEYN]
    call    push_node
    test    eax, eax
    jnz     step_rej
    jmp     step_push
.named:
    mov     edi, [r13 + F_A]
    call    obj_allowed
    test    rax, rax
    jz      step_rej
    mov     [r13 + F_C], rax
    mov     qword [r13 + F_D], 1
    mov     word [r13 + F_ST], 2
    jmp     step_ok
.key:
    cmp     eax, 2
    jne     .colon
    mov     r8, [r13 + F_C]                 ; candidates
    mov     r9, [r13 + F_D]                 ; position
    xor     r10d, r10d                      ; still matching
    mov     r11, -1                         ; matched in full
.kl:
    test    r8, r8
    jz      .kd
    bsf     rcx, r8
    mov     rdx, rcx
    shl     rdx, 4
    lea     rdx, [r14 + rdx + O_ENT]
    mov     esi, [rdx + 4]                  ; key length
    cmp     r9, rsi
    jae     .kn
    mov     edi, [rdx]
    add     rdi, r9
    cmp     [rbx + rdi], r12b
    jne     .kn
    bts     r10, rcx
    lea     rdi, [r9 + 1]
    cmp     rdi, rsi
    cmove   r11, rcx
.kn:
    lea     rdx, [r8 - 1]
    and     r8, rdx
    jmp     .kl
.kd:
    test    r10, r10
    jz      step_rej
    inc     r9
    mov     [r13 + F_D], r9
    test    r11, r11
    js      .kmore
    mov     [r13 + F_B], r11d
    mov     word [r13 + F_ST], 3
    jmp     step_ok
.kmore:
    mov     [r13 + F_C], r10
    jmp     step_ok
.colon:
    cmp     eax, 3
    jne     .after
    ISWS    r12d, gap_ws
    cmp     r12d, ':'
    jne     step_rej
    mov     word [r13 + F_WS], 0
    mov     word [r13 + F_ST], 4
    mov     edi, [r14 + O_VALN]
    test    byte [r14 + N_FLAGS], 1
    jnz     .cpush
    mov     ecx, [r13 + F_B]
    shl     ecx, 4
    mov     edi, [r14 + rcx + O_ENT + 8]
.cpush:
    call    push_node
    test    eax, eax
    jnz     step_rej
    jmp     step_ok
.after:
    cmp     eax, 5
    jne     step_rej
    ISWS    r12d, gap_ws
    cmp     r12d, ','
    jne     .close
    test    byte [r14 + N_FLAGS], 1
    jnz     .comma
    mov     edi, [r13 + F_A]
    call    obj_allowed
    test    rax, rax
    jz      step_rej
.comma:
    mov     word [r13 + F_WS], 0
    mov     word [r13 + F_ST], 6
    jmp     step_ok
.close:
    cmp     r12d, '}'
    jne     step_rej
    mov     edi, [r13 + F_A]
    call    obj_can_close
    test    eax, eax
    jnz     step_pdone
    jmp     step_rej

; obj_allowed(edi = a), r14 = node -> rax: property indices that may come next
obj_allowed:
    mov     r8d, [r14 + O_N]
    cmp     edi, r8d
    jae     .none
    mov     ecx, edi
    mov     rax, [r14 + O_REQ]
    shr     rax, cl                         ; a < n <= 64
    lea     edx, [r8 - 1]                   ; j = n - 1
    test    rax, rax
    jz      .j
    bsf     rax, rax
    lea     edx, [rdi + rax]                ; the first required from a
.j: mov     rax, -1
    cmp     edx, 63
    je      .hi
    lea     ecx, [rdx + 1]
    mov     eax, 1
    shl     rax, cl
    dec     rax
.hi:
    mov     ecx, edi
    mov     edx, 1
    shl     rdx, cl
    dec     rdx
    not     rdx
    and     rax, rdx
    ret
.none:
    xor     eax, eax
    ret

; obj_can_close(edi = a), r14 = node -> eax = 1 if '}' may come
obj_can_close:
    test    byte [r14 + N_FLAGS], 1
    jnz     .yes
    cmp     edi, 64
    jae     .yes
    mov     ecx, edi
    mov     rax, [r14 + O_REQ]
    shr     rax, cl
    test    rax, rax
    jnz     .no
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ---- array: st 0 '['; 1 after '['; 2 an item runs; 3 after it. a = items ----
st_arr:
    movzx   eax, word [r13 + F_ST]
    test    eax, eax
    jnz     .s1
    cmp     r12d, '['
    jne     step_rej
    mov     word [r13 + F_ST], 1
    mov     word [r13 + F_WS], 0
    jmp     step_ok
.s1:
    cmp     eax, 1
    jne     .s3
    ISWS    r12d, gap_ws
    cmp     r12d, ']'
    jne     .item
    cmp     dword [r14 + A_MIN], 0
    je      step_pdone
    jmp     step_rej
.item:
    cmp     dword [r14 + A_MAX], 0
    je      step_rej
    mov     word [r13 + F_ST], 2
    mov     word [r13 + F_WS], 0
    mov     edi, [r14 + A_ITEM]
    call    push_node
    test    eax, eax
    jnz     step_rej
    jmp     step_push
.s3:
    cmp     eax, 3
    jne     step_rej
    ISWS    r12d, gap_ws
    cmp     r12d, ','
    jne     .close
    mov     eax, [r13 + F_A]
    cmp     eax, [r14 + A_MAX]
    jae     step_rej
    mov     word [r13 + F_ST], 2
    mov     word [r13 + F_WS], 0
    mov     edi, [r14 + A_ITEM]
    call    push_node
    test    eax, eax
    jnz     step_rej
    jmp     step_ok
.close:
    cmp     r12d, ']'
    jne     step_rej
    mov     eax, [r13 + F_A]
    cmp     eax, [r14 + A_MIN]
    jae     step_pdone
    jmp     step_rej

; ---- string: st 0 '"'; 1 in the text. a = characters, b = escape (bits
; 0-2) | UTF-8 continuation bytes left << 4 | lowest next byte << 8 |
; highest << 16, c = pattern state ----
st_str:
    cmp     word [r13 + F_ST], 0
    jne     .s1
    cmp     r12d, '"'
    jne     step_rej
    mov     word [r13 + F_ST], 1
    mov     word [r13 + F_WS], 0
    jmp     step_ok
.s1:
    mov     eax, [r13 + F_B]
    mov     ecx, eax
    shr     ecx, 4
    and     ecx, 3                          ; continuation bytes left
    jz      .noc
    movzx   edx, ah                         ; lowest
    cmp     r12d, edx
    jb      step_rej
    mov     edx, eax
    shr     edx, 16
    and     edx, 0xFF
    cmp     r12d, edx
    ja      step_rej
    dec     ecx
    shl     ecx, 4
    or      ecx, 0xBF8000
    mov     [r13 + F_B], ecx
    jmp     step_ok
.noc:
    and     eax, 7                          ; escape state
    jz      .plain
    cmp     eax, 1
    jne     .hex
    cmp     r12d, 'u'
    jne     .esc
    mov     dword [r13 + F_B], 2
    jmp     step_ok
.esc:
    lea     rdx, [s_escs]
.el:
    movzx   ecx, byte [rdx]
    test    ecx, ecx
    jz      step_rej
    inc     rdx
    cmp     ecx, r12d
    jne     .el
    mov     dword [r13 + F_B], 0
    jmp     step_ok
.hex:
    mov     ebp, eax
    mov     edi, r12d
    call    is_hex
    test    eax, eax
    jz      step_rej
    lea     eax, [rbp + 1]
    xor     ecx, ecx
    cmp     ebp, 5
    cmove   eax, ecx
    mov     [r13 + F_B], eax
    jmp     step_ok
.plain:
    cmp     r12d, '"'
    jne     .ch
    mov     eax, [r13 + F_A]
    cmp     eax, [r14 + S_MIN]
    jb      step_rej
    mov     edi, [r14 + S_RX]
    test    edi, edi
    jz      step_pdone
    add     rdi, rbx
    mov     rsi, [r13 + F_C]
    call    rx_accepts
    test    eax, eax
    jnz     step_pdone
    jmp     step_rej
.ch:
    cmp     r12d, 0x20
    jb      step_rej
    mov     eax, [r13 + F_A]                ; a character starts
    cmp     eax, [r14 + S_MAX]
    jae     step_rej
    cmp     r12d, '\'
    jne     .nb
    cmp     dword [r14 + S_RX], 0
    jne     step_rej
    inc     dword [r13 + F_A]
    mov     dword [r13 + F_B], 1
    jmp     step_ok
.nb:
    cmp     r12d, 0x80
    jb      .ascii
    mov     edi, r12d
    call    utf8_lead
    test    eax, eax
    jz      step_rej
    mov     ebp, eax                        ; b for the continuation bytes
    mov     edi, [r14 + S_RX]
    test    edi, edi
    jz      .u8
    add     rdi, rbx
    mov     rsi, [r13 + F_C]
    mov     edx, 0x80
    call    rx_step
    test    rax, rax
    jz      step_rej
    mov     [r13 + F_C], rax
.u8:
    mov     [r13 + F_B], ebp
    inc     dword [r13 + F_A]
    jmp     step_ok
.ascii:
    mov     edi, [r14 + S_RX]
    test    edi, edi
    jz      .cnt
    add     rdi, rbx
    mov     rsi, [r13 + F_C]
    mov     edx, r12d
    call    rx_step
    test    rax, rax
    jz      step_rej
    mov     [r13 + F_C], rax
.cnt:
    inc     dword [r13 + F_A]
    jmp     step_ok

; ws_step(): whitespace byte r12d in the gap of frame r13 -> eax = 1 taken.
; A gap holds nothing, one space, or a newline and up to WS_INDENT spaces /
; tabs (F_WS: 0 none, 0xFF a space, 1 + indent after a newline).
ws_step:
    movzx   eax, word [r13 + F_WS]
    cmp     r12d, 10
    jne     .sp
    test    eax, eax
    jnz     .no
    mov     eax, 1
    jmp     .st
.sp:
    cmp     r12d, ' '
    jne     .ind
    test    eax, eax
    jnz     .ind
    mov     eax, 0xFF
    jmp     .st
.ind:
    cmp     r12d, 13
    je      .no
    lea     ecx, [rax - 1]                  ; 1 <= F_WS <= WS_INDENT: indent
    cmp     ecx, WS_INDENT - 1
    ja      .no
    inc     eax
.st:
    mov     [r13 + F_WS], ax
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; is_hex(edi) -> eax = 1 if [0-9A-Fa-f]
is_hex:
    lea     eax, [rdi - '0']
    cmp     eax, 9
    jbe     .y
    mov     eax, edi
    or      eax, 0x20
    sub     eax, 'a'
    cmp     eax, 5
    jbe     .y
    xor     eax, eax
    ret
.y: mov     eax, 1
    ret

; utf8_lead(edi) -> eax = continuation bytes << 4 | lowest next << 8 |
; highest next << 16, or 0: not a lead byte
utf8_lead:
    xor     eax, eax
    cmp     edi, 0xC2
    jb      .r
    mov     ecx, 0x80                       ; lowest
    mov     edx, 0xBF                       ; highest
    mov     esi, 1
    cmp     edi, 0xDF
    jbe     .mk
    mov     esi, 2
    cmp     edi, 0xE0
    jne     .e1
    mov     ecx, 0xA0
    jmp     .mk
.e1:
    cmp     edi, 0xED
    jne     .e2
    mov     edx, 0x9F
    jmp     .mk
.e2:
    cmp     edi, 0xEF
    jbe     .mk
    mov     esi, 3
    cmp     edi, 0xF0
    jne     .f1
    mov     ecx, 0x90
    jmp     .mk
.f1:
    cmp     edi, 0xF4
    ja      .r
    jne     .mk
    mov     edx, 0x8F
.mk:
    mov     eax, esi
    shl     eax, 4
    shl     ecx, 8
    or      eax, ecx
    shl     edx, 16
    or      eax, edx
.r: ret

; ---- number: st 0 start; 1 after '-'; 2 integer digits; 3 after '.'; 4
; decimals. a = 1 minus | 2 decimals | 4 integer part "0" | digits << 8 |
; decimals << 16, c = integer part, d = decimals ----
st_num:
    movzx   eax, word [r13 + F_ST]
    lea     ecx, [r12 - '0']
    xor     ebp, ebp
    cmp     ecx, 9
    setbe   bpl                             ; a digit
    test    eax, eax
    jnz     .run
    cmp     r12d, '-'
    jne     .d0
    cmp     qword [r14 + U_LO], 0
    jge     step_rej                        ; no negative number fits
    mov     dword [r13 + F_A], 1
    mov     word [r13 + F_ST], 1
    mov     word [r13 + F_WS], 0
    jmp     .check
.d0:
    test    ebp, ebp
    jz      step_rej
    mov     word [r13 + F_WS], 0
    mov     word [r13 + F_ST], 1
    mov     eax, 1
.run:
    cmp     eax, 3
    jae     .dec
    test    ebp, ebp
    jz      .nd
    mov     edx, [r13 + F_A]
    movzx   ecx, dh                         ; digits so far
    test    ecx, ecx
    jz      .cap
    test    edx, 4
    jnz     step_rej                        ; "0" takes no more digits
.cap:
    cmp     ecx, [r14 + U_CAP]
    jae     step_rej
    test    ecx, ecx
    jnz     .add
    cmp     r12d, '0'
    jne     .add
    or      edx, 4
.add:
    add     edx, 0x100
    mov     [r13 + F_A], edx
    mov     rax, [r13 + F_C]
    imul    rax, rax, 10
    lea     ecx, [r12 - '0']
    add     rax, rcx
    mov     [r13 + F_C], rax
    mov     word [r13 + F_ST], 2
    jmp     .check
.nd:
    cmp     eax, 2
    jne     step_rej
    cmp     r12d, '.'
    jne     .end
    cmp     dword [r14 + U_F], 0
    je      .end
    mov     word [r13 + F_ST], 3
    or      dword [r13 + F_A], 2
    jmp     .check
.end:
    mov     rdi, r14
    mov     rsi, r13
    call    num_can_end
    test    eax, eax
    jnz     step_predo
    jmp     step_rej
.dec:
    test    ebp, ebp
    jz      .ndd
    mov     edx, [r13 + F_A]
    mov     ecx, edx
    shr     ecx, 16
    and     ecx, 0xFF
    cmp     ecx, [r14 + U_F]
    jae     step_rej
    add     edx, 0x10000
    mov     [r13 + F_A], edx
    mov     rax, [r13 + F_D]
    imul    rax, rax, 10
    lea     ecx, [r12 - '0']
    add     rax, rcx
    mov     [r13 + F_D], rax
    mov     word [r13 + F_ST], 4
    jmp     .check
.ndd:
    cmp     eax, 4
    jne     step_rej
    jmp     .end
.check:
    mov     rdi, r14
    mov     rsi, r13
    call    num_feasible
    test    eax, eax
    jnz     step_ok
    jmp     step_rej

; num_interval(r8 = low, r9 = high magnitude, r10d = a) -> the values'
; interval in r8, r9 (negated when the number has a minus); macro
%macro SIGNED_IV 0
    test    r10d, 1
    jz      %%p
    mov     rax, r9
    neg     rax
    neg     r8
    mov     r9, r8
    mov     r8, rax
%%p:
%endmacro

; num_feasible(rdi = node, rsi = frame) -> eax = 1 if some way on from here
; ends inside the bounds
; r8, r9 = an interval; r10d = a; r11 = c; rcx = 10^F
num_feasible:
    push    r12
    push    r13
    mov     rcx, [rdi + U_S]
    movzx   edx, word [rsi + F_ST]
    mov     r10d, [rsi + F_A]
    mov     r11, [rsi + F_C]
    lea     r12, [pow10]
    cmp     edx, 1
    jne     .s2
    mov     eax, [rdi + U_CAP]              ; [0, 10^cap * S - 1]
    mov     r9, [r12 + rax * 8]
    imul    r9, rcx
    dec     r9
    xor     r8d, r8d
    jmp     .one
.s2:
    cmp     edx, 2
    jne     .s3
    test    r10d, 4
    jz      .more
    xor     r8d, r8d                        ; "0": [0, S - 1]
    lea     r9, [rcx - 1]
    jmp     .one
.more:
    mov     r13d, [rdi + U_CAP]             ; k = 0 .. cap - digits
    mov     eax, r10d
    shr     eax, 8
    and     eax, 0xFF
    sub     r13d, eax
    xor     edx, edx                        ; k
.k: mov     rax, [r12 + rdx * 8]
    mov     r8, r11
    imul    r8, rax
    imul    r8, rcx                         ; I * 10^k * S
    lea     r9, [r11 + 1]
    imul    r9, rax
    imul    r9, rcx
    dec     r9
    SIGNED_IV
    cmp     r8, [rdi + U_HI]
    jg      .kn
    cmp     r9, [rdi + U_LO]
    jge     .yes
.kn:
    inc     edx
    cmp     edx, r13d
    jbe     .k
    jmp     .no
.s3:
    cmp     edx, 3
    jne     .s4
    mov     r8, r11                         ; [I * S, I * S + S - 1]
    imul    r8, rcx
    lea     r9, [r8 + rcx - 1]
    jmp     .one
.s4:
    mov     eax, [rdi + U_F]                ; M = I * S + d * 10^(F - nf)
    mov     edx, r10d
    shr     edx, 16
    and     edx, 0xFF
    sub     eax, edx
    mov     rdx, [r12 + rax * 8]
    mov     r8, [rsi + F_D]
    imul    r8, rdx
    mov     rax, r11
    imul    rax, rcx
    add     r8, rax
    lea     r9, [r8 + rdx - 1]
.one:
    SIGNED_IV
    cmp     r8, [rdi + U_HI]
    jg      .no
    cmp     r9, [rdi + U_LO]
    jl      .no
.yes:
    mov     eax, 1
    pop     r13
    pop     r12
    ret
.no:
    xor     eax, eax
    pop     r13
    pop     r12
    ret

; num_can_end(rdi = node, rsi = frame) -> eax = 1 if the number may end here
num_can_end:
    movzx   edx, word [rsi + F_ST]
    cmp     edx, 2
    je      .v
    cmp     edx, 4
    jne     .no
.v: mov     rax, [rsi + F_C]
    imul    rax, [rdi + U_S]
    cmp     edx, 4
    jne     .s
    mov     ecx, [rdi + U_F]
    mov     r8d, [rsi + F_A]
    shr     r8d, 16
    and     r8d, 0xFF
    sub     ecx, r8d
    lea     r8, [pow10]
    mov     rcx, [r8 + rcx * 8]
    imul    rcx, [rsi + F_D]
    add     rax, rcx
.s: test    dword [rsi + F_A], 1
    jz      .c
    neg     rax
.c: cmp     rax, [rdi + U_LO]
    jl      .no
    cmp     rax, [rdi + U_HI]
    jg      .no
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ---- literals: st 1 matching; a, b = the range of the sorted literals that
; match so far, c = bytes matched ----
st_lit:
    cmp     word [r13 + F_ST], 0
    jne     .m
    mov     word [r13 + F_ST], 1
    mov     word [r13 + F_WS], 0
    mov     dword [r13 + F_A], 0
    mov     eax, [r14 + T_N]
    mov     [r13 + F_B], eax
    mov     qword [r13 + F_C], 0
.m: mov     r8d, [r13 + F_A]                ; lo
    mov     r9d, [r13 + F_B]                ; hi
    mov     r10, [r13 + F_C]                ; p
    mov     ecx, r8d                        ; i: past the literals of length p
.l1:
    cmp     ecx, r9d
    jae     .l2
    mov     eax, [r14 + rcx * 8 + T_ENT + 4]
    cmp     rax, r10
    ja      .l2
    inc     ecx
    jmp     .l1
.l2:                                        ; i: the first with byte p >= b
    cmp     ecx, r9d
    jae     .l3
    mov     eax, [r14 + rcx * 8 + T_ENT]
    add     rax, r10
    cmp     [rbx + rax], r12b
    jae     .l3
    inc     ecx
    jmp     .l2
.l3:
    mov     edx, ecx                        ; j: past those with byte p == b
.l4:
    cmp     edx, r9d
    jae     .l5
    mov     eax, [r14 + rdx * 8 + T_ENT]
    add     rax, r10
    cmp     [rbx + rax], r12b
    jne     .l5
    inc     edx
    jmp     .l4
.l5:
    cmp     ecx, edx
    jne     .go
    mov     eax, [r14 + r8 * 8 + T_ENT + 4] ; no literal goes on with b
    cmp     rax, r10
    je      step_predo                      ; one ended: b is the parent's
    jmp     step_rej
.go:
    mov     [r13 + F_A], ecx
    mov     [r13 + F_B], edx
    inc     r10
    mov     [r13 + F_C], r10
    mov     eax, edx
    sub     eax, ecx
    cmp     eax, 1
    jne     step_ok
    mov     eax, [r14 + rcx * 8 + T_ENT + 4]
    cmp     rax, r10
    je      step_pdone
    jmp     step_ok

; ---- patterns ----
; rx_step(rdi = pattern, rsi = state, edx = character: ASCII, or 0x80 for
; any non-ASCII) -> rax = next state, 0: refused. The same work for every
; state: the union of the follow sets is 16 lookups (X_FT, a table per 4
; positions), the positions taking the character one more (X_CB).
rx_step:
    test    rsi, rsi
    jnz     .fol
    mov     r8, [rdi + X_FIRST]
    jmp     .cand
.fol:
    xor     r8d, r8d
%assign g 0
%rep 16
    mov     ecx, esi
    and     ecx, 15
    or      r8, [rdi + rcx * 8 + X_FT + g * 128]
    shr     rsi, 4
%assign g g + 1
%endrep
.cand:
    cmp     edx, 0x80
    jb      .asc
    mov     rax, [rdi + X_NONA]
    and     rax, r8
    ret
.asc:
    mov     eax, edx
    mov     rax, [rdi + rax * 8 + X_CB]
    and     rax, r8
    ret

; rx_accepts(rdi = pattern, rsi = state) -> eax = 1 if the text may end
rx_accepts:
    test    rsi, rsi
    jnz     .l
    mov     eax, [rdi + X_NULL]
    ret
.l: xor     eax, eax
    test    rsi, [rdi + X_LAST]
    setnz   al
    ret

; can_finish() -> eax: the end of text may come here
can_finish:
    cmp     dword [rbx + H_DONE], 0
    jne     .yes
    cmp     dword [rbx + H_DEPTH], 1
    jne     .no
    lea     rsi, [rbx + H_STACK]
    mov     eax, [rsi + F_NODE]
    lea     rdi, [rbx + rax]
    movzx   eax, byte [rdi + N_KIND]
    cmp     eax, K_NUM
    je      num_can_end
    cmp     eax, K_LIT
    jne     .no
    cmp     word [rsi + F_ST], 1
    jne     .no
    mov     eax, [rsi + F_A]
    mov     eax, [rdi + rax * 8 + T_ENT + 4]
    cmp     rax, [rsi + F_C]
    jne     .no
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; matcher_reset(): one frame, the root
matcher_reset:
    xor     eax, eax
    mov     [rbx + H_STACK], rax
    mov     [rbx + H_STACK + 8], rax
    mov     [rbx + H_STACK + 16], rax
    mov     [rbx + H_STACK + 24], rax
    mov     eax, [rbx + H_ROOT]
    mov     [rbx + H_STACK + F_NODE], eax
    mov     dword [rbx + H_DEPTH], 1
    mov     dword [rbx + H_DONE], 0
    mov     dword [rbx + H_DEAD], 0
    ret

; save_level(rdi = level), restore_level(rdi = level). Clobber xmm0-xmm7.
save_level:
    imul    rdi, rdi, L_SZ
    lea     rdi, [rbx + rdi + H_LVL]
    mov     rax, [rbx + H_DEPTH]            ; depth, done
    mov     [rdi + L_DEPTH], rax
    mov     eax, [rbx + H_DEPTH]
    sub     eax, 3
    xor     ecx, ecx
    test    eax, eax
    cmovs   eax, ecx
    mov     [rdi + L_BASE], eax
    shl     eax, 5
    lea     rsi, [rbx + rax + H_STACK]
    vmovdqu xmm0, [rsi]
    vmovdqu xmm1, [rsi + 16]
    vmovdqu xmm2, [rsi + 32]
    vmovdqu xmm3, [rsi + 48]
    vmovdqu xmm4, [rsi + 64]
    vmovdqu xmm5, [rsi + 80]
    vmovdqu xmm6, [rsi + 96]
    vmovdqu xmm7, [rsi + 112]
    vmovdqu [rdi + L_FR], xmm0
    vmovdqu [rdi + L_FR + 16], xmm1
    vmovdqu [rdi + L_FR + 32], xmm2
    vmovdqu [rdi + L_FR + 48], xmm3
    vmovdqu [rdi + L_FR + 64], xmm4
    vmovdqu [rdi + L_FR + 80], xmm5
    vmovdqu [rdi + L_FR + 96], xmm6
    vmovdqu [rdi + L_FR + 112], xmm7
    ret
restore_level:
    imul    rdi, rdi, L_SZ
    lea     rdi, [rbx + rdi + H_LVL]
    mov     rax, [rdi + L_DEPTH]
    mov     [rbx + H_DEPTH], rax
    mov     eax, [rdi + L_BASE]
    shl     eax, 5
    lea     rsi, [rbx + rax + H_STACK]
    vmovdqu xmm0, [rdi + L_FR]
    vmovdqu xmm1, [rdi + L_FR + 16]
    vmovdqu xmm2, [rdi + L_FR + 32]
    vmovdqu xmm3, [rdi + L_FR + 48]
    vmovdqu xmm4, [rdi + L_FR + 64]
    vmovdqu xmm5, [rdi + L_FR + 80]
    vmovdqu xmm6, [rdi + L_FR + 96]
    vmovdqu xmm7, [rdi + L_FR + 112]
    vmovdqu [rsi], xmm0
    vmovdqu [rsi + 16], xmm1
    vmovdqu [rsi + 32], xmm2
    vmovdqu [rsi + 48], xmm3
    vmovdqu [rsi + 64], xmm4
    vmovdqu [rsi + 80], xmm5
    vmovdqu [rsi + 96], xmm6
    vmovdqu [rsi + 112], xmm7
    ret

; ============================================================================
; Vocabulary tables (once per process), in g_v (as aarch64/jgram.s)
; ============================================================================

; mmap_anon(rdi = bytes) -> rax = zeroed memory or 0
mmap_anon:
    mov     rsi, rdi
    xor     edi, edi
    mov     edx, 3                          ; PROT_READ | PROT_WRITE
    mov     r10d, 0x22                      ; MAP_PRIVATE | MAP_ANONYMOUS
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4096
    jbe     .ok
    xor     eax, eax
.ok:
    ret

; tok(edi = id) -> rax = bytes, rdx = length
tok:
    lea     rcx, [g_v]
    mov     rsi, [rcx + G_OFFS]
    mov     eax, edi
    mov     edx, [rsi + rax * 4 + 4]
    mov     eax, [rsi + rax * 4]
    sub     edx, eax
    add     rax, [rcx + G_BYTES]
    ret

; tok_cmp(edi = a, esi = b) -> eax < 0, 0, > 0: by bytes, then length, then id
tok_cmp:
    push    rbx
    push    r12
    mov     r12d, edi
    mov     ebx, esi
    call    tok                             ; rax, rdx = a
    mov     r8, rax
    mov     r9, rdx
    mov     edi, ebx
    call    tok                             ; rax, rdx = b
    mov     rcx, r9
    cmp     rdx, rcx
    cmovb   rcx, rdx
    xor     esi, esi
.l: cmp     rsi, rcx
    jae     .len
    movzx   r10d, byte [r8 + rsi]
    movzx   r11d, byte [rax + rsi]
    sub     r10d, r11d
    jnz     .d
    inc     rsi
    jmp     .l
.len:
    mov     r10d, r9d
    sub     r10d, edx
    jnz     .d
    mov     r10d, r12d
    sub     r10d, ebx
.d: mov     eax, r10d
    pop     r12
    pop     rbx
    ret

; msort(rdi = ids, rsi = n, rdx = scratch of n): the ids in tok_cmp order
msort:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     [rsp], rdi                      ; the caller's array
    mov     r12, rdi                        ; src
    mov     r13, rdx                        ; dst
    mov     [rsp + 8], rsi                  ; n
    mov     qword [rsp + 16], 1             ; width
.w: mov     rax, [rsp + 16]
    cmp     rax, [rsp + 8]
    jae     .done
    xor     r14d, r14d                      ; lo
.lo:
    cmp     r14, [rsp + 8]
    jae     .swap
    mov     rax, r14
    add     rax, [rsp + 16]
    cmp     rax, [rsp + 8]
    cmova   rax, [rsp + 8]
    mov     [rsp + 24], rax                 ; mid
    add     rax, [rsp + 16]
    cmp     rax, [rsp + 8]
    cmova   rax, [rsp + 8]
    mov     [rsp + 32], rax                 ; hi
    mov     r15, r14                        ; i
    mov     rbp, [rsp + 24]                 ; j
    mov     rbx, r14                        ; k
.m: cmp     r15, [rsp + 24]
    jae     .rest
    cmp     rbp, [rsp + 32]
    jae     .left
    mov     edi, [r12 + r15 * 4]
    mov     esi, [r12 + rbp * 4]
    call    tok_cmp
    test    eax, eax
    jg      .right
.left:
    mov     eax, [r12 + r15 * 4]
    mov     [r13 + rbx * 4], eax
    inc     r15
    inc     rbx
    jmp     .m
.right:
    mov     eax, [r12 + rbp * 4]
    mov     [r13 + rbx * 4], eax
    inc     rbp
    inc     rbx
    jmp     .m
.rest:
    cmp     rbp, [rsp + 32]
    jae     .next
    mov     eax, [r12 + rbp * 4]
    mov     [r13 + rbx * 4], eax
    inc     rbp
    inc     rbx
    jmp     .rest
.next:
    mov     r14, [rsp + 32]
    jmp     .lo
.swap:
    xchg    r12, r13
    shl     qword [rsp + 16], 1
    jmp     .w
.done:
    mov     rdi, [rsp]
    cmp     r12, rdi                        ; the result in the scratch: copy back
    je      .ret
    xor     ecx, ecx
.cp:
    cmp     rcx, [rsp + 8]
    jae     .ret
    mov     eax, [r12 + rcx * 4]
    mov     [rdi + rcx * 4], eax
    inc     rcx
    jmp     .cp
.ret:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; lcp_groups(rdi = sorted ids, rsi = n, rdx = lcp out (u8), rcx = gend out)
lcp_groups:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    xor     eax, eax
.z: mov     dword [r15 + rax * 4], 0
    inc     eax
    cmp     eax, 256
    jb      .z
    xor     ebx, ebx                        ; i
    xor     ebp, ebp                        ; the previous token's bytes
    push    rbp                             ; and length (on the stack)
.l: cmp     rbx, r13
    jae     .r
    mov     edi, [r12 + rbx * 4]
    call    tok                             ; rax = bytes, rdx = length
    movzx   ecx, byte [rax]
    lea     esi, [rbx + 1]
    mov     [r15 + rcx * 4], esi            ; the run of this first byte ends after i
    xor     esi, esi                        ; shared with i - 1
    test    rbx, rbx
    jz      .st
    mov     rcx, [rsp]
    cmp     rdx, rcx
    cmovb   rcx, rdx
    mov     edi, 255
    cmp     rcx, rdi
    cmova   rcx, rdi
.c: cmp     rsi, rcx
    jae     .st
    movzx   edi, byte [rax + rsi]
    cmp     dil, [rbp + rsi]
    jne     .st
    inc     rsi
    jmp     .c
.st:
    mov     [r14 + rbx], sil
    mov     rbp, rax
    mov     [rsp], rdx
    inc     rbx
    jmp     .l
.r: pop     rbp
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; jg_vocab(rdi = descriptor) -> rax = 0, or -1: no memory. Once per process.
jg_vocab:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    lea     rbp, [g_v]
    cmp     qword [rbp + G_READY], 0
    jne     .ok
    mov     rbx, rdi
    mov     rax, [rbx + JV_OFFS]
    mov     [rbp + G_OFFS], rax
    mov     rax, [rbx + JV_BYTES]
    mov     [rbp + G_BYTES], rax
    mov     r12, [rbx + JV_VOCAB]           ; V
    mov     [rbp + G_V], r12
    mov     rax, [rbx + JV_SAMPLE]
    mov     [rbp + G_SAMPLE], rax
    mov     rax, [rbx + JV_EOS1]
    mov     [rbp + G_EOS1], rax
    mov     rax, [rbx + JV_EOS2]
    mov     [rbp + G_EOS2], rax
    lea     r13, [r12 + 63]
    shr     r13, 6
    shl     r13, 3                          ; bytes of a bit set
    lea     r14, [r12 + 15]
    and     r14, -16                        ; V, rounded
    lea     r15, [r14 * 4]                  ; u32[V]
    lea     rdi, [r13 * 2 + r13]            ; elig, safe, the caller's bits
    add     rdi, r14
    lea     rax, [r15 * 3]
    add     rdi, rax
    lea     rdi, [rdi + r14 * 2 + 2048]
    imul    rax, r13, CUM_N + 1             ; the length sets, the long list
    add     rdi, rax
    add     rdi, r15
    call    mmap_anon
    test    rax, rax
    jz      .fail
    mov     [rbp + G_ELIG], rax
    add     rax, r13
    mov     [rbp + G_SAFE], rax
    add     rax, r13
    mov     [rbp + G_CC], rax
    add     rax, r14
    mov     [rbp + G_SRT], rax
    add     rax, r15
    mov     [rbp + G_USRT], rax
    add     rax, r15
    mov     [rbp + G_TMP], rax
    add     rax, r15
    mov     [rbp + G_LCP], rax
    add     rax, r14
    mov     [rbp + G_ULCP], rax
    add     rax, r14
    mov     [rbp + G_GEND], rax
    add     rax, 1024
    mov     [rbp + G_UGEND], rax
    add     rax, 1024
    mov     [rbp + G_BITS], rax
    add     rax, r13
    mov     [rbp + G_CUM], rax
    imul    rcx, r13, CUM_N
    add     rax, rcx
    mov     [rbp + G_LONG], rax
    mov     [rbp + G_BSZ], r13
    ; ids from the lower end-of-text id up are specials when it sits in the
    ; upper half of the vocabulary (Qwen, Llama 3)
    mov     rax, [rbx + JV_EOS1]
    mov     rcx, [rbx + JV_EOS2]
    cmp     rax, rcx
    cmova   rax, rcx
    mov     rcx, r12
    shr     rcx, 1
    cmp     rax, rcx
    cmovb   rax, r12                        ; lim
    mov     rcx, [rbx + JV_SAMPLE]
    cmp     rcx, rax
    cmovb   rax, rcx
    mov     [rsp], rax                      ; lim
    xor     r13d, r13d                      ; eligible
    xor     r14d, r14d                      ; not safe
    xor     r15d, r15d                      ; id
.id:
    cmp     r15, r12
    jae     .sort
    cmp     r15, [rsp]
    jae     .next
    xor     ecx, ecx                        ; eos1, eos2, the four extra ids
.ex:
    cmp     r15, [rbx + JV_EOS1 + rcx * 8]
    je      .next
    inc     ecx
    cmp     ecx, 6
    jb      .ex
    mov     edi, r15d
    call    tok                             ; rax = bytes, rdx = length
    test    rdx, rdx
    jz      .next
    cmp     rdx, MAX_TOKLEN
    ja      .next
    cmp     rdx, 4                          ; "<|...|>": a special token's text
    jb      .el
    cmp     word [rax], 0x7C3C
    jne     .el
    cmp     word [rax + rdx - 2], 0x3E7C
    je      .next
.el:
    mov     rcx, [rbp + G_ELIG]
    bts     [rcx], r15
    mov     rcx, [rbp + G_SRT]
    mov     [rcx + r13 * 4], r15d
    inc     r13
    ; safe? rax = bytes, rdx = length; r8 = characters, r9 = position
    xor     r8d, r8d
    xor     r9d, r9d
.sc:
    cmp     r9, rdx
    jae     .safe
    movzx   ecx, byte [rax + r9]
    cmp     ecx, 0x80
    jae     .lead
    cmp     ecx, 0x20
    jb      .unsafe
    cmp     ecx, 0x7F
    je      .unsafe
    cmp     ecx, '"'
    je      .unsafe
    cmp     ecx, '\'
    je      .unsafe
    inc     r9
    inc     r8
    jmp     .sc
.lead:
    mov     [rsp + 8], rax
    mov     [rsp + 16], rdx
    mov     edi, ecx
    call    utf8_lead
    mov     r10d, eax
    mov     rax, [rsp + 8]
    mov     rdx, [rsp + 16]
    test    r10d, r10d
    jz      .unsafe
    inc     r9
    mov     ecx, r10d
    shr     ecx, 4
    and     ecx, 3                          ; continuation bytes
    mov     r11d, r10d
    shr     r11d, 8
    and     r11d, 0xFF                      ; lowest
    shr     r10d, 16                        ; highest
.cb:
    test    ecx, ecx
    jz      .c1
    cmp     r9, rdx
    jae     .unsafe
    movzx   edi, byte [rax + r9]
    cmp     edi, r11d
    jb      .unsafe
    cmp     edi, r10d
    ja      .unsafe
    mov     r11d, 0x80
    mov     r10d, 0xBF
    inc     r9
    dec     ecx
    jmp     .cb
.c1:
    inc     r8
    jmp     .sc
.safe:
    mov     rcx, [rbp + G_SAFE]
    bts     [rcx], r15
    mov     rcx, [rbp + G_CC]
    mov     [rcx + r15], r8b
    cmp     r8, [rbp + G_MAXCC]
    jbe     .cmax
    mov     [rbp + G_MAXCC], r8
.cmax:
    cmp     r8, CUM_N
    ja      .clong
    lea     rcx, [r8 - 1]                   ; its own length's set (summed below)
    imul    rcx, [rbp + G_BSZ]
    add     rcx, [rbp + G_CUM]
    bts     [rcx], r15
    jmp     .next
.clong:
    mov     rcx, [rbp + G_LONG]
    mov     rdx, [rbp + G_NLONG]
    mov     [rcx + rdx * 4], r15d
    inc     qword [rbp + G_NLONG]
    jmp     .next
.unsafe:
    mov     rcx, [rbp + G_USRT]
    mov     [rcx + r14 * 4], r15d
    inc     r14
.next:
    inc     r15
    jmp     .id
.sort:
    mov     [rbp + G_NE], r13
    mov     [rbp + G_UNE], r14
    mov     rsi, [rbp + G_CUM]              ; set k |= set k - 1: at most k characters
    mov     rdx, [rbp + G_BSZ]
    shr     rdx, 3                          ; words
    mov     r8d, CUM_N - 1
.cum:
    lea     rdi, [rsi + rdx * 8]
    xor     ecx, ecx
.cw:
    mov     rax, [rsi + rcx * 8]
    or      [rdi + rcx * 8], rax
    inc     rcx
    cmp     rcx, rdx
    jb      .cw
    mov     rsi, rdi
    dec     r8d
    jnz     .cum
    mov     rdi, [rbp + G_SRT]
    mov     rsi, r13
    mov     rdx, [rbp + G_TMP]
    call    msort
    mov     rdi, [rbp + G_USRT]
    mov     rsi, r14
    mov     rdx, [rbp + G_TMP]
    call    msort
    mov     rdi, [rbp + G_SRT]
    mov     rsi, r13
    mov     rdx, [rbp + G_LCP]
    mov     rcx, [rbp + G_GEND]
    call    lcp_groups
    mov     rdi, [rbp + G_USRT]
    mov     rsi, r14
    mov     rdx, [rbp + G_ULCP]
    mov     rcx, [rbp + G_UGEND]
    call    lcp_groups
    mov     qword [rbp + G_READY], 1
.ok:
    xor     eax, eax
    jmp     .ret
.fail:
    mov     rax, -1
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; The token mask
; ============================================================================

; dfs(rdi = sorted ids, rsi = lcp, rdx = gend, rcx = n, r8 = out): every id
; of the list whose bytes the matcher takes in turn gets its bit. rbx = arena.
; r12 = ids, r13 = lcp, r14 = i, r15 = levels fed, rbp = k;
; [rsp] gend, [rsp+8] n, [rsp+16] out, [rsp+24] refused level, [rsp+32]
; bytes, [rsp+40] length
dfs:
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    mov     r12, rdi
    mov     r13, rsi
    mov     [rsp], rdx
    mov     [rsp + 8], rcx
    mov     [rsp + 16], r8
    mov     qword [rsp + 24], -1
    xor     r14d, r14d
    xor     r15d, r15d
.loop:
    cmp     r14, [rsp + 8]
    jae     .end
    movzx   ebp, byte [r13 + r14]           ; shared with the id before
    mov     rax, [rsp + 24]
    test    rax, rax
    js      .back
    cmp     rbp, rax
    jg      .next                           ; has the refused prefix
    mov     qword [rsp + 24], -1
.back:
    cmp     r15, rbp
    jbe     .tok
    dec     r15
    mov     rdi, r15
    call    restore_level
    jmp     .back
.tok:
    mov     edi, [r12 + r14 * 4]
    call    tok
    mov     [rsp + 32], rax
    mov     [rsp + 40], rdx
    mov     rbp, r15                        ; k
.feed:
    cmp     rbp, [rsp + 40]
    jae     .allowed
    mov     rdi, rbp
    call    save_level
    mov     rax, [rsp + 32]
    movzx   edi, byte [rax + rbp]
    call    feed1
    test    eax, eax
    jz      .refused
    inc     rbp
    jmp     .feed
.refused:
    mov     rdi, rbp
    call    restore_level
    mov     r15, rbp
    test    rbp, rbp
    jnz     .deep
    mov     rax, [rsp + 32]                 ; at the first byte: skip its run
    movzx   eax, byte [rax]
    mov     rcx, [rsp]
    mov     r14d, [rcx + rax * 4]
    jmp     .loop
.deep:
    mov     [rsp + 24], rbp
    jmp     .next
.allowed:
    mov     r15, rbp
    mov     eax, [r12 + r14 * 4]
    mov     rcx, [rsp + 16]
    bts     [rcx], rax
.next:
    inc     r14
    jmp     .loop
.end:
    test    r15, r15
    jz      .ret
    dec     r15
    mov     rdi, r15
    call    restore_level
    jmp     .end
.ret:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; jg_mask(rdi = arena, rsi = out) -> rax = 1 if the end of text may come
; here; out: a bit per id, the ids allowed next. When nothing is, the end of
; text is (the grammar cannot go on).
jg_mask:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rsi
    lea     r13, [g_v]
    mov     r14, [r13 + G_V]
    add     r14, 63
    shr     r14, 6                          ; words
    xor     eax, eax
.z: mov     qword [r12 + rax * 8], 0
    inc     rax
    cmp     rax, r14
    jb      .z
    cmp     dword [rbx + H_DEAD], 0
    jne     .eos
    cmp     dword [rbx + H_DONE], 0
    jne     .fin
    ; inside a plain string's text: every safe token that fits, then the
    ; walk over the others only
    mov     eax, [rbx + H_DEPTH]
    dec     eax
    shl     eax, 5
    lea     rdx, [rbx + rax + H_STACK]
    mov     eax, [rdx + F_NODE]
    lea     rsi, [rbx + rax]
    cmp     byte [rsi + N_KIND], K_STR
    jne     .full
    cmp     word [rdx + F_ST], 1
    jne     .full
    cmp     dword [rdx + F_B], 0
    jne     .full
    cmp     dword [rsi + S_RX], 0
    jne     .full
    mov     ecx, [rsi + S_MAX]
    mov     r8, [r13 + G_SAFE]
    cmp     ecx, NOLIMIT
    jne     .lim
    xor     eax, eax                        ; no length limit: all of them
.all:
    mov     r9, [r8 + rax * 8]
    mov     [r12 + rax * 8], r9
    inc     rax
    cmp     rax, r14
    jb      .all
    jmp     .unsafe
.lim:
    sub     ecx, [rdx + F_A]                ; characters left
    cmp     rcx, [r13 + G_MAXCC]
    jae     .all0                           ; as good as no limit
    test    ecx, ecx
    jz      .unsafe
    mov     eax, ecx                        ; the set of at most that many
    cmp     eax, CUM_N
    jbe     .set
    mov     eax, CUM_N
.set:
    dec     eax
    imul    rax, [r13 + G_BSZ]
    add     rax, [r13 + G_CUM]
    xor     esi, esi
.cp:
    mov     r9, [rax + rsi * 8]
    mov     [r12 + rsi * 8], r9
    inc     rsi
    cmp     rsi, r14
    jb      .cp
    cmp     ecx, CUM_N
    jbe     .unsafe
    mov     r9, [r13 + G_LONG]              ; and the longer ones that fit
    mov     r10, [r13 + G_NLONG]
    mov     r11, [r13 + G_CC]
    xor     esi, esi
.lg:
    cmp     rsi, r10
    jae     .unsafe
    mov     eax, [r9 + rsi * 4]
    movzx   edi, byte [r11 + rax]
    inc     rsi
    cmp     edi, ecx
    ja      .lg
    bts     [r12], rax
    jmp     .lg
.all0:
    xor     eax, eax
    jmp     .all
.unsafe:
    mov     rdi, [r13 + G_USRT]
    mov     rsi, [r13 + G_ULCP]
    mov     rdx, [r13 + G_UGEND]
    mov     rcx, [r13 + G_UNE]
    mov     r8, r12
    call    dfs
    jmp     .fin
.full:
    mov     rdi, [r13 + G_SRT]
    mov     rsi, [r13 + G_LCP]
    mov     rdx, [r13 + G_GEND]
    mov     rcx, [r13 + G_NE]
    mov     r8, r12
    call    dfs
.fin:
    call    can_finish
    mov     r15d, eax
    test    eax, eax
    jz      .any
    call    set_eos
    jmp     .ret
.any:
    xor     eax, eax                        ; anything allowed?
    xor     ecx, ecx
.a: or      rcx, [r12 + rax * 8]
    inc     rax
    cmp     rax, r14
    jb      .a
    test    rcx, rcx
    jnz     .ret
.eos:
    xor     r15d, r15d
    call    set_eos
.ret:
    mov     eax, r15d
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; set_eos(): r12 = out, r13 = g_v: the end-of-text ids that can be sampled
set_eos:
    mov     rax, [r13 + G_EOS1]
    cmp     rax, [r13 + G_SAMPLE]
    jae     .2
    bts     [r12], rax
.2: mov     rax, [r13 + G_EOS2]
    cmp     rax, [r13 + G_SAMPLE]
    jae     .r
    bts     [r12], rax
.r: ret

; is_eos(edi = id) -> eax = 1 if an end-of-text id
is_eos:
    lea     rcx, [g_v]
    mov     eax, edi
    cmp     rax, [rcx + G_EOS1]
    je      .y
    cmp     rax, [rcx + G_EOS2]
    je      .y
    xor     eax, eax
    ret
.y: mov     eax, 1
    ret

; jg_check(rdi = arena, esi = id) -> rax = 1 if the token may come next;
; the state is left as it was
jg_check:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12d, esi
    cmp     dword [rbx + H_DEAD], 0
    jne     .no
    mov     edi, r12d
    call    is_eos
    test    eax, eax
    jz      .tok
    call    can_finish
    jmp     .ret
.tok:
    lea     rcx, [g_v]                      ; eligible?
    mov     rcx, [rcx + G_ELIG]
    bt      [rcx], r12
    jnc     .no
    mov     edi, r12d
    call    tok
    mov     r13, rax
    mov     r14, rdx
    xor     r15d, r15d
.f: cmp     r15, r14
    jae     .ok
    mov     rdi, r15
    call    save_level
    movzx   edi, byte [r13 + r15]
    call    feed1
    test    eax, eax
    jz      .bad
    inc     r15
    jmp     .f
.ok:
    mov     r12d, 1
    jmp     .undo
.bad:
    xor     r12d, r12d
    inc     r15                             ; the refused byte's level too
.undo:
    test    r15, r15
    jz      .done
    dec     r15
    mov     rdi, r15
    call    restore_level
    jmp     .undo
.done:
    mov     eax, r12d
    jmp     .ret
.no:
    xor     eax, eax
.ret:
    and     eax, 1
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; jg_accept(rdi = arena, esi = id) -> rax = 0, or 1: refused (dead from here)
jg_accept:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12d, esi
    mov     edi, r12d
    call    is_eos
    test    eax, eax
    jnz     .ok
    cmp     dword [rbx + H_DEAD], 0
    jne     .bad
    mov     edi, r12d
    call    tok
    mov     r13, rax
    mov     r14, rdx
    test    r14, r14
    jz      .bad
.f: test    r14, r14
    jz      .ok
    movzx   edi, byte [r13]
    call    feed1
    test    eax, eax
    jz      .bad
    inc     r13
    dec     r14
    jmp     .f
.ok:
    xor     eax, eax
    jmp     .ret
.bad:
    mov     dword [rbx + H_DEAD], 1
    mov     eax, 1
.ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; jg_feed_bytes(rdi = arena, rsi = bytes, rdx = n) -> rax = bytes accepted
jg_feed_bytes:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    xor     r14d, r14d
.l: cmp     r14, r13
    jae     .r
    xor     edi, edi
    call    save_level
    movzx   edi, byte [r12 + r14]
    call    feed1
    test    eax, eax
    jz      .bad
    inc     r14
    jmp     .l
.bad:
    xor     edi, edi
    call    restore_level
.r: mov     rax, r14
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; jg_can_finish(rdi = arena) -> rax
jg_can_finish:
    push    rbx
    mov     rbx, rdi
    call    can_finish
    and     eax, 1
    pop     rbx
    ret

; jg_reset(rdi = arena)
jg_reset:
    push    rbx
    mov     rbx, rdi
    call    matcher_reset
    pop     rbx
    ret

; jg_maskbuf() -> rax = a buffer of a bit per id (after jg_vocab)
jg_maskbuf:
    lea     rax, [g_v]
    mov     rax, [rax + G_BITS]
    ret

; jg_new() -> rax = a zeroed arena, or 0
jg_new:
    mov     edi, JG_ARENA
    jmp     mmap_anon

; ============================================================================
; Compiler. While it runs: rbx = arena, r15 = schema text, r14 = its length,
; r13 = the parser's position (parse only). An error writes its message and
; unwinds to jg_compile's caller (fail_raw, fail_path).
; ============================================================================

%define D_T             0
%define D_S             4
%define D_E             8
%define D_FIRST         12
%define D_NEXT          16
%define D_KS            20
%define D_KE            24
%define D_CNT           28
%define DT_OBJ          1
%define DT_ARR          2
%define DT_STR          3
%define DT_NUM          4
%define DT_TRUE         5
%define DT_FALSE        6
%define DT_NULL         7

%define KW_TYPE         0
%define KW_PROPS        1
%define KW_REQ          2
%define KW_ADDP         3
%define KW_ITEMS        4
%define KW_MINI         5
%define KW_MAXI         6
%define KW_MINL         7
%define KW_MAXL         8
%define KW_PAT          9
%define KW_FMT          10
%define KW_ENUM         11
%define KW_CONST        12
%define KW_MIN          13
%define KW_MAX          14
%define KW_XMIN         15
%define KW_XMAX         16
%define KW_ANYOF        17
%define KW_ONEOF        18
%define KW_ALLOF        19
%define KW_REF          20
%define KW_DEFS         21
%define KW_DEFN         22
%define KW_UNIQ         23
%define KW_N            24
%define KW_ANNOT        255

; ---- errors ----

; fail_raw(rdi = message): the message as it is, then unwind
fail_raw:
    lea     rsi, [rbx + H_ERR]
    xor     ecx, ecx
.l: mov     al, [rdi + rcx]
    mov     [rsi + rcx], al
    test    al, al
    jz      jg_unwind
    inc     ecx
    cmp     ecx, H_ERRMAX
    jb      .l
    mov     byte [rsi + rcx], 0
    jmp     jg_unwind

; fail_path(rdi = template, rsi = insert, rdx = its length, or -1: rsi is a
; number): "schema/<path>: " then the template, '%' replaced by the insert
; r8 = buffer, r9 = written
fail_path:
    mov     r10, rdi
    mov     r11, rsi
    mov     rbp, rdx
    lea     r8, [rbx + H_ERR]
    xor     r9d, r9d
    lea     rdi, [s_schema]
    call    err_cstr
    mov     r12d, [rbx + H_PBASE]
.p: cmp     r12d, [rbx + H_NPATH]
    jae     .t
    cmp     r12d, MAX_PATH                  ; only the segments stored
    jae     .t
    mov     al, '/'
    call    err_c
    mov     eax, r12d
    shl     eax, 4
    mov     rdi, [rbx + rax + H_PATH]
    mov     rsi, [rbx + rax + H_PATH + 8]
    test    rdi, rdi
    jz      .idx
    call    err_mem
    jmp     .pn
.idx:
    mov     rdi, rsi
    call    err_num
.pn:
    inc     r12d
    jmp     .p
.t: mov     al, ':'
    call    err_c
    mov     al, ' '
    call    err_c
.m: mov     al, [r10]
    inc     r10
    test    al, al
    jz      .z
    cmp     al, '%'
    jne     .c
    mov     rdi, r11
    mov     rsi, rbp
    cmp     rbp, -1
    je      .n
    call    err_mem
    jmp     .m
.n: call    err_num
    jmp     .m
.c: call    err_c
    jmp     .m
.z: mov     byte [r8 + r9], 0
    jmp     jg_unwind
; pieces: r8 = buffer, r9 = written (at most H_ERRMAX)
err_c:
    cmp     r9, H_ERRMAX
    jae     .r
    mov     [r8 + r9], al
    inc     r9
.r: ret
err_cstr:                                   ; rdi
.l: mov     al, [rdi]
    test    al, al
    jz      .r
    inc     rdi
    call    err_c
    jmp     .l
.r: ret
err_mem:                                    ; rdi = bytes, rsi = length
.l: test    rsi, rsi
    jz      .r
    mov     al, [rdi]
    inc     rdi
    dec     rsi
    call    err_c
    jmp     .l
.r: ret
err_num:                                    ; rdi = number
    sub     rsp, 40
    mov     rax, rdi
    xor     ecx, ecx
    mov     edi, 10
.d: xor     edx, edx
    div     rdi
    add     dl, '0'
    mov     [rsp + rcx], dl
    inc     ecx
    test    rax, rax
    jnz     .d
.o: dec     ecx
    mov     al, [rsp + rcx]
    call    err_c
    test    ecx, ecx
    jnz     .o
    add     rsp, 40
    ret

; back to jg_compile's caller with -1
jg_unwind:
    mov     rsp, [rbx + H_SP0]
    mov     rax, -1
    jmp     jg_compile.ret

; ---- path ----
; path_push(rdi = bytes, or 0: an index in rsi; rsi = length or index)
path_push:
    mov     eax, [rbx + H_NPATH]
    cmp     eax, MAX_PATH
    jae     .full
    mov     ecx, eax
    shl     ecx, 4
    mov     [rbx + rcx + H_PATH], rdi
    mov     [rbx + rcx + H_PATH + 8], rsi
.full:
    inc     eax
    mov     [rbx + H_NPATH], eax
    ret
path_pop2:
    sub     dword [rbx + H_NPATH], 2
    ret
path_pop:
    dec     dword [rbx + H_NPATH]
    ret

; ---- memory ----
; node_alloc(edi = bytes) -> eax = offset of zeroed memory, 8-aligned
node_alloc:
    mov     eax, [rbx + H_USED]
    add     eax, 7
    and     eax, -8
    lea     ecx, [rax + rdi]
    mov     edx, [rbx + H_DTOP]
    sub     edx, 256
    cmp     ecx, edx
    ja      nomem
    mov     [rbx + H_USED], ecx
    lea     rdx, [rbx + rax]
    mov     ecx, edi
.z: test    ecx, ecx
    jz      .r
    mov     byte [rdx], 0
    inc     rdx
    dec     ecx
    jmp     .z
.r: ret
nomem:
    lea     rdi, [s_e_big]
    jmp     fail_raw

; dom_new(edi = type) -> eax = a zeroed document node starting at r13
dom_new:
    mov     eax, [rbx + H_DTOP]
    sub     eax, 32
    mov     ecx, [rbx + H_USED]
    add     ecx, 4096
    cmp     eax, ecx
    jb      nomem
    mov     [rbx + H_DTOP], eax
    xor     ecx, ecx
    mov     [rbx + rax], rcx
    mov     [rbx + rax + 8], rcx
    mov     [rbx + rax + 16], rcx
    mov     [rbx + rax + 24], rcx
    mov     [rbx + rax + D_T], dil
    mov     [rbx + rax + D_S], r13d
    ret

; ---- the schema text ----
p_ws:
.l: cmp     r13, r14
    jae     .r
    movzx   eax, byte [r15 + r13]
    ISWS    eax, .s
.r: ret
.s: inc     r13
    jmp     .l

bad_json:
    lea     rdi, [s_e_json]
    jmp     fail_raw

; p_strspan(): a string at r13, checked; r13 after it
p_strspan:
    cmp     r13, r14
    jae     bad_json
    cmp     byte [r15 + r13], '"'
    jne     bad_json
    inc     r13
.l: cmp     r13, r14
    jae     bad_json
    movzx   eax, byte [r15 + r13]
    inc     r13
    cmp     eax, '"'
    je      .r
    cmp     eax, 0x20
    jb      bad_json
    cmp     eax, '\'
    jne     .l
    cmp     r13, r14
    jae     bad_json
    movzx   eax, byte [r15 + r13]
    inc     r13
    cmp     eax, 'u'
    je      .u
    lea     rcx, [s_escs]
.e: movzx   edx, byte [rcx]
    test    edx, edx
    jz      bad_json
    inc     rcx
    cmp     edx, eax
    jne     .e
    jmp     .l
.u: mov     ecx, 4
.h: cmp     r13, r14
    jae     bad_json
    movzx   edi, byte [r15 + r13]
    inc     r13
    push    rcx
    call    is_hex
    pop     rcx
    test    eax, eax
    jz      bad_json
    dec     ecx
    jnz     .h
    jmp     .l
.r: ret

; p_digits(): one or more digits at r13
p_digits:
    cmp     r13, r14
    jae     bad_json
    movzx   eax, byte [r15 + r13]
    sub     eax, '0'
    cmp     eax, 9
    ja      bad_json
.l: inc     r13
    cmp     r13, r14
    jae     .r
    movzx   eax, byte [r15 + r13]
    sub     eax, '0'
    cmp     eax, 9
    jbe     .l
.r: ret

; p_value(edi = depth) -> eax = document node; r13 after the value
; [rsp]: depth, this node, its last child, a key's start and end
p_value:
    push    rbp
    push    r12
    sub     rsp, 40
    mov     [rsp], edi
    cmp     edi, MAX_DOM_DEPTH
    jbe     .go
    lea     rdi, [s_e_deep]
    jmp     fail_raw
.go:
    call    p_ws
    cmp     r13, r14
    jae     bad_json
    movzx   eax, byte [r15 + r13]
    cmp     eax, '{'
    je      .obj
    cmp     eax, '['
    je      .arr
    cmp     eax, '"'
    je      .str
    cmp     eax, '-'
    je      .num
    lea     ecx, [rax - '0']
    cmp     ecx, 9
    jbe     .num
    mov     edi, DT_TRUE
    lea     rsi, [s_true]
    mov     edx, 4
    cmp     eax, 't'
    je      .word
    mov     edi, DT_FALSE
    lea     rsi, [s_false]
    mov     edx, 5
    cmp     eax, 'f'
    je      .word
    mov     edi, DT_NULL
    lea     rsi, [s_null]
    mov     edx, 4
    cmp     eax, 'n'
    je      .word
    jmp     bad_json
.word:
    lea     rcx, [r13 + rdx]
    cmp     rcx, r14
    ja      bad_json
    xor     ecx, ecx
.wl:
    mov     al, [rsi + rcx]
    lea     r8, [r13 + rcx]
    cmp     al, [r15 + r8]
    jne     bad_json
    inc     ecx
    cmp     ecx, edx
    jb      .wl
    mov     ebp, edx
    call    dom_new
    add     r13, rbp
    jmp     .end
.str:
    mov     edi, DT_STR
    call    dom_new
    mov     ebp, eax
    call    p_strspan
    mov     eax, ebp
    jmp     .end
.num:
    mov     edi, DT_NUM
    call    dom_new
    mov     ebp, eax
    cmp     byte [r15 + r13], '-'
    jne     .n1
    inc     r13
.n1:
    cmp     r13, r14
    jae     bad_json
    cmp     byte [r15 + r13], '0'
    jne     .n2
    inc     r13
    jmp     .n3
.n2:
    call    p_digits
.n3:
    cmp     r13, r14
    jae     .n5
    movzx   eax, byte [r15 + r13]
    cmp     eax, '.'
    jne     .n4
    inc     r13
    call    p_digits
    cmp     r13, r14
    jae     .n5
    movzx   eax, byte [r15 + r13]
.n4:
    cmp     eax, 'e'
    je      .ne
    cmp     eax, 'E'
    jne     .n5
.ne:
    inc     r13
    cmp     r13, r14
    jae     bad_json
    movzx   eax, byte [r15 + r13]
    cmp     eax, '+'
    je      .ns
    cmp     eax, '-'
    jne     .nd
.ns:
    inc     r13
.nd:
    call    p_digits
.n5:
    mov     eax, ebp
    jmp     .end
.obj:
    mov     edi, DT_OBJ
    call    dom_new
    mov     ebp, eax                        ; the object
    xor     r12d, r12d                      ; its last member
    inc     r13
    call    p_ws
    cmp     r13, r14
    jae     bad_json
    cmp     byte [r15 + r13], '}'
    jne     .om
    inc     r13
    jmp     .cend
.om:
    call    p_ws
    mov     [rsp + 8], r13                  ; key start
    call    p_strspan
    mov     [rsp + 16], r13                 ; key end
    call    p_ws
    cmp     r13, r14
    jae     bad_json
    cmp     byte [r15 + r13], ':'
    jne     bad_json
    inc     r13
    mov     edi, [rsp]
    inc     edi
    call    p_value
    mov     ecx, [rsp + 8]
    mov     [rbx + rax + D_KS], ecx
    mov     ecx, [rsp + 16]
    mov     [rbx + rax + D_KE], ecx
    call    pv_link
    call    p_ws
    cmp     r13, r14
    jae     bad_json
    movzx   eax, byte [r15 + r13]
    inc     r13
    cmp     eax, ','
    je      .om
    cmp     eax, '}'
    jne     bad_json
    jmp     .cend
.arr:
    mov     edi, DT_ARR
    call    dom_new
    mov     ebp, eax
    xor     r12d, r12d
    inc     r13
    call    p_ws
    cmp     r13, r14
    jae     bad_json
    cmp     byte [r15 + r13], ']'
    jne     .am
    inc     r13
    jmp     .cend
.am:
    mov     edi, [rsp]
    inc     edi
    call    p_value
    call    pv_link
    call    p_ws
    cmp     r13, r14
    jae     bad_json
    movzx   eax, byte [r15 + r13]
    inc     r13
    cmp     eax, ','
    je      .am
    cmp     eax, ']'
    jne     bad_json
.cend:
    mov     eax, ebp
.end:                                       ; eax = the node; it ends at r13
    mov     [rbx + rax + D_E], r13d
    add     rsp, 40
    pop     r12
    pop     rbp
    ret
; append child eax to ebp (its last child r12d)
pv_link:
    inc     dword [rbx + rbp + D_CNT]
    test    r12d, r12d
    jnz     .n
    mov     [rbx + rbp + D_FIRST], eax
    jmp     .r
.n: mov     [rbx + r12 + D_NEXT], eax
.r: mov     r12d, eax
    ret

; ---- helpers ----
; name_lookup(rdi = table, rsi = name, rdx = length) -> eax = value byte, or -1
name_lookup:
.l: movzx   ecx, byte [rdi]
    test    ecx, ecx
    jz      .no
    movzx   r8d, byte [rdi + 1]
    lea     r9, [rdi + 2]
    cmp     rcx, rdx
    jne     .nx
    xor     r10d, r10d
.c: cmp     r10, rdx
    jae     .y
    mov     al, [r9 + r10]
    cmp     al, [rsi + r10]
    jne     .nx
    inc     r10
    jmp     .c
.nx:
    lea     rdi, [r9 + rcx]
    jmp     .l
.y: mov     eax, r8d
    ret
.no:
    mov     eax, -1
    ret

; d_raw(edi = node) -> rax = text, rdx = length
d_raw:
    mov     eax, [rbx + rdi + D_S]
    mov     edx, [rbx + rdi + D_E]
    sub     edx, eax
    add     rax, r15
    ret

; d_inner(edi = string node) -> rax = text inside the quotes, rdx = length
d_inner:
    call    d_raw
    inc     rax
    sub     rdx, 2
    ret

; mem_eq(rdi, rsi, rdx = length) -> eax
mem_eq:
    xor     ecx, ecx
.l: cmp     rcx, rdx
    jae     .y
    mov     al, [rdi + rcx]
    cmp     al, [rsi + rcx]
    jne     .n
    inc     rcx
    jmp     .l
.y: mov     eax, 1
    ret
.n: xor     eax, eax
    ret

; ---- jg_compile ----
; jg_compile(rdi = arena, esi = kind: 1 any object, 2 schema, rdx = text,
; rcx = length) -> rax = 0, or -1 (the message at arena + JG_ERR)
jg_compile:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     [rbx + H_SP0], rsp
    mov     [rbx + H_KIND], esi
    mov     dword [rbx + H_USED], H_NODES
    mov     dword [rbx + H_DTOP], JG_ARENA
    xor     eax, eax
    mov     [rbx + H_ANY], eax
    mov     [rbx + H_NDEF], eax
    mov     [rbx + H_NPATH], eax
    mov     [rbx + H_NDEFER], eax
    mov     [rbx + H_PBASE], eax
    mov     [rbx + H_NEST], eax
    mov     [rbx + H_RXDEP], eax
    mov     [rbx + H_NPAT], eax
    mov     [rbx + H_ROOT], eax
    mov     byte [rbx + H_ERR], 0
    mov     r15, rdx
    mov     r14, rcx
    cmp     esi, 1
    jne     .schema
    call    any_node                        ; any object: the generic object
    mov     eax, [rbx + rax + Y_ENT]
    jmp     .root
.schema:
    cmp     r14, MAX_SCHEMA
    jbe     .parse
    lea     rdi, [s_e_size]
    jmp     fail_raw
.parse:
    xor     r13d, r13d
    mov     edi, 1
    call    p_value
    mov     ebp, eax                        ; the document
    call    p_ws
    cmp     r13, r14
    jne     bad_json
    ; definitions: entry 0 is the root ("#"), then $defs / definitions
    mov     dword [rbx + H_DEFS], -1
    mov     dword [rbx + H_DEFS + 4], -1
    mov     [rbx + H_DEFS + 8], ebp
    mov     dword [rbx + H_DEFS + 12], 0
    mov     dword [rbx + H_NDEF], 1
    cmp     byte [rbx + rbp], DT_OBJ
    jne     .comp
    mov     r12d, [rbx + rbp + D_FIRST]
.mem:
    test    r12d, r12d
    jz      .comp
    mov     r13d, [rbx + r12 + D_KS]
    inc     r13d                            ; key start (inside the quotes)
    mov     edx, [rbx + r12 + D_KE]
    dec     edx
    sub     edx, r13d                       ; its length
    cmp     edx, 5
    jne     .dn
    lea     rdi, [r15 + r13]
    lea     rsi, [s_k_defs]
    call    mem_eq
    test    eax, eax
    jz      .nxt
    xor     ecx, ecx                        ; kind 0: $defs
    jmp     .isdef
.dn:
    cmp     edx, 11
    jne     .nxt
    lea     rdi, [r15 + r13]
    lea     rsi, [s_k_defn]
    call    mem_eq
    test    eax, eax
    jz      .nxt
    mov     ecx, 1                          ; kind 1: definitions
.isdef:
    mov     [rsp], ecx
    cmp     byte [rbx + r12], DT_OBJ
    je      .dl
    lea     rdi, [s_e_defsobj]
    lea     rsi, [r15 + r13]
    mov     edx, [rbx + r12 + D_KE]
    dec     edx
    sub     edx, r13d
    jmp     fail_path
.dl:
    mov     r13d, [rbx + r12 + D_FIRST]
.d1:
    test    r13d, r13d
    jz      .nxt
    mov     edi, [rbx + r13 + D_KS]
    inc     edi
    mov     esi, [rbx + r13 + D_KE]
    dec     esi
    mov     edx, [rsp]
    mov     ecx, r13d
    call    def_add
    mov     r13d, [rbx + r13 + D_NEXT]
    jmp     .d1
.nxt:
    mov     r12d, [rbx + r12 + D_NEXT]
    jmp     .mem
.comp:
    mov     edi, ebp
    call    cs_compile
    mov     ebp, eax
    ; $ref cycles that never write a byte
    xor     r12d, r12d
.rc:
    cmp     r12d, [rbx + H_NDEF]
    jae     .defer
    mov     eax, r12d
    shl     eax, 4
    mov     eax, [rbx + rax + H_DEFS + 12]
    inc     r12d
    test    eax, eax
    jz      .rc
    xor     ecx, ecx
.rf:
    cmp     byte [rbx + rax], K_REF
    jne     .rc
    mov     eax, [rbx + rax + R_TGT]
    inc     ecx
    cmp     ecx, 64
    jbe     .rf
    lea     rdi, [s_e_cycle]
    xor     edx, edx
    jmp     fail_path
.defer:                                     ; anyOf nodes with a branch in recursion
    xor     r12d, r12d
.df:
    cmp     r12d, [rbx + H_NDEFER]
    jae     .done
    mov     eax, [rbx + r12 * 4 + H_DEFER]
    lea     r13, [rbx + rax]                ; the node
    mov     r14d, [r13 + Y_N]
    lea     r15, [r13 + Y_ENT]
    mov     dword [rsp], 0                  ; seen
.db:
    test    r14d, r14d
    jz      .dset
    mov     edi, [r15]
    call    node_cls
    test    eax, [rsp]
    jz      .dok
    lea     rdi, [s_e_anyof]
    xor     edx, edx
    jmp     fail_path
.dok:
    or      [rsp], eax
    mov     [r15 + 4], eax
    add     r15, 8
    dec     r14d
    jmp     .db
.dset:
    mov     eax, [rsp]
    mov     [r13 + N_CLS], al
    inc     r12d
    jmp     .df
.done:
    mov     eax, ebp
.root:
    mov     edi, eax
    call    resolve
    mov     [rbx + H_ROOT], eax
    call    matcher_reset
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; def_add(edi = name start, esi = name end, edx = kind, ecx = document node);
; the same kind and name again: the later one counts
def_add:
    push    rbp
    push    r12
    push    r13
    sub     rsp, 32
    mov     [rsp], edi
    mov     [rsp + 4], esi
    mov     [rsp + 8], edx
    mov     [rsp + 12], ecx
    mov     r12d, 1
.l: cmp     r12d, [rbx + H_NDEF]
    jae     .add
    mov     eax, r12d
    shl     eax, 4
    lea     r13, [rbx + rax + H_DEFS]
    mov     eax, [r13 + 4]
    shr     eax, 31
    cmp     eax, [rsp + 8]
    jne     .n
    mov     edx, [r13 + 4]
    and     edx, 0x7FFFFFFF
    sub     edx, [r13]
    mov     eax, [rsp + 4]
    sub     eax, [rsp]
    cmp     edx, eax
    jne     .n
    mov     edi, [r13]
    add     rdi, r15
    mov     esi, [rsp]
    add     rsi, r15
    call    mem_eq
    test    eax, eax
    jz      .n
    mov     eax, [rsp + 12]
    mov     [r13 + 8], eax
    jmp     .r
.n: inc     r12d
    jmp     .l
.add:
    cmp     r12d, MAX_DEFS
    jb      .ok
    lea     rdi, [s_e_defs]
    xor     edx, edx
    jmp     fail_path
.ok:
    mov     eax, r12d
    shl     eax, 4
    lea     r13, [rbx + rax + H_DEFS]
    mov     eax, [rsp]
    mov     [r13], eax
    mov     eax, [rsp + 8]
    shl     eax, 31
    or      eax, [rsp + 4]
    mov     [r13 + 4], eax
    mov     eax, [rsp + 12]
    mov     [r13 + 8], eax
    mov     dword [r13 + 12], 0
    inc     r12d
    mov     [rbx + H_NDEF], r12d
.r: add     rsp, 32
    pop     r13
    pop     r12
    pop     rbp
    ret

; ---- the generic value (json_object, {}) ----
; any_node() -> eax = the any-value node: an anyOf of a generic object,
; array, string, number and false / null / true, built once per compile
any_node:
    mov     eax, [rbx + H_ANY]
    test    eax, eax
    jz      .mk
    ret
.mk:
    push    rbp
    push    r12
    push    r13
    mov     edi, Y_ENT + 5 * 8
    call    node_alloc
    mov     ebp, eax                        ; the anyOf
    mov     [rbx + H_ANY], eax
    mov     byte [rbx + rbp + N_KIND], K_ANYOF
    mov     byte [rbx + rbp + N_CLS], C_ALL
    mov     dword [rbx + rbp + Y_N], 5
    mov     edi, 16                         ; string
    call    node_alloc
    mov     r12d, eax
    mov     byte [rbx + r12 + N_KIND], K_STR
    mov     byte [rbx + r12 + N_CLS], C_STR
    mov     dword [rbx + r12 + S_MAX], NOLIMIT
    mov     edi, O_ENT                      ; object
    call    node_alloc
    mov     r13d, eax
    mov     byte [rbx + r13 + N_KIND], K_OBJ
    mov     byte [rbx + r13 + N_FLAGS], 1
    mov     byte [rbx + r13 + N_CLS], C_OBJ
    mov     [rbx + r13 + O_KEYN], r12d
    mov     [rbx + r13 + O_VALN], ebp
    mov     [rbx + rbp + Y_ENT], r13d
    mov     dword [rbx + rbp + Y_ENT + 4], C_OBJ
    mov     [rbx + rbp + Y_ENT + 16], r12d
    mov     dword [rbx + rbp + Y_ENT + 20], C_STR
    mov     edi, 16                         ; array
    call    node_alloc
    mov     byte [rbx + rax + N_KIND], K_ARR
    mov     byte [rbx + rax + N_CLS], C_ARR
    mov     [rbx + rax + A_ITEM], ebp
    mov     dword [rbx + rax + A_MAX], NOLIMIT
    mov     [rbx + rbp + Y_ENT + 8], eax
    mov     dword [rbx + rbp + Y_ENT + 12], C_ARR
    xor     edi, edi                        ; number
    mov     esi, NUM_INT
    mov     edx, NUM_FRAC
    call    num_new
    mov     [rbx + rbp + Y_ENT + 24], eax
    mov     dword [rbx + rbp + Y_ENT + 28], C_NUM
    lea     rdi, [lits_fnt]                 ; false, null, true
    call    lit_static
    mov     [rbx + rbp + Y_ENT + 32], eax
    movzx   ecx, byte [rbx + rax + N_CLS]
    mov     [rbx + rbp + Y_ENT + 36], ecx
    mov     eax, ebp
    pop     r13
    pop     r12
    pop     rbp
    ret

; num_new(edi = 1 integer, esi = integer digits, edx = decimals) -> eax: a
; number node with the widest bounds
num_new:
    push    rbp
    push    r12
    push    r13
    mov     ebp, edi
    mov     r12d, esi
    mov     r13d, edx
    mov     edi, U_SZ
    call    node_alloc
    mov     byte [rbx + rax + N_KIND], K_NUM
    mov     [rbx + rax + N_FLAGS], bpl
    mov     byte [rbx + rax + N_CLS], C_NUM
    mov     [rbx + rax + U_CAP], r12d
    mov     [rbx + rax + U_F], r13d
    lea     rcx, [pow10]
    mov     rdx, [rcx + r13 * 8]
    mov     [rbx + rax + U_S], rdx
    mov     rdx, [rcx + 18 * 8]
    dec     rdx                             ; 10^18 - 1
    mov     [rbx + rax + U_HI], rdx
    neg     rdx
    mov     [rbx + rax + U_LO], rdx
    pop     r13
    pop     r12
    pop     rbp
    ret

; lit_static(rdi = list: u8 count, then {u8 length, bytes}, sorted) -> eax:
; a literal node of them
lit_static:
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12, rdi
    movzx   r13d, byte [r12]
    inc     r12
    lea     edi, [r13 * 8 + T_ENT]
    call    node_alloc
    mov     ebp, eax
    mov     byte [rbx + rbp + N_KIND], K_LIT
    mov     [rbx + rbp + T_N], r13d
    xor     r14d, r14d
.l: cmp     r14d, r13d
    jae     .d
    movzx   esi, byte [r12]
    lea     rdi, [r12 + 1]
    lea     r12, [r12 + rsi + 1]
    call    lit_copy
    lea     rcx, [rbx + rbp + T_ENT]
    mov     [rcx + r14 * 8], eax
    mov     [rcx + r14 * 8 + 4], edx
    inc     r14d
    jmp     .l
.d: mov     edi, ebp
    call    lit_cls
    mov     eax, ebp
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; lit_copy(rdi = bytes, rsi = length) -> eax = arena offset of a copy, edx = length
lit_copy:
    push    rbp
    push    r12
    sub     rsp, 8
    mov     rbp, rdi
    mov     r12, rsi
    mov     edi, r12d
    call    node_alloc
    xor     ecx, ecx
.l: cmp     rcx, r12
    jae     .d
    mov     dl, [rbp + rcx]
    lea     rsi, [rax + rcx]
    mov     [rbx + rsi], dl
    inc     rcx
    jmp     .l
.d: mov     edx, r12d
    add     rsp, 8
    pop     r12
    pop     rbp
    ret

; lit_cls(edi = literal node): its classes, from the literals' first bytes
lit_cls:
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    lea     rbp, [rbx + rdi]
    mov     r12d, [rbp + T_N]
    lea     r13, [rbp + T_ENT]
    xor     r14d, r14d
.l: test    r12d, r12d
    jz      .d
    mov     eax, [r13]
    add     r13, 8
    movzx   edi, byte [rbx + rax]
    call    byte_class
    or      r14d, eax
    dec     r12d
    jmp     .l
.d: mov     [rbp + N_CLS], r14b
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; lit_sort(edi = literal node): entries by bytes, a prefix before what it
; starts (insertion sort)
lit_sort:
    push    r12
    push    r13
    lea     r8, [rbx + rdi + T_ENT]
    mov     r9d, [rbx + rdi + T_N]
    mov     r10d, 1                         ; i
.i: cmp     r10d, r9d
    jae     .r
    mov     r11, [r8 + r10 * 8]             ; the entry to place
    mov     ecx, r10d                       ; j
.j: test    ecx, ecx
    jz      .put
    mov     rdx, [r8 + rcx * 8 - 8]         ; the one before: greater than r11?
    mov     r12, rdx
    shr     r12, 32                         ; its length
    mov     r13, r11
    shr     r13, 32
    mov     rax, r12
    cmp     rax, r13
    cmova   rax, r13
    xor     esi, esi
.c: cmp     rsi, rax
    jae     .len
    mov     edi, edx
    add     rdi, rsi
    push    rax
    mov     al, [rbx + rdi]
    mov     edi, r11d
    add     rdi, rsi
    cmp     al, [rbx + rdi]
    pop     rax
    ja      .shift
    jb      .put
    inc     rsi
    jmp     .c
.len:
    cmp     r12, r13
    jbe     .put
.shift:
    mov     [r8 + rcx * 8], rdx
    dec     ecx
    jmp     .j
.put:
    mov     [r8 + rcx * 8], r11
    inc     r10d
    jmp     .i
.r: pop     r13
    pop     r12
    ret

; ---- cs_compile(edi = document node) -> eax = node ----
; frame: [rsp] slots (24 x u32: the member's document node), [rsp+96] type
; numbers, [rsp+104] the typed branches, [rsp+136] a name (ptr, length),
; [rsp+152] the node, [rsp+156] others
cs_compile:
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 168
    mov     [rsp + 152], edi
    mov     eax, [rbx + H_NEST]             ; schemas inside schemas, "$ref" too
    inc     eax
    mov     [rbx + H_NEST], eax
    cmp     eax, MAX_NEST
    jbe     .nest
    lea     rdi, [s_e_deep]
    jmp     fail_raw
.nest:
    cmp     byte [rbx + rdi], DT_OBJ
    je      .obj
    lea     rdi, [s_e_notobj]
    xor     edx, edx
    jmp     fail_path
.obj:
    xor     eax, eax
.z: mov     qword [rsp + rax * 8], 0
    inc     eax
    cmp     eax, KW_N / 2
    jb      .z
    xor     r12d, r12d                      ; keywords present
    mov     ebp, [rbx + rdi + D_FIRST]
.k: test    ebp, ebp
    jz      .kd
    mov     r13d, [rbx + rbp + D_KS]
    inc     r13d
    mov     r14d, [rbx + rbp + D_KE]
    dec     r14d
    lea     rdi, [kw_table]
    lea     rsi, [r15 + r13]
    mov     edx, r14d
    sub     edx, r13d
    call    name_lookup
    cmp     eax, -1
    jne     .kf
    lea     rdi, [s_e_kw]
    lea     rsi, [r15 + r13]
    mov     edx, r14d
    sub     edx, r13d
    jmp     fail_path
.kf:
    cmp     eax, KW_ANNOT
    je      .kn
    cmp     dword [rsp + rax * 4], 0
    jne     .ks
    inc     r12d
.ks:
    mov     [rsp + rax * 4], ebp
.kn:
    mov     ebp, [rbx + rbp + D_NEXT]
    jmp     .k
.kd:
    cmp     dword [rsp + KW_DEFS * 4], 0    ; others: not counting $defs, definitions
    je      .k1
    dec     r12d
.k1:
    cmp     dword [rsp + KW_DEFN * 4], 0
    je      .k2
    dec     r12d
.k2:
    mov     [rsp + 156], r12d
    mov     edi, [rsp + KW_REF * 4]
    test    edi, edi
    jz      .allof
    cmp     r12d, 1
    jbe     .ref
    lea     rdi, [s_e_nextref]
    xor     edx, edx
    jmp     fail_path
.ref:
    call    cs_ref
    jmp     .ret
.allof:
    mov     ebp, [rsp + KW_ALLOF * 4]
    test    ebp, ebp
    jz      .any
    cmp     r12d, 1
    ja      .allbad
    cmp     byte [rbx + rbp], DT_ARR
    jne     .allbad
    cmp     dword [rbx + rbp + D_CNT], 1
    jne     .allbad
    lea     rdi, [s_k_allof]
    mov     esi, 5
    call    path_push
    xor     edi, edi
    xor     esi, esi
    call    path_push
    mov     edi, [rbx + rbp + D_FIRST]
    call    cs_compile
    mov     r12d, eax
    call    path_pop2
    mov     eax, r12d
    jmp     .ret
.allbad:
    lea     rdi, [s_e_allof]
    xor     edx, edx
    jmp     fail_path
.any:
    mov     r13d, KW_ANYOF                  ; anyOf, then oneOf
    lea     r14, [s_k_anyof]
.a1:
    mov     ebp, [rsp + r13 * 4]
    test    ebp, ebp
    jnz     .a2
    cmp     r13d, KW_ONEOF
    je      .enum
    mov     r13d, KW_ONEOF
    lea     r14, [s_k_oneof]
    jmp     .a1
.a2:
    cmp     r12d, 1
    jbe     .a3
    lea     rdi, [s_e_nextany]
    mov     rsi, r14
    mov     edx, 5
    jmp     fail_path
.a3:
    cmp     byte [rbx + rbp], DT_ARR
    jne     .a4
    mov     eax, [rbx + rbp + D_CNT]
    test    eax, eax
    jz      .a4
    cmp     eax, MAX_BRANCH
    jbe     .a5
.a4:
    lea     rdi, [s_e_anyarr]
    mov     rsi, r14
    mov     edx, 5
    jmp     fail_path
.a5:
    mov     ebp, [rbx + rbp + D_FIRST]      ; the branches, into the slots' place
    xor     r12d, r12d
.a6:
    test    ebp, ebp
    jz      .a7
    mov     rdi, r14
    mov     esi, 5
    call    path_push
    xor     edi, edi
    mov     esi, r12d
    call    path_push
    mov     edi, ebp
    call    cs_compile
    mov     [rsp + r12 * 4], eax
    call    path_pop2
    inc     r12d
    mov     ebp, [rbx + rbp + D_NEXT]
    jmp     .a6
.a7:
    mov     rdi, rsp
    mov     esi, r12d
    call    cs_anyof
    jmp     .ret
.enum:
    mov     ebp, [rsp + KW_ENUM * 4]
    mov     r13d, [rsp + KW_CONST * 4]
    mov     eax, ebp
    or      eax, r13d
    jz      .type
    test    ebp, ebp
    jz      .e1
    test    r13d, r13d
    jz      .e1
    lea     rdi, [s_e_enumconst]
    xor     edx, edx
    jmp     fail_path
.e1:
    test    ebp, ebp
    jz      .const
    cmp     byte [rbx + rbp], DT_ARR        ; enum: its values
    jne     .e2
    mov     esi, [rbx + rbp + D_CNT]
    test    esi, esi
    jz      .e2
    cmp     esi, MAX_ENUM
    jbe     .e3
.e2:
    lea     rdi, [s_e_enumarr]
    xor     edx, edx
    jmp     fail_path
.const:
    mov     edi, r13d                       ; const: one value
    mov     esi, 1
    lea     rdx, [s_k_const]
    mov     ecx, 5
    call    cs_lit
    jmp     .ret
.e3:
    mov     edi, [rbx + rbp + D_FIRST]
    lea     rdx, [s_k_enum]
    mov     ecx, 4
    call    cs_lit
    jmp     .ret
.type:
    mov     ebp, [rsp + KW_TYPE * 4]
    test    ebp, ebp
    jnz     .t2
    xor     edi, edi                        ; no type: from the keywords
    cmp     dword [rsp + KW_PROPS * 4], 0
    jne     .t1
    mov     edi, 1
    cmp     dword [rsp + KW_ITEMS * 4], 0
    jne     .t1
    call    any_node
    jmp     .ret
.t1:
    mov     rsi, rsp
    call    cs_typed
    jmp     .ret
.t2:
    cmp     byte [rbx + rbp], DT_STR
    jne     .t3
    mov     r13d, ebp                       ; one type name: a list of one
    mov     r14d, 1
    jmp     .t5
.t3:
    cmp     byte [rbx + rbp], DT_ARR
    jne     .t4
    mov     r14d, [rbx + rbp + D_CNT]
    test    r14d, r14d
    jz      .t4
    cmp     r14d, 7
    ja      .t4
    mov     r13d, [rbx + rbp + D_FIRST]
    mov     eax, r13d
.t31:
    test    eax, eax
    jz      .t5
    cmp     byte [rbx + rax], DT_STR
    jne     .t4
    mov     eax, [rbx + rax + D_NEXT]
    jmp     .t31
.t4:
    lea     rdi, [s_e_type]
    xor     edx, edx
    jmp     fail_path
.t5:
    mov     ebp, r13d                       ; every name known?
    xor     r12d, r12d
.t51:
    cmp     r12d, r14d
    jae     .t6
    mov     edi, ebp
    call    d_inner
    mov     [rsp + 136], rax
    mov     [rsp + 144], rdx
    lea     rdi, [type_table]
    mov     rsi, rax
    call    name_lookup
    cmp     eax, -1
    jne     .t52
    lea     rdi, [s_e_typename]
    mov     rsi, [rsp + 136]
    mov     rdx, [rsp + 144]
    jmp     fail_path
.t52:
    mov     [rsp + r12 + 96], al
    inc     r12d
    mov     ebp, [rbx + rbp + D_NEXT]
    jmp     .t51
.t6:
    xor     r12d, r12d                      ; each type: a branch
.t61:
    cmp     r12d, r14d
    jae     .t62
    movzx   edi, byte [rsp + r12 + 96]
    mov     rsi, rsp
    call    cs_typed
    mov     [rsp + r12 * 4 + 104], eax
    inc     r12d
    jmp     .t61
.t62:
    mov     eax, [rsp + 104]
    cmp     r14d, 1
    je      .ret
    lea     rdi, [rsp + 104]
    mov     esi, r14d
    call    cs_anyof
.ret:
    dec     dword [rbx + H_NEST]
    add     rsp, 168
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; cs_anyof(rdi = branch nodes (u32), esi = count) -> eax: one branch alone,
; or an anyOf node (branches must differ in their values' first byte; one
; that is a reference still being compiled waits for the end)
cs_anyof:
    cmp     esi, 1
    jne     .mk
    mov     eax, [rdi]
    ret
.mk:
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12, rdi
    mov     r13d, esi
    lea     edi, [rsi * 8 + Y_ENT]
    call    node_alloc
    mov     ebp, eax
    mov     byte [rbx + rbp + N_KIND], K_ANYOF
    mov     [rbx + rbp + Y_N], r13d
    xor     r14d, r14d                      ; seen
    mov     dword [rsp], 0                  ; deferred
    xor     r15d, r15d                      ; i
.l: cmp     r15d, r13d
    jae     .d
    mov     edi, [r12 + r15 * 4]
    lea     rcx, [rbx + rbp + Y_ENT]
    mov     [rcx + r15 * 8], edi
    cmp     byte [rbx + rdi + N_KIND], K_REF
    jne     .c
    cmp     dword [rbx + rdi + R_TGT], 0
    jne     .c
    mov     dword [rsp], 1
    jmp     .n
.c: call    node_cls
    lea     rcx, [rbx + rbp + Y_ENT]
    mov     [rcx + r15 * 8 + 4], eax
    test    eax, r14d
    jz      .o
    lea     rdi, [s_e_anyof]
    xor     edx, edx
    jmp     fail_path
.o: or      r14d, eax
.n: inc     r15d
    jmp     .l
.d: mov     [rbx + rbp + N_CLS], r14b
    cmp     dword [rsp], 0
    je      .r
    mov     eax, [rbx + H_NDEFER]
    cmp     eax, MAX_DEFER
    jb      .df
    lea     rdi, [s_e_defer]
    xor     edx, edx
    jmp     fail_path
.df:
    mov     [rbx + rax * 4 + H_DEFER], ebp
    inc     eax
    mov     [rbx + H_NDEFER], eax
.r: mov     eax, ebp
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; cs_lit(edi = first value, esi = count, rdx = keyword, rcx = its length) ->
; eax: a literal node of the values' texts
cs_lit:
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 24
    mov     r12d, edi
    mov     r13d, esi
    mov     [rsp], rdx
    mov     [rsp + 8], rcx
    lea     edi, [rsi * 8 + T_ENT]
    call    node_alloc
    mov     ebp, eax
    mov     byte [rbx + rbp + N_KIND], K_LIT
    mov     [rbx + rbp + T_N], r13d
    xor     r14d, r14d
.l: cmp     r14d, r13d
    jae     .d
    cmp     byte [rbx + r12], DT_OBJ
    je      .bad
    cmp     byte [rbx + r12], DT_ARR
    je      .bad
    mov     edi, r12d
    call    d_raw
    mov     rdi, rax
    mov     rsi, rdx
    call    lit_copy
    lea     rcx, [rbx + rbp + T_ENT]
    mov     [rcx + r14 * 8], eax
    mov     [rcx + r14 * 8 + 4], edx
    inc     r14d
    mov     r12d, [rbx + r12 + D_NEXT]
    jmp     .l
.bad:
    lea     rdi, [s_e_enumval]
    mov     rsi, [rsp]
    mov     rdx, [rsp + 8]
    jmp     fail_path
.d: mov     edi, ebp
    call    lit_sort
    mov     edi, ebp
    call    lit_cls
    mov     eax, ebp
    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; cs_ref(edi = the "$ref" value) -> eax: the definition's reference node
; (made, and its target compiled, the first time)
; rbp = the text, r12 = its length, r13d = entry, r14 = prefix length
cs_ref:
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 24
    cmp     byte [rbx + rdi], DT_STR
    je      .s
    lea     rdi, [s_e_refstr]
    xor     edx, edx
    jmp     fail_path
.s: call    d_inner
    mov     rbp, rax
    mov     r12, rdx
    cmp     r12, 1
    jne     .p
    cmp     byte [rbp], '#'
    jne     .p
    xor     r13d, r13d                      ; "#": entry 0
    jmp     .have
.p: mov     dword [rsp], 0                  ; kind 0: "#/$defs/"
    mov     r14d, 8
    cmp     r12, r14
    jbe     .p2
    mov     rdi, rbp
    lea     rsi, [s_p_defs]
    mov     rdx, r14
    call    mem_eq
    test    eax, eax
    jnz     .name
.p2:
    mov     dword [rsp], 1                  ; kind 1: "#/definitions/"
    mov     r14d, 14
    cmp     r12, r14
    jbe     .bad
    mov     rdi, rbp
    lea     rsi, [s_p_defn]
    mov     rdx, r14
    call    mem_eq
    test    eax, eax
    jz      .bad
.name:
    mov     rcx, r14                        ; no '/' in the name
.sl:
    cmp     rcx, r12
    jae     .find
    cmp     byte [rbp + rcx], '/'
    je      .bad
    inc     rcx
    jmp     .sl
.find:
    mov     r13d, 1
.f: cmp     r13d, [rbx + H_NDEF]
    jae     .unknown
    mov     eax, r13d
    shl     eax, 4
    lea     rcx, [rbx + rax + H_DEFS]
    mov     eax, [rcx + 4]
    shr     eax, 31
    cmp     eax, [rsp]
    jne     .fn
    mov     edx, [rcx + 4]
    and     edx, 0x7FFFFFFF
    sub     edx, [rcx]
    mov     rax, r12
    sub     rax, r14
    cmp     rdx, rax
    jne     .fn
    mov     edi, [rcx]
    add     rdi, r15
    lea     rsi, [rbp + r14]
    call    mem_eq
    test    eax, eax
    jnz     .have
.fn:
    inc     r13d
    jmp     .f
.bad:
    lea     rdi, [s_e_refform]
    xor     edx, edx
    jmp     fail_path
.unknown:
    lea     rdi, [s_e_refunk]
    mov     rsi, rbp
    mov     rdx, r12
    jmp     fail_path
.have:                                      ; r13d = the entry
    mov     eax, r13d
    shl     eax, 4
    mov     eax, [rbx + rax + H_DEFS + 12]
    test    eax, eax
    jnz     .r
    mov     edi, R_SZ
    call    node_alloc
    mov     r14d, eax
    mov     byte [rbx + r14 + N_KIND], K_REF
    mov     eax, r13d
    shl     eax, 4
    mov     [rbx + rax + H_DEFS + 12], r14d
    mov     ecx, [rbx + H_PBASE]            ; the definition's own path
    mov     [rsp + 8], ecx
    mov     ecx, [rbx + H_NPATH]
    mov     [rsp + 12], ecx
    mov     [rbx + H_PBASE], ecx
    test    r13d, r13d
    jz      .c
    mov     ebp, [rbx + rax + H_DEFS]       ; name start
    mov     r12d, [rbx + rax + H_DEFS + 4]
    lea     rdi, [s_k_defs]
    mov     esi, 5
    test    r12d, r12d
    jns     .pk
    lea     rdi, [s_k_defn]
    mov     esi, 11
.pk:
    and     r12d, 0x7FFFFFFF
    call    path_push
    lea     rdi, [r15 + rbp]
    mov     esi, r12d
    sub     esi, ebp
    call    path_push
.c: mov     eax, r13d
    shl     eax, 4
    mov     edi, [rbx + rax + H_DEFS + 8]
    call    cs_compile
    mov     [rbx + r14 + R_TGT], eax
    mov     ecx, [rsp + 12]
    mov     [rbx + H_NPATH], ecx
    mov     ecx, [rsp + 8]
    mov     [rbx + H_PBASE], ecx
    mov     eax, r14d
.r: add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; check_required(edi = "required", esi = "properties" or 0) -> rax: bit per
; property named
check_required:
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 40
    mov     [rsp], edi
    mov     [rsp + 4], esi
    cmp     byte [rbx + rdi], DT_ARR
    jne     .bad
    mov     eax, [rbx + rdi + D_FIRST]
.t: test    eax, eax
    jz      .go
    cmp     byte [rbx + rax], DT_STR
    jne     .bad
    mov     eax, [rbx + rax + D_NEXT]
    jmp     .t
.bad:
    lea     rdi, [s_e_reqarr]
    xor     edx, edx
    jmp     fail_path
.go:
    xor     r14d, r14d                      ; the mask
    mov     ebp, [rbx + rdi + D_FIRST]
.n: test    ebp, ebp
    jz      .r
    mov     edi, ebp
    call    d_raw
    mov     [rsp + 8], rax                  ; the name, quotes included
    mov     [rsp + 16], rdx
    xor     r13d, r13d                      ; property index
    mov     r12d, [rsp + 4]
    test    r12d, r12d
    jz      .miss
    mov     r12d, [rbx + r12 + D_FIRST]
.p: test    r12d, r12d
    jz      .miss
    mov     eax, [rbx + r12 + D_KS]
    mov     edx, [rbx + r12 + D_KE]
    sub     edx, eax
    cmp     rdx, [rsp + 16]
    jne     .pn
    lea     rdi, [r15 + rax]
    mov     rsi, [rsp + 8]
    call    mem_eq
    test    eax, eax
    jz      .pn
    bts     r14, r13
    mov     ebp, [rbx + rbp + D_NEXT]
    jmp     .n
.pn:
    inc     r13d
    mov     r12d, [rbx + r12 + D_NEXT]
    jmp     .p
.miss:
    lea     rdi, [s_e_reqmiss]
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp + 16]
    jmp     fail_path
.r: mov     rax, r14
    add     rsp, 40
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; nonneg(edi = node, rsi = keyword, rdx = its length) -> eax: a non-negative
; integer up to 0xFFFFFFFE written as plain digits
nonneg:
    cmp     byte [rbx + rdi], DT_NUM
    jne     .bad
    mov     eax, [rbx + rdi + D_S]
    mov     ecx, [rbx + rdi + D_E]
    sub     ecx, eax                        ; length
    cmp     ecx, 10
    ja      .bad
    lea     r8, [r15 + rax]
    cmp     byte [r8], '0'
    jne     .d
    cmp     ecx, 1
    jne     .bad
.d: xor     eax, eax
    xor     r9d, r9d
.l: cmp     r9d, ecx
    jae     .c
    movzx   r10d, byte [r8 + r9]
    sub     r10d, '0'
    cmp     r10d, 9
    ja      .bad
    imul    rax, rax, 10
    add     rax, r10
    inc     r9d
    jmp     .l
.c: mov     r9d, 0xFFFFFFFE
    cmp     rax, r9
    ja      .bad
    ret
.bad:
    lea     rdi, [s_e_nonneg]
    jmp     fail_path

; bound(edi = node, rsi = keyword, rdx = its length, ecx = F, r8d = 1 lower,
; r9d = 1 exclusive) -> rax: the bound in units of 10^-F, rounded inward,
; within +-10^18
; [rsp]: keyword, length; r12d = minus, r13 = exponent, r14 = D, rbp = F
bound:
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 40
    mov     [rsp], rsi
    mov     [rsp + 8], rdx
    mov     ebp, ecx
    mov     [rsp + 16], r8d
    mov     [rsp + 20], r9d
    cmp     byte [rbx + rdi], DT_NUM
    je      .n
    lea     rdi, [s_e_num]
    jmp     fail_path
.n: call    d_raw
    mov     rdi, rax                        ; text
    lea     rsi, [rax + rdx]                ; end
    xor     r12d, r12d                      ; minus
    cmp     byte [rdi], '-'
    jne     .e
    mov     r12d, 1
    inc     rdi
.e: mov     rcx, rdi                        ; exponent first: find e / E
    xor     r13d, r13d
.ef:
    cmp     rcx, rsi
    jae     .mant
    mov     al, [rcx]
    or      al, 0x20
    cmp     al, 'e'
    je      .ex
    inc     rcx
    jmp     .ef
.ex:
    lea     rdx, [rcx + 1]
    xor     r8d, r8d                        ; exponent minus
    cmp     byte [rdx], '+'
    je      .es
    cmp     byte [rdx], '-'
    jne     .ed
    mov     r8d, 1
.es:
    inc     rdx
.ed:
    mov     rax, rsi
    sub     rax, rdx
    cmp     rax, 3
    jbe     .ev
    lea     rdi, [s_e_range]
    mov     rsi, [rsp]
    mov     rdx, [rsp + 8]
    jmp     fail_path
.ev:
    cmp     rdx, rsi
    jae     .eg
    movzx   eax, byte [rdx]
    inc     rdx
    sub     eax, '0'
    imul    r13, r13, 10
    add     r13, rax
    jmp     .ev
.eg:
    test    r8d, r8d
    jz      .em
    neg     r13
.em:
    mov     rsi, rcx                        ; the mantissa ends at e
.mant:
    xor     r14d, r14d                      ; D
    xor     r8d, r8d                        ; significant digits
    xor     r9d, r9d                        ; decimals
    xor     r10d, r10d                      ; after '.'
.ml:
    cmp     rdi, rsi
    jae     .md
    movzx   eax, byte [rdi]
    inc     rdi
    cmp     eax, '.'
    jne     .dg
    mov     r10d, 1
    jmp     .ml
.dg:
    sub     eax, '0'
    test    r10d, r10d
    jz      .sg
    inc     r9
.sg:
    test    r8, r8
    jnz     .cnt
    test    eax, eax
    jz      .ml                             ; a leading zero
.cnt:
    inc     r8
    cmp     r8, 18
    jbe     .acc
    lea     rdi, [s_e_digits]
    mov     rsi, [rsp]
    mov     rdx, [rsp + 8]
    jmp     fail_path
.acc:
    imul    r14, r14, 10
    add     r14, rax
    jmp     .ml
.md:
    sub     r13, r9                         ; t = exponent - decimals + F
    add     r13, rbp
    lea     r10, [pow10]
    mov     r11, [r10 + 18 * 8]             ; BEY = 10^18
    xor     r8d, r8d                        ; q
    xor     r9d, r9d                        ; rem
    test    r14, r14
    jz      .rd
    test    r13, r13
    js      .neg
    cmp     r13, 18
    jg      .bey
    lea     rax, [r11 - 1]                  ; MAXMAG / 10^t
    xor     edx, edx
    div     qword [r10 + r13 * 8]
    cmp     r14, rax
    ja      .bey
    mov     r8, r14
    imul    r8, [r10 + r13 * 8]
    jmp     .rd
.bey:
    mov     r8, r11
    jmp     .rd
.neg:
    neg     r13
    cmp     r13, 18
    jle     .div
    mov     r9, r14
    jmp     .rd
.div:
    mov     rax, r14
    xor     edx, edx
    div     qword [r10 + r13 * 8]
    mov     r8, rax
    mov     r9, rdx
.rd:
    xor     ecx, ecx
    test    r9, r9
    setnz   cl                              ; up
    ; lower: plain ceil(x), exclusive floor(x) + 1
    ; upper: plain floor(x), exclusive ceil(x) - 1
    cmp     dword [rsp + 16], 0
    je      .up
    cmp     dword [rsp + 20], 0
    jne     .lx
    test    r12d, r12d
    jz      .l1
    mov     rax, r8
    neg     rax
    jmp     .clamp
.l1:
    lea     rax, [r8 + rcx]
    jmp     .clamp
.lx:
    test    r12d, r12d
    jz      .l2
    lea     rax, [r8 + rcx]
    neg     rax
    inc     rax
    jmp     .clamp
.l2:
    lea     rax, [r8 + 1]
    jmp     .clamp
.up:
    cmp     dword [rsp + 20], 0
    jne     .ux
    test    r12d, r12d
    jz      .u1
    lea     rax, [r8 + rcx]
    neg     rax
    jmp     .clamp
.u1:
    mov     rax, r8
    jmp     .clamp
.ux:
    test    r12d, r12d
    jz      .u2
    mov     rax, r8
    neg     rax
    dec     rax
    jmp     .clamp
.u2:
    lea     rax, [r8 + rcx - 1]
.clamp:
    cmp     rax, r11
    cmovg   rax, r11
    mov     rdx, r11
    neg     rdx
    cmp     rax, rdx
    cmovl   rax, rdx
    add     rsp, 40
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; cs_typed(edi = type number, rsi = slots) -> eax = node for that type
; [rsp]: slots, [rsp+8] F, [rsp+16] a name (ptr, length)
cs_typed:
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 40
    mov     [rsp], rsi
    mov     ebp, edi
    cmp     ebp, 0
    je      .obj
    cmp     ebp, 1
    je      .arr
    cmp     ebp, 2
    je      .str
    cmp     ebp, 5
    je      .bool
    cmp     ebp, 6
    je      .null
    ; number (3), integer (4)
    mov     r12d, [rsi + KW_XMIN * 4]
    mov     r13d, [rsi + KW_XMAX * 4]
    test    r12d, r12d
    jz      .x2
    movzx   eax, byte [rbx + r12]
    cmp     eax, DT_NUM
    je      .x2
    cmp     eax, DT_TRUE
    je      .x2
    cmp     eax, DT_FALSE
    je      .x2
    lea     rsi, [s_k_xmin]
    mov     edx, 16
    jmp     .numerr
.x2:
    test    r13d, r13d
    jz      .x3
    movzx   eax, byte [rbx + r13]
    cmp     eax, DT_NUM
    je      .x3
    cmp     eax, DT_TRUE
    je      .x3
    cmp     eax, DT_FALSE
    je      .x3
    lea     rsi, [s_k_xmax]
    mov     edx, 16
.numerr:
    lea     rdi, [s_e_num]
    jmp     fail_path
.x3:
    xor     edi, edi
    mov     esi, NUM_INT
    mov     edx, NUM_FRAC
    cmp     ebp, 4
    jne     .x4
    mov     edi, 1
    mov     esi, INT_DIG
    xor     edx, edx
.x4:
    mov     [rsp + 8], edx                  ; F
    call    num_new
    mov     r14d, eax
    mov     rsi, [rsp]
    mov     edi, [rsi + KW_MIN * 4]
    test    edi, edi
    jz      .x5
    xor     r9d, r9d                        ; exclusive: "exclusiveMinimum": true
    test    r12d, r12d
    jz      .x41
    cmp     byte [rbx + r12], DT_TRUE
    sete    r9b
.x41:
    lea     rsi, [s_k_min]
    mov     edx, 7
    mov     ecx, [rsp + 8]
    mov     r8d, 1
    call    bound
    cmp     rax, [rbx + r14 + U_LO]
    jle     .x5
    mov     [rbx + r14 + U_LO], rax
.x5:
    mov     rsi, [rsp]
    mov     edi, [rsi + KW_MAX * 4]
    test    edi, edi
    jz      .x6
    xor     r9d, r9d
    test    r13d, r13d
    jz      .x51
    cmp     byte [rbx + r13], DT_TRUE
    sete    r9b
.x51:
    lea     rsi, [s_k_max]
    mov     edx, 7
    mov     ecx, [rsp + 8]
    xor     r8d, r8d
    call    bound
    cmp     rax, [rbx + r14 + U_HI]
    jge     .x6
    mov     [rbx + r14 + U_HI], rax
.x6:
    test    r12d, r12d
    jz      .x7
    cmp     byte [rbx + r12], DT_NUM
    jne     .x7
    mov     edi, r12d
    lea     rsi, [s_k_xmin]
    mov     edx, 16
    mov     ecx, [rsp + 8]
    mov     r8d, 1
    mov     r9d, 1
    call    bound
    cmp     rax, [rbx + r14 + U_LO]
    jle     .x7
    mov     [rbx + r14 + U_LO], rax
.x7:
    test    r13d, r13d
    jz      .x8
    cmp     byte [rbx + r13], DT_NUM
    jne     .x8
    mov     edi, r13d
    lea     rsi, [s_k_xmax]
    mov     edx, 16
    mov     ecx, [rsp + 8]
    xor     r8d, r8d
    mov     r9d, 1
    call    bound
    cmp     rax, [rbx + r14 + U_HI]
    jge     .x8
    mov     [rbx + r14 + U_HI], rax
.x8:
    mov     rax, [rbx + r14 + U_LO]
    cmp     rax, [rbx + r14 + U_HI]
    jle     .x9
    lea     rdi, [s_e_nobound]
    xor     edx, edx
    jmp     fail_path
.x9:
    mov     eax, r14d
    jmp     .ret
.bool:
    lea     rdi, [lits_ft]
    call    lit_static
    jmp     .ret
.null:
    lea     rdi, [lits_n]
    call    lit_static
    jmp     .ret

.obj:
    mov     r12d, [rsi + KW_PROPS * 4]
    mov     r13d, [rsi + KW_ADDP * 4]
    test    r12d, r12d
    jz      .o1
    cmp     byte [rbx + r12], DT_OBJ
    je      .o1
    lea     rdi, [s_e_propsobj]
    xor     edx, edx
    jmp     fail_path
.o1:
    test    r13d, r13d
    jz      .o2
    movzx   eax, byte [rbx + r13]
    cmp     eax, DT_TRUE
    je      .o2
    cmp     eax, DT_FALSE
    je      .o2
    cmp     eax, DT_OBJ
    je      .o2
    lea     rdi, [s_e_addptype]
    xor     edx, edx
    jmp     fail_path
.o2:
    xor     r14d, r14d                      ; properties
    test    r12d, r12d
    jz      .o3
    mov     r14d, [rbx + r12 + D_CNT]
.o3:
    test    r14d, r14d
    jnz     .o5
    xor     ebp, ebp                        ; no properties: "additionalProperties": false?
    test    r13d, r13d
    jz      .o4
    cmp     byte [rbx + r13], DT_FALSE
    sete    bpl
.o4:
    mov     rsi, [rsp]
    mov     edi, [rsi + KW_REQ * 4]
    test    edi, edi
    jz      .o41
    xor     esi, esi
    call    check_required
.o41:
    test    ebp, ebp
    jnz     .o42
    call    any_node                        ; any object
    mov     eax, [rbx + rax + Y_ENT]
    jmp     .ret
.o42:
    mov     edi, O_ENT                      ; only {}
    call    node_alloc
    mov     byte [rbx + rax + N_KIND], K_OBJ
    mov     byte [rbx + rax + N_CLS], C_OBJ
    jmp     .ret
.o5:
    test    r13d, r13d
    jz      .o51
    cmp     byte [rbx + r13], DT_FALSE
    je      .o51
    lea     rdi, [s_e_addp]
    xor     edx, edx
    jmp     fail_path
.o51:
    cmp     r14d, MAX_PROPS
    jbe     .o52
    lea     rdi, [s_e_props]
    xor     edx, edx
    jmp     fail_path
.o52:
    xor     ebp, ebp                        ; required
    mov     rsi, [rsp]
    mov     edi, [rsi + KW_REQ * 4]
    test    edi, edi
    jz      .o53
    mov     esi, r12d
    call    check_required
    mov     rbp, rax
.o53:
    mov     edi, r14d
    shl     edi, 4
    add     edi, O_ENT
    call    node_alloc
    mov     r13d, eax                       ; the node
    mov     byte [rbx + r13 + N_KIND], K_OBJ
    mov     byte [rbx + r13 + N_CLS], C_OBJ
    mov     [rbx + r13 + O_N], r14d
    mov     [rbx + r13 + O_REQ], rbp
    mov     r12d, [rbx + r12 + D_FIRST]
    xor     r14d, r14d                      ; index
.o6:
    test    r12d, r12d
    jz      .o7
    mov     eax, [rbx + r12 + D_KS]
    mov     esi, [rbx + r12 + D_KE]
    sub     esi, eax
    lea     rdi, [r15 + rax]                ; the key, quotes included
    call    lit_copy
    mov     ecx, r14d
    shl     ecx, 4
    add     rcx, r13
    lea     rcx, [rbx + rcx + O_ENT]
    mov     [rcx], eax
    mov     [rcx + 4], edx
    lea     rdi, [s_k_props]
    mov     esi, 10
    call    path_push
    mov     eax, [rbx + r12 + D_KS]
    inc     eax
    mov     esi, [rbx + r12 + D_KE]
    dec     esi
    sub     esi, eax
    lea     rdi, [r15 + rax]
    call    path_push
    mov     edi, r12d
    call    cs_compile
    mov     ecx, r14d
    shl     ecx, 4
    add     rcx, r13
    mov     [rbx + rcx + O_ENT + 8], eax
    call    path_pop2
    inc     r14d
    mov     r12d, [rbx + r12 + D_NEXT]
    jmp     .o6
.o7:
    mov     eax, r13d
    jmp     .ret

.arr:
    mov     r12d, [rsi + KW_ITEMS * 4]
    test    r12d, r12d
    jnz     .a1
    call    any_node
    mov     r13d, eax
    jmp     .a2
.a1:
    cmp     byte [rbx + r12], DT_OBJ
    je      .a11
    lea     rdi, [s_e_items]
    xor     edx, edx
    jmp     fail_path
.a11:
    lea     rdi, [s_k_items]
    mov     esi, 5
    call    path_push
    mov     edi, r12d
    call    cs_compile
    mov     r13d, eax
    call    path_pop
.a2:
    xor     r14d, r14d                      ; minItems
    mov     rsi, [rsp]
    mov     edi, [rsi + KW_MINI * 4]
    test    edi, edi
    jz      .a3
    lea     rsi, [s_k_mini]
    mov     edx, 8
    call    nonneg
    mov     r14d, eax
.a3:
    mov     ebp, NOLIMIT                    ; maxItems
    mov     rsi, [rsp]
    mov     edi, [rsi + KW_MAXI * 4]
    test    edi, edi
    jz      .a4
    lea     rsi, [s_k_maxi]
    mov     edx, 8
    call    nonneg
    mov     ebp, eax
.a4:
    cmp     r14d, ebp
    jbe     .a5
    lea     rdi, [s_e_minmaxi]
    xor     edx, edx
    jmp     fail_path
.a5:
    mov     rsi, [rsp]
    mov     eax, [rsi + KW_UNIQ * 4]
    test    eax, eax
    jz      .a6
    cmp     byte [rbx + rax], DT_FALSE
    je      .a6
    lea     rdi, [s_e_uniq]
    xor     edx, edx
    jmp     fail_path
.a6:
    mov     edi, 16
    call    node_alloc
    mov     byte [rbx + rax + N_KIND], K_ARR
    mov     byte [rbx + rax + N_CLS], C_ARR
    mov     [rbx + rax + A_ITEM], r13d
    mov     [rbx + rax + A_MIN], r14d
    mov     [rbx + rax + A_MAX], ebp
    jmp     .ret

.str:
    xor     r12d, r12d                      ; minLength
    mov     edi, [rsi + KW_MINL * 4]
    test    edi, edi
    jz      .s1
    lea     rsi, [s_k_minl]
    mov     edx, 9
    call    nonneg
    mov     r12d, eax
.s1:
    mov     r13d, NOLIMIT                   ; maxLength
    mov     rsi, [rsp]
    mov     edi, [rsi + KW_MAXL * 4]
    test    edi, edi
    jz      .s2
    lea     rsi, [s_k_maxl]
    mov     edx, 9
    call    nonneg
    mov     r13d, eax
.s2:
    cmp     r12d, r13d
    jbe     .s3
    lea     rdi, [s_e_minmaxl]
    xor     edx, edx
    jmp     fail_path
.s3:
    xor     r14d, r14d                      ; the pattern node
    mov     rsi, [rsp]
    mov     ebp, [rsi + KW_PAT * 4]
    mov     eax, [rsi + KW_FMT * 4]
    mov     [rsp + 8], eax
    test    ebp, ebp
    jz      .s4
    test    eax, eax
    jz      .s4
    lea     rdi, [s_e_patfmt]
    xor     edx, edx
    jmp     fail_path
.s4:
    test    ebp, ebp
    jz      .s5
    cmp     byte [rbx + rbp], DT_STR
    je      .s41
    lea     rdi, [s_e_patstr]
    xor     edx, edx
    jmp     fail_path
.s41:
    mov     edi, ebp
    call    rx_from_json
    mov     r14d, eax
.s5:
    mov     ebp, [rsp + 8]
    test    ebp, ebp
    jz      .s6
    cmp     byte [rbx + rbp], DT_STR
    je      .s51
    lea     rdi, [s_e_fmtstr]
    xor     edx, edx
    jmp     fail_path
.s51:
    mov     edi, ebp
    call    d_inner
    mov     [rsp + 16], rax
    mov     [rsp + 24], rdx
    lea     rbp, [fmt_table]                ; {u8 name length, name, u8 pattern length, pattern}
.s52:
    movzx   eax, byte [rbp]
    test    eax, eax
    jz      .s54
    lea     rdi, [rbp + 1]                  ; name
    movzx   ecx, byte [rdi + rax]           ; pattern length
    cmp     rax, [rsp + 24]
    jne     .s53
    mov     rsi, [rsp + 16]
    mov     rdx, rax
    call    mem_eq
    test    eax, eax
    jz      .s53
    movzx   eax, byte [rbp]
    lea     rdi, [rbp + rax + 2]            ; pattern
    movzx   esi, byte [rbp + rax + 1]
    call    rx_compile
    mov     r14d, eax
    jmp     .s6
.s53:
    movzx   eax, byte [rbp]
    movzx   ecx, byte [rbp + rax + 1]
    lea     rbp, [rbp + rax + 2]
    add     rbp, rcx
    jmp     .s52
.s54:
    lea     rdi, [s_e_fmt]
    mov     rsi, [rsp + 16]
    mov     rdx, [rsp + 24]
    jmp     fail_path
.s6:
    mov     edi, 16
    call    node_alloc
    mov     byte [rbx + rax + N_KIND], K_STR
    mov     byte [rbx + rax + N_CLS], C_STR
    mov     [rbx + rax + S_MIN], r12d
    mov     [rbx + rax + S_MAX], r13d
    mov     [rbx + rax + S_RX], r14d
.ret:
    add     rsp, 40
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; ============================================================================
; Patterns: a Glushkov automaton over at most 64 character positions. While
; compiling one: r12 = the pattern node (address), r13 = the pattern, r14 =
; its end (without a closing '$'). A fragment is rax = first positions, rdx =
; last positions, rcx = 1 if it matches the empty text; rsi = where parsing
; goes on.
; ============================================================================

; rx_from_json(edi = string node) -> eax: the pattern node of its text
rx_from_json:
    push    rbp
    push    r12
    sub     rsp, 8
    call    d_raw                           ; rax = the token, quotes included
    mov     ecx, [rbx + H_USED]
    add     ecx, 7
    and     ecx, -8
    add     ecx, X_SZ + 64                  ; past the node rx_compile will take
    lea     r8d, [rcx + rdx]
    mov     r9d, [rbx + H_DTOP]
    sub     r9d, 256
    cmp     r8d, r9d
    ja      nomem
    lea     rbp, [rbx + rcx]                ; decoded text
    xor     r12d, r12d
    lea     rsi, [rax + 1]                  ; in
    lea     rdi, [rax + rdx - 1]            ; the closing quote
.l: cmp     rsi, rdi
    jae     .d
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     eax, '\'
    jne     .put
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     eax, 'u'
    jne     .e
    xor     edx, edx                        ; four hex digits
    mov     ecx, 4
.h: movzx   r8d, byte [rsi]
    inc     rsi
    lea     r9d, [r8 - '0']
    cmp     r9d, 9
    jbe     .hv
    or      r8d, 0x20
    lea     r9d, [r8 - 'a' + 10]
.hv:
    shl     edx, 4
    add     edx, r9d
    dec     ecx
    jnz     .h
    mov     eax, 0x80
    cmp     edx, 0x80
    cmovb   eax, edx
    jmp     .put
.e: mov     ecx, 8
    cmp     eax, 'b'
    cmove   eax, ecx
    mov     ecx, 12
    cmp     eax, 'f'
    cmove   eax, ecx
    mov     ecx, 10
    cmp     eax, 'n'
    cmove   eax, ecx
    mov     ecx, 13
    cmp     eax, 'r'
    cmove   eax, ecx
    mov     ecx, 9
    cmp     eax, 't'
    cmove   eax, ecx
.put:
    mov     [rbp + r12], al
    inc     r12
    jmp     .l
.d: mov     rdi, rbp
    mov     rsi, r12
    call    rx_compile
    add     rsp, 8
    pop     r12
    pop     rbp
    ret

; rx_bad(rdi = offset): "pattern: unsupported syntax at offset N"
rx_bad:
    mov     rsi, rdi
    mov     rdx, -1
    lea     rdi, [s_e_rxsyn]
    jmp     fail_path

; rx_compile(rdi = pattern, rsi = length) -> eax = the pattern node
; [rsp]: n, i0, anchored start, anchored end, node, a saved fragment
rx_compile:
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 64
    mov     r13, rdi
    mov     [rsp], rsi                      ; n
    mov     eax, [rbx + H_NPAT]
    inc     eax
    mov     [rbx + H_NPAT], eax
    cmp     eax, MAX_PATTERNS
    jbe     .cnt
    lea     rdi, [s_e_npat]
    xor     edx, edx
    jmp     fail_path
.cnt:
    mov     dword [rbx + H_RXDEP], 0
    xor     ecx, ecx
.a: cmp     rcx, rsi
    jae     .ok
    cmp     byte [r13 + rcx], 0x80
    jae     .na
    inc     rcx
    jmp     .a
.na:
    lea     rdi, [s_e_rxascii]
    xor     edx, edx
    jmp     fail_path
.ok:
    mov     edi, X_SZ                       ; (the text is past it)
    call    node_alloc
    mov     [rsp + 32], eax
    lea     r12, [rbx + rax]
    xor     r15d, r15d                      ; i0
    xor     ebp, ebp                        ; anchored: bit 0 start, bit 1 end
    cmp     qword [rsp], 0
    je      .e
    cmp     byte [r13], '^'
    jne     .e
    mov     r15d, 1
    or      ebp, 1
.e: mov     r14, [rsp]                      ; n0
    cmp     r14, r15
    jbe     .pre
    cmp     byte [r13 + r14 - 1], '$'
    jne     .pre
    lea     rcx, [r14 - 2]                  ; backslashes before it
    xor     edx, edx
.bs:
    cmp     rcx, r15
    jl      .bd
    cmp     byte [r13 + rcx], '\'
    jne     .bd
    inc     edx
    dec     rcx
    jmp     .bs
.bd:
    test    edx, 1
    jnz     .pre
    or      ebp, 2
    dec     r14
.pre:
    test    ebp, 1                          ; not anchored: a leading .*
    jnz     .parse
    mov     rdi, -1
    mov     rsi, -1
    mov     edx, 1
    call    rx_newpos
    mov     [rsp + 40], rax
    call    rx_loop                         ; rax = rdx = the position
.parse:
    mov     rdi, r15
    call    rx_alt
    cmp     rsi, r14
    je      .p1
    mov     rdi, rsi
    jmp     rx_bad
.p1:
    test    ebp, 1
    jnz     .post
    mov     r8, rax                         ; .* then the pattern
    mov     r9, rdx
    mov     r10, rcx
    mov     rax, [rsp + 40]
    mov     rdx, rax
    mov     ecx, 1
    call    rx_concat
.post:
    test    ebp, 2                          ; not anchored: a trailing .*
    jnz     .st
    mov     [rsp + 40], rax
    mov     [rsp + 48], rdx
    mov     [rsp + 56], rcx
    mov     rdi, -1
    mov     rsi, -1
    mov     edx, 1
    call    rx_newpos
    call    rx_loop
    mov     r8, rax
    mov     r9, rdx
    mov     r10d, 1
    mov     rax, [rsp + 40]
    mov     rdx, [rsp + 48]
    mov     rcx, [rsp + 56]
    call    rx_concat
.st:
    mov     [r12 + X_FIRST], rax
    mov     [r12 + X_LAST], rdx
    mov     [r12 + X_NULL], ecx
    ; rx_step's tables. X_FT[g][v] = the follow sets of the positions
    ; 4g + (bits of v): X_FT[g][v & (v - 1)] | X_FOL[4g + lowest bit of v]
    lea     rdi, [r12 + X_FT]
    lea     rsi, [r12 + X_FOL]
    xor     r8d, r8d                        ; g
.tg:
    mov     qword [rdi], 0
    mov     ecx, 1                          ; v
.tv:
    lea     edx, [rcx - 1]
    and     edx, ecx
    mov     rax, [rdi + rdx * 8]
    bsf     edx, ecx
    or      rax, [rsi + rdx * 8]
    mov     [rdi + rcx * 8], rax
    inc     ecx
    cmp     ecx, 16
    jb      .tv
    add     rdi, 128
    add     rsi, 32
    inc     r8d
    cmp     r8d, 16
    jb      .tg
    ; X_CB[c] = the positions whose class holds the ASCII byte c
    mov     r9d, [r12 + X_NPOS]
    xor     ecx, ecx                        ; c
.tc:
    xor     eax, eax
    mov     edx, ecx
    shr     edx, 6
    lea     rsi, [r12 + rdx * 8 + X_CLS]    ; which half of the bitmaps
    xor     r8d, r8d                        ; position
.tp:
    cmp     r8d, r9d
    jae     .ts
    mov     rdi, r8
    shl     rdi, 4
    mov     rdi, [rsi + rdi]
    bt      rdi, rcx                        ; (the count is taken mod 64)
    jnc     .tn
    bts     rax, r8
.tn:
    inc     r8d
    jmp     .tp
.ts:
    mov     [r12 + rcx * 8 + X_CB], rax
    inc     ecx
    cmp     ecx, 128
    jb      .tc
    mov     eax, [rsp + 32]
    add     rsp, 64
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; rx_newpos(rdi, rsi = ASCII class bits 0-63, 64-127, edx = 1: non-ASCII
; too) -> rax = rdx = the new position, rcx = 0
rx_newpos:
    mov     ecx, [r12 + X_NPOS]
    cmp     ecx, MAX_POS
    jb      .n
    lea     rdi, [s_e_rxbig]
    xor     edx, edx
    jmp     fail_path
.n: mov     rax, 0xFFFFFFFB00000000         ; what a JSON string holds raw:
    and     rdi, rax                        ; 0x20-0x7F but '"' and '\'
    mov     rax, 0xFFFFFFFFEFFFFFFF
    and     rsi, rax
    mov     rax, rdi
    or      rax, rsi
    jnz     .s
    test    edx, edx
    jnz     .s
    lea     rdi, [s_e_rxnone]
    xor     edx, edx
    jmp     fail_path
.s: mov     eax, ecx
    shl     eax, 4
    mov     [r12 + rax + X_CLS], rdi
    mov     [r12 + rax + X_CLS + 8], rsi
    mov     qword [r12 + rcx * 8 + X_FOL], 0
    xor     eax, eax
    bts     rax, rcx
    test    edx, edx
    jz      .c
    or      [r12 + X_NONA], rax
.c: inc     ecx
    mov     [r12 + X_NPOS], ecx
    mov     rdx, rax
    xor     ecx, ecx
    ret

; rx_loop(rax = first, rdx = last): the fragment repeats (each last position
; is followed by every first one); keeps rax, rdx, rcx
rx_loop:
    mov     r8, rdx
.l: test    r8, r8
    jz      .r
    bsf     r9, r8
    or      [r12 + r9 * 8 + X_FOL], rax
    lea     r9, [r8 - 1]
    and     r8, r9
    jmp     .l
.r: ret

; rx_concat(rax, rdx, rcx = A; r8, r9, r10 = B) -> A then B in rax, rdx, rcx
rx_concat:
    mov     r11, rdx                        ; A's last ones are followed by B's first
.l: test    r11, r11
    jz      .f
    bsf     rdi, r11
    or      [r12 + rdi * 8 + X_FOL], r8
    lea     rdi, [r11 - 1]
    and     r11, rdi
    jmp     .l
.f: test    rcx, rcx                        ; first = A.first | (A empty ? B.first : 0)
    jz      .f1
    or      rax, r8
.f1:
    test    r10, r10                        ; last = B.last | (B empty ? A.last : 0)
    jz      .f2
    or      r9, rdx
.f2:
    mov     rdx, r9
    and     rcx, r10
    ret

; rx_alt(rdi = i) -> fragment, rsi = position after it
rx_alt:
    push    rbp
    push    r15
    sub     rsp, 24
    call    rx_seq
.l: cmp     rsi, r14
    jae     .r
    cmp     byte [r13 + rsi], '|'
    jne     .r
    mov     [rsp], rax
    mov     [rsp + 8], rdx
    mov     rbp, rcx
    lea     rdi, [rsi + 1]
    call    rx_seq
    or      rax, [rsp]
    or      rdx, [rsp + 8]
    or      rcx, rbp
    jmp     .l
.r: add     rsp, 24
    pop     r15
    pop     rbp
    ret

; rx_seq(rdi = i) -> fragment, rsi = position after it
; [rsp]: the sequence so far (3 qwords), +24 i, +32 s (the atom's start), +40
; j, +48 lo, +56 hi (-1: none), +64 total, +72 c, +80 the atom (3 qwords),
; +104 its copies so far (3 qwords), +128 the positions before the atom
rx_seq:
    push    rbp
    push    r15
    sub     rsp, 136
    mov     qword [rsp], 0
    mov     qword [rsp + 8], 0
    mov     qword [rsp + 16], 1
    mov     [rsp + 24], rdi
.loop:
    mov     rsi, [rsp + 24]
    cmp     rsi, r14
    jae     .end
    movzx   eax, byte [r13 + rsi]
    cmp     eax, '|'
    je      .end
    cmp     eax, ')'
    je      .end
    mov     [rsp + 32], rsi
    mov     eax, [r12 + X_NPOS]
    mov     [rsp + 128], rax
    mov     rdi, rsi
    call    rx_atom
    mov     [rsp + 80], rax
    mov     [rsp + 88], rdx
    mov     [rsp + 96], rcx
    mov     [rsp + 40], rsi
    cmp     rsi, r14
    jae     .cat
    movzx   eax, byte [r13 + rsi]
    cmp     eax, '*'
    je      .star
    cmp     eax, '+'
    je      .plus
    cmp     eax, '?'
    je      .opt
    cmp     eax, '{'
    jne     .cat
    lea     rdi, [rsi + 1]                  ; {lo[,[hi]]}
    call    rx_int
    test    rax, rax
    jns     .q1
    mov     rdi, [rsp + 40]
    jmp     rx_bad
.q1:
    mov     [rsp + 48], rax
    mov     [rsp + 56], rax
    cmp     rsi, r14
    jae     .q3
    cmp     byte [r13 + rsi], ','
    jne     .q3
    inc     rsi
    mov     rdi, rsi
    call    rx_int
    mov     [rsp + 56], rax                 ; -1: no upper bound
    test    rax, rax
    js      .q3
    cmp     rax, [rsp + 48]
    jae     .q3
    mov     rdi, [rsp + 40]
    jmp     rx_bad
.q3:
    cmp     rsi, r14
    jae     .q4
    cmp     byte [r13 + rsi], '}'
    je      .q5
.q4:
    mov     rdi, [rsp + 40]
    jmp     rx_bad
.q5:
    inc     rsi
    mov     [rsp + 40], rsi
    jmp     .lazy
.star:
    mov     qword [rsp + 48], 0
    mov     qword [rsp + 56], -1
    jmp     .q
.plus:
    mov     qword [rsp + 48], 1
    mov     qword [rsp + 56], -1
    jmp     .q
.opt:
    mov     qword [rsp + 48], 0
    mov     qword [rsp + 56], 1
.q: inc     qword [rsp + 40]
.lazy:
    mov     rsi, [rsp + 40]                 ; a lazy '?' changes nothing
    cmp     rsi, r14
    jae     .tot
    movzx   eax, byte [r13 + rsi]
    cmp     eax, '?'
    jne     .z
    inc     rsi
    mov     [rsp + 40], rsi
    cmp     rsi, r14
    jae     .tot
    movzx   eax, byte [r13 + rsi]
.z: cmp     eax, '*'
    je      .zb
    cmp     eax, '+'
    je      .zb
    cmp     eax, '{'
    jne     .tot
.zb:
    mov     rdi, rsi
    jmp     rx_bad
.tot:
    mov     eax, [r12 + X_NPOS]             ; an atom without positions (an empty
    cmp     rax, [rsp + 128]                ; group) stays as it is: every copy
    je      .cat                            ; then takes a position
    mov     rax, [rsp + 56]                 ; total copies
    test    rax, rax
    jns     .t1
    mov     rax, [rsp + 48]
    test    rax, rax
    jnz     .t1
    mov     eax, 1
.t1:
    mov     [rsp + 64], rax
    mov     qword [rsp + 104], 0            ; the copies so far: empty
    mov     qword [rsp + 112], 0
    mov     qword [rsp + 120], 1
    mov     qword [rsp + 72], 0             ; c
.copy:
    mov     rax, [rsp + 72]
    cmp     rax, [rsp + 64]
    jae     .copied
    test    rax, rax
    jnz     .again
    mov     rax, [rsp + 80]                 ; the first copy: the atom parsed
    mov     rdx, [rsp + 88]
    mov     rcx, [rsp + 96]
    jmp     .have
.again:
    mov     rdi, [rsp + 32]                 ; another: parsed again
    call    rx_atom
.have:
    mov     r8, [rsp + 72]
    cmp     r8, [rsp + 48]
    jae     .optc
    cmp     qword [rsp + 56], 0             ; a mandatory copy; the last of an
    jns     .cat1                           ; unbounded run repeats
    mov     r9, [rsp + 48]
    dec     r9
    cmp     r8, r9
    jne     .cat1
    call    rx_loop
    jmp     .cat1
.optc:
    cmp     qword [rsp + 56], 0             ; an optional copy (starred if unbounded)
    jns     .o1
    call    rx_loop
.o1:
    mov     ecx, 1
.cat1:
    mov     r8, rax
    mov     r9, rdx
    mov     r10, rcx
    mov     rax, [rsp + 104]
    mov     rdx, [rsp + 112]
    mov     rcx, [rsp + 120]
    call    rx_concat
    mov     [rsp + 104], rax
    mov     [rsp + 112], rdx
    mov     [rsp + 120], rcx
    inc     qword [rsp + 72]
    jmp     .copy
.copied:
    mov     rax, [rsp + 104]
    mov     [rsp + 80], rax
    mov     rax, [rsp + 112]
    mov     [rsp + 88], rax
    mov     rax, [rsp + 120]
    mov     [rsp + 96], rax
.cat:
    mov     rax, [rsp]
    mov     rdx, [rsp + 8]
    mov     rcx, [rsp + 16]
    mov     r8, [rsp + 80]
    mov     r9, [rsp + 88]
    mov     r10, [rsp + 96]
    call    rx_concat
    mov     [rsp], rax
    mov     [rsp + 8], rdx
    mov     [rsp + 16], rcx
    mov     rax, [rsp + 40]
    mov     [rsp + 24], rax
    jmp     .loop
.end:
    mov     rax, [rsp]
    mov     rdx, [rsp + 8]
    mov     rcx, [rsp + 16]
    mov     rsi, [rsp + 24]
    add     rsp, 136
    pop     r15
    pop     rbp
    ret

; rx_int(rdi = i) -> rax = the number there (-1: no digit), rsi = after it
rx_int:
    mov     rsi, rdi
    xor     eax, eax
.l: cmp     rsi, r14
    jae     .d
    movzx   ecx, byte [r13 + rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .d
    imul    rax, rax, 10
    add     rax, rcx
    inc     rsi
    cmp     rax, 1000
    jbe     .l
    jmp     rx_bad                          ; rdi = the start
.d: cmp     rsi, rdi
    jne     .r
    mov     rax, -1
.r: ret

; rx_atom(rdi = i) -> fragment, rsi = position after it
rx_atom:
    push    rbp
    push    r15
    sub     rsp, 8
    mov     rbp, rdi
    movzx   eax, byte [r13 + rbp]
    cmp     eax, '('
    jne     .cls
    lea     r15, [rbp + 1]                  ; (  (?:
    lea     rcx, [r15 + 1]
    cmp     rcx, r14
    jae     .g1
    cmp     byte [r13 + r15], '?'
    jne     .g2
    cmp     byte [r13 + rcx], ':'
    jne     .gb
    add     r15, 2
    jmp     .g2
.g1:
    cmp     r15, r14
    jae     .g2
    cmp     byte [r13 + r15], '?'
    jne     .g2
.gb:
    mov     rdi, r15
    jmp     rx_bad
.g2:
    mov     eax, [rbx + H_RXDEP]            ; groups inside groups: bounded
    inc     eax
    mov     [rbx + H_RXDEP], eax
    cmp     eax, MAX_RXDEPTH
    jbe     .g5
    lea     rdi, [s_e_rxdeep]
    xor     edx, edx
    jmp     fail_path
.g5:
    mov     rdi, r15
    call    rx_alt
    dec     dword [rbx + H_RXDEP]
    cmp     rsi, r14
    jae     .g3
    cmp     byte [r13 + rsi], ')'
    je      .g4
.g3:
    mov     rdi, rsi
    jmp     rx_bad
.g4:
    inc     rsi
    jmp     .ret
.cls:
    cmp     eax, '['
    jne     .dot
    lea     rdi, [rbp + 1]
    call    rx_class                        ; rdi, rsi = bits, edx = negated, r8 = after
    mov     r15, r8
    call    rx_newpos
    mov     rsi, r15
    jmp     .ret
.dot:
    cmp     eax, '.'
    jne     .esc
    mov     rdi, -1
    mov     rsi, -1
    mov     edx, 1
    call    rx_newpos
    lea     rsi, [rbp + 1]
    jmp     .ret
.esc:
    cmp     eax, '\'
    jne     .lit
    lea     rcx, [rbp + 1]
    cmp     rcx, r14
    jb      .e1
    mov     rdi, rbp
    jmp     rx_bad
.e1:
    movzx   edi, byte [r13 + rcx]
    call    rx_escclass                     ; rdi, rsi, edx, eax = found
    test    eax, eax
    jz      .e2
    call    rx_newpos
    lea     rsi, [rbp + 2]
    jmp     .ret
.e2:
    movzx   edi, byte [r13 + rbp + 1]
    mov     rsi, rbp
    call    rx_escchar
    jmp     .one
.lit:
    lea     rcx, [s_rxspecial]
.sp:
    movzx   edx, byte [rcx]
    test    edx, edx
    jz      .ok
    inc     rcx
    cmp     edx, eax
    jne     .sp
    mov     rdi, rbp
    jmp     rx_bad
.ok:
    dec     rbp                             ; one byte, not two
.one:
    mov     edi, eax
    call    rx_bit
    xor     edx, edx
    call    rx_newpos
    lea     rsi, [rbp + 2]
.ret:
    add     rsp, 8
    pop     r15
    pop     rbp
    ret

; rx_bit(edi = character) -> rdi, rsi: its class bits
rx_bit:
    mov     ecx, edi
    xor     eax, eax
    bts     rax, rcx                        ; the low 6 bits
    xor     esi, esi
    xor     edi, edi
    cmp     ecx, 64
    jae     .h
    mov     rdi, rax
    ret
.h: mov     rsi, rax
    ret

; rx_escclass(edi = character after '\') -> rdi, rsi, edx = a class (\d \D
; \w \W \s \S), eax = 1; or eax = 0
rx_escclass:
    mov     ecx, edi
    mov     eax, 1
    xor     edx, edx
    mov     rdi, 0x03FF000000000000         ; \d
    xor     esi, esi
    cmp     ecx, 'd'
    je      .r
    mov     rsi, 0x07FFFFFE87FFFFFE         ; \w
    cmp     ecx, 'w'
    je      .r
    mov     rdi, 0x0000000100003E00         ; \s
    xor     esi, esi
    cmp     ecx, 's'
    je      .r
    mov     edx, 1                          ; the complements, with non-ASCII
    mov     rdi, 0x03FF000000000000
    xor     esi, esi
    cmp     ecx, 'D'
    je      .c
    mov     rsi, 0x07FFFFFE87FFFFFE
    cmp     ecx, 'W'
    je      .c
    mov     rdi, 0x0000000100003E00
    xor     esi, esi
    cmp     ecx, 'S'
    je      .c
    xor     eax, eax
    ret
.c: not     rdi
    not     rsi
.r: ret

; rx_escchar(edi = character after '\', rsi = offset for an error) -> eax:
; the character it stands for
rx_escchar:
    mov     eax, 10
    cmp     edi, 'n'
    je      .r
    mov     eax, 13
    cmp     edi, 'r'
    je      .r
    mov     eax, 9
    cmp     edi, 't'
    je      .r
    mov     eax, 12
    cmp     edi, 'f'
    je      .r
    mov     eax, 11
    cmp     edi, 'v'
    je      .r
    mov     eax, edi                        ; punctuation: itself
    cmp     edi, 0x21
    jb      .bad
    cmp     edi, 0x2F
    jbe     .r
    cmp     edi, 0x3A
    jb      .bad
    cmp     edi, 0x40
    jbe     .r
    cmp     edi, 0x5B
    jb      .bad
    cmp     edi, 0x60
    jbe     .r
    cmp     edi, 0x7B
    jb      .bad
    cmp     edi, 0x7E
    jbe     .r
.bad:
    mov     rdi, rsi
    jmp     rx_bad
.r: ret

; rx_class(rdi = i after '[') -> rdi, rsi = class bits, edx = 1 negated, r8
; = position after ']'
; rbp = i, r15 = flags (1 negated, 2 first); [rsp]: bits (2 qwords), low character
rx_class:
    push    rbp
    push    r15
    sub     rsp, 40
    mov     rbp, rdi
    mov     qword [rsp], 0
    mov     qword [rsp + 8], 0
    mov     r15d, 2                         ; first
    cmp     rbp, r14
    jae     .l
    cmp     byte [r13 + rbp], '^'
    jne     .l
    or      r15d, 1
    inc     rbp
.l: cmp     rbp, r14
    jb      .c
    mov     rdi, rbp
    jmp     rx_bad
.c: movzx   eax, byte [r13 + rbp]
    cmp     eax, ']'
    jne     .nf
    test    r15d, 2
    jnz     .nf
    inc     rbp
    jmp     .end
.nf:
    and     r15d, 1                         ; no longer the first
    cmp     eax, '\'
    jne     .plain
    lea     rcx, [rbp + 1]
    cmp     rcx, r14
    jb      .e
    mov     rdi, rbp
    jmp     rx_bad
.e: movzx   edi, byte [r13 + rcx]
    call    rx_escclass
    test    eax, eax
    jz      .ec
    or      [rsp], rdi
    or      [rsp + 8], rsi
    add     rbp, 2
    jmp     .l
.ec:
    movzx   edi, byte [r13 + rbp + 1]
    mov     rsi, rbp
    call    rx_escchar
    mov     [rsp + 16], eax
    add     rbp, 2
    jmp     .range
.plain:
    mov     [rsp + 16], eax
    inc     rbp
.range:
    lea     rcx, [rbp + 1]                  ; a range?
    cmp     rcx, r14
    jae     .single
    cmp     byte [r13 + rbp], '-'
    jne     .single
    movzx   eax, byte [r13 + rcx]
    cmp     eax, ']'
    je      .single
    cmp     eax, '\'
    jne     .rp
    lea     rcx, [rbp + 2]
    cmp     rcx, r14
    jb      .r1
    mov     rdi, rbp
    jmp     rx_bad
.r1:
    movzx   edi, byte [r13 + rcx]
    call    rx_escclass
    test    eax, eax
    jz      .r2
    mov     rdi, rbp
    jmp     rx_bad
.r2:
    movzx   edi, byte [r13 + rbp + 2]
    lea     rsi, [rbp + 1]
    call    rx_escchar
    add     rbp, 3
    jmp     .rc
.rp:
    add     rbp, 2
.rc:
    cmp     eax, [rsp + 16]
    jae     .rs
    mov     rdi, rbp
    jmp     rx_bad
.rs:
    mov     [rsp + 24], eax                 ; the range's bits
.rl:
    mov     edi, [rsp + 16]
    call    rx_bit
    or      [rsp], rdi
    or      [rsp + 8], rsi
    mov     eax, [rsp + 16]
    cmp     eax, [rsp + 24]
    jae     .l
    inc     dword [rsp + 16]
    jmp     .rl
.single:
    mov     edi, [rsp + 16]
    call    rx_bit
    or      [rsp], rdi
    or      [rsp + 8], rsi
    jmp     .l
.end:
    mov     rdi, [rsp]
    mov     rsi, [rsp + 8]
    mov     edx, r15d
    and     edx, 1
    jz      .r
    not     rdi
    not     rsi
.r: mov     r8, rbp
    add     rsp, 40
    pop     r15
    pop     rbp
    ret

; ============================================================================
section .rodata
align 8
pow10:  dq      1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000
        dq      1000000000, 10000000000, 100000000000, 1000000000000
        dq      10000000000000, 100000000000000, 1000000000000000
        dq      10000000000000000, 100000000000000000, 1000000000000000000

s_escs:         db '"\/bfnrt', 0
s_rxspecial:    db ')*+?{}|^$]', 0
s_true:         db 'true'
s_false:        db 'false'
s_null:         db 'null'
s_schema:       db 'schema', 0
s_k_defs:       db '$defs'
s_k_defn:       db 'definitions'
s_k_allof:      db 'allOf'
s_k_anyof:      db 'anyOf'
s_k_oneof:      db 'oneOf'
s_k_enum:       db 'enum'
s_k_const:      db 'const'
s_k_props:      db 'properties'
s_k_items:      db 'items'
s_k_mini:       db 'minItems'
s_k_maxi:       db 'maxItems'
s_k_minl:       db 'minLength'
s_k_maxl:       db 'maxLength'
s_k_min:        db 'minimum'
s_k_max:        db 'maximum'
s_k_xmin:       db 'exclusiveMinimum'
s_k_xmax:       db 'exclusiveMaximum'
s_p_defs:       db '#/$defs/'
s_p_defn:       db '#/definitions/'

s_e_json:       db 'schema is not valid JSON', 0
s_e_deep:       db 'schema nested too deeply', 0
s_e_size:       db 'schema too large (at most 16384 bytes)', 0
s_e_big:        db 'schema too large', 0
s_e_notobj:     db 'schemas must be objects', 0
s_e_kw:         db 'unsupported keyword "%"', 0
s_e_nextref:    db 'keywords next to "$ref" are not supported', 0
s_e_allof:      db '"allOf" is supported with one schema and nothing next to it', 0
s_e_nextany:    db 'keywords next to "%" are not supported', 0
s_e_anyarr:     db '"%" must be an array of 1 to 16 schemas', 0
s_e_enumconst:  db 'use "enum" or "const", not both', 0
s_e_enumarr:    db '"enum" must be an array of 1 to 1024 values', 0
s_e_enumval:    db '"%" values must be strings, numbers, booleans or null', 0
s_e_type:       db '"type" must be a type name or an array of them', 0
s_e_typename:   db 'unsupported type "%"', 0
s_e_anyof:      db 'anyOf branches must start with different JSON types', 0
s_e_propsobj:   db '"properties" must be an object', 0
s_e_addptype:   db '"additionalProperties" must be a boolean or a schema', 0
s_e_addp:       db '"additionalProperties" must be false', 0
s_e_props:      db 'too many properties (at most 64)', 0
s_e_reqarr:     db '"required" must be an array of strings', 0
s_e_reqmiss:    db 'required property % is not in "properties"', 0
s_e_items:      db '"items" must be a schema', 0
s_e_nonneg:     db '"%" must be a non-negative integer', 0
s_e_minmaxi:    db 'minItems is greater than maxItems', 0
s_e_uniq:       db '"uniqueItems" is not supported', 0
s_e_minmaxl:    db 'minLength is greater than maxLength', 0
s_e_patfmt:     db 'use "pattern" or "format", not both', 0
s_e_patstr:     db '"pattern" must be a string', 0
s_e_fmtstr:     db '"format" must be a string', 0
s_e_fmt:        db 'unsupported format "%"', 0
s_e_num:        db '"%" must be a number', 0
s_e_range:      db '"%" is out of range', 0
s_e_digits:     db '"%" has too many digits', 0
s_e_nobound:    db 'no number satisfies the bounds', 0
s_e_refstr:     db '"$ref" must be a string', 0
s_e_refform:    db '"$ref" must be "#", "#/$defs/NAME" or "#/definitions/NAME"', 0
s_e_refunk:     db 'unknown "$ref": %', 0
s_e_defsobj:    db '"%" must be an object', 0
s_e_defs:       db 'too many definitions (at most 127)', 0
s_e_cycle:      db '"$ref" cycle', 0
s_e_rxsyn:      db 'pattern: unsupported syntax at offset %', 0
s_e_rxbig:      db 'pattern: too complex (at most 64 character positions)', 0
s_e_rxdeep:     db 'pattern: groups nested too deeply (at most 32)', 0
s_e_npat:       db 'too many patterns (at most 64)', 0
s_e_defer:      db 'too many anyOf with a branch in recursion (at most 64)', 0
s_e_rxnone:     db 'pattern: matches no character a JSON string can hold', 0
s_e_rxascii:    db 'pattern: only ASCII characters are supported', 0

; keywords: {u8 length, u8 slot (255: an annotation, ignored), name}
%macro KW 2
    db  %strlen(%1), %2, %1
%endmacro
kw_table:
    KW  'type', KW_TYPE
    KW  'properties', KW_PROPS
    KW  'required', KW_REQ
    KW  'additionalProperties', KW_ADDP
    KW  'items', KW_ITEMS
    KW  'minItems', KW_MINI
    KW  'maxItems', KW_MAXI
    KW  'minLength', KW_MINL
    KW  'maxLength', KW_MAXL
    KW  'pattern', KW_PAT
    KW  'format', KW_FMT
    KW  'enum', KW_ENUM
    KW  'const', KW_CONST
    KW  'minimum', KW_MIN
    KW  'maximum', KW_MAX
    KW  'exclusiveMinimum', KW_XMIN
    KW  'exclusiveMaximum', KW_XMAX
    KW  'anyOf', KW_ANYOF
    KW  'oneOf', KW_ONEOF
    KW  'allOf', KW_ALLOF
    KW  '$ref', KW_REF
    KW  '$defs', KW_DEFS
    KW  'definitions', KW_DEFN
    KW  'uniqueItems', KW_UNIQ
    KW  'description', KW_ANNOT
    KW  'title', KW_ANNOT
    KW  '$schema', KW_ANNOT
    KW  '$id', KW_ANNOT
    KW  '$comment', KW_ANNOT
    KW  'default', KW_ANNOT
    KW  'examples', KW_ANNOT
    KW  'deprecated', KW_ANNOT
    KW  'readOnly', KW_ANNOT
    KW  'writeOnly', KW_ANNOT
    db  0

type_table:
    KW  'object', 0
    KW  'array', 1
    KW  'string', 2
    KW  'number', 3
    KW  'integer', 4
    KW  'boolean', 5
    KW  'null', 6
    db  0

; literal lists: u8 count, then {u8 length, bytes}, sorted
lits_fnt:       db 3, 5, 'false', 4, 'null', 4, 'true'
lits_ft:        db 2, 5, 'false', 4, 'true'
lits_n:         db 1, 4, 'null'

; formats: {u8 name length, name, u8 pattern length, pattern}
%macro FMT 2
    db  %strlen(%1), %1, %strlen(%2), %2
%endmacro
fmt_table:
    FMT 'date', '^\d{4}-\d{2}-\d{2}$'
    FMT 'time', '^\d{2}:\d{2}:\d{2}(\.\d{1,6})?(Z|[+-]\d{2}:\d{2})?$'
    FMT 'date-time', '^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?(Z|[+-]\d{2}:\d{2})$'
    FMT 'uuid', '^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$'
    FMT 'email', '^[^@\s]+@[^@\s]+\.[^@\s]+$'
    db  0

section .bss
alignb 16
g_v:    resb    G_SZ
