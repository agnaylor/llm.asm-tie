; ============================================================================
; api.asm -- POST /v1/chat/completions (OpenAI-compatible subset), same fields
; and the same answers as the Go front end in server/api.go:
;
;   messages (role system | developer | user | assistant; content a string or
;   an array of {"type":"text","text":...}), max_tokens,
;   max_completion_tokens, temperature, top_p, seed, stream,
;   stream_options.include_usage, think, chat_template_kwargs.enable_thinking,
;   model; n must be 1; stop, tools and logprobs are refused.
;
; The request is parsed in place (strings are unescaped where they lie in the
; body) and becomes a job of its connection (below), started in an engine
; slot (engine_start) when one is free; the chat template and tokens are the
; engine's business. Replies are a chat.completion object or, with
; "stream": true, chat.completion.chunk server-sent events ended by [DONE].
;
; JSON parser: strict on what it reads, lenient on what it skips (values of
; unknown keys are only bracket-matched).
; r12 = cursor, r13 = end of body, rbx = the connection throughout.
; A port of aarch64/baremetal/platform/api.s.
; ============================================================================

%include "bm.inc"

%define MAX_MESSAGES    256
%define CONTENT_SIZE    524288
%define DEF_MAX_TOKENS  512

extern k_memset, k_memeq, k_memcpy, k_strlen, k_atou, cfg_num, plat_unix_time, boot_mark
extern boot_print, plat_alloc, plat_clock_ns, plat_fatal, kputs, kputu
extern engine_slots, engine_start, engine_cancel
extern tcp_write, tcp_close, tcp_abort, http_reply, http_error, http_log
extern g_tcbs, g_net_stat, g_boot_ticks, g_http_method, g_http_path
extern ob_reset, ob_s, ob_c, ob_u, ob_json, utf8_push
extern g_ob, g_resp, g_content, g_content_len, g_utf, g_utf_len
extern g_cfg, g_engine_info, g_power_cut, s_ct_json, s_t_invalid

section .text
global api_chat, api_init, api_tick, api_sched, api_has_job, api_stop
global api_cancel_all, api_active, api_abort_all, job_out, g_stopping, g_reply_job

; if the key (r14, length r15) is %1, go to %2
%macro  KEY 2
    [section .rodata]
%%k:    db      %1
%%e:
    __SECT__
    cmp     r15, %%e - %%k
    jne     %%no
    mov     rdi, r14
    lea     rsi, [rel %%k]
    mov     rdx, r15
    call    k_memeq
    test    eax, eax
    jnz     %2
%%no:
%endmacro

; answer 400 (or %4) with code / param / message and leave api_chat
%macro  FAIL 3-4 400
    [section .rodata]
%%c:    db      %1, 0
%%p:    db      %2, 0
%%m:    db      %3, 0
    __SECT__
    mov     edi, %4
    lea     rdx, [rel %%c]
    lea     rcx, [rel %%p]
    lea     r8, [rel %%m]
    jmp     .fail
%endmacro

%macro  WS 0
    call    js_ws
%endmacro

; next byte must be %1
%macro  EXPECT 1
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, %1
    jne     .bad_json
%endmacro

; locals of api_chat
%define L_CONT          0               ; content of the message being read
%define L_CLEN          8
%define L_FIRST         16              ; first text part seen
%define L_PTYPE         24              ; part: type is "text"
%define L_PTEXT         32              ; part: text, length
%define L_PTLEN         40
%define L_A             48              ; scratch
%define L_B             56
%define L_C             64
%define L_SIZE          72

; api_chat(rdi = tcb, rsi = body, rdx = length)
api_chat:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, L_SIZE
    mov     rbx, rdi
    mov     r12, rsi
    lea     r13, [rsi + rdx]
    lea     rdi, [rel c_state]
    xor     esi, esi
    mov     edx, C_SIZE
    call    k_memset
    mov     qword [rel c_think_kw], -1

    WS
    EXPECT  '{'
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .key
    inc     r12
    jmp     .obj_done
.key:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    call    js_null
    test    eax, eax
    jnz     .next                       ; null: as if absent
    KEY     "messages", .k_messages
    KEY     "max_tokens", .k_max_tokens
    KEY     "max_completion_tokens", .k_max_ctokens
    KEY     "temperature", .k_temp
    KEY     "top_p", .k_top_p
    KEY     "seed", .k_seed
    KEY     "stream", .k_stream
    KEY     "stream_options", .k_stream_opts
    KEY     "think", .k_think
    KEY     "chat_template_kwargs", .k_kwargs
    KEY     "n", .k_n
    KEY     "stop", .k_stop
    KEY     "tools", .k_tools
    KEY     "logprobs", .k_logprobs
    KEY     "model", .k_model
    KEY     "response_format", .k_rfmt
    call    js_skip
    test    eax, eax
    jnz     .bad_json
.next:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .key
    cmp     eax, '}'
    jne     .bad_json
.obj_done:
    WS
    cmp     r12, r13
    jne     .bad_json
    jmp     .check

.bad_json:
    FAIL    "invalid_json", "", "invalid JSON body"

    ; ---- scalar fields ----
.k_max_tokens:
    call    js_num
    cmp     edx, 1
    jne     .bad_json
    mov     [rel c_max_tokens], rax
    mov     qword [rel c_has_max], 1
    jmp     .next
.k_max_ctokens:                         ; wins over max_tokens
    call    js_num
    cmp     edx, 1
    jne     .bad_json
    mov     [rel c_max_ctokens], rax
    mov     qword [rel c_has_cmax], 1
    jmp     .next
.k_temp:
    call    js_num
    test    edx, edx
    jz      .bad_json
    movsd   [rel c_temp], xmm0
    mov     qword [rel c_has_temp], 1
    jmp     .next
.k_top_p:
    call    js_num
    test    edx, edx
    jz      .bad_json
    movsd   [rel c_top_p], xmm0
    mov     qword [rel c_has_top_p], 1
    jmp     .next
.k_seed:
    call    js_num
    cmp     edx, 1
    jne     .bad_json
    mov     [rel c_seed], rax
    mov     qword [rel c_has_seed], 1
    jmp     .next
.k_stream:
    call    js_bool
    test    edx, edx
    jz      .bad_json
    mov     [rel c_stream], rax
    jmp     .next
.k_think:
    call    js_bool
    test    edx, edx
    jz      .bad_json
    mov     [rel c_think], rax
    jmp     .next
.k_logprobs:
    call    js_bool
    test    edx, edx
    jz      .bad_json
    mov     [rel c_logprobs], rax
    jmp     .next
.k_n:
    call    js_num
    cmp     edx, 1
    jne     .bad_json
    dec     rax
    mov     [rel c_n_bad], rax
    jmp     .next
.k_model:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rel c_model], rax
    mov     [rel c_model_len], rdx
    jmp     .next
    ; ---- response_format: checked in .check, as server/structured.go ----
.k_rfmt:
    lea     rax, [r12 + 2]              ; [] and "" are as if absent
    cmp     rax, r13
    ja      .rf_obj
    movzx   eax, word [r12]
    cmp     eax, 0x5D5B
    je      .rf_absent
    cmp     eax, 0x2222
    jne     .rf_obj
.rf_absent:
    add     r12, 2
    jmp     .next
.rf_obj:
    mov     qword [rel c_rf_on], 1
    cmp     byte [r12], '{'
    je      .rf_open
    mov     qword [rel c_rf_bad], 1     ; not an object
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .next
.rf_open:
    inc     r12
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .rf_key
    inc     r12
    jmp     .next
.rf_key:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    KEY     "type", .rf_type
    KEY     "json_schema", .rf_js
    call    js_skip
    test    eax, eax
    jnz     .bad_json
.rf_next:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .rf_key
    cmp     eax, '}'
    jne     .bad_json
    jmp     .next
.rf_type:
    mov     qword [rel c_rf_type], 0
    call    js_null
    test    eax, eax
    jnz     .rf_next
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '"'
    je      .rf_tstr
    mov     qword [rel c_rf_bad], 1     ; not a string
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .rf_next
.rf_tstr:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rel c_rf_type], rax
    mov     [rel c_rf_type_len], rdx
    jmp     .rf_next
.rf_js:                                 ; {"name": "...", "schema": {...}, "strict": b}
    mov     qword [rel c_rf_schema], 0
    mov     qword [rel c_rf_js_ok], 0
    call    js_null
    test    eax, eax
    jnz     .rf_next
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '{'
    je      .js_open
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .rf_next
.js_open:
    mov     qword [rel c_rf_js_ok], 1
    inc     r12
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .js_key
    inc     r12
    jmp     .rf_next
.js_key:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    call    js_null
    test    eax, eax
    jnz     .js_null
    KEY     "name", .js_name
    KEY     "strict", .js_strict
    KEY     "schema", .js_schema
.js_skip:
    call    js_skip
    test    eax, eax
    jnz     .bad_json
.js_next:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .js_key
    cmp     eax, '}'
    jne     .bad_json
    jmp     .rf_next
.js_null:                               ; "schema": null is no schema
    KEY     "schema", .js_noschema
    jmp     .js_next
.js_noschema:
    mov     qword [rel c_rf_schema], 0
    jmp     .js_next
.js_name:
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '"'
    je      .js_skip
.js_wrong:
    mov     qword [rel c_rf_js_ok], 0
    jmp     .js_skip
.js_strict:
    call    js_bool
    test    edx, edx
    jz      .js_wrong
    jmp     .js_next
.js_schema:                             ; kept as it is: escapes stay escaped
    mov     r14, r12
    call    js_raw
    test    eax, eax
    jnz     .bad_json
    mov     [rel c_rf_schema], r14
    mov     rax, r12
    sub     rax, r14
    mov     [rel c_rf_schema_len], rax
    jmp     .js_next

.k_stop:
    lea     rbp, [rel c_stop_bad]
    jmp     .raw
.k_tools:
    lea     rbp, [rel c_tools_bad]
.raw:
    mov     [rsp + L_A], r12            ; raw value: only [] and "" pass
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    mov     rax, r12
    mov     rcx, [rsp + L_A]
    sub     rax, rcx
    mov     edx, 1
    cmp     rax, 2
    jne     .raw_set
    movzx   eax, word [rcx]
    cmp     eax, 0x5D5B                 ; []
    je      .raw_ok
    cmp     eax, 0x2222                 ; ""
    jne     .raw_set
.raw_ok:
    xor     edx, edx
.raw_set:
    mov     [rbp], rdx
    jmp     .next
.k_stream_opts:
    lea     rax, [rel s_include_usage]
    mov     ecx, 13
    lea     rbp, [rel c_usage]
    jmp     .flagobj
.k_kwargs:
    lea     rax, [rel s_enable_thinking]
    mov     ecx, 15
    lea     rbp, [rel c_think_kw]
.flagobj:
    ; an object with one boolean of interest: key and length on the stack,
    ; rbp = where
    mov     [rsp + L_A], rax
    mov     [rsp + L_B], rcx
    EXPECT  '{'
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .fkey
    inc     r12
    jmp     .next
.fkey:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    cmp     r15, [rsp + L_B]
    jne     .fskip
    mov     rdi, r14
    mov     rsi, [rsp + L_A]
    mov     rdx, r15
    call    k_memeq
    test    eax, eax
    jz      .fskip
    call    js_null
    test    eax, eax
    jnz     .fnext
    call    js_bool
    test    edx, edx
    jz      .bad_json
    mov     [rbp], rax
    jmp     .fnext
.fskip:
    call    js_skip
    test    eax, eax
    jnz     .bad_json
.fnext:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .fkey
    cmp     eax, '}'
    jne     .bad_json
    jmp     .next

    ; ---- messages: [ {"role":..,"content":..}, ... ] ----
.k_messages:
    EXPECT  '['
    mov     qword [rel c_nmsg], 0
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], ']'
    jne     .msg
    inc     r12
    jmp     .next
.msg:
    WS
    EXPECT  '{'
    mov     rbp, -1                     ; role
    mov     qword [rsp + L_CONT], 0     ; content
    mov     qword [rsp + L_CLEN], 0
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .mkey
    inc     r12
    jmp     .msg_end
.mkey:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    KEY     "role", .m_role
    KEY     "content", .m_content
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .mnext
.m_role:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    mov     rbp, -2                     ; present but unknown
    KEY     "system", .r_sys
    KEY     "developer", .r_sys
    KEY     "user", .r_user
    KEY     "assistant", .r_asst
    jmp     .mnext
.r_sys:
    mov     ebp, ROLE_SYSTEM
    jmp     .mnext
.r_user:
    mov     ebp, ROLE_USER
    jmp     .mnext
.r_asst:
    mov     ebp, ROLE_ASSISTANT
    jmp     .mnext
.m_content:
    call    js_null
    test    eax, eax
    jnz     .mnext
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    cmp     eax, '"'
    jne     .m_array
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rsp + L_CONT], rax
    mov     [rsp + L_CLEN], rdx
    jmp     .mnext
.m_array:
    cmp     eax, '['
    jne     .bad_content
    ; array of text parts, joined in place
    inc     r12
    mov     [rsp + L_CONT], r12         ; an empty array is ""
    mov     qword [rsp + L_CLEN], 0
    mov     qword [rsp + L_FIRST], 0
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], ']'
    jne     .part
    inc     r12
    jmp     .mnext
.part:
    WS
    EXPECT  '{'
    mov     qword [rsp + L_PTYPE], 0
    mov     qword [rsp + L_PTEXT], 0
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .pkey
    inc     r12
    jmp     .part_end
.pkey:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    KEY     "type", .p_type
    KEY     "text", .p_text
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .pnext
.p_type:
    call    js_str
    test    rax, rax
    jz      .bad_part
    mov     r14, rax
    mov     r15, rdx
    KEY     "text", .p_is_text
    jmp     .bad_part
.p_is_text:
    mov     qword [rsp + L_PTYPE], 1
    jmp     .pnext
.p_text:
    call    js_str
    test    rax, rax
    jz      .bad_part
    mov     [rsp + L_PTEXT], rax
    mov     [rsp + L_PTLEN], rdx
.pnext:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .pkey
    cmp     eax, '}'
    jne     .bad_json
.part_end:
    cmp     qword [rsp + L_PTYPE], 0
    je      .bad_part
    mov     rsi, [rsp + L_PTEXT]
    test    rsi, rsi
    jz      .bad_part
    mov     rdx, [rsp + L_PTLEN]
    cmp     qword [rsp + L_FIRST], 0
    jne     .append
    mov     qword [rsp + L_FIRST], 1
    mov     [rsp + L_CONT], rsi
    mov     [rsp + L_CLEN], rdx
    jmp     .part_sep
.append:
    mov     rdi, [rsp + L_CONT]         ; append (always towards lower addresses)
    add     rdi, [rsp + L_CLEN]
    add     [rsp + L_CLEN], rdx
    call    k_memcpy
.part_sep:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .part
    cmp     eax, ']'
    jne     .bad_json
.mnext:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .mkey
    cmp     eax, '}'
    jne     .bad_json
.msg_end:
    test    rbp, rbp
    js      .bad_role                   ; -1 absent, -2 unknown
    cmp     qword [rsp + L_CONT], 0
    je      .no_content
    mov     rax, [rel c_nmsg]
    cmp     rax, MAX_MESSAGES
    jae     .too_many
    imul    rcx, rax, MSG_SIZE
    lea     rdx, [rel c_msgs]
    add     rcx, rdx
    mov     [rcx + MSG_ROLE], rbp
    mov     rdx, [rsp + L_CONT]
    mov     [rcx + MSG_TEXT], rdx
    mov     rdx, [rsp + L_CLEN]
    mov     [rcx + MSG_LEN], rdx
    inc     rax
    mov     [rel c_nmsg], rax
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .msg
    cmp     eax, ']'
    jne     .bad_json
    jmp     .next

.bad_content:
    lea     r14, [rel s_m_content]
    jmp     .sfx_content
.bad_part:
    lea     r14, [rel s_m_part]
    jmp     .sfx_content
.no_content:
    lea     r14, [rel s_m_nocontent]
.sfx_content:
    lea     r15, [rel s_sfx_content]
    jmp     .param
.bad_role:
    lea     r14, [rel s_m_role]
    lea     r15, [rel s_sfx_role]
.param:
    ; param "messages[N].role" / "messages[N].content", N = messages read so far
    mov     rbp, [rel g_ob]
    lea     rax, [rel c_param]
    mov     [rel g_ob], rax
    lea     rdi, [rel s_messages_idx]
    call    ob_s
    mov     rdi, [rel c_nmsg]
    call    ob_u
    mov     rdi, r15
    call    ob_s
    xor     edi, edi
    call    ob_c
    mov     [rel g_ob], rbp
    mov     edi, 400
    lea     rdx, [rel s_invalid_value]
    lea     rcx, [rel c_param]
    mov     r8, r14
    jmp     .fail
.too_many:
    FAIL    "invalid_value", "messages", "at most 256 messages are allowed"

    ; ---- the request is read: check it as the Go front end does ----
.check:
    mov     r14, [rel c_model]
    test    r14, r14
    jz      .msgs
    mov     r15, [rel c_model_len]
    test    r15, r15
    jz      .msgs
    mov     rdi, [rel g_engine_info + EI_NAME]
    call    k_strlen
    cmp     rax, r15
    jne     .no_model
    mov     rdi, [rel g_engine_info + EI_NAME]
    mov     rsi, r14
    mov     rdx, r15
    call    k_memeq
    test    eax, eax
    jz      .no_model
.msgs:
    mov     rax, [rel c_nmsg]
    test    rax, rax
    jnz     .last
    FAIL    "invalid_value", "messages", "messages must not be empty"
.last:
    dec     rax
    imul    rax, rax, MSG_SIZE
    lea     rcx, [rel c_msgs]
    cmp     qword [rcx + rax + MSG_ROLE], ROLE_USER
    je      .n_ok
    FAIL    "invalid_value", "messages", "the last message must have role user"
.n_ok:
    cmp     qword [rel c_n_bad], 0
    je      .stop_ok
    FAIL    "invalid_value", "n", "only n = 1 is supported"
.stop_ok:
    cmp     qword [rel c_stop_bad], 0
    je      .tools_ok
    FAIL    "unsupported_parameter", "stop", "stop sequences are not supported"
.tools_ok:
    cmp     qword [rel c_tools_bad], 0
    je      .lp_ok
    FAIL    "unsupported_parameter", "tools", "tools are not supported"
.lp_ok:
    cmp     qword [rel c_logprobs], 0
    je      .rf
    FAIL    "unsupported_parameter", "logprobs", "logprobs are not supported"
.rf:
    call    rf_check                    ; rax = 0 or a FAIL below, rdx = grammar kind
    cmp     eax, 1
    je      .rf1
    cmp     eax, 2
    je      .rf2
    cmp     eax, 3
    je      .rf3
    cmp     eax, 4
    je      .rf4
    cmp     eax, 5
    je      .rf5
    jmp     .rf_ok
.rf1:
    FAIL    "invalid_value", "response_format", "response_format must be an object with a type"
.rf2:
    FAIL    "invalid_value", "response_format.type", "response_format.type must be text, json_object or json_schema"
.rf3:
    FAIL    "invalid_value", "response_format.json_schema", "response_format.json_schema must be an object with a schema"
.rf4:
    FAIL    "invalid_value", "response_format.json_schema.schema", "response_format.json_schema.schema is required"
.rf5:
    FAIL    "invalid_schema", "response_format", "response_format: schema too large (at most 16384 bytes)"
.rf_think:
    FAIL    "unsupported_parameter", "response_format", "response_format cannot be combined with thinking (think / enable_thinking)"
.rf_ok:
    lea     rbp, [rel g_gen]
    mov     [rbp + GR_GKIND], edx
    test    edx, edx
    jz      .rf_set
    mov     rax, [rel c_think]
    mov     rcx, [rel c_think_kw]
    cmp     rcx, -1
    cmovne  rax, rcx
    test    eax, 1
    jnz     .rf_think
.rf_set:
    mov     rax, [rel c_rf_schema_len]
    mov     [rbp + GR_SCHEMA_LEN], eax
    mov     rax, [rel c_rf_schema]
    mov     [rbp + GR_SCHEMA], rax
.max:
    lea     rbp, [rel g_gen]
    ; max_tokens: 1 .. the engine's limit; default from LLM.CFG or 512
    mov     r14, [rel g_engine_info + EI_MAX_TOKENS]
    lea     rcx, [rel s_max_ctokens]
    mov     rax, [rel c_max_ctokens]
    cmp     qword [rel c_has_cmax], 0
    jne     .max_given
    cmp     qword [rel c_has_max], 0
    je      .max_default
    lea     rcx, [rel s_max_tokens]
    mov     rax, [rel c_max_tokens]
.max_given:
    cmp     rax, 1
    jl      .max_bad
    cmp     rax, r14
    jle     .max_set
.max_bad:
    mov     edi, 400
    lea     rdx, [rel s_invalid_value]
    lea     r8, [rel s_m_max_tokens]
    jmp     .fail
.max_default:
    mov     rdi, [rel g_cfg + CFG_MAXTOK]
    call    cfg_num
    test    rax, rax
    jnz     .max_cap
    mov     eax, DEF_MAX_TOKENS
.max_cap:
    cmp     rax, r14
    jb      .max_set
    mov     rax, r14
.max_set:
    mov     [rbp + GR_MAX_TOKENS], rax
    xorpd   xmm0, xmm0                  ; temperature: 0 .. 2, default 0
    cmp     qword [rel c_has_temp], 0
    je      .temp_set
    movsd   xmm0, [rel c_temp]
    comisd  xmm0, [rel d_zero]
    jb      .temp_bad
    comisd  xmm0, [rel d_two]
    jbe     .temp_set
.temp_bad:
    FAIL    "invalid_value", "temperature", "temperature must be between 0 and 2"
.temp_set:
    cvtsd2ss xmm0, xmm0
    movss   [rbp + GR_TEMP], xmm0
    movsd   xmm0, [rel d_095]           ; top_p: (0, 1], default 0.95
    cmp     qword [rel c_has_top_p], 0
    je      .top_set
    movsd   xmm0, [rel c_top_p]
    comisd  xmm0, [rel d_zero]
    jbe     .top_bad
    comisd  xmm0, [rel d_one]
    jbe     .top_set
.top_bad:
    FAIL    "invalid_value", "top_p", "top_p must be in (0, 1]"
.top_set:
    cvtsd2ss xmm0, xmm0
    movss   [rbp + GR_TOP_P], xmm0
    mov     rax, [rel c_seed]
    cmp     qword [rel c_has_seed], 0
    jne     .seed_set
    call    rand64
.seed_set:
    mov     [rbp + GR_SEED], rax
    mov     rax, [rel c_think]
    mov     rcx, [rel c_think_kw]
    cmp     rcx, -1
    cmovne  rax, rcx
    and     eax, 1
    mov     [rbp + GR_FLAGS], rax
    mov     rax, [rel c_nmsg]
    mov     [rbp + GR_NMSG], rax
    lea     rax, [rel c_msgs]
    mov     [rbp + GR_MSGS], rax
    mov     qword [rbp + GR_POLL], 0
    ; id "chatcmpl-" + 24 hex digits, creation time
    lea     r14, [rel c_id]
    xor     r15d, r15d
.id:
    call    rand64
    mov     ecx, 12
.id_digit:
    mov     edx, eax
    and     edx, 15
    lea     esi, [rdx + '0']
    add     edx, 'a' - 10
    cmp     esi, '9'
    cmovbe  edx, esi
    mov     [r14], dl
    inc     r14
    shr     rax, 4
    dec     ecx
    jnz     .id_digit
    inc     r15d
    cmp     r15d, 2
    jb      .id
    mov     byte [r14], 0
    call    plat_unix_time
    mov     [rel c_created], rax
    mov     rdi, rbx
    call    job_new                     ; waits for a slot, or the queue is full
    test    rax, rax
    jz      .ret
    mov     edi, 503
    lea     rsi, [rel s_t_server]
    lea     rdx, [rel s_queue_full]
    lea     rcx, [rel s_empty]
    lea     r8, [rel s_m_queue_full]
    jmp     .fail_typed
.no_model:
    FAIL    "model_not_found", "model", "this server does not serve that model", 404
.fail:                                  ; edi = status, rdx code, rcx param, r8 message
    lea     rsi, [rel s_t_invalid]
.fail_typed:
    cmp     byte [rcx], 0               ; "" -> no param
    jne     .fail_send
    xor     ecx, ecx
.fail_send:
    call    ob_reset
    call    http_error
.ret:
    add     rsp, L_SIZE
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Jobs: a request that passed its checks, one per connection record (the same
; index), from api_chat until its answer has gone to TCP. As in
; aarch64/baremetal/platform/api.s:
;   JS_QUEUED  waits for an engine slot and an answer buffer, oldest first
;   JS_RUN     runs in an engine slot; its output goes into its answer buffer
;   JS_SEND    the engine is done with it; the rest of its answer goes out
; http_serve's loop calls api_tick, api_sched and engine_step in turn: nothing
; here waits for a client or for the engine.
; ============================================================================
%define J_STATE         0               ; JS_*
%define J_SLOT          8               ; engine slot while JS_RUN, or -1
%define J_TCB           16
%define J_SEQ           24              ; order of arrival
%define J_FLAGS         32              ; JF_*
%define J_OUT           40              ; answer buffer (OUT_SIZE), or 0
%define J_OUT_LEN       48              ; bytes in it
%define J_OUT_SENT      56              ; of which handed to TCP
%define J_TEXT          64              ; text buffer (CONTENT_SIZE): g_content
%define J_TEXT_LEN      72
%define J_LAST          80              ; last look at a full send buffer (ns), or 0
%define J_CREATED       88
%define J_AB            96              ; which answer buffer pair
%define J_ID            104             ; 32 bytes
%define J_GR            136             ; the engine request (GR_SIZE)
%define J_MSGS          280             ; MAX_MESSAGES * MSG_SIZE
%define J_SIZE          8192
%if J_MSGS + MAX_MESSAGES * MSG_SIZE > J_SIZE
%error "J_SIZE"
%endif
%if T_SIZE != 128
%error "job_of assumes T_SIZE 128"
%endif
%define JS_FREE         0
%define JS_QUEUED       1
%define JS_RUN          2
%define JS_SEND         3
%define JF_STREAM       1
%define JF_USAGE        2
%define JF_GONE         4               ; the client left or stalled: cancelled, no answer
%define JF_OVER         8               ; its answer buffer filled, or it stalled: reset
%define JF_DEFER        16              ; a structured stream: its head waits for the first token
%define OUT_SIZE        4194304         ; the largest answer (as RESP_SIZE of http.asm)
%define DEF_QUEUE       16              ; half the connections; a one-slot model still takes 6 at once
%define SEND_STALL_NS   10000000000     ; a client may leave its send buffer full this long

; api_init(): two answer buffer pairs per engine slot, the queue limit
api_init:
    push    rbx
    call    engine_slots
    cmp     rax, 1
    jae     .lo
    mov     eax, 1
.lo:
    cmp     rax, MAX_SLOTS
    jbe     .hi
    mov     eax, MAX_SLOTS
.hi:
    mov     [rel g_api_slots], rax
    lea     rbx, [rax + rax]
    mov     [rel g_ab_n], rbx
    imul    rdi, rbx, OUT_SIZE
    call    plat_alloc
    test    rax, rax
    jz      .nomem
    mov     [rel g_ab_out], rax
    imul    rdi, rbx, CONTENT_SIZE
    call    plat_alloc
    test    rax, rax
    jz      .nomem
    mov     [rel g_ab_text], rax
    mov     rdi, [rel g_cfg + CFG_QUEUE]
    mov     eax, DEF_QUEUE
    test    rdi, rdi
    jz      .q
    call    k_atou
.q: mov     ecx, TCP_MAX_CONN
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel g_queue_max], rax
    KPUTS   "http: slots "
    mov     rdi, [rel g_api_slots]
    call    kputu
    KPUTS   ", queue "
    mov     rdi, [rel g_queue_max]
    call    kputu
    KPUTS   `\n`
    pop     rbx
    ret
.nomem:
    lea     rdi, [rel s_no_ab]
    call    plat_fatal

; job_of(rdi = tcb) -> rax = its job. Leaf; clobbers rdi.
job_of:
    lea     rax, [rel g_tcbs]
    sub     rdi, rax
    shr     rdi, 7
    imul    rax, rdi, J_SIZE
    lea     rdi, [rel g_jobs]
    add     rax, rdi
    ret

; api_has_job(rdi = tcb) -> rax = the state of its job (JS_FREE: none)
api_has_job:
    call    job_of
    mov     rax, [rax + J_STATE]
    ret

; free_slot() -> rax = an engine slot without a job, or -1; free_ab() -> rax =
; an answer buffer pair not in use, or -1. Leaves; clobber rcx, rdx.
free_slot:
    mov     rcx, [rel g_api_slots]
    lea     rdx, [rel g_slot_job]
    xor     eax, eax
.l: cmp     rax, rcx
    jae     .no
    cmp     qword [rdx + rax * 8], 0
    je      .r
    inc     rax
    jmp     .l
.no:
    mov     rax, -1
.r: ret
free_ab:
    mov     rcx, [rel g_ab_n]
    mov     rdx, [rel g_ab_used]
    xor     eax, eax
.l: cmp     rax, rcx
    jae     .no
    bt      rdx, rax
    jnc     .r
    inc     rax
    jmp     .l
.no:
    mov     rax, -1
.r: ret

; job_new(rdi = tcb) -> rax = 0: the request just read (g_gen, c_*) is the
; connection's job, waiting for a slot; 1: queue= jobs wait already beyond
; the free slots (503). (A free slot takes its job at the next engine step:
; jobs that will have one do not count against queue=.)
job_new:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    lea     rcx, [rel g_jobs]
    xor     edx, edx
    xor     r12d, r12d                  ; jobs waiting
.c: cmp     qword [rcx + J_STATE], JS_QUEUED
    jne     .c2
    inc     r12
.c2:
    add     rcx, J_SIZE
    inc     edx
    cmp     edx, TCP_MAX_CONN
    jb      .c
    mov     rcx, [rel g_api_slots]      ; less the slots without a job
    lea     rdx, [rel g_slot_job]
.f: test    rcx, rcx
    jz      .fd
    dec     rcx
    cmp     qword [rdx + rcx * 8], 0
    jne     .f
    dec     r12
    jmp     .f
.fd:
    test    r12, r12
    js      .take                       ; one of them will have it
    cmp     r12, [rel g_queue_max]
    jae     .full
.take:
    mov     rdi, rbx
    call    job_of
    mov     r13, rax
    lea     rdi, [r13 + J_GR]
    lea     rsi, [rel g_gen]
    mov     edx, GR_SIZE
    call    k_memcpy
    lea     rdi, [r13 + J_MSGS]
    lea     rsi, [rel c_msgs]
    imul    rdx, [rel c_nmsg], MSG_SIZE
    call    k_memcpy
    lea     rax, [r13 + J_MSGS]
    mov     [r13 + J_GR + GR_MSGS], rax
    lea     rax, [rel api_emit]
    mov     [r13 + J_GR + GR_EMIT], rax
    mov     [r13 + J_GR + GR_CTX], r13
    mov     qword [r13 + J_GR + GR_POLL], 0
    mov     rax, [rel c_stream]
    and     eax, 1
    mov     rcx, [rel c_usage]
    and     ecx, 1
    lea     rax, [rax + rcx * 2]
    cmp     dword [r13 + J_GR + GR_GKIND], 0 ; a schema may yet be refused: a 400,
    je      .flags                      ; not a stream, until the first token
    test    eax, JF_STREAM
    jz      .flags
    or      eax, JF_DEFER
.flags:
    mov     [r13 + J_FLAGS], rax
    lea     rdi, [r13 + J_ID]
    lea     rsi, [rel c_id]
    mov     edx, 32
    call    k_memcpy
    mov     rax, [rel c_created]
    mov     [r13 + J_CREATED], rax
    mov     [r13 + J_TCB], rbx
    mov     rax, [rel g_seq]
    inc     rax
    mov     [rel g_seq], rax
    mov     [r13 + J_SEQ], rax
    mov     qword [r13 + J_SLOT], -1
    mov     qword [r13 + J_OUT], 0
    mov     qword [r13 + J_STATE], JS_QUEUED
    xor     eax, eax
    jmp     .r
.full:
    mov     eax, 1
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; job_enter(rdi = job): its text buffer, id and flags become what the answer
; writers use (g_content, c_id, c_created, c_usage), its answer buffer the
; place http_reply and sse_send write to (g_reply_job); job_leave(rdi = job)
; keeps the text length and ends that
job_enter:
    push    rbx
    mov     rbx, rdi
    mov     [rel g_job], rbx
    mov     [rel g_reply_job], rbx
    mov     rax, [rbx + J_TEXT]
    mov     [rel g_content], rax
    mov     rax, [rbx + J_TEXT_LEN]
    mov     [rel g_content_len], rax
    mov     rax, [rbx + J_CREATED]
    mov     [rel c_created], rax
    mov     rax, [rbx + J_FLAGS]
    shr     eax, 1
    and     eax, 1
    mov     [rel c_usage], rax
    lea     rdi, [rel c_id]
    lea     rsi, [rbx + J_ID]
    mov     edx, 32
    call    k_memcpy
    lea     rdi, [rel g_http_method]    ; for the console line of its answer
    lea     rsi, [rel s_post_m]
    mov     edx, 5
    call    k_memcpy
    lea     rdi, [rel g_http_path]
    lea     rsi, [rel s_chat_path]
    mov     edx, 21
    call    k_memcpy
    pop     rbx
    ret
job_leave:
    mov     rax, [rel g_content_len]
    mov     [rdi + J_TEXT_LEN], rax
    mov     qword [rel g_reply_job], 0
    ret

; job_log(rdi = job, esi = status): the console line of its answer
job_log:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12d, esi
    call    job_enter
    mov     edi, r12d
    call    http_log
    mov     rdi, rbx
    call    job_leave
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; job_out(rdi = bytes, rsi = length) -> rax = 0, or 1 if g_reply_job's answer
; buffer is full (JF_OVER: the client is not reading)
job_out:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, [rel g_reply_job]
    mov     r12, rdi
    mov     r13, rsi
    test    qword [rbx + J_FLAGS], JF_OVER
    jnz     .full
    mov     r14, [rbx + J_OUT_LEN]
    lea     rax, [r14 + r13]
    cmp     rax, OUT_SIZE
    jbe     .put
    mov     rcx, [rbx + J_OUT_SENT]     ; what is not sent yet to the front
    test    rcx, rcx
    jz      .over
    mov     rdi, [rbx + J_OUT]
    lea     rsi, [rdi + rcx]
    mov     rdx, r14
    sub     rdx, rcx
    mov     r14, rdx
    call    k_memcpy                    ; forward copy: overlap is safe
    mov     [rbx + J_OUT_LEN], r14
    mov     qword [rbx + J_OUT_SENT], 0
    lea     rax, [r14 + r13]
    cmp     rax, OUT_SIZE
    ja      .over
.put:
    mov     rdi, [rbx + J_OUT]
    add     rdi, r14
    mov     rsi, r12
    mov     rdx, r13
    call    k_memcpy
    add     r14, r13
    mov     [rbx + J_OUT_LEN], r14
    xor     eax, eax
    jmp     .r
.over:
    or      qword [rbx + J_FLAGS], JF_OVER
.full:
    mov     eax, 1
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; job_free(rdi = job): its answer buffers back, the job slot free. Leaf.
job_free:
    cmp     qword [rdi + J_OUT], 0
    je      .s
    mov     rax, [rdi + J_AB]
    mov     rcx, [rel g_ab_used]
    btr     rcx, rax
    mov     [rel g_ab_used], rcx
    mov     qword [rdi + J_OUT], 0
.s: mov     qword [rdi + J_STATE], 0
    ret

; first_done(): the boot timings once the first answer with a token is sent
first_done:
    cmp     qword [rel g_boot_ticks + BOOT_FIRST_TOKEN * 8], 0
    je      .r
    cmp     qword [rel g_boot_ticks + BOOT_FIRST_DONE * 8], 0
    jne     .r
    sub     rsp, 8
    mov     edi, BOOT_FIRST_DONE
    call    boot_mark
    mov     edi, 1
    call    boot_print
    add     rsp, 8
.r: ret

; job_start(rdi = job, rsi = slot, rdx = answer buffer pair) -> rax = 0:
; started (or refused by the engine at once: the end is there for api_tick);
; 1: the engine cannot take it yet
job_start:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    lea     rdi, [rbx + J_GR]
    mov     rsi, r12
    call    engine_start
    cmp     rax, START_AGAIN
    je      .again
    mov     r14, rax
    mov     rax, [rel g_ab_used]
    bts     rax, r13
    mov     [rel g_ab_used], rax
    mov     [rbx + J_AB], r13
    imul    rax, r13, OUT_SIZE
    add     rax, [rel g_ab_out]
    mov     [rbx + J_OUT], rax
    imul    rax, r13, CONTENT_SIZE
    add     rax, [rel g_ab_text]
    mov     [rbx + J_TEXT], rax
    xor     eax, eax
    mov     [rbx + J_OUT_LEN], rax
    mov     [rbx + J_OUT_SENT], rax
    mov     [rbx + J_TEXT_LEN], rax
    mov     [rbx + J_LAST], rax
    mov     qword [rbx + J_STATE], JS_RUN
    test    r14, r14
    jnz     .refused
    lea     rax, [rel g_slot_job]
    mov     [rax + r12 * 8], rbx
    mov     [rbx + J_SLOT], r12
    jmp     .head
.refused:                               ; refused at once (too long; engine gone)
    mov     [rbx + J_GR + GR_STATUS], r14d
    mov     dword [rbx + J_GR + GR_DONE], 1
.head:
    test    qword [rbx + J_FLAGS], JF_STREAM
    jz      .ok                         ; a stream: its head and first chunk now
    test    qword [rbx + J_FLAGS], JF_DEFER
    jnz     .ok                         ; (JF_DEFER: at its first token)
    mov     rdi, rbx
    call    job_enter
    call    stream_head
    mov     rdi, rbx
    call    job_leave
.ok:
    xor     eax, eax
    jmp     .r
.again:
    mov     eax, 1
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; stream_head(): the stream's head and first chunk, for the entered job
stream_head:
    sub     rsp, 8
    mov     edi, 200
    call    http_log
    lea     rdi, [rel s_sse_head]
    mov     esi, s_sse_head_end - s_sse_head
    call    job_out
    call    ob_reset
    lea     rdi, [rel s_c_role]
    call    ob_s
    lea     rdi, [rel s_o_chunk]
    call    ob_tail
    lea     rdi, [rel s_c_end]
    call    ob_s
    call    sse_send
    add     rsp, 8
    ret

; api_sched(): waiting jobs into free engine slots, oldest first
api_sched:
    push    rbx
    push    r12
    push    r13
    cmp     qword [rel g_stopping], 0
    jne     .r
.again:
    lea     rcx, [rel g_jobs]
    xor     edx, edx
    xor     ebx, ebx                    ; the oldest waiting job
    mov     r12, -1
.l: cmp     qword [rcx + J_STATE], JS_QUEUED
    jne     .n
    mov     rax, [rcx + J_SEQ]
    cmp     rax, r12
    jae     .n
    mov     r12, rax
    mov     rbx, rcx
.n: add     rcx, J_SIZE
    inc     edx
    cmp     edx, TCP_MAX_CONN
    jb      .l
    test    rbx, rbx
    jz      .r
    call    free_slot
    test    rax, rax
    js      .r
    mov     r13, rax
    call    free_ab
    test    rax, rax
    js      .r
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, rax
    call    job_start
    test    rax, rax
    jz      .again
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; api_tick(): every job one look: a client gone while waiting or running, a
; request the engine has ended (its answer written), answers out to TCP
api_tick:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_jobs]
    xor     r12d, r12d
.l: mov     rax, [rbx + J_STATE]
    test    rax, rax
    jz      .n
    mov     rcx, [rbx + J_TCB]
    mov     ecx, [rcx + T_FLAGS]
    and     ecx, TF_DEAD | TF_FIN_RCVD
    cmp     rax, JS_QUEUED
    jne     .run
    test    ecx, ecx
    jz      .n
    mov     rdi, rbx                    ; the client left while waiting
    mov     esi, 499
    call    job_log
    mov     rdi, [rbx + J_TCB]
    call    tcp_close
    mov     rdi, rbx
    call    job_free
    jmp     .n
.run:
    cmp     rax, JS_RUN
    jne     .flush
    cmp     dword [rbx + J_GR + GR_DONE], 0
    je      .alive
    mov     rdi, rbx
    call    job_finalize
    cmp     qword [rbx + J_STATE], JS_SEND
    jne     .n
    jmp     .flush
.alive:
    test    ecx, ecx
    jz      .flush
    test    qword [rbx + J_FLAGS], JF_GONE ; the client left: the engine is told once
    jnz     .n
    or      qword [rbx + J_FLAGS], JF_GONE
    mov     rdi, [rbx + J_SLOT]
    call    engine_cancel
    jmp     .n
.flush:
    mov     rdi, rbx
    call    job_flush
.n: add     rbx, J_SIZE
    inc     r12d
    cmp     r12d, TCP_MAX_CONN
    jb      .l
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; job_flush(rdi = job): as much of its answer as the send buffer takes, never
; waiting. A client that leaves its send buffer full SEND_STALL_NS in all is
; reset (a running request is cancelled first). Once the engine is done and
; all is handed to TCP, the connection is closed and the job ends.
job_flush:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15, rdi
    mov     rbx, [r15 + J_TCB]
    test    qword [r15 + J_FLAGS], JF_GONE
    jnz     .r                          ; gone: waits for the engine's end
    test    dword [rbx + T_FLAGS], TF_DEAD
    jnz     .dead
    mov     r12, [r15 + J_OUT_LEN]
    mov     r13, [r15 + J_OUT_SENT]
    mov     r14, r12
    sub     r14, r13
    jz      .empty
    mov     rdi, rbx
    mov     rsi, [r15 + J_OUT]
    add     rsi, r13
    mov     rdx, r14
    call    tcp_write
    add     r13, rax
    mov     [r15 + J_OUT_SENT], r13
    cmp     rax, r14
    je      .all
    call    plat_clock_ns               ; the send buffer is full
    mov     rcx, [r15 + J_LAST]
    mov     [r15 + J_LAST], rax
    test    rcx, rcx
    jz      .r
    sub     rax, rcx
    add     rax, [rbx + T_STALL_NS]
    mov     [rbx + T_STALL_NS], rax
    mov     rcx, SEND_STALL_NS
    cmp     rax, rcx
    jb      .r
    NSTAT   NS_TCP_GIVEN_UP
    jmp     .drop
.all:
    mov     qword [r15 + J_LAST], 0
.empty:
    cmp     qword [r15 + J_STATE], JS_SEND
    je      .answered
    xor     eax, eax                    ; all out: the buffer starts over
    mov     [r15 + J_OUT_LEN], rax
    mov     [r15 + J_OUT_SENT], rax
    jmp     .r
.answered:
    call    first_done
    mov     rdi, rbx
    call    tcp_close
    mov     rdi, r15
    call    job_free
    jmp     .r
.dead:                                  ; reset by the client, or timed out
    cmp     qword [r15 + J_STATE], JS_RUN
    je      .gone
    mov     rdi, rbx
    call    tcp_close
    mov     rdi, r15
    call    job_free
    jmp     .r
.drop:                                  ; a client that does not read
    cmp     qword [r15 + J_STATE], JS_RUN
    je      .over
    mov     rdi, rbx
    call    tcp_abort
    mov     rdi, r15
    call    job_free
    jmp     .r
.over:
    or      qword [r15 + J_FLAGS], JF_OVER
.gone:
    or      qword [r15 + J_FLAGS], JF_GONE
    mov     rdi, [r15 + J_SLOT]
    call    engine_cancel
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; api_emit(rdi = job, rsi = bytes, rdx = n) -> rax = nonzero: stop: the
; engine's output for the job, into its text and (streams) its answer buffer
api_emit:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    call    job_enter
    test    qword [rbx + J_FLAGS], JF_DEFER
    jz      .go
    and     qword [rbx + J_FLAGS], ~JF_DEFER
    call    stream_head
.go:
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    test    qword [rbx + J_FLAGS], JF_STREAM
    jz      .col
    call    emit_stream
    jmp     .e
.col:
    call    emit_collect
.e: mov     r14, rax
    test    qword [rbx + J_FLAGS], JF_OVER
    jz      .k
    mov     r14d, 1
.k: mov     rdi, rbx
    call    job_leave
    mov     rax, r14
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; job_finalize(rdi = job): the engine has ended its request: the answer (or
; the error) into its answer buffer, JS_SEND; or, if its client has gone, the
; connection closed and the job ended. r15 = job, rbp = g_gen (its copy),
; rbx = tcb; on the stack the error event's type, code and message.
job_finalize:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r15
    sub     rsp, 32
    mov     r15, rdi
    mov     rax, [r15 + J_SLOT]
    test    rax, rax
    js      .slotfree
    lea     rcx, [rel g_slot_job]
    mov     qword [rcx + rax * 8], 0
    mov     qword [r15 + J_SLOT], -1
.slotfree:
    mov     rdi, r15
    call    job_enter
    lea     rdi, [rel g_gen]
    lea     rsi, [r15 + J_GR]
    mov     edx, GR_SIZE
    call    k_memcpy
    lea     rbp, [rel g_gen]
    mov     rbx, [r15 + J_TCB]
    test    qword [r15 + J_FLAGS], JF_GONE | JF_OVER
    jnz     .gone
    movsxd  rax, dword [rbp + GR_STATUS]
    test    qword [r15 + J_FLAGS], JF_STREAM
    jnz     .stream
    test    rax, rax
    jnz     .failed
    ; ---- one JSON object ----
    cmp     qword [rbp + GR_STOP], GS_CANCELLED
    jne     .whole
    cmp     qword [rel g_power_cut], 0  ; cut by a stop request: answer
    je      .gone                       ; with what there is ("length")
    mov     qword [rbp + GR_STOP], GS_LENGTH
.whole:
    mov     edi, 1
    call    utf8_push
    call    ob_reset
    lea     rdi, [rel s_r_a]
    call    ob_s
    call    ob_finish
    lea     rdi, [rel s_r_b]
    call    ob_s
    mov     rdi, [rel g_utf]
    mov     rsi, [rel g_utf_len]
    call    ob_json
    lea     rdi, [rel s_r_c]
    call    ob_s
    lea     rdi, [rel s_o_completion]
    call    ob_tail
    mov     edi, ','
    call    ob_c
    call    ob_usage
    lea     rdi, [rel s_r_end]
    call    ob_s
    mov     edi, 200
    lea     rsi, [rel s_ct_json]
    xor     edx, edx
    call    http_reply
    jmp     .sent
.failed:
    call    gen_error
    cmp     byte [rcx], 0               ; "" -> no param
    jne     .fsend
    xor     ecx, ecx
.fsend:
    call    ob_reset
    call    http_error
    jmp     .sent
    ; ---- server-sent events: head and first chunk went out at the start ----
.stream:
    test    qword [r15 + J_FLAGS], JF_DEFER
    jz      .s_began                    ; its head has not gone out:
    test    rax, rax                    ; a plain error, or the head now
    jnz     .failed
    and     qword [r15 + J_FLAGS], ~JF_DEFER
    call    stream_head
    xor     eax, eax
.s_began:
    test    rax, rax
    jz      .s_done
    ; failed after the stream began: an error event, then [DONE]
    call    gen_error
    mov     [rsp], rsi                  ; type
    mov     [rsp + 8], rdx              ; code
    mov     [rsp + 16], r8              ; message
    call    ob_reset
    lea     rdi, [rel s_data]
    call    ob_s
    lea     rdi, [rel s_se_code]
    call    ob_s
    mov     rdi, [rsp + 8]
    call    ob_zstr
    lea     rdi, [rel s_se_msg]
    call    ob_s
    mov     rdi, [rsp + 16]
    call    ob_zstr
    lea     rdi, [rel s_se_type]
    call    ob_s
    mov     rdi, [rsp]
    call    ob_zstr
    lea     rdi, [rel s_se_end]
    call    ob_s
    jmp     .s_end
.s_done:
    cmp     qword [rbp + GR_STOP], GS_CANCELLED
    jne     .s_rest
    cmp     qword [rel g_power_cut], 0  ; cut by a stop request: answer
    je      .gone                       ; with what there is ("length")
    mov     qword [rbp + GR_STOP], GS_LENGTH
.s_rest:
    mov     edi, 1                      ; what is left of a cut-off sequence
    call    utf8_push
    cmp     qword [rel g_utf_len], 0
    je      .s_final
    call    sse_content
.s_final:
    call    ob_reset
    lea     rdi, [rel s_c_final]
    call    ob_s
    call    ob_finish
    lea     rdi, [rel s_c_final_b]
    call    ob_s
    lea     rdi, [rel s_o_chunk]
    call    ob_tail
    lea     rdi, [rel s_c_end]
    call    ob_s
    cmp     qword [rel c_usage], 0
    je      .s_end
    lea     rdi, [rel s_c_usage]
    call    ob_s
    lea     rdi, [rel s_o_chunk]
    call    ob_tail
    mov     edi, ','
    call    ob_c
    call    ob_usage
    lea     rdi, [rel s_c_end]
    call    ob_s
.s_end:
    lea     rdi, [rel s_done]
    call    ob_s
    call    sse_send
.sent:
    test    qword [r15 + J_FLAGS], JF_OVER ; the answer did not fit: as a
    jnz     .gone                       ; client that stopped reading
    mov     qword [r15 + J_STATE], JS_SEND
    jmp     .ret
.gone:                                  ; client closed, stalled, or never read
    mov     edi, 499
    call    http_log
    mov     rdi, rbx
    test    qword [r15 + J_FLAGS], JF_OVER
    jnz     .abort
    call    tcp_close
    jmp     .free
.abort:
    call    tcp_abort
.free:
    mov     rdi, r15
    call    job_free
.ret:
    mov     rdi, r15
    call    job_leave
    add     rsp, 32
    pop     r15
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; api_stop(): a stop was requested: waiting jobs are dropped (their
; connections reset), running ones go on until api_cancel_all
api_stop:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     qword [rel g_stopping], 1
    lea     rbx, [rel g_jobs]
    xor     r12d, r12d
.l: cmp     qword [rbx + J_STATE], JS_QUEUED
    jne     .n
    mov     rdi, [rbx + J_TCB]
    call    tcp_abort
    mov     rdi, rbx
    call    job_free
.n: add     rbx, J_SIZE
    inc     r12d
    cmp     r12d, TCP_MAX_CONN
    jb      .l
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; api_cancel_all(): every running request is to stop now
api_cancel_all:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_jobs]
    xor     r12d, r12d
.l: cmp     qword [rbx + J_STATE], JS_RUN
    jne     .n
    mov     rdi, [rbx + J_SLOT]
    call    engine_cancel
.n: add     rbx, J_SIZE
    inc     r12d
    cmp     r12d, TCP_MAX_CONN
    jb      .l
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; api_active() -> rax = 1 while a job runs or sends its answer. Leaf.
api_active:
    lea     rcx, [rel g_jobs]
    xor     edx, edx
.l: cmp     qword [rcx + J_STATE], JS_RUN
    jae     .yes
    add     rcx, J_SIZE
    inc     edx
    cmp     edx, TCP_MAX_CONN
    jb      .l
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; api_abort_all(): what still runs or sends is reset (the stop's last second)
api_abort_all:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_jobs]
    xor     r12d, r12d
.l: cmp     qword [rbx + J_STATE], JS_RUN
    jb      .n
    mov     rdi, [rbx + J_TCB]
    call    tcp_abort
    mov     rdi, rbx
    call    job_free
.n: add     rbx, J_SIZE
    inc     r12d
    cmp     r12d, TCP_MAX_CONN
    jb      .l
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; gen_error(rax = engine_generate status, not 0; rbp = request)
;   -> edi = HTTP status, rsi = type, rdx = code, rcx = param, r8 = message
gen_error:
    lea     rsi, [rel s_t_invalid]
    lea     rcx, [rel s_messages]
    cmp     rax, GEN_TOO_LONG
    jne     .a
    lea     rdx, [rel s_ctx_exceeded]
    lea     r8, [rel s_m_too_long]
    mov     edi, 400
    ret
.a: cmp     rax, GEN_BAD_SCHEMA
    jne     .a2
    mov     r8, [rbp + GR_ERRMSG]
    lea     rdx, [rel s_invalid_schema]
    lea     rcx, [rel s_response_format]
    mov     edi, 400
    ret
.a2:
    cmp     rax, GEN_BAD_REQUEST
    jne     .b
    mov     r8, [rbp + GR_ERRMSG]
    lea     rdx, [rel s_invalid_value]
    mov     edi, 400
    test    r8, r8
    jnz     .r
    lea     r8, [rel s_m_rejected]
.r: ret
.b: lea     rsi, [rel s_t_server]
    lea     rdx, [rel s_engine_error]
    lea     rcx, [rel s_empty]
    lea     r8, [rel s_m_engine]
    mov     edi, 500
    ret

; rand64() -> rax: xorshift64*, seeded from the TSC. Clobbers rcx, rdx.
rand64:
    mov     rax, [rel c_rng]
    test    rax, rax
    jnz     .x
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, 0x9E3779B97F4A7C15
    xor     rax, rcx
.x: mov     rcx, rax
    shr     rcx, 12
    xor     rax, rcx
    mov     rcx, rax
    shl     rcx, 25
    xor     rax, rcx
    mov     rcx, rax
    shr     rcx, 27
    xor     rax, rcx
    mov     [rel c_rng], rax
    mov     rcx, 0x2545F4914F6CDD1D
    imul    rax, rcx
    ret

; ob_zstr(rdi = NUL-terminated string): as a JSON string
ob_zstr:
    push    rdi
    call    k_strlen
    pop     rdi
    mov     rsi, rax
    jmp     ob_json

; ob_finish: "stop" or "length" (with quotes), from the request in g_gen
ob_finish:
    lea     rdi, [rel s_f_stop]
    cmp     qword [rel g_gen + GR_STOP], GS_STOP
    je      ob_s
    lea     rdi, [rel s_f_length]
    jmp     ob_s

; ob_tail(rdi = object type): "created":N,"id":"..","model":"..","object":".."
ob_tail:
    push    r12
    mov     r12, rdi
    lea     rdi, [rel s_t_created]
    call    ob_s
    mov     rdi, [rel c_created]
    call    ob_u
    lea     rdi, [rel s_t_id]
    call    ob_s
    lea     rdi, [rel c_id]
    call    ob_s
    lea     rdi, [rel s_t_model]
    call    ob_s
    mov     rdi, [rel g_engine_info + EI_NAME]
    call    ob_zstr
    lea     rdi, [rel s_t_object]
    call    ob_s
    mov     rdi, r12
    call    ob_s
    mov     edi, '"'
    call    ob_c
    pop     r12
    ret

; ob_usage: "usage":{"completion_tokens":C,"prompt_tokens":P,"total_tokens":T}
ob_usage:
    sub     rsp, 8
    lea     rdi, [rel s_u_a]
    call    ob_s
    mov     rdi, [rel g_gen + GR_NGEN]
    call    ob_u
    lea     rdi, [rel s_u_b]
    call    ob_s
    mov     rdi, [rel g_gen + GR_NPROMPT]
    call    ob_u
    lea     rdi, [rel s_u_c]
    call    ob_s
    mov     rdi, [rel g_gen + GR_NGEN]
    add     rdi, [rel g_gen + GR_NPROMPT]
    call    ob_u
    mov     edi, '}'
    call    ob_c
    add     rsp, 8
    ret

; sse_send: the body buffer into the job's answer -> rax = 1 if it is full
sse_send:
    mov     rdi, [rel g_resp]
    mov     rsi, [rel g_ob]
    sub     rsi, rdi
    jmp     job_out

; sse_content: one chunk whose delta is the text in g_utf -> rax = 1 if dead
sse_content:
    sub     rsp, 8
    call    ob_reset
    lea     rdi, [rel s_c_content]
    call    ob_s
    mov     rdi, [rel g_utf]
    mov     rsi, [rel g_utf_len]
    call    ob_json
    lea     rdi, [rel s_c_content_b]
    call    ob_s
    lea     rdi, [rel s_o_chunk]
    call    ob_tail
    lea     rdi, [rel s_c_end]
    call    ob_s
    call    sse_send
    add     rsp, 8
    ret

; emit callbacks (rdi = ctx, rsi = bytes, rdx = n) -> rax nonzero stops the
; generation
emit_collect:
    push    r12
    push    r13
    sub     rsp, 8
    mov     r12, rsi
    mov     r13, rdx
    mov     edi, BOOT_FIRST_TOKEN
    call    boot_mark
    mov     rax, [rel g_content_len]
    lea     rcx, [rax + r13]
    cmp     rcx, CONTENT_SIZE
    ja      .full
    mov     [rel g_content_len], rcx
    mov     rdi, [rel g_content]
    add     rdi, rax
    mov     rsi, r12
    mov     rdx, r13
    call    k_memcpy
    xor     eax, eax
    jmp     .r
.full:
    mov     eax, 1
.r: add     rsp, 8
    pop     r13
    pop     r12
    ret
emit_stream:
    sub     rsp, 8
    call    emit_collect
    test    rax, rax
    jnz     .r
    xor     edi, edi
    call    utf8_push
    xor     eax, eax
    cmp     qword [rel g_utf_len], 0
    je      .r
    call    sse_content
.r: add     rsp, 8
    ret

; rf_check() -> rax = 0, or which response_format refusal (1 .. 5, api_chat);
; rdx = GR_GKIND. A schema is compacted in place (as json.Compact).
rf_check:
    push    r14
    push    r15
    sub     rsp, 8
    xor     eax, eax
    xor     edx, edx
    cmp     qword [rel c_rf_on], 0
    je      .r
    mov     eax, 1
    cmp     qword [rel c_rf_bad], 0
    jne     .r
    mov     r14, [rel c_rf_type]
    mov     eax, 2
    test    r14, r14
    jz      .r
    mov     r15, [rel c_rf_type_len]
    KEY     "text", .text
    KEY     "json_object", .object
    KEY     "json_schema", .schema
    mov     eax, 2
    xor     edx, edx
    jmp     .r
.text:
    xor     eax, eax
    xor     edx, edx
    jmp     .r
.object:
    xor     eax, eax
    mov     edx, 1
    jmp     .r
.schema:
    mov     eax, 3
    xor     edx, edx
    cmp     qword [rel c_rf_js_ok], 0
    je      .r
    mov     eax, 4
    mov     rsi, [rel c_rf_schema]
    test    rsi, rsi
    jz      .r
    mov     rcx, [rel c_rf_schema_len]
    add     rcx, rsi                    ; end
    mov     rdi, rsi                    ; write
    xor     r8d, r8d                    ; in a string
.c: cmp     rsi, rcx
    jae     .cdone
    movzx   eax, byte [rsi]
    inc     rsi
    test    r8d, r8d
    jnz     .instr
    cmp     eax, ' '
    jbe     .c                          ; blanks between tokens
    cmp     eax, '"'
    sete    r8b
    mov     [rdi], al
    inc     rdi
    jmp     .c
.instr:
    mov     [rdi], al
    inc     rdi
    cmp     eax, '"'
    je      .send
    cmp     eax, '\'
    jne     .c
    cmp     rsi, rcx
    jae     .cdone
    mov     al, [rsi]
    inc     rsi
    mov     [rdi], al
    inc     rdi
    jmp     .c
.send:
    xor     r8d, r8d
    jmp     .c
.cdone:
    sub     rdi, [rel c_rf_schema]
    mov     [rel c_rf_schema_len], rdi
    mov     eax, 5
    xor     edx, edx
    cmp     rdi, 16384
    ja      .r
    xor     eax, eax
    mov     edx, 2
.r: add     rsp, 8
    pop     r15
    pop     r14
    ret

; js_raw -> eax = 0 once the cursor is past one value, 1 if it is malformed;
; unlike js_skip it leaves strings as they are. Clobbers rcx, rdx.
js_raw:
    xor     ecx, ecx                    ; nesting depth
.v: cmp     r12, r13
    jae     .bad
    movzx   eax, byte [r12]
    cmp     eax, '"'
    jne     .nostr
    inc     r12
.s: cmp     r12, r13
    jae     .bad
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, '\'
    jne     .s1
    inc     r12
    jmp     .s
.s1:
    cmp     eax, '"'
    jne     .s
    test    ecx, ecx
    jz      .ok
    jmp     .v
.nostr:
    mov     edx, eax
    or      edx, 0x20                   ; '[' -> '{', ']' -> '}'
    cmp     edx, '{'
    jne     .close
    inc     r12
    inc     ecx
    jmp     .v
.close:
    cmp     edx, '}'
    jne     .other
    test    ecx, ecx
    jz      .bad
    inc     r12
    dec     ecx
    jz      .ok
    jmp     .v
.other:
    test    ecx, ecx
    jnz     .inside
    mov     rdx, r12                    ; a scalar at the top: to its end
.sc:
    cmp     r12, r13
    jae     .scend
    movzx   eax, byte [r12]
    cmp     eax, ','
    je      .scend
    cmp     eax, '}'
    je      .scend
    cmp     eax, ']'
    je      .scend
    cmp     eax, ' '
    jbe     .scend
    inc     r12
    jmp     .sc
.scend:
    cmp     r12, rdx
    je      .bad
    jmp     .ok
.inside:
    inc     r12                         ; inside: anything else is passed over
    jmp     .v
.ok:
    xor     eax, eax
    ret
.bad:
    mov     eax, 1
    ret

; ---- JSON reader: r12 = cursor, r13 = end ----------------------------------
; js_ws: skip blanks. Clobbers rax.
js_ws:
.l: cmp     r12, r13
    jae     .r
    movzx   eax, byte [r12]
    cmp     eax, ' '
    je      .s
    cmp     eax, `\n`
    je      .s
    cmp     eax, `\r`
    je      .s
    cmp     eax, `\t`
    jne     .r
.s: inc     r12
    jmp     .l
.r: ret

; js_null -> rax = 1 and the cursor past it if the value is null
js_null:
    xor     eax, eax
    lea     rcx, [r12 + 4]
    cmp     rcx, r13
    ja      .r
    cmp     dword [r12], 'null'
    jne     .r
    add     r12, 4
    mov     eax, 1
.r: ret

; js_bool -> rax = 0 / 1, rdx = 1 if it was true or false
js_bool:
    xor     edx, edx
    xor     eax, eax
    lea     rcx, [r12 + 4]
    cmp     rcx, r13
    ja      .r
    cmp     dword [r12], 'true'
    jne     .f
    add     r12, 4
    mov     eax, 1
    mov     edx, 1
    ret
.f: lea     rcx, [r12 + 5]
    cmp     rcx, r13
    ja      .r
    cmp     dword [r12], 'fals'
    jne     .r
    cmp     byte [r12 + 4], 'e'
    jne     .r
    add     r12, 5
    mov     edx, 1
.r: ret

; js_num -> rdx = 0 not a number, 1 integer (rax), 2 other; xmm0 = value
; Decimal mantissa (first 18 digits) scaled by powers of ten: exact for the
; short literals an API client sends.
; r8 = mantissa, r9 = decimal exponent, r10 = digits taken, r11 = bit 0
; negative, bit 1 not an integer, bit 2 in the fraction; rsi = digits in
; this part
js_num:
    xor     r8d, r8d
    xor     r9d, r9d
    xor     r10d, r10d
    xor     r11d, r11d
    xor     edx, edx
    cmp     r12, r13
    jae     .ret
    cmp     byte [r12], '-'
    jne     .part
    or      r11d, 1
    inc     r12
.part:
    xor     esi, esi                    ; digits in this part
.digit:
    cmp     r12, r13
    jae     .part_end
    movzx   eax, byte [r12]
    sub     eax, '0'
    cmp     eax, 9
    ja      .part_end
    inc     r12
    inc     rsi
    cmp     r10, 18
    jae     .dropped
    imul    r8, r8, 10
    add     r8, rax
    inc     r10
    test    r11d, 4
    jz      .digit
    dec     r9                          ; a fraction digit
    jmp     .digit
.dropped:
    test    r11d, 4                     ; dropped fraction digit
    jnz     .digit
    inc     r9                          ; dropped integer digit
    jmp     .digit
.part_end:
    test    rsi, rsi                    ; no digit where one must be
    jz      .ret
    test    r11d, 4
    jnz     .exp
    cmp     r12, r13
    jae     .value
    cmp     byte [r12], '.'
    jne     .exp
    inc     r12
    or      r11d, 6                     ; fraction, not an integer
    jmp     .part
.exp:
    cmp     r12, r13
    jae     .value
    movzx   eax, byte [r12]
    or      eax, 0x20
    cmp     eax, 'e'
    jne     .value
    inc     r12
    or      r11d, 2
    xor     ecx, ecx                    ; exponent sign
    cmp     r12, r13
    jae     .ret
    movzx   eax, byte [r12]
    cmp     eax, '+'
    je      .esign
    cmp     eax, '-'
    jne     .edigits
    mov     ecx, 1
.esign:
    inc     r12
.edigits:
    xor     esi, esi
    xor     edi, edi                    ; exponent, capped at 4000
.ed:
    cmp     r12, r13
    jae     .eend
    movzx   eax, byte [r12]
    sub     eax, '0'
    cmp     eax, 9
    ja      .eend
    inc     r12
    inc     rsi
    imul    rdi, rdi, 10
    add     rdi, rax
    cmp     rdi, 4000
    jb      .ed
    mov     edi, 4000
    jmp     .ed
.eend:
    test    rsi, rsi
    jz      .ret
    test    ecx, ecx
    jz      .eadd
    neg     rdi
.eadd:
    add     r9, rdi
.value:
    cvtsi2sd xmm0, r8
    lea     rcx, [rel pow10]
.scale:
    test    r9, r9
    jz      .sign
    js      .down
    cmp     r9, 22
    ja      .up22
    mulsd   xmm0, [rcx + r9 * 8]
    jmp     .sign
.up22:
    mulsd   xmm0, [rel d_1e22]
    sub     r9, 22
    jmp     .scale
.down:
    mov     rax, r9
    neg     rax
    cmp     rax, 22
    ja      .down22
    divsd   xmm0, [rcx + rax * 8]
    jmp     .sign
.down22:
    divsd   xmm0, [rel d_1e22]
    add     r9, 22
    jmp     .scale
.sign:
    mov     rax, r8
    test    r11d, 1
    jz      .kind
    neg     rax
    movq    rcx, xmm0
    btc     rcx, 63
    movq    xmm0, rcx
.kind:
    mov     edx, 1
    test    r11d, 2
    jz      .ret
    mov     edx, 2
.ret:
    ret

; js_hex4 -> eax = value of four hex digits at the cursor (advanced), or -1.
; Clobbers rcx, rdx.
js_hex4:
    lea     rcx, [r12 + 4]
    cmp     rcx, r13
    ja      .bad
    xor     eax, eax
    mov     edx, 4
.l: movzx   ecx, byte [r12]
    inc     r12
    sub     ecx, '0'
    cmp     ecx, 9
    jbe     .d
    add     ecx, '0'
    or      ecx, 0x20
    sub     ecx, 'a'
    cmp     ecx, 5
    ja      .bad
    add     ecx, 10
.d: shl     eax, 4
    or      eax, ecx
    dec     edx
    jnz     .l
    ret
.bad:
    mov     eax, -1
    ret

; js_str -> rax = text, rdx = length; rax = 0 if there is no valid string
; here. The string is unescaped where it lies (never longer than its
; source). \uXXXX becomes UTF-8; surrogate pairs are joined, lone ones are
; U+FFFD. Clobbers rcx, rsi, rdi, r8.
; rsi = start, rdi = write pointer, r8d = code point
js_str:
    cmp     r12, r13
    jae     .bad
    cmp     byte [r12], '"'
    jne     .bad
    inc     r12
    mov     rsi, r12                    ; start
    mov     rdi, r12                    ; write pointer
.l: cmp     r12, r13
    jae     .bad
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, '"'
    je      .done
    cmp     eax, 0x20
    jb      .bad
    cmp     eax, '\'
    je      .esc
    mov     [rdi], al
    inc     rdi
    jmp     .l
.esc:
    cmp     r12, r13
    jae     .bad
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, 'u'
    je      .u
    mov     ecx, eax
    cmp     eax, '"'
    je      .put
    cmp     eax, '\'
    je      .put
    cmp     eax, '/'
    je      .put
    mov     ecx, 8
    cmp     eax, 'b'
    je      .put
    mov     ecx, 12
    cmp     eax, 'f'
    je      .put
    mov     ecx, 10
    cmp     eax, 'n'
    je      .put
    mov     ecx, 13
    cmp     eax, 'r'
    je      .put
    mov     ecx, 9
    cmp     eax, 't'
    jne     .bad
.put:
    mov     [rdi], cl
    inc     rdi
    jmp     .l
.u: call    js_hex4
    test    eax, eax
    js      .bad
    mov     r8d, eax
    shr     eax, 10
    cmp     eax, 0x36                   ; D800..DBFF: high surrogate
    jne     .low
    lea     rcx, [r12 + 6]
    cmp     rcx, r13
    ja      .fffd
    cmp     word [r12], '\u'
    jne     .fffd
    add     r12, 2
    call    js_hex4
    test    eax, eax
    js      .bad
    mov     ecx, eax
    shr     ecx, 10
    cmp     ecx, 0x37                   ; DC00..DFFF
    je      .pair
    sub     r12, 6                      ; not a pair: read it again on its own
    jmp     .fffd
.pair:
    and     r8d, 0x3FF
    and     eax, 0x3FF
    shl     r8d, 10
    add     r8d, eax
    add     r8d, 0x10000
    jmp     .enc
.low:
    cmp     eax, 0x37                   ; lone low surrogate
    jne     .enc
.fffd:
    mov     r8d, 0xFFFD
.enc:
    cmp     r8d, 0x80                   ; encode r8d
    jae     .two
    mov     [rdi], r8b
    inc     rdi
    jmp     .l
.two:
    cmp     r8d, 0x800
    jae     .three
    mov     eax, r8d
    shr     eax, 6
    or      eax, 0xC0
    mov     [rdi], al
    inc     rdi
    jmp     .last
.three:
    cmp     r8d, 0x10000
    jae     .four
    mov     eax, r8d
    shr     eax, 12
    or      eax, 0xE0
    mov     [rdi], al
    inc     rdi
    jmp     .mid
.four:
    mov     eax, r8d
    shr     eax, 18
    or      eax, 0xF0
    mov     [rdi], al
    mov     eax, r8d
    shr     eax, 12
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi + 1], al
    add     rdi, 2
.mid:
    mov     eax, r8d
    shr     eax, 6
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi], al
    inc     rdi
.last:
    mov     eax, r8d
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi], al
    inc     rdi
    jmp     .l
.done:
    mov     rax, rsi
    mov     rdx, rdi
    sub     rdx, rsi
    ret
.bad:
    xor     eax, eax
    ret

; js_skip -> rax = 0 once the cursor is past one value, 1 if it is malformed
; rbx = nesting depth (saved)
js_skip:
    push    rbx
    cmp     r12, r13
    jae     .bad
    movzx   eax, byte [r12]
    cmp     eax, '"'
    jne     .nest
    call    js_str
    test    rax, rax
    jz      .bad
    jmp     .ok
.nest:
    cmp     eax, '{'
    je      .open
    cmp     eax, '['
    jne     .atom
.open:
    xor     ebx, ebx                    ; nesting depth
.n: cmp     r12, r13
    jae     .bad
    movzx   eax, byte [r12]
    cmp     eax, '"'
    jne     .c
    call    js_str
    test    rax, rax
    jz      .bad
    jmp     .n
.c: inc     r12
    or      eax, 0x20                   ; '[' -> '{', ']' -> '}'
    cmp     eax, '{'
    jne     .close
    inc     rbx
.close:
    cmp     eax, '}'
    jne     .n
    dec     rbx
    jnz     .n
    jmp     .ok
.atom:
    mov     rbx, r12                    ; number or literal
.a: cmp     r12, r13
    jae     .aend
    movzx   eax, byte [r12]
    cmp     eax, ','
    je      .aend
    cmp     eax, '}'
    je      .aend
    cmp     eax, ']'
    je      .aend
    cmp     eax, ' '
    jbe     .aend
    inc     r12
    jmp     .a
.aend:
    cmp     r12, rbx
    je      .bad
.ok:
    xor     eax, eax
    pop     rbx
    ret
.bad:
    mov     eax, 1
    pop     rbx
    ret

section .rodata
align 8
pow10:  dq      1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11
        dq      1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21
d_1e22: dq      1e22
d_095:  dq      0.95
d_zero: dq      0.0
d_one:  dq      1.0
d_two:  dq      2.0
s_max_tokens:   db "max_tokens", 0
s_max_ctokens:  db "max_completion_tokens", 0
s_include_usage: db "include_usage"
s_enable_thinking: db "enable_thinking"
s_empty:        db 0
s_messages_idx: db "messages[", 0
s_sfx_role:     db "].role", 0
s_sfx_content:  db "].content", 0
s_m_content:    db "content must be a string or an array of text parts", 0
s_m_part:       db "only text content parts are supported", 0
s_m_nocontent:  db "content is required", 0
s_m_role:       db "role is not supported (system, developer, user, assistant)", 0
s_messages:     db "messages", 0
s_invalid_schema: db "invalid_schema", 0
s_response_format: db "response_format", 0
s_invalid_value: db "invalid_value", 0
s_m_max_tokens: db "out of range (1 to the engine's largest completion)", 0
s_ctx_exceeded: db "context_length_exceeded", 0
s_m_too_long:   db "the prompt does not fit the context or the engine's prompt buffer", 0
s_m_rejected:   db "the engine rejected the request", 0
s_t_server:     db "server_error", 0
s_queue_full:   db "queue_full", 0
s_m_queue_full: db "too many requests waiting; retry later", 0
s_no_ab:        db "no memory for the answer buffers", 0
s_post_m:       db "POST", 0
s_chat_path:    db "/v1/chat/completions", 0
s_engine_error: db "engine_error", 0
s_m_engine:     db "engine failure", 0
s_f_stop:       db `"stop"`, 0
s_f_length:     db `"length"`, 0
s_o_completion: db "chat.completion", 0
s_o_chunk:      db "chat.completion.chunk", 0
s_r_a:          db `{"choices":[{"finish_reason":`, 0
s_r_b:          db `,"index":0,"message":{"content":`, 0
s_r_c:          db `,"role":"assistant"}}],`, 0
s_r_end:        db `}\n`, 0
s_t_created:    db `"created":`, 0
s_t_id:         db `,"id":"chatcmpl-`, 0
s_t_model:      db `","model":`, 0
s_t_object:     db `,"object":"`, 0
s_u_a:          db `"usage":{"completion_tokens":`, 0
s_u_b:          db `,"prompt_tokens":`, 0
s_u_c:          db `,"total_tokens":`, 0
s_data:         db "data: ", 0
s_c_role:       db `data: {"choices":[{"delta":{"content":"","role":"assistant"},`
                db `"finish_reason":null,"index":0}],`, 0
s_c_content:    db `data: {"choices":[{"delta":{"content":`, 0
s_c_content_b:  db `},"finish_reason":null,"index":0}],`, 0
s_c_final:      db `data: {"choices":[{"delta":{},"finish_reason":`, 0
s_c_final_b:    db `,"index":0}],`, 0
s_c_usage:      db `data: {"choices":[],`, 0
s_c_end:        db `}\n\n`, 0
s_done:         db `data: [DONE]\n\n`, 0
s_se_code:      db `{"error":{"code":`, 0
s_se_msg:       db `,"message":`, 0
s_se_type:      db `,"type":`, 0
s_se_end:       db `}}\n\n`, 0
s_sse_head:     db `HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n`
                db `Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\n`
                db `Connection: close\r\n\r\n`
s_sse_head_end:

section .bss
alignb 16
c_state:
c_nmsg:         resq 1
c_max_tokens:   resq 1
c_max_ctokens:  resq 1
c_has_max:      resq 1
c_has_cmax:     resq 1
c_temp:         resq 1
c_top_p:        resq 1
c_has_temp:     resq 1
c_has_top_p:    resq 1
c_seed:         resq 1
c_has_seed:     resq 1
c_stream:       resq 1
c_usage:        resq 1
c_think:        resq 1
c_think_kw:     resq 1
c_logprobs:     resq 1
c_n_bad:        resq 1
c_stop_bad:     resq 1
c_tools_bad:    resq 1
c_model:        resq 1
c_model_len:    resq 1
c_rf_on:        resq 1                  ; response_format: present
c_rf_bad:       resq 1                  ; not an object, or its type not a string
c_rf_type:      resq 1
c_rf_type_len:  resq 1
c_rf_js_ok:     resq 1                  ; json_schema: an object; name, strict of their types
c_rf_schema:    resq 1                  ; the schema's JSON text in the body, or 0
c_rf_schema_len: resq 1
C_SIZE          equ $ - c_state
c_created:      resq 1
c_rng:          resq 1
c_id:           resb 32
c_param:        resb 48
g_gen:          resb GR_SIZE
c_msgs:         resb MAX_MESSAGES * MSG_SIZE
g_stopping:     resq 1                  ; a stop request: no job starts
g_job:          resq 1                  ; the job the answer writers work for
g_reply_job:    resq 1                  ; http_reply / sse_send write into its answer
g_api_slots:    resq 1                  ; engine slots
g_slot_job:     resq MAX_SLOTS          ; the job in each slot, or 0
g_ab_n:         resq 1                  ; answer buffer pairs (two per slot)
g_ab_used:      resq 1                  ; bit per pair
g_ab_out:       resq 1                  ; g_ab_n answer buffers of OUT_SIZE
g_ab_text:      resq 1                  ; g_ab_n text buffers of CONTENT_SIZE
g_queue_max:    resq 1
g_seq:          resq 1
alignb 16
g_jobs:         resb TCP_MAX_CONN * J_SIZE
