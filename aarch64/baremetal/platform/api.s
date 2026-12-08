// ============================================================================
// api.s -- POST /v1/chat/completions (OpenAI-compatible subset), same fields
// and the same answers as the Go front end in server/api.go:
//
//   messages (role system | developer | user | assistant; content a string or
//   an array of {"type":"text","text":...}), max_tokens,
//   max_completion_tokens, temperature, top_p, seed, stream,
//   stream_options.include_usage, think, chat_template_kwargs.enable_thinking,
//   model, response_format (structured output: text, json_object or
//   json_schema; the engine compiles the schema); n must be 1; stop, tools
//   and logprobs are refused.
//
// The request is parsed in place (strings are unescaped where they lie in the
// body) and becomes a job of its connection (below), started in an engine
// slot (engine_start) when one is free; the chat template and tokens are the
// engine's business. Replies are a chat.completion object or, with
// "stream": true, chat.completion.chunk server-sent events ended by [DONE],
// written into the job's answer buffer and from there to TCP as the client
// takes them.
//
// JSON parser: strict on what it reads, lenient on what it skips (values of
// unknown keys are only bracket-matched).
// x26 = cursor, x27 = end of body throughout.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    MAX_MESSAGES,   256
        .equ    CONTENT_SIZE,   524288
        .equ    DEF_MAX_TOKENS, 512

        .text
        .global api_chat

// if the key (x20, length x21) is \name, go to \label
.macro  KEY name, label
        .pushsection .rodata
.Lkey\@: .ascii "\name"
.Lkeyend\@:
        .popsection
        cmp     x21, #(.Lkeyend\@ - .Lkey\@)
        b.ne    .Lnokey\@
        mov     x0, x20
        ADRL    x1, .Lkey\@
        mov     x2, x21
        bl      k_memeq
        cbnz    x0, \label
.Lnokey\@:
.endm

// answer 400 (or \status) with code / param / message and leave api_chat
.macro  FAIL code, param, msg, status=400
        .pushsection .rodata
.Lfc\@: .asciz "\code"
.Lfp\@: .asciz "\param"
.Lfm\@: .asciz "\msg"
        .popsection
        mov     w0, #\status
        ADRL    x2, .Lfc\@
        ADRL    x3, .Lfp\@
        ADRL    x4, .Lfm\@
        b       .Lfail
.endm

.macro  WS
        bl      js_ws
.endm

// next byte must be \ch
.macro  EXPECT ch
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #\ch
        b.ne    .Lbad_json
.endm

        .type api_chat, %function
api_chat:
        ENTER   32
        mov     x19, x0
        mov     x26, x1
        add     x27, x1, x2
        ADRL    x0, c_state
        mov     w1, #0
        mov     x2, #C_SIZE
        bl      k_memset
        mov     x9, #-1
        STG     x9, c_think_kw

        WS
        EXPECT  '{'
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Lkey
        add     x26, x26, #1
        b       .Lobj_done
.Lkey:  WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        bl      js_null
        cbnz    x0, .Lnext                      // null: as if absent
        KEY     "messages", .Lk_messages
        KEY     "max_tokens", .Lk_max_tokens
        KEY     "max_completion_tokens", .Lk_max_ctokens
        KEY     "temperature", .Lk_temp
        KEY     "top_p", .Lk_top_p
        KEY     "seed", .Lk_seed
        KEY     "stream", .Lk_stream
        KEY     "stream_options", .Lk_stream_opts
        KEY     "think", .Lk_think
        KEY     "chat_template_kwargs", .Lk_kwargs
        KEY     "n", .Lk_n
        KEY     "stop", .Lk_stop
        KEY     "tools", .Lk_tools
        KEY     "logprobs", .Lk_logprobs
        KEY     "model", .Lk_model
        KEY     "response_format", .Lk_rfmt
        bl      js_skip
        cbnz    x0, .Lbad_json
.Lnext: WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lkey
        cmp     w9, #'}'
        b.ne    .Lbad_json
.Lobj_done:
        WS
        cmp     x26, x27
        b.ne    .Lbad_json
        b       .Lcheck

.Lbad_json:
        FAIL    "invalid_json", "", "invalid JSON body"

        // ---- scalar fields ----
.Lk_max_tokens:
        bl      js_num
        cmp     x1, #1
        b.ne    .Lbad_json
        STG     x0, c_max_tokens
        mov     w9, #1
        STG     w9, c_has_max
        b       .Lnext
.Lk_max_ctokens:                                // wins over max_tokens
        bl      js_num
        cmp     x1, #1
        b.ne    .Lbad_json
        STG     x0, c_max_ctokens
        mov     w9, #1
        STG     w9, c_has_cmax
        b       .Lnext
.Lk_temp:
        bl      js_num
        cbz     x1, .Lbad_json
        ADRL    x9, c_temp
        str     d0, [x9]
        mov     w10, #1
        STG     w10, c_has_temp
        b       .Lnext
.Lk_top_p:
        bl      js_num
        cbz     x1, .Lbad_json
        ADRL    x9, c_top_p
        str     d0, [x9]
        mov     w10, #1
        STG     w10, c_has_top_p
        b       .Lnext
.Lk_seed:
        bl      js_num
        cmp     x1, #1
        b.ne    .Lbad_json
        STG     x0, c_seed
        mov     w10, #1
        STG     w10, c_has_seed
        b       .Lnext
.Lk_stream:
        bl      js_bool
        cbz     x1, .Lbad_json
        STG     x0, c_stream
        b       .Lnext
.Lk_think:
        bl      js_bool
        cbz     x1, .Lbad_json
        STG     x0, c_think
        b       .Lnext
.Lk_logprobs:
        bl      js_bool
        cbz     x1, .Lbad_json
        STG     x0, c_logprobs
        b       .Lnext
.Lk_n:  bl      js_num
        cmp     x1, #1
        b.ne    .Lbad_json
        sub     x0, x0, #1
        STG     x0, c_n_bad
        b       .Lnext
.Lk_model:
        bl      js_str
        cbz     x0, .Lbad_json
        STG     x0, c_model
        STG     x1, c_model_len
        b       .Lnext
.Lk_stop:
        ADRL    x22, c_stop_bad
        b       1f
.Lk_tools:
        ADRL    x22, c_tools_bad
1:      mov     x23, x26                        // raw value: only [] and "" pass
        bl      js_skip
        cbnz    x0, .Lbad_json
        sub     x9, x26, x23
        mov     x10, #1
        cmp     x9, #2
        b.ne    2f
        ldrh    w11, [x23]
        mov     w12, #0x5D5B                    // []
        cmp     w11, w12
        mov     w12, #0x2222                    // ""
        ccmp    w11, w12, #4, ne
        cset    x10, ne
2:      str     x10, [x22]
        b       .Lnext
.Lk_stream_opts:
        ADRL    x22, s_include_usage
        mov     x23, #13
        ADRL    x24, c_usage
        b       1f
.Lk_kwargs:
        ADRL    x22, s_enable_thinking
        mov     x23, #15
        ADRL    x24, c_think_kw
1:      // an object with one boolean of interest: x22/x23 = key, x24 = where
        EXPECT  '{'
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    2f
        add     x26, x26, #1
        b       .Lnext
2:      WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        cmp     x21, x23
        b.ne    3f
        mov     x0, x20
        mov     x1, x22
        mov     x2, x23
        bl      k_memeq
        cbz     x0, 3f
        bl      js_null
        cbnz    x0, 4f
        bl      js_bool
        cbz     x1, .Lbad_json
        str     x0, [x24]
        b       4f
3:      bl      js_skip
        cbnz    x0, .Lbad_json
4:      WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    2b
        cmp     w9, #'}'
        b.ne    .Lbad_json
        b       .Lnext

        // ---- response_format: checked in .Lcheck, as server/structured.go ----
.Lk_rfmt:
        add     x9, x26, #2                     // [] and "" are as if absent
        cmp     x9, x27
        b.hi    1f
        ldrh    w9, [x26]
        mov     w10, #0x5D5B
        cmp     w9, w10
        mov     w10, #0x2222
        ccmp    w9, w10, #4, ne
        b.ne    1f
        add     x26, x26, #2
        b       .Lnext
1:      mov     x9, #1
        STG     x9, c_rf_on
        ldrb    w9, [x26]
        cmp     w9, #'{'
        b.eq    2f
        STG     x9, c_rf_bad                    // not an object
        bl      js_skip
        cbnz    x0, .Lbad_json
        b       .Lnext
2:      add     x26, x26, #1
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Lrf_key
        add     x26, x26, #1
        b       .Lnext
.Lrf_key:
        WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        KEY     "type", .Lrf_type
        KEY     "json_schema", .Lrf_js
        bl      js_skip
        cbnz    x0, .Lbad_json
.Lrf_next:
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lrf_key
        cmp     w9, #'}'
        b.ne    .Lbad_json
        b       .Lnext
.Lrf_type:
        STG     xzr, c_rf_type
        bl      js_null
        cbnz    x0, .Lrf_next
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.eq    3f
        mov     x9, #1                          // not a string
        STG     x9, c_rf_bad
        bl      js_skip
        cbnz    x0, .Lbad_json
        b       .Lrf_next
3:      bl      js_str
        cbz     x0, .Lbad_json
        STG     x0, c_rf_type
        STG     x1, c_rf_type_len
        b       .Lrf_next
.Lrf_js:                                        // {"name": "...", "schema": {...}, "strict": b}
        STG     xzr, c_rf_schema
        STG     xzr, c_rf_js_ok
        bl      js_null
        cbnz    x0, .Lrf_next
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'{'
        b.eq    4f
        bl      js_skip
        cbnz    x0, .Lbad_json
        b       .Lrf_next
4:      mov     x9, #1
        STG     x9, c_rf_js_ok
        add     x26, x26, #1
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Ljs_key
        add     x26, x26, #1
        b       .Lrf_next
.Ljs_key:
        WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        bl      js_null
        cbnz    x0, .Ljs_null
        KEY     "name", .Ljs_name
        KEY     "strict", .Ljs_strict
        KEY     "schema", .Ljs_schema
.Ljs_skip:
        bl      js_skip
        cbnz    x0, .Lbad_json
.Ljs_next:
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Ljs_key
        cmp     w9, #'}'
        b.ne    .Lbad_json
        b       .Lrf_next
.Ljs_null:                                      // "schema": null is no schema
        KEY     "schema", 5f
        b       .Ljs_next
5:      STG     xzr, c_rf_schema
        b       .Ljs_next
.Ljs_name:
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.eq    .Ljs_skip
6:      STG     xzr, c_rf_js_ok
        b       .Ljs_skip
.Ljs_strict:
        bl      js_bool
        cbz     x1, 6b
        b       .Ljs_next
.Ljs_schema:                                    // kept as it is: escapes stay escaped
        mov     x20, x26
        bl      js_raw
        cbnz    x0, .Lbad_json
        STG     x20, c_rf_schema
        sub     x9, x26, x20
        STG     x9, c_rf_schema_len
        b       .Ljs_next

        // ---- messages: [ {"role":..,"content":..}, ... ] ----
.Lk_messages:
        EXPECT  '['
        STG     xzr, c_nmsg
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #']'
        b.ne    .Lmsg
        add     x26, x26, #1
        b       .Lnext
.Lmsg:  WS
        EXPECT  '{'
        mov     x22, #-1                        // role
        mov     x23, #0                         // content
        mov     x24, #0
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Lmkey
        add     x26, x26, #1
        b       .Lmsg_end
.Lmkey: WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        KEY     "role", .Lm_role
        KEY     "content", .Lm_content
        bl      js_skip
        cbnz    x0, .Lbad_json
        b       .Lmnext
.Lm_role:
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        mov     x22, #-2                        // present but unknown
        KEY     "system", .Lr_sys
        KEY     "developer", .Lr_sys
        KEY     "user", .Lr_user
        KEY     "assistant", .Lr_asst
        b       .Lmnext
.Lr_sys:
        mov     x22, #ROLE_SYSTEM
        b       .Lmnext
.Lr_user:
        mov     x22, #ROLE_USER
        b       .Lmnext
.Lr_asst:
        mov     x22, #ROLE_ASSISTANT
        b       .Lmnext
.Lm_content:
        bl      js_null
        cbnz    x0, .Lmnext
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    1f
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x23, x0
        mov     x24, x1
        b       .Lmnext
1:      cmp     w9, #'['
        b.ne    .Lbad_content
        // array of text parts, joined in place
        add     x26, x26, #1
        mov     x23, x26                        // an empty array is ""
        mov     x24, #0
        mov     x25, #0                         // first part seen
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #']'
        b.ne    .Lpart
        add     x26, x26, #1
        b       .Lmnext
.Lpart: WS
        EXPECT  '{'
        str     xzr, [x29, #96]                 // type is "text"
        str     xzr, [x29, #104]                // text
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Lpkey
        add     x26, x26, #1
        b       .Lpart_end
.Lpkey: WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        KEY     "type", .Lp_type
        KEY     "text", .Lp_text
        bl      js_skip
        cbnz    x0, .Lbad_json
        b       .Lpnext
.Lp_type:
        bl      js_str
        cbz     x0, .Lbad_part
        mov     x20, x0
        mov     x21, x1
        KEY     "text", 2f
        b       .Lbad_part
2:      mov     x9, #1
        str     x9, [x29, #96]
        b       .Lpnext
.Lp_text:
        bl      js_str
        cbz     x0, .Lbad_part
        stp     x0, x1, [x29, #104]
.Lpnext:
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lpkey
        cmp     w9, #'}'
        b.ne    .Lbad_json
.Lpart_end:
        ldr     x9, [x29, #96]
        cbz     x9, .Lbad_part
        ldp     x1, x2, [x29, #104]
        cbz     x1, .Lbad_part
        cbnz    x25, 3f
        mov     x25, #1
        mov     x23, x1
        mov     x24, x2
        b       4f
3:      add     x0, x23, x24                    // append (always towards lower addresses)
        add     x24, x24, x2
        bl      k_memcpy
4:      WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lpart
        cmp     w9, #']'
        b.ne    .Lbad_json
.Lmnext:
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lmkey
        cmp     w9, #'}'
        b.ne    .Lbad_json
.Lmsg_end:
        cmn     x22, #1
        b.eq    .Lbad_role
        cmn     x22, #2
        b.eq    .Lbad_role
        cbz     x23, .Lno_content
        LDG     x9, c_nmsg
        cmp     x9, #MAX_MESSAGES
        b.hs    .Ltoo_many
        ADRL    x10, c_msgs
        mov     x11, #MSG_SIZE
        madd    x10, x9, x11, x10
        str     x22, [x10, #MSG_ROLE]
        stp     x23, x24, [x10, #MSG_TEXT]
        add     x9, x9, #1
        STG     x9, c_nmsg
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lmsg
        cmp     w9, #']'
        b.ne    .Lbad_json
        b       .Lnext

.Lbad_content:
        ADRL    x4, s_m_content
        b       1f
.Lbad_part:
        ADRL    x4, s_m_part
        b       1f
.Lno_content:
        ADRL    x4, s_m_nocontent
1:      ADRL    x0, s_sfx_content
        b       2f
.Lbad_role:
        ADRL    x4, s_m_role
        ADRL    x0, s_sfx_role
2:      // param "messages[N].role" / "messages[N].content", N = messages read so far
        mov     x20, x4
        mov     x21, x0
        LDG     x22, g_ob
        ADRL    x9, c_param
        STG     x9, g_ob
        ADRL    x0, s_messages_idx
        bl      ob_s
        LDG     x0, c_nmsg
        bl      ob_u
        mov     x0, x21
        bl      ob_s
        mov     w0, #0
        bl      ob_c
        STG     x22, g_ob
        mov     w0, #400
        ADRL    x2, s_invalid_value
        ADRL    x3, c_param
        mov     x4, x20
        b       .Lfail
.Ltoo_many:
        FAIL    "invalid_value", "messages", "at most 256 messages are allowed"

        // ---- the request is read: check it as the Go front end does ----
.Lcheck:
        ADRL    x28, g_engine_info
        LDG     x20, c_model
        cbz     x20, 1f
        LDG     x21, c_model_len
        cbz     x21, 1f
        ldr     x0, [x28, #EI_NAME]
        bl      k_strlen
        cmp     x0, x21
        b.ne    .Lno_model
        ldr     x0, [x28, #EI_NAME]
        mov     x1, x20
        mov     x2, x21
        bl      k_memeq
        cbz     x0, .Lno_model
1:      LDG     x9, c_nmsg
        cbnz    x9, 2f
        FAIL    "invalid_value", "messages", "messages must not be empty"
2:      ADRL    x10, c_msgs
        mov     x11, #MSG_SIZE
        sub     x9, x9, #1
        madd    x10, x9, x11, x10
        ldr     x9, [x10, #MSG_ROLE]
        cmp     x9, #ROLE_USER
        b.eq    3f
        FAIL    "invalid_value", "messages", "the last message must have role user"
3:      LDG     x9, c_n_bad
        cbz     x9, 4f
        FAIL    "invalid_value", "n", "only n = 1 is supported"
4:      LDG     x9, c_stop_bad
        cbz     x9, 5f
        FAIL    "unsupported_parameter", "stop", "stop sequences are not supported"
5:      LDG     x9, c_tools_bad
        cbz     x9, 6f
        FAIL    "unsupported_parameter", "tools", "tools are not supported"
6:      LDG     x9, c_logprobs
        cbz     x9, 7f
        FAIL    "unsupported_parameter", "logprobs", "logprobs are not supported"
7:      bl      rf_check                        // x0 = 0 or a FAIL below, x1 grammar kind
        cbz     x0, 76f
        cmp     x0, #2
        b.eq    72f
        cmp     x0, #3
        b.eq    73f
        cmp     x0, #4
        b.eq    74f
        cmp     x0, #5
        b.eq    75f
        FAIL    "invalid_value", "response_format", "response_format must be an object with a type"
72:     FAIL    "invalid_value", "response_format.type", "response_format.type must be text, json_object or json_schema"
73:     FAIL    "invalid_value", "response_format.json_schema", "response_format.json_schema must be an object with a schema"
74:     FAIL    "invalid_value", "response_format.json_schema.schema", "response_format.json_schema.schema is required"
75:     FAIL    "invalid_schema", "response_format", "response_format: schema too large (at most 16384 bytes)"
77:     FAIL    "unsupported_parameter", "response_format", "response_format cannot be combined with thinking (think / enable_thinking)"
76:     ADRL    x22, g_gen
        str     w1, [x22, #GR_GKIND]
        cbz     w1, 78f
        LDG     x9, c_think
        LDG     x10, c_think_kw
        cmn     x10, #1
        csel    x9, x9, x10, eq
        tbnz    x9, #0, 77b
78:     LDG     x9, c_rf_schema_len
        str     w9, [x22, #GR_SCHEMA_LEN]
        LDG     x9, c_rf_schema
        str     x9, [x22, #GR_SCHEMA]
        // max_tokens: 1 .. the engine's limit; default from LLM.CFG or 512
        ldr     x23, [x28, #EI_MAX_TOKENS]
        ADRL    x9, s_max_ctokens
        LDG     x10, c_max_ctokens
        LDG     w11, c_has_cmax
        cbnz    w11, 70f
        LDG     w11, c_has_max
        cbz     w11, 8f
        ADRL    x9, s_max_tokens
        LDG     x10, c_max_tokens
70:     cmp     x10, #1
        b.lt    71f
        cmp     x10, x23
        b.le    9f
71:     mov     w0, #400
        ADRL    x2, s_invalid_value
        mov     x3, x9
        ADRL    x4, s_m_max_tokens
        b       .Lfail
8:      ADRL    x9, g_cfg
        ldr     x0, [x9, #CFG_MAXTOK]
        bl      cfg_num
        mov     x10, #DEF_MAX_TOKENS
        cmp     x0, #0
        csel    x10, x10, x0, eq
        cmp     x10, x23
        csel    x10, x10, x23, lo
9:      str     x10, [x22, #GR_MAX_TOKENS]
        movi    d0, #0                          // temperature: 0 .. 2, default 0
        LDG     w9, c_has_temp
        cbz     w9, 10f
        ADRL    x9, c_temp
        ldr     d0, [x9]
        fmov    d1, #2.0
        fcmp    d0, #0.0
        b.mi    91f
        fcmp    d0, d1
        b.le    10f
91:     FAIL    "invalid_value", "temperature", "temperature must be between 0 and 2"
10:     fcvt    s0, d0
        str     s0, [x22, #GR_TEMP]
        ADRL    x9, d_095                       // top_p: (0, 1], default 0.95
        ldr     d0, [x9]
        LDG     w9, c_has_top_p
        cbz     w9, 11f
        ADRL    x9, c_top_p
        ldr     d0, [x9]
        fmov    d1, #1.0
        fcmp    d0, #0.0
        b.le    101f
        fcmp    d0, d1
        b.le    11f
101:    FAIL    "invalid_value", "top_p", "top_p must be in (0, 1]"
11:     fcvt    s0, d0
        str     s0, [x22, #GR_TOP_P]
        LDG     x9, c_seed
        LDG     w10, c_has_seed
        cbnz    w10, 12f
        bl      rand64
        mov     x9, x0
12:     str     x9, [x22, #GR_SEED]
        LDG     x9, c_think
        LDG     x10, c_think_kw
        cmn     x10, #1
        csel    x9, x9, x10, eq
        and     x9, x9, #1
        str     x9, [x22, #GR_FLAGS]
        LDG     x9, c_nmsg
        str     x9, [x22, #GR_NMSG]
        ADRL    x9, c_msgs
        str     x9, [x22, #GR_MSGS]
        str     xzr, [x22, #GR_POLL]
        // id "chatcmpl-" + 24 hex digits, creation time
        ADRL    x23, c_id
        mov     x24, #0
13:     bl      rand64
        mov     x9, #0
14:     and     x10, x0, #15
        cmp     x10, #10
        add     w11, w10, #'0'
        add     w10, w10, #'a' - 10
        csel    w10, w11, w10, lo
        strb    w10, [x23], #1
        lsr     x0, x0, #4
        add     x9, x9, #1
        cmp     x9, #12
        b.lo    14b
        add     x24, x24, #1
        cmp     x24, #2
        b.lo    13b
        strb    wzr, [x23]
        bl      plat_unix_time
        STG     x0, c_created
        mov     x0, x19
        bl      job_new                         // waits for a slot, or the queue is full
        cbz     x0, .Lret
        mov     w0, #503
        ADRL    x1, s_t_server
        ADRL    x2, s_queue_full
        ADRL    x3, s_empty
        ADRL    x4, s_m_queue_full
        b       .Lfail_typed
.Lno_model:
        FAIL    "model_not_found", "model", "this server does not serve that model", 404
.Lfail: ADRL    x1, s_t_invalid                 // w0 = status, x2 code, x3 param, x4 message
.Lfail_typed:
        mov     w20, w0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        mov     x24, x4
        ldrb    w9, [x23]                       // "" -> no param
        cmp     w9, #0
        csel    x23, xzr, x23, eq
        bl      ob_reset
        mov     w0, w20
        mov     x1, x21
        mov     x2, x22
        mov     x3, x23
        mov     x4, x24
        bl      http_error
.Lret:  LEAVE   32
        .size api_chat, . - api_chat
        .ltorg

// ============================================================================
// Jobs: a request that passed its checks, one per connection record (the same
// index), from api_chat until its answer has gone to TCP.
//   JS_QUEUED  waits for an engine slot and an answer buffer, oldest first
//   JS_RUN     runs in an engine slot; its output goes into its answer buffer
//   JS_SEND    the engine is done with it; the rest of its answer goes out
// http_serve's loop calls api_tick, api_sched and engine_step in turn: nothing
// here waits for a client or for the engine, so /healthz and the other routes
// are answered between two engine steps.
// ============================================================================
        .equ    J_STATE,        0               // JS_*
        .equ    J_SLOT,         8               // engine slot while JS_RUN, or -1
        .equ    J_TCB,          16
        .equ    J_SEQ,          24              // order of arrival
        .equ    J_FLAGS,        32              // JF_*
        .equ    J_OUT,          40              // answer buffer (OUT_SIZE), or 0
        .equ    J_OUT_LEN,      48              // bytes in it
        .equ    J_OUT_SENT,     56              // of which handed to TCP
        .equ    J_TEXT,         64              // text buffer (CONTENT_SIZE): g_content
        .equ    J_TEXT_LEN,     72
        .equ    J_LAST,         80              // last look at a full send buffer (ns), or 0
        .equ    J_CREATED,      88
        .equ    J_AB,           96              // which answer buffer pair
        .equ    J_ID,           104             // 32 bytes
        .equ    J_GR,           136             // the engine request (GR_SIZE)
        .equ    J_MSGS,         280             // MAX_MESSAGES * MSG_SIZE
        .equ    J_SIZE,         8192
        .if     J_MSGS + MAX_MESSAGES * MSG_SIZE > J_SIZE
        .error  "J_SIZE"
        .endif
        .if     T_SIZE != 128
        .error  "job_of assumes T_SIZE 128"
        .endif
        .equ    JS_FREE,        0
        .equ    JS_QUEUED,      1
        .equ    JS_RUN,         2
        .equ    JS_SEND,        3
        .equ    JF_STREAM,      1
        .equ    JF_USAGE,       2
        .equ    JF_GONE,        4               // the client left or stalled: cancelled, no answer
        .equ    JF_OVER,        8               // its answer buffer filled, or it stalled: reset
        .equ    JF_DEFER,       16              // a structured stream: its head waits for the first token
        .equ    OUT_SIZE,       4194304         // the largest answer (as RESP_SIZE of http.s)
        .equ    DEF_QUEUE,      16              // half the connections; a one-slot model still takes 6 at once
        .equ    SEND_STALL_NS,  10000000000     // a client may leave its send buffer full this long

        .global api_init, api_tick, api_sched, api_has_job, api_stop, api_cancel_all
        .global api_active, api_abort_all, g_stopping, g_reply_job

// api_init(): two answer buffer pairs per engine slot, the queue limit
        .type api_init, %function
api_init:
        ENTER
        bl      engine_slots
        mov     x9, #1
        cmp     x0, #1
        csel    x0, x9, x0, lo
        mov     x9, #MAX_SLOTS
        cmp     x0, x9
        csel    x0, x9, x0, hi
        STG     x0, g_api_slots
        lsl     x19, x0, #1
        STG     x19, g_ab_n
        mov     x9, #OUT_SIZE
        mul     x0, x19, x9
        bl      plat_alloc
        cbz     x0, 8f
        STG     x0, g_ab_out
        mov     x9, #CONTENT_SIZE
        mul     x0, x19, x9
        bl      plat_alloc
        cbz     x0, 8f
        STG     x0, g_ab_text
        ADRL    x9, g_cfg
        ldr     x0, [x9, #CFG_QUEUE]
        mov     x1, #DEF_QUEUE
        cbz     x0, 1f
        bl      k_atou
        mov     x1, x0
1:      mov     x9, #TCP_MAX_CONN
        cmp     x1, x9
        csel    x1, x9, x1, hi
        STG     x1, g_queue_max
        KPUTS   "http: slots "
        LDG     x0, g_api_slots
        bl      kputu
        KPUTS   ", queue "
        LDG     x0, g_queue_max
        bl      kputu
        KPUTS   "\n"
        LEAVE
8:      ADRL    x0, s_no_ab
        bl      plat_fatal
        .size api_init, . - api_init

// job_of(x0 = tcb) -> x0 = its job. Leaf; clobbers x9, x10.
job_of:
        ADRL    x9, g_tcbs
        sub     x0, x0, x9
        lsr     x0, x0, #7
        ADRL    x9, g_jobs
        mov     x10, #J_SIZE
        madd    x0, x0, x10, x9
        ret

// api_has_job(x0 = tcb) -> x0 = the state of its job (JS_FREE: none)
        .type api_has_job, %function
api_has_job:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      job_of
        ldr     x0, [x0, #J_STATE]
        ldp     x29, x30, [sp], #16
        ret
        .size api_has_job, . - api_has_job

// free_slot() -> x0 = an engine slot without a job, or -1; free_ab() -> x0 =
// an answer buffer pair not in use, or -1. Leaves; clobber x9-x11, x16.
free_slot:
        LDG     x10, g_api_slots
        ADRL    x11, g_slot_job
        mov     x0, #0
1:      cmp     x0, x10
        b.hs    2f
        ldr     x9, [x11, x0, lsl #3]
        cbz     x9, 3f
        add     x0, x0, #1
        b       1b
2:      mov     x0, #-1
3:      ret
free_ab:
        LDG     x10, g_ab_n
        LDG     x11, g_ab_used
        mov     x0, #0
1:      cmp     x0, x10
        b.hs    2f
        lsr     x9, x11, x0
        tbz     x9, #0, 3f
        add     x0, x0, #1
        b       1b
2:      mov     x0, #-1
3:      ret

// job_new(x0 = tcb) -> x0 = 0: the request just read (g_gen, c_*) is the
// connection's job, waiting for a slot; 1: queue= jobs wait already beyond
// the free slots (503). (A free slot takes its job at the next engine step:
// jobs that will have one do not count against queue=.)
job_new:
        ENTER
        mov     x19, x0
        ADRL    x20, g_jobs
        mov     x21, #0
        mov     x22, #0                         // jobs waiting
1:      ldr     x9, [x20, #J_STATE]
        cmp     x9, #JS_QUEUED
        cinc    x22, x22, eq
        mov     x9, #J_SIZE
        add     x20, x20, x9
        add     x21, x21, #1
        cmp     x21, #TCP_MAX_CONN
        b.lo    1b
        LDG     x10, g_api_slots                // less the slots without a job
        ADRL    x11, g_slot_job
        mov     x12, #0
11:     cbz     x10, 12f
        sub     x10, x10, #1
        ldr     x9, [x11, x10, lsl #3]
        cbnz    x9, 11b
        add     x12, x12, #1
        b       11b
12:     subs    x22, x22, x12
        csel    x22, xzr, x22, lo
        b.lo    2f                              // one of them will have it
        LDG     x9, g_queue_max
        cmp     x22, x9
        b.hs    8f
2:      mov     x0, x19
        bl      job_of
        mov     x20, x0
        add     x0, x20, #J_GR
        ADRL    x1, g_gen
        mov     x2, #GR_SIZE
        bl      k_memcpy
        LDG     x21, c_nmsg
        add     x0, x20, #J_MSGS
        ADRL    x1, c_msgs
        mov     x9, #MSG_SIZE
        mul     x2, x21, x9
        bl      k_memcpy
        add     x9, x20, #J_MSGS
        str     x9, [x20, #J_GR + GR_MSGS]
        ADRL    x9, api_emit
        str     x9, [x20, #J_GR + GR_EMIT]
        str     x20, [x20, #J_GR + GR_CTX]
        str     xzr, [x20, #J_GR + GR_POLL]
        LDG     x9, c_stream
        LDG     x10, c_usage
        and     x9, x9, #1
        and     x10, x10, #1
        orr     x9, x9, x10, lsl #1
        ldr     w10, [x20, #J_GR + GR_GKIND]    // a schema may yet be refused: a 400,
        cmp     w10, #0                         // not a stream, until the first token
        ccmp    x9, #0, #4, ne
        and     x10, x9, #1
        orr     x10, x9, x10, lsl #4
        csel    x9, x10, x9, ne
        str     x9, [x20, #J_FLAGS]
        add     x0, x20, #J_ID
        ADRL    x1, c_id
        mov     x2, #32
        bl      k_memcpy
        LDG     x9, c_created
        str     x9, [x20, #J_CREATED]
        str     x19, [x20, #J_TCB]
        LDG     x9, g_seq
        add     x9, x9, #1
        STG     x9, g_seq
        str     x9, [x20, #J_SEQ]
        mov     x9, #-1
        str     x9, [x20, #J_SLOT]
        str     xzr, [x20, #J_OUT]
        mov     x9, #JS_QUEUED
        str     x9, [x20, #J_STATE]
        mov     x0, #0
        b       9f
8:      mov     x0, #1
9:      LEAVE

// job_enter(x0 = job): its text buffer, id and flags become what the answer
// writers use (g_content, c_id, c_created, c_usage), its answer buffer the
// place http_reply and sse_send write to (g_reply_job); job_leave(x0 = job)
// keeps the text length and ends that
job_enter:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        STG     x19, g_job
        STG     x19, g_reply_job
        ldr     x9, [x19, #J_TEXT]
        STG     x9, g_content
        ldr     x9, [x19, #J_TEXT_LEN]
        STG     x9, g_content_len
        ldr     x9, [x19, #J_CREATED]
        STG     x9, c_created
        ldr     x9, [x19, #J_FLAGS]
        ubfx    x9, x9, #1, #1
        STG     x9, c_usage
        ADRL    x0, c_id
        add     x1, x19, #J_ID
        mov     x2, #32
        bl      k_memcpy
        ADRL    x0, g_http_method               // for the console line of its answer
        ADRL    x1, s_post_m
        mov     x2, #5
        bl      k_memcpy
        ADRL    x0, g_http_path
        ADRL    x1, s_chat_path
        mov     x2, #21
        bl      k_memcpy
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
job_leave:
        LDG     x9, g_content_len
        str     x9, [x0, #J_TEXT_LEN]
        STG     xzr, g_reply_job
        ret

// job_log(x0 = job, w1 = status): the console line of its answer
job_log:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     w20, w1
        bl      job_enter
        mov     w0, w20
        bl      http_log
        mov     x0, x19
        bl      job_leave
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// job_out(x0 = bytes, x1 = length) -> x0 = 0, or 1 if g_reply_job's answer
// buffer is full (JF_OVER: the client is not reading)
        .global job_out
job_out:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        LDG     x19, g_reply_job
        mov     x20, x0
        mov     x21, x1
        ldr     x9, [x19, #J_FLAGS]
        tbnz    x9, #3, 8f                      // JF_OVER
        ldr     x22, [x19, #J_OUT_LEN]
        add     x9, x22, x21
        mov     x10, #OUT_SIZE
        cmp     x9, x10
        b.ls    2f
        ldr     x9, [x19, #J_OUT_SENT]          // what is not sent yet to the front
        cbz     x9, 7f
        ldr     x0, [x19, #J_OUT]
        add     x1, x0, x9
        sub     x2, x22, x9
        mov     x22, x2
        bl      k_memcpy                        // forward copy: overlap is safe
        str     x22, [x19, #J_OUT_LEN]
        str     xzr, [x19, #J_OUT_SENT]
        add     x9, x22, x21
        mov     x10, #OUT_SIZE
        cmp     x9, x10
        b.hi    7f
2:      ldr     x0, [x19, #J_OUT]
        add     x0, x0, x22
        mov     x1, x20
        mov     x2, x21
        bl      k_memcpy
        add     x22, x22, x21
        str     x22, [x19, #J_OUT_LEN]
        mov     x0, #0
        b       9f
7:      ldr     x9, [x19, #J_FLAGS]
        orr     x9, x9, #JF_OVER
        str     x9, [x19, #J_FLAGS]
8:      mov     x0, #1
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// job_free(x0 = job): its answer buffers back, the job slot free. Leaf.
job_free:
        ldr     x9, [x0, #J_OUT]
        cbz     x9, 1f
        ldr     x9, [x0, #J_AB]
        LDG     x10, g_ab_used
        mov     x11, #1
        lsl     x11, x11, x9
        bic     x10, x10, x11
        STG     x10, g_ab_used
        str     xzr, [x0, #J_OUT]
1:      str     xzr, [x0, #J_STATE]
        ret

// first_done(): the boot timings once the first answer with a token is sent
first_done:
        ADRL    x9, g_boot_ms
        ldr     x10, [x9, #BOOT_FIRST_TOKEN * 8]
        ldr     x11, [x9, #BOOT_FIRST_DONE * 8]
        cbz     x10, 1f
        cbnz    x11, 1f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     w0, #BOOT_FIRST_DONE
        bl      boot_mark
        mov     w0, #1
        bl      boot_print
        ldp     x29, x30, [sp], #16
1:      ret

// job_start(x0 = job, x1 = slot, x2 = answer buffer pair) -> x0 = 0: started
// (or refused by the engine at once: the end is there for api_tick); 1: the
// engine cannot take it yet
job_start:
        ENTER
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        add     x0, x19, #J_GR
        mov     x1, x20
        bl      engine_start
        cmp     x0, #START_AGAIN
        b.eq    8f
        mov     x22, x0
        LDG     x9, g_ab_used
        mov     x10, #1
        lsl     x10, x10, x21
        orr     x9, x9, x10
        STG     x9, g_ab_used
        str     x21, [x19, #J_AB]
        LDG     x9, g_ab_out
        mov     x10, #OUT_SIZE
        madd    x9, x21, x10, x9
        str     x9, [x19, #J_OUT]
        LDG     x9, g_ab_text
        mov     x10, #CONTENT_SIZE
        madd    x9, x21, x10, x9
        str     x9, [x19, #J_TEXT]
        stp     xzr, xzr, [x19, #J_OUT_LEN]     // and J_OUT_SENT
        str     xzr, [x19, #J_TEXT_LEN]
        str     xzr, [x19, #J_LAST]
        mov     x9, #JS_RUN
        str     x9, [x19, #J_STATE]
        cbnz    x22, 1f
        ADRL    x9, g_slot_job
        str     x19, [x9, x20, lsl #3]
        str     x20, [x19, #J_SLOT]
        b       2f
1:      str     w22, [x19, #J_GR + GR_STATUS]   // refused at once (too long; engine gone)
        mov     w9, #1
        str     w9, [x19, #J_GR + GR_DONE]
2:      ldr     x9, [x19, #J_FLAGS]
        tbz     x9, #0, 3f                      // a stream: its head and first chunk now
        tbnz    x9, #4, 3f                      // (JF_DEFER: at its first token)
        mov     x0, x19
        bl      job_enter
        bl      stream_head
        mov     x0, x19
        bl      job_leave
3:      mov     x0, #0
        b       9f
8:      mov     x0, #1
9:      LEAVE

// stream_head(): the stream's head and first chunk, for the entered job
stream_head:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     w0, #200
        bl      http_log
        ADRL    x0, s_sse_head
        ADRL    x1, s_sse_head_end
        sub     x1, x1, x0
        bl      job_out
        bl      ob_reset
        ADRL    x0, s_c_role
        bl      ob_s
        ADRL    x0, s_o_chunk
        bl      ob_tail
        ADRL    x0, s_c_end
        bl      ob_s
        bl      sse_send
        ldp     x29, x30, [sp], #16
        ret

// api_sched(): waiting jobs into free engine slots, oldest first
        .type api_sched, %function
api_sched:
        ENTER
        LDG     x9, g_stopping
        cbnz    x9, 9f
1:      ADRL    x19, g_jobs
        mov     x20, #0
        mov     x21, #0                         // the oldest waiting job
        mov     x22, #-1
2:      ldr     x9, [x19, #J_STATE]
        cmp     x9, #JS_QUEUED
        b.ne    3f
        ldr     x9, [x19, #J_SEQ]
        cmp     x9, x22
        b.hs    3f
        mov     x22, x9
        mov     x21, x19
3:      mov     x9, #J_SIZE
        add     x19, x19, x9
        add     x20, x20, #1
        cmp     x20, #TCP_MAX_CONN
        b.lo    2b
        cbz     x21, 9f
        bl      free_slot
        tbnz    x0, #63, 9f
        mov     x23, x0
        bl      free_ab
        tbnz    x0, #63, 9f
        mov     x2, x0
        mov     x0, x21
        mov     x1, x23
        bl      job_start
        cbz     x0, 1b
9:      LEAVE
        .size api_sched, . - api_sched

// api_tick(): every job one look: a client gone while waiting or running, a
// request the engine has ended (its answer written), answers out to TCP
        .type api_tick, %function
api_tick:
        ENTER
        ADRL    x19, g_jobs
        mov     x20, #0
1:      ldr     x9, [x19, #J_STATE]
        cbz     x9, 9f
        ldr     x10, [x19, #J_TCB]
        ldr     w11, [x10, #T_FLAGS]
        mov     w12, #(TF_DEAD | TF_FIN_RCVD)
        and     w11, w11, w12
        cmp     x9, #JS_QUEUED
        b.ne    3f
        cbz     w11, 9f
        mov     x0, x19                         // the client left while waiting
        mov     w1, #499
        bl      job_log
        ldr     x0, [x19, #J_TCB]
        bl      tcp_close
        mov     x0, x19
        bl      job_free
        b       9f
3:      cmp     x9, #JS_RUN
        b.ne    5f
        ldr     w12, [x19, #J_GR + GR_DONE]
        cbz     w12, 4f
        mov     x0, x19
        bl      job_finalize
        ldr     x9, [x19, #J_STATE]
        cmp     x9, #JS_SEND
        b.ne    9f
        b       5f
4:      cbz     w11, 5f
        ldr     x12, [x19, #J_FLAGS]            // the client left: the engine is told
        tbnz    x12, #2, 9f                     // once (JF_GONE)
        orr     x12, x12, #JF_GONE
        str     x12, [x19, #J_FLAGS]
        ldr     x0, [x19, #J_SLOT]
        bl      engine_cancel
        b       9f
5:      mov     x0, x19
        bl      job_flush
9:      mov     x9, #J_SIZE
        add     x19, x19, x9
        add     x20, x20, #1
        cmp     x20, #TCP_MAX_CONN
        b.lo    1b
        LEAVE
        .size api_tick, . - api_tick

// job_flush(x0 = job): as much of its answer as the send buffer takes, never
// waiting. A client that leaves its send buffer full SEND_STALL_NS in all is
// reset (a running request is cancelled first). Once the engine is done and
// all is handed to TCP, the connection is closed and the job ends.
job_flush:
        ENTER
        mov     x28, x0
        ldr     x19, [x28, #J_TCB]
        ldr     x9, [x28, #J_FLAGS]
        tbnz    x9, #2, 9f                      // gone: waits for the engine's end
        ldr     w9, [x19, #T_FLAGS]
        tbnz    w9, #4, .Lfl_dead               // TF_DEAD
        ldr     x20, [x28, #J_OUT_LEN]
        ldr     x21, [x28, #J_OUT_SENT]
        subs    x22, x20, x21
        b.eq    .Lfl_empty
        mov     x0, x19
        ldr     x1, [x28, #J_OUT]
        add     x1, x1, x21
        mov     x2, x22
        bl      tcp_write
        add     x21, x21, x0
        str     x21, [x28, #J_OUT_SENT]
        cmp     x0, x22
        b.eq    3f
        bl      plat_clock_ns                   // the send buffer is full
        ldr     x9, [x28, #J_LAST]
        str     x0, [x28, #J_LAST]
        cbz     x9, 9f
        sub     x9, x0, x9
        ldr     x10, [x19, #T_STALL_NS]
        add     x10, x10, x9
        str     x10, [x19, #T_STALL_NS]
        ldr     x11, =SEND_STALL_NS
        cmp     x10, x11
        b.lo    9f
        NSTAT   NS_TCP_GIVEN_UP
        b       .Lfl_drop
3:      str     xzr, [x28, #J_LAST]
.Lfl_empty:
        ldr     x9, [x28, #J_STATE]
        cmp     x9, #JS_SEND
        b.eq    4f
        stp     xzr, xzr, [x28, #J_OUT_LEN]     // all out: the buffer starts over
        b       9f
4:      bl      first_done                      // answered in full
        mov     x0, x19
        bl      tcp_close
        mov     x0, x28
        bl      job_free
        b       9f
.Lfl_dead:                                      // reset by the client, or timed out
        ldr     x9, [x28, #J_STATE]
        cmp     x9, #JS_RUN
        b.eq    5f
        mov     x0, x19
        bl      tcp_close
        mov     x0, x28
        bl      job_free
        b       9f
.Lfl_drop:                                      // a client that does not read
        ldr     x9, [x28, #J_STATE]
        cmp     x9, #JS_RUN
        b.eq    6f
        mov     x0, x19
        bl      tcp_abort
        mov     x0, x28
        bl      job_free
        b       9f
6:      ldr     x9, [x28, #J_FLAGS]
        orr     x9, x9, #JF_OVER
        str     x9, [x28, #J_FLAGS]
5:      ldr     x9, [x28, #J_FLAGS]
        orr     x9, x9, #JF_GONE
        str     x9, [x28, #J_FLAGS]
        ldr     x0, [x28, #J_SLOT]
        bl      engine_cancel
9:      LEAVE
        .ltorg

// api_emit(x0 = job, x1 = bytes, x2 = n) -> x0 = nonzero: stop: the engine's
// output for the job, into its text and (streams) its answer buffer
api_emit:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        bl      job_enter
        ldr     x9, [x19, #J_FLAGS]
        tbz     x9, #4, 3f
        and     x9, x9, #~JF_DEFER
        str     x9, [x19, #J_FLAGS]
        bl      stream_head
3:      mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        ldr     x9, [x19, #J_FLAGS]
        tbz     x9, #0, 1f
        bl      emit_stream
        b       2f
1:      bl      emit_collect
2:      mov     x22, x0
        ldr     x9, [x19, #J_FLAGS]
        tst     x9, #JF_OVER
        csinc   x22, x22, xzr, eq
        mov     x0, x19
        bl      job_leave
        mov     x0, x22
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// job_finalize(x0 = job): the engine has ended its request: the answer (or
// the error) into its answer buffer, JS_SEND; or, if its client has gone, the
// connection closed and the job ended. x28 = job, x22 = g_gen (its copy).
job_finalize:
        ENTER
        mov     x28, x0
        ldr     x0, [x28, #J_SLOT]
        tbnz    x0, #63, 1f
        ADRL    x9, g_slot_job
        str     xzr, [x9, x0, lsl #3]
        mov     x9, #-1
        str     x9, [x28, #J_SLOT]
1:      mov     x0, x28
        bl      job_enter
        ADRL    x0, g_gen
        add     x1, x28, #J_GR
        mov     x2, #GR_SIZE
        bl      k_memcpy
        ADRL    x22, g_gen
        ldr     x19, [x28, #J_TCB]
        ldr     x9, [x28, #J_FLAGS]
        tst     x9, #(JF_GONE | JF_OVER)
        b.ne    .Ljf_gone
        ldrsw   x0, [x22, #GR_STATUS]
        tbnz    x9, #0, .Ljf_stream
        cbnz    x0, .Ljf_failed
        // ---- one JSON object ----
        ldr     x9, [x22, #GR_STOP]
        cmp     x9, #GS_CANCELLED
        b.ne    2f
        LDG     x9, g_power_cut                 // cut by a stop request: answer
        cbz     x9, .Ljf_gone                   // with what there is ("length")
        mov     x9, #GS_LENGTH
        str     x9, [x22, #GR_STOP]
2:      mov     w0, #1
        bl      utf8_push
        bl      ob_reset
        ADRL    x0, s_r_a
        bl      ob_s
        bl      ob_finish
        ADRL    x0, s_r_b
        bl      ob_s
        LDG     x0, g_utf
        LDG     x1, g_utf_len
        bl      ob_json
        ADRL    x0, s_r_c
        bl      ob_s
        ADRL    x0, s_o_completion
        bl      ob_tail
        mov     w0, #','
        bl      ob_c
        bl      ob_usage
        ADRL    x0, s_r_end
        bl      ob_s
        mov     w0, #200
        ADRL    x1, s_ct_json
        mov     x2, #0
        bl      http_reply
        b       .Ljf_sent
.Ljf_failed:
        bl      gen_error                       // w0 = status, x21..x24
        mov     w20, w0
        ldrb    w9, [x23]                       // "" -> no param
        cmp     w9, #0
        csel    x23, xzr, x23, eq
        bl      ob_reset
        mov     w0, w20
        mov     x1, x21
        mov     x2, x22
        mov     x3, x23
        mov     x4, x24
        bl      http_error
        b       .Ljf_sent
        // ---- server-sent events: head and first chunk went out at the start ----
.Ljf_stream:
        ldr     x9, [x28, #J_FLAGS]
        tbz     x9, #4, 0f                      // its head has not gone out:
        cbnz    x0, .Ljf_failed                 // a plain error, or the head now
        and     x9, x9, #~JF_DEFER
        str     x9, [x28, #J_FLAGS]
        bl      stream_head
        mov     x0, #0
0:      cbz     x0, 1f
        // failed after the stream began: an error event, then [DONE]
        bl      gen_error                       // x21..x24 = type, code, param, message
        bl      ob_reset
        ADRL    x0, s_data
        bl      ob_s
        ADRL    x0, s_se_code
        bl      ob_s
        mov     x0, x22
        bl      ob_zstr
        ADRL    x0, s_se_msg
        bl      ob_s
        mov     x0, x24
        bl      ob_zstr
        ADRL    x0, s_se_type
        bl      ob_s
        mov     x0, x21
        bl      ob_zstr
        ADRL    x0, s_se_end
        bl      ob_s
        b       3f
1:      ldr     x9, [x22, #GR_STOP]
        cmp     x9, #GS_CANCELLED
        b.ne    11f
        LDG     x9, g_power_cut                 // cut by a stop request: answer
        cbz     x9, .Ljf_gone                   // with what there is ("length")
        mov     x9, #GS_LENGTH
        str     x9, [x22, #GR_STOP]
11:     mov     w0, #1                          // what is left of a cut-off sequence
        bl      utf8_push
        LDG     x9, g_utf_len
        cbz     x9, 2f
        bl      sse_content
2:      bl      ob_reset
        ADRL    x0, s_c_final
        bl      ob_s
        bl      ob_finish
        ADRL    x0, s_c_final_b
        bl      ob_s
        ADRL    x0, s_o_chunk
        bl      ob_tail
        ADRL    x0, s_c_end
        bl      ob_s
        LDG     x9, c_usage
        cbz     x9, 3f
        ADRL    x0, s_c_usage
        bl      ob_s
        ADRL    x0, s_o_chunk
        bl      ob_tail
        mov     w0, #','
        bl      ob_c
        bl      ob_usage
        ADRL    x0, s_c_end
        bl      ob_s
3:      ADRL    x0, s_done
        bl      ob_s
        bl      sse_send
.Ljf_sent:
        ldr     x9, [x28, #J_FLAGS]             // the answer did not fit: as a client
        tbnz    x9, #3, .Ljf_gone               // that stopped reading
        mov     x9, #JS_SEND
        str     x9, [x28, #J_STATE]
        b       .Ljf_ret
.Ljf_gone:                                      // client closed, stalled, or never read
        mov     w0, #499
        bl      http_log
        ldr     x9, [x28, #J_FLAGS]
        mov     x0, x19
        tbnz    x9, #3, 4f
        bl      tcp_close
        b       5f
4:      bl      tcp_abort
5:      mov     x0, x28
        bl      job_free
.Ljf_ret:
        mov     x0, x28
        bl      job_leave
        LEAVE

// api_stop(): a stop was requested: waiting jobs are dropped (their
// connections reset), running ones go on until api_cancel_all
        .type api_stop, %function
api_stop:
        ENTER
        mov     x9, #1
        STG     x9, g_stopping
        ADRL    x19, g_jobs
        mov     x20, #0
1:      ldr     x9, [x19, #J_STATE]
        cmp     x9, #JS_QUEUED
        b.ne    2f
        ldr     x0, [x19, #J_TCB]
        bl      tcp_abort
        mov     x0, x19
        bl      job_free
2:      mov     x9, #J_SIZE
        add     x19, x19, x9
        add     x20, x20, #1
        cmp     x20, #TCP_MAX_CONN
        b.lo    1b
        LEAVE
        .size api_stop, . - api_stop

// api_cancel_all(): every running request is to stop now
        .type api_cancel_all, %function
api_cancel_all:
        ENTER
        ADRL    x19, g_jobs
        mov     x20, #0
1:      ldr     x9, [x19, #J_STATE]
        cmp     x9, #JS_RUN
        b.ne    2f
        ldr     x0, [x19, #J_SLOT]
        bl      engine_cancel
2:      mov     x9, #J_SIZE
        add     x19, x19, x9
        add     x20, x20, #1
        cmp     x20, #TCP_MAX_CONN
        b.lo    1b
        LEAVE
        .size api_cancel_all, . - api_cancel_all

// api_active() -> x0 = 1 while a job runs or sends its answer. Leaf.
        .type api_active, %function
api_active:
        ADRL    x9, g_jobs
        mov     x10, #0
        mov     x11, #J_SIZE
1:      ldr     x12, [x9, #J_STATE]
        cmp     x12, #JS_RUN
        b.hs    2f
        add     x9, x9, x11
        add     x10, x10, #1
        cmp     x10, #TCP_MAX_CONN
        b.lo    1b
        mov     x0, #0
        ret
2:      mov     x0, #1
        ret
        .size api_active, . - api_active

// api_abort_all(): what still runs or sends is reset (the stop's last second)
        .type api_abort_all, %function
api_abort_all:
        ENTER
        ADRL    x19, g_jobs
        mov     x20, #0
1:      ldr     x9, [x19, #J_STATE]
        cmp     x9, #JS_RUN
        b.lo    2f
        ldr     x0, [x19, #J_TCB]
        bl      tcp_abort
        mov     x0, x19
        bl      job_free
2:      mov     x9, #J_SIZE
        add     x19, x19, x9
        add     x20, x20, #1
        cmp     x20, #TCP_MAX_CONN
        b.lo    1b
        LEAVE
        .size api_abort_all, . - api_abort_all

// gen_error: x0 = engine_generate status (not 0), x22 = request
//   -> w0 = HTTP status, x21 = type, x22 = code, x23 = param, x24 = message
gen_error:
        ADRL    x21, s_t_invalid
        ADRL    x23, s_messages
        cmp     x0, #GEN_TOO_LONG
        b.ne    1f
        ADRL    x22, s_ctx_exceeded
        ADRL    x24, s_m_too_long
        mov     w0, #400
        ret
1:      cmp     x0, #GEN_BAD_SCHEMA
        b.ne    4f
        ldr     x24, [x22, #GR_ERRMSG]
        ADRL    x22, s_invalid_schema
        ADRL    x23, s_response_format
        mov     w0, #400
        ret
4:      cmp     x0, #GEN_BAD_REQUEST
        b.ne    2f
        ldr     x24, [x22, #GR_ERRMSG]
        ADRL    x22, s_invalid_value
        mov     w0, #400
        cbnz    x24, 3f
        ADRL    x24, s_m_rejected
3:      ret
2:      ADRL    x21, s_t_server
        ADRL    x22, s_engine_error
        ADRL    x23, s_empty
        ADRL    x24, s_m_engine
        mov     w0, #500
        ret

// rand64() -> x0: xorshift64*, seeded from the counter. Clobbers x9, x10.
rand64: LDG     x0, c_rng
        cbnz    x0, 1f
        mrs     x0, cntvct_el0
        ldr     x9, =0x9E3779B97F4A7C15
        eor     x0, x0, x9
1:      eor     x0, x0, x0, lsr #12
        eor     x0, x0, x0, lsl #25
        eor     x0, x0, x0, lsr #27
        STG     x0, c_rng, x10
        ldr     x9, =0x2545F4914F6CDD1D
        mul     x0, x0, x9
        ret
        .ltorg

// ob_zstr(x0 = NUL-terminated string): as a JSON string
ob_zstr:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        bl      k_strlen
        mov     x1, x0
        mov     x0, x19
        bl      ob_json
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ob_finish: "stop" or "length" (with quotes), from the request in g_gen
ob_finish:
        ADRL    x9, g_gen
        ldr     x9, [x9, #GR_STOP]
        ADRL    x0, s_f_stop
        cmp     x9, #GS_STOP
        b.eq    ob_s
        ADRL    x0, s_f_length
        b       ob_s

// ob_tail(x0 = object type): "created":N,"id":"..","model":"..","object":".."
ob_tail:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        ADRL    x0, s_t_created
        bl      ob_s
        LDG     x0, c_created
        bl      ob_u
        ADRL    x0, s_t_id
        bl      ob_s
        ADRL    x0, c_id
        bl      ob_s
        ADRL    x0, s_t_model
        bl      ob_s
        ADRL    x9, g_engine_info
        ldr     x0, [x9, #EI_NAME]
        bl      ob_zstr
        ADRL    x0, s_t_object
        bl      ob_s
        mov     x0, x19
        bl      ob_s
        mov     w0, #'"'
        bl      ob_c
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ob_usage: "usage":{"completion_tokens":C,"prompt_tokens":P,"total_tokens":T}
ob_usage:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADRL    x9, g_gen
        ldr     x19, [x9, #GR_NGEN]
        ldr     x20, [x9, #GR_NPROMPT]
        ADRL    x0, s_u_a
        bl      ob_s
        mov     x0, x19
        bl      ob_u
        ADRL    x0, s_u_b
        bl      ob_s
        mov     x0, x20
        bl      ob_u
        ADRL    x0, s_u_c
        bl      ob_s
        add     x0, x19, x20
        bl      ob_u
        mov     w0, #'}'
        bl      ob_c
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// sse_send: the body buffer into the job's answer -> x0 = 1 if it is full
sse_send:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDG     x0, g_resp
        LDG     x1, g_ob
        sub     x1, x1, x0
        bl      job_out
        ldp     x29, x30, [sp], #16
        ret

// sse_content: one chunk whose delta is the text in g_utf -> x0 = 1 if dead
sse_content:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      ob_reset
        ADRL    x0, s_c_content
        bl      ob_s
        LDG     x0, g_utf
        LDG     x1, g_utf_len
        bl      ob_json
        ADRL    x0, s_c_content_b
        bl      ob_s
        ADRL    x0, s_o_chunk
        bl      ob_tail
        ADRL    x0, s_c_end
        bl      ob_s
        bl      sse_send
        ldp     x29, x30, [sp], #16
        ret

// emit callbacks (ctx, bytes, n) -> nonzero stops the generation
emit_collect:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x1
        mov     x20, x2
        mov     w0, #BOOT_FIRST_TOKEN
        bl      boot_mark
        mov     x1, x19
        mov     x2, x20
        mov     x19, x2
        LDG     x9, g_content_len
        add     x10, x9, x2
        cmp     x10, #CONTENT_SIZE
        b.hi    1f
        STG     x10, g_content_len
        LDG     x0, g_content
        add     x0, x0, x9
        bl      k_memcpy
        mov     x0, #0
        b       2f
1:      mov     x0, #1
2:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
emit_stream:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      emit_collect
        cbnz    x0, 1f
        mov     w0, #0
        bl      utf8_push
        LDG     x9, g_utf_len
        mov     x0, #0
        cbz     x9, 1f
        bl      sse_content
1:      ldp     x29, x30, [sp], #16
        ret

// rf_check() -> x0 = 0, or which response_format refusal (1 .. 5, api_chat);
// x1 = GR_GKIND. A schema is compacted in place (as json.Compact).
rf_check:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        mov     x1, #0
        mov     x0, #0
        LDG     x9, c_rf_on
        cbz     x9, 9f
        mov     x0, #1
        LDG     x9, c_rf_bad
        cbnz    x9, 9f
        mov     x0, #2
        LDG     x20, c_rf_type
        cbz     x20, 9f
        LDG     x21, c_rf_type_len
        KEY     "text", 7f
        KEY     "json_object", 6f
        KEY     "json_schema", 1f
        mov     x0, #2
        b       9f
7:      mov     x0, #0
        mov     x1, #0
        b       9f
6:      mov     x0, #0
        mov     x1, #1
        b       9f
1:      mov     x0, #3
        LDG     x9, c_rf_js_ok
        cbz     x9, 9f
        mov     x0, #4
        LDG     x10, c_rf_schema
        cbz     x10, 9f
        LDG     x11, c_rf_schema_len
        add     x11, x11, x10                   // end
        mov     x12, x10                        // write
        mov     w13, #0                         // in a string
2:      cmp     x10, x11
        b.hs    5f
        ldrb    w9, [x10], #1
        cbnz    w13, 3f
        cmp     w9, #' '
        b.ls    2b                              // blanks between tokens
        cmp     w9, #'"'
        cset    w13, eq
        strb    w9, [x12], #1
        b       2b
3:      strb    w9, [x12], #1
        cmp     w9, #'"'
        b.eq    4f
        cmp     w9, #'\\'
        b.ne    2b
        cmp     x10, x11
        b.hs    5f
        ldrb    w9, [x10], #1
        strb    w9, [x12], #1
        b       2b
4:      mov     w13, #0
        b       2b
5:      LDG     x10, c_rf_schema
        sub     x12, x12, x10
        STG     x12, c_rf_schema_len
        mov     x0, #5
        cmp     x12, #16384
        b.hi    9f
        mov     x0, #0
        mov     x1, #2
9:      ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// js_raw -> x0 = 0 once the cursor is past one value, 1 if it is malformed;
// unlike js_skip it leaves strings as they are
js_raw:
        mov     x10, #0                         // nesting depth
1:      cmp     x26, x27
        b.hs    8f
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    3f
        add     x26, x26, #1
2:      cmp     x26, x27
        b.hs    8f
        ldrb    w9, [x26], #1
        cmp     w9, #'\\'
        cinc    x26, x26, eq
        cmp     w9, #'"'
        b.ne    2b
        cbz     x10, 7f
        b       1b
3:      orr     w11, w9, #0x20                  // '[' -> '{', ']' -> '}'
        cmp     w11, #'{'
        b.ne    4f
        add     x26, x26, #1
        add     x10, x10, #1
        b       1b
4:      cmp     w11, #'}'
        b.ne    5f
        cbz     x10, 8f
        add     x26, x26, #1
        subs    x10, x10, #1
        b.eq    7f
        b       1b
5:      cbnz    x10, 6f                         // a scalar at the top: to its end
        mov     x11, x26
51:     cmp     x26, x27
        b.hs    52f
        ldrb    w9, [x26]
        cmp     w9, #','
        b.eq    52f
        cmp     w9, #'}'
        b.eq    52f
        cmp     w9, #']'
        b.eq    52f
        cmp     w9, #' '
        b.ls    52f
        add     x26, x26, #1
        b       51b
52:     cmp     x26, x11
        b.eq    8f
        b       7f
6:      add     x26, x26, #1                    // inside: anything else is passed over
        b       1b
7:      mov     x0, #0
        ret
8:      mov     x0, #1
        ret

// ---- JSON reader -----------------------------------------------------------
// js_ws: skip blanks. Clobbers x9.
js_ws:
1:      cmp     x26, x27
        b.hs    2f
        ldrb    w9, [x26]
        cmp     w9, #' '
        b.eq    3f
        cmp     w9, #'\n'
        b.eq    3f
        cmp     w9, #'\r'
        b.eq    3f
        cmp     w9, #'\t'
        b.ne    2f
3:      add     x26, x26, #1
        b       1b
2:      ret

// js_null -> x0 = 1 and the cursor past it if the value is null
js_null:
        mov     x0, #0
        add     x9, x26, #4
        cmp     x9, x27
        b.hi    1f
        ldr     w9, [x26]
        ldr     w10, =0x6C6C756E
        cmp     w9, w10
        b.ne    1f
        add     x26, x26, #4
        mov     x0, #1
1:      ret

// js_bool -> x0 = 0 / 1, x1 = 1 if it was true or false
js_bool:
        mov     x1, #0
        add     x9, x26, #4
        cmp     x9, x27
        b.hi    2f
        ldr     w9, [x26]
        ldr     w10, =0x65757274                // true
        cmp     w9, w10
        b.ne    1f
        add     x26, x26, #4
        mov     x0, #1
        mov     x1, #1
        ret
1:      add     x11, x26, #5
        cmp     x11, x27
        b.hi    2f
        ldr     w10, =0x736C6166                // fals
        cmp     w9, w10
        b.ne    2f
        ldrb    w9, [x26, #4]
        cmp     w9, #'e'
        b.ne    2f
        add     x26, x26, #5
        mov     x0, #0
        mov     x1, #1
2:      ret
        .ltorg

// js_num -> x1 = 0 not a number, 1 integer (x0), 2 other; d0 = value
// Decimal mantissa (first 18 digits) scaled by powers of ten: exact for the
// short literals an API client sends.
js_num:
        mov     x12, #0                         // mantissa
        mov     x13, #0                         // decimal exponent
        mov     x14, #0                         // digits taken
        mov     x15, #0                         // bit 0 negative, bit 1 not an integer
        mov     x1, #0
        cmp     x26, x27
        b.hs    9f
        ldrb    w9, [x26]
        cmp     w9, #'-'
        b.ne    1f
        orr     x15, x15, #1
        add     x26, x26, #1
1:      mov     x11, #0                         // digits in this part
2:      cmp     x26, x27
        b.hs    3f
        ldrb    w9, [x26]
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    3f
        add     x26, x26, #1
        add     x11, x11, #1
        cmp     x14, #18
        b.hs    21f
        mov     x10, #10
        madd    x12, x12, x10, x9
        add     x14, x14, #1
        tbz     x15, #2, 2b
        sub     x13, x13, #1                    // a fraction digit
        b       2b
21:     tbnz    x15, #2, 2b                     // dropped fraction digit
        add     x13, x13, #1                    // dropped integer digit
        b       2b
3:      cbz     x11, 9f                         // no digit where one must be
        tbnz    x15, #2, 4f
        cmp     x26, x27
        b.hs    6f
        ldrb    w9, [x26]
        cmp     w9, #'.'
        b.ne    4f
        add     x26, x26, #1
        orr     x15, x15, #6                    // fraction, not an integer
        b       1b
4:      cmp     x26, x27
        b.hs    6f
        ldrb    w9, [x26]
        orr     w9, w9, #0x20
        cmp     w9, #'e'
        b.ne    6f
        add     x26, x26, #1
        orr     x15, x15, #2
        mov     x10, #0                         // exponent sign
        cmp     x26, x27
        b.hs    9f
        ldrb    w9, [x26]
        cmp     w9, #'+'
        b.eq    41f
        cmp     w9, #'-'
        b.ne    42f
        mov     x10, #1
41:     add     x26, x26, #1
42:     mov     x11, #0
        mov     x2, #0
5:      cmp     x26, x27
        b.hs    51f
        ldrb    w9, [x26]
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    51f
        add     x26, x26, #1
        add     x11, x11, #1
        mov     x3, #10
        madd    x2, x2, x3, x9
        cmp     x2, #4000
        mov     x3, #4000
        csel    x2, x2, x3, lo
        b       5b
51:     cbz     x11, 9f
        cmp     x10, #0
        cneg    x2, x2, ne
        add     x13, x13, x2
6:      ucvtf   d0, x12
        ADRL    x9, d_1e22
        ldr     d1, [x9]
        ADRL    x9, pow10
7:      cbz     x13, 8f
        tbnz    x13, #63, 71f
        cmp     x13, #22
        b.hi    72f
        ldr     d2, [x9, x13, lsl #3]
        fmul    d0, d0, d2
        b       8f
72:     fmul    d0, d0, d1
        sub     x13, x13, #22
        b       7b
71:     neg     x10, x13
        cmp     x10, #22
        b.hi    73f
        ldr     d2, [x9, x10, lsl #3]
        fdiv    d0, d0, d2
        b       8f
73:     fdiv    d0, d0, d1
        add     x13, x13, #22
        b       7b
8:      mov     x0, x12
        tbz     x15, #0, 81f
        neg     x0, x0
        fneg    d0, d0
81:     mov     x1, #1
        tbz     x15, #1, 9f
        mov     x1, #2
9:      ret

// js_hex4 -> w0 = value of four hex digits at the cursor (advanced), or -1
js_hex4:
        add     x9, x26, #4
        cmp     x9, x27
        b.hi    3f
        mov     w0, #0
        mov     w10, #4
1:      ldrb    w9, [x26], #1
        sub     w11, w9, #'0'
        cmp     w11, #9
        b.ls    2f
        orr     w9, w9, #0x20
        sub     w11, w9, #'a'
        cmp     w11, #5
        b.hi    3f
        add     w11, w11, #10
2:      orr     w0, w11, w0, lsl #4
        subs    w10, w10, #1
        b.ne    1b
        ret
3:      mov     w0, #-1
        ret

// js_str -> x0 = text, x1 = length; x0 = 0 if there is no valid string here.
// The string is unescaped where it lies (never longer than its source).
// \uXXXX becomes UTF-8; surrogate pairs are joined, lone ones are U+FFFD.
js_str:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        cmp     x26, x27
        b.hs    .Ls_bad
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    .Ls_bad
        add     x26, x26, #1
        mov     x19, x26                        // start
        mov     x20, x26                        // write pointer
1:      cmp     x26, x27
        b.hs    .Ls_bad
        ldrb    w9, [x26], #1
        cmp     w9, #'"'
        b.eq    .Ls_done
        cmp     w9, #0x20
        b.lo    .Ls_bad
        cmp     w9, #'\\'
        b.eq    2f
        strb    w9, [x20], #1
        b       1b
2:      cmp     x26, x27
        b.hs    .Ls_bad
        ldrb    w9, [x26], #1
        cmp     w9, #'u'
        b.eq    4f
        mov     w10, w9
        cmp     w9, #'"'
        b.eq    3f
        cmp     w9, #'\\'
        b.eq    3f
        cmp     w9, #'/'
        b.eq    3f
        mov     w10, #8
        cmp     w9, #'b'
        b.eq    3f
        mov     w10, #12
        cmp     w9, #'f'
        b.eq    3f
        mov     w10, #10
        cmp     w9, #'n'
        b.eq    3f
        mov     w10, #13
        cmp     w9, #'r'
        b.eq    3f
        mov     w10, #9
        cmp     w9, #'t'
        b.ne    .Ls_bad
3:      strb    w10, [x20], #1
        b       1b
4:      bl      js_hex4
        tbnz    w0, #31, .Ls_bad
        mov     w21, w0
        lsr     w9, w21, #10
        cmp     w9, #0x36                       // D800..DBFF: high surrogate
        b.ne    6f
        add     x9, x26, #6
        cmp     x9, x27
        b.hi    7f
        ldrh    w9, [x26]
        mov     w10, #0x755C                    // \u
        cmp     w9, w10
        b.ne    7f
        add     x26, x26, #2
        bl      js_hex4
        tbnz    w0, #31, .Ls_bad
        lsr     w9, w0, #10
        cmp     w9, #0x37                       // DC00..DFFF
        b.eq    5f
        sub     x26, x26, #6                    // not a pair: read it again on its own
        b       7f
5:      and     w21, w21, #0x3FF
        and     w0, w0, #0x3FF
        add     w21, w0, w21, lsl #10
        add     w21, w21, #0x10000
        b       8f
6:      cmp     w9, #0x37                       // lone low surrogate
        b.ne    8f
7:      mov     w21, #0xFFFD
8:      cmp     w21, #0x80                      // encode w21
        b.hs    9f
        strb    w21, [x20], #1
        b       1b
9:      cmp     w21, #0x800
        b.hs    10f
        lsr     w9, w21, #6
        orr     w9, w9, #0xC0
        strb    w9, [x20], #1
        b       12f
10:     cmp     w21, #0x10000
        b.hs    11f
        lsr     w9, w21, #12
        orr     w9, w9, #0xE0
        strb    w9, [x20], #1
        b       13f
11:     lsr     w9, w21, #18
        orr     w9, w9, #0xF0
        strb    w9, [x20], #1
        ubfx    w9, w21, #12, #6
        orr     w9, w9, #0x80
        strb    w9, [x20], #1
13:     ubfx    w9, w21, #6, #6
        orr     w9, w9, #0x80
        strb    w9, [x20], #1
12:     and     w9, w21, #0x3F
        orr     w9, w9, #0x80
        strb    w9, [x20], #1
        b       1b
.Ls_done:
        mov     x0, x19
        sub     x1, x20, x19
        b       14f
.Ls_bad:
        mov     x0, #0
14:     ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// js_skip -> x0 = 0 once the cursor is past one value, 1 if it is malformed
js_skip:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        cmp     x26, x27
        b.hs    .Lk_bad
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    1f
        bl      js_str
        cbz     x0, .Lk_bad
        b       .Lk_ok
1:      cmp     w9, #'{'
        b.eq    2f
        cmp     w9, #'['
        b.ne    5f
2:      mov     x19, #0                         // nesting depth
3:      cmp     x26, x27
        b.hs    .Lk_bad
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    4f
        bl      js_str
        cbz     x0, .Lk_bad
        b       3b
4:      add     x26, x26, #1
        orr     w10, w9, #0x20                  // '[' -> '{', ']' -> '}'
        cmp     w10, #'{'
        cinc    x19, x19, eq
        cmp     w10, #'}'
        b.ne    3b
        subs    x19, x19, #1
        b.ne    3b
        b       .Lk_ok
5:      mov     x19, x26                        // number or literal
6:      cmp     x26, x27
        b.hs    7f
        ldrb    w9, [x26]
        cmp     w9, #','
        b.eq    7f
        cmp     w9, #'}'
        b.eq    7f
        cmp     w9, #']'
        b.eq    7f
        cmp     w9, #' '
        b.ls    7f
        add     x26, x26, #1
        b       6b
7:      cmp     x26, x19
        b.eq    .Lk_bad
.Lk_ok: mov     x0, #0
        b       8f
.Lk_bad:
        mov     x0, #1
8:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .section .rodata
        .balign 8
pow10:  .double 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11
        .double 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21
d_1e22: .double 1e22
d_095:  .double 0.95
s_max_tokens:   .asciz "max_tokens"
s_max_ctokens:  .asciz "max_completion_tokens"
s_include_usage: .ascii "include_usage"
s_enable_thinking: .ascii "enable_thinking"
s_empty:        .asciz ""
s_messages_idx: .asciz "messages["
s_sfx_role:     .asciz "].role"
s_sfx_content:  .asciz "].content"
s_m_content:    .asciz "content must be a string or an array of text parts"
s_m_part:       .asciz "only text content parts are supported"
s_m_nocontent:  .asciz "content is required"
s_m_role:       .asciz "role is not supported (system, developer, user, assistant)"
s_messages:     .asciz "messages"
s_invalid_schema: .asciz "invalid_schema"
s_response_format: .asciz "response_format"
s_invalid_value: .asciz "invalid_value"
s_m_max_tokens: .asciz "out of range (1 to the engine's largest completion)"
s_ctx_exceeded: .asciz "context_length_exceeded"
s_m_too_long:   .asciz "the prompt does not fit the context or the engine's prompt buffer"
s_m_rejected:   .asciz "the engine rejected the request"
s_t_server:     .asciz "server_error"
s_engine_error: .asciz "engine_error"
s_m_engine:     .asciz "engine failure"
s_f_stop:       .asciz "\"stop\""
s_f_length:     .asciz "\"length\""
s_o_completion: .asciz "chat.completion"
s_o_chunk:      .asciz "chat.completion.chunk"
s_r_a:          .asciz "{\"choices\":[{\"finish_reason\":"
s_r_b:          .asciz ",\"index\":0,\"message\":{\"content\":"
s_r_c:          .asciz ",\"role\":\"assistant\"}}],"
s_r_end:        .asciz "}\n"
s_t_created:    .asciz "\"created\":"
s_t_id:         .asciz ",\"id\":\"chatcmpl-"
s_t_model:      .asciz "\",\"model\":"
s_t_object:     .asciz ",\"object\":\""
s_u_a:          .asciz "\"usage\":{\"completion_tokens\":"
s_u_b:          .asciz ",\"prompt_tokens\":"
s_u_c:          .asciz ",\"total_tokens\":"
s_data:         .asciz "data: "
s_c_role:       .ascii "data: {\"choices\":[{\"delta\":{\"content\":\"\",\"role\":\"assistant\"},"
                .asciz "\"finish_reason\":null,\"index\":0}],"
s_c_content:    .asciz "data: {\"choices\":[{\"delta\":{\"content\":"
s_c_content_b:  .asciz "},\"finish_reason\":null,\"index\":0}],"
s_c_final:      .asciz "data: {\"choices\":[{\"delta\":{},\"finish_reason\":"
s_c_final_b:    .asciz ",\"index\":0}],"
s_c_usage:      .asciz "data: {\"choices\":[],"
s_c_end:        .asciz "}\n\n"
s_done:         .asciz "data: [DONE]\n\n"
s_se_code:      .asciz "{\"error\":{\"code\":"
s_se_msg:       .asciz ",\"message\":"
s_se_type:      .asciz ",\"type\":"
s_se_end:       .asciz "}}\n\n"
s_queue_full:   .asciz "queue_full"
s_m_queue_full: .asciz "too many requests waiting; retry later"
s_no_ab:        .asciz "no memory for the answer buffers"
s_post_m:       .asciz "POST"
s_chat_path:    .asciz "/v1/chat/completions"
s_sse_head:     .ascii "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                .ascii "Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\n"
                .ascii "Connection: close\r\n\r\n"
s_sse_head_end:

        .bss
        .balign 16
c_state:
c_nmsg:         .quad 0
c_max_tokens:   .quad 0
c_max_ctokens:  .quad 0
c_has_max:      .quad 0
c_has_cmax:     .quad 0
c_temp:         .quad 0
c_top_p:        .quad 0
c_has_temp:     .quad 0
c_has_top_p:    .quad 0
c_seed:         .quad 0
c_has_seed:     .quad 0
c_stream:       .quad 0
c_usage:        .quad 0
c_think:        .quad 0
c_think_kw:     .quad 0
c_logprobs:     .quad 0
c_n_bad:        .quad 0
c_stop_bad:     .quad 0
c_tools_bad:    .quad 0
c_model:        .quad 0
c_model_len:    .quad 0
c_rf_on:        .quad 0                         // response_format: present
c_rf_bad:       .quad 0                         // not an object, or its type not a string
c_rf_type:      .quad 0
c_rf_type_len:  .quad 0
c_rf_js_ok:     .quad 0                         // json_schema: an object; name, strict of their types
c_rf_schema:    .quad 0                         // the schema's JSON text in the body, or 0
c_rf_schema_len: .quad 0
        .equ    C_SIZE, . - c_state
c_created:      .quad 0
c_rng:          .quad 0
c_id:           .skip 32
c_param:        .skip 48
g_gen:          .skip GR_SIZE
c_msgs:         .skip MAX_MESSAGES * MSG_SIZE
g_stopping:     .quad 0                         // a stop request: no job starts
g_job:          .quad 0                         // the job the answer writers work for
g_reply_job:    .quad 0                         // http_reply / sse_send write into its answer
g_api_slots:    .quad 0                         // engine slots
g_slot_job:     .skip 8 * MAX_SLOTS             // the job in each slot, or 0
g_ab_n:         .quad 0                         // answer buffer pairs (two per slot)
g_ab_used:      .quad 0                         // bit per pair
g_ab_out:       .quad 0                         // g_ab_n answer buffers of OUT_SIZE
g_ab_text:      .quad 0                         // g_ab_n text buffers of CONTENT_SIZE
g_queue_max:    .quad 0
g_seq:          .quad 0
        .balign 16
g_jobs:         .skip TCP_MAX_CONN * J_SIZE
