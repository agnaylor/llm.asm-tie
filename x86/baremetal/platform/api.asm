; ============================================================================
; api.asm -- POST /v1/chat/completions. Not ported yet: every request gets
; 503 until the port of aarch64/baremetal/platform/api.s lands.
; ============================================================================

%include "bm.inc"

extern ob_reset, http_error, s_t_invalid

section .text
global api_chat

; api_chat(rdi = tcb, rsi = body, rdx = length)
api_chat:
    push    rbx
    mov     rbx, rdi
    call    ob_reset
    mov     edi, 503
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_c_busy]
    xor     ecx, ecx
    lea     r8, [rel s_m_none]
    call    http_error
    pop     rbx
    ret

section .rodata
s_c_busy:       db "unavailable", 0
s_m_none:       db "the chat API is not in this image yet", 0
