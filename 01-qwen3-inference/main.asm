; ============================================================================
; main.asm — Pure x86-64 Linux ELF entrypoint (_start), CLI & Generation Loop
;
; Zero libc, zero libm, zero dynamic libraries.
; Build: nasm -f elf64 + ld --gc-sections -s
;
; Without -t (or with -t 0) tp_init picks min(32, max(1, avail - 1)), avail =
; CPUs in the affinity mask capped by the cgroup CPU quota (threads.asm). Test
; hooks, not in the usage text: --cpus <n> replaces avail,
; --cgroup-root <dir> reads the quota files under dir instead of
; /sys/fs/cgroup, --proc-cgroup <file> replaces /proc/self/cgroup.
;
; Startup line "cpu: x86-64 · ..." on stderr once the model is loaded (cpu_line; the grammar in
; docs/USAGE.md "The cpu line", the same as the ARM engine's); --cpu-info
; writes it to stdout and exits 0 without a model. Not in the usage text.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "isa.inc"

%define EXIT_CPU            4           ; exit status of the CPU feature check
%define FAST_DEFAULT        0           ; 1: fast mode unless --exact (0: unless --fast)

; ---- Worker mode (--worker): framed protocol on stdin/stdout ----
; Same wire protocol as the AArch64 port (aarch64/DESIGN.md, "Worker mode").
; All integers are little-endian. Frame = 8-byte header {u32 payload_len,
; u8 version, u8 type, u16 reserved = 0} + payload.
%define SYS_ppoll           271
%define W_VERSION           1
%define W_MAX_PAYLOAD       65536       ; a frame the engine sends (HIDDEN)
%define W_MAX_REQUEST       1048576     ; a frame the engine reads
%define W_MAX_SEGMENTS      4096
%define W_REQ_FIXED         32          ; fixed part of a GENERATE payload
%define WT_GENERATE         0x01        ; front end -> engine
%define WT_CANCEL           0x02
%define WT_SCORE            0x03
%define WT_POINT            0x04
%define WT_SPEC             0x05        ; speculative decoding step
%define WT_SPECD            0x88
%define SF_PROMPT           4           ; SPEC flags (RESET, THINK as GENERATE)
%define SF_DRAFT            8
%define W_SPEC_MAX          16          ; tokens per verify pass / draft
%define PREFILL_SLICE       128         ; worker mode: prompt tokens between cancel polls
%define WT_READY            0x81        ; engine -> front end
%define WT_TOKEN            0x82
%define WT_DONE             0x83
%define WT_ERROR            0x84
%define WT_SCORED           0x85
%define WT_LOGPROBS         0x86
%define WT_HIDDEN           0x87
%define W_MAX_TOP           20          ; top_logprobs of a GENERATE
%define W_MAX_BIAS          1024        ; logit bias entries of a GENERATE
%define W_LP_BYTES          255         ; longest token text in a LOGPROBS frame
%define W_SCORE_FIXED       16          ; fixed part of a SCORE or POINT payload
%define W_MAX_MARKS         1024        ; GROUP + CAND segments of one SCORE
%define WF_RESET            1           ; GENERATE flags
%define WF_THINK            2
%define WF_SEED             4
%define WF_LOGPROBS         8
%define WF_BIAS             16
%define WF_GRAMMAR          32          ; a grammar block follows (structured output)
%define SEG_TOKENS          1           ; segment kinds
%define SEG_TEXT            2
%define SEG_CHAT            3
%define SEG_GROUP           4           ; SCORE only: a group starts (no data)
%define SEG_CAND            5           ; SCORE only: a candidate starts (no data)
%define SEG_MARK            6           ; POINT only: report the token before it (no data)
%define WS_EOS              1           ; DONE stop reasons
%define WS_MAX_TOKENS       2
%define WS_CTX_FULL         3
%define WS_CANCELLED        4
%define WS_ERROR            5
%define WS_SCORED           6
%define WS_POINTED          7
%define WD_CTX_RESET        1           ; DONE flags
%define WD_KV_DISCARDED     2
%define WE_FRAME            1           ; ERROR codes (index into w_err_tab)
%define WE_VERSION          2
%define WE_TOO_LARGE        3
%define WE_TYPE             4
%define WE_FIELD            5
%define WE_SEGMENT          6
%define WE_TOKEN            7
%define WE_PROMPT_LEN       8
%define WE_EMPTY            9
%define WE_PROTOCOL         10
%define WE_TRUNCATED        11
%define WE_NOMEM            12
%define WE_BUSY             13          ; --slots: the slot is in use
%define WE_SCHEMA           14          ; the grammar block's schema is refused
%define JG_ERR              1536        ; jgram.asm: the message of a refused schema
%ifdef QWEN35
%define CTX_SCORE_N         CTX_SAMPLE_N    ; ids the engine can generate
%else
%define CTX_SCORE_N         CTX_VOCAB_SIZE
%endif
%define EXIT_WORKER         5           ; exit code after a fatal protocol error

; ---- Worker slots (--slots N): requests side by side, decoded together ----
; Needs batched decode (transformer_decode_batch): the default build
; (FAST_Q8=1, AVX2), Qwen3 layers, Q8_0 weights. Elsewhere one slot.
%ifdef QWEN35
%define WS_ON               0
%elif FAST_Q8 && AVX1 == 0
%define WS_ON               1
%else
%define WS_ON               0
%endif
%define WS_MAX              16          ; slots at most
%define WS_PF               32          ; prompt tokens a slot reads per step
%define SL_STATE            0           ; u32 0 free, 1 reading its prompt, 2 generating, 3 SCORE / POINT
%define SL_FLAGS            4           ; u32 DONE flags
%define SL_POS              8           ; KV position (tokens in its cache)
%define SL_NPROMPT          16
%define SL_DONEP            24          ; prompt tokens read
%define SL_NGEN             32
%define SL_MAXTOK           40
%define SL_TOK              48          ; token to feed next
%define SL_RNG              56          ; sampler state
%define SL_TEMP             64          ; f32
%define SL_TOPP             68          ; f32
%define SL_LP               72          ; u32 0, or top_n + 1
%define SL_NBIAS            76          ; u32 bias entries (in sl_bias)
%define SL_T0               80          ; request accepted
%define SL_T1               88          ; prompt read, first token picked
%define SL_KVTAB            96          ; its KV block table (CTX_KV_TABLE)
%define SL_KVNBLK           104         ; blocks mapped in it (CTX_KV_NBLK)
%define SL_PROMPT           112         ; its prompt buffer
%define SL_MODE             128         ; u32 1 SCORE, 2 POINT
%define SL_PHASE            132         ; u32 WD_*: what the run is for
%define SL_NMARKS           136         ; u32 markers (in sl_marks)
%define SL_OUT              140         ; u32 transformer_forward's third argument at the run's last pass
%define SL_GIDX             144         ; u32 group index
%define SL_CIDX             148         ; u32 candidate / mark index in the group
%define SL_PFX              152         ; prefix length
%define SL_TI               160         ; next token of the run
%define SL_TEND             168         ; end of the run
%define SL_MI               176         ; marker index
%define SL_GPOS             184         ; KV position at the end of the group
%define SL_HW               192         ; highest KV position written
%define SL_GRAM             200         ; its grammar (jgram.asm arena), or 0
%define SL_SZ               256
%define WD_PFX              0           ; phases: the shared prefix
%define WD_GROUP            1           ; SCORE: a group's own tokens
%define WD_CAND             2           ; SCORE: one pass of a candidate
%define WD_MARK             3           ; POINT: the tokens up to a MARK
%define WS_MARKS_SZ         (W_MAX_MARKS * 8)
%define W_FEAT_SCORE_IN_SLOT 1          ; READY feature word: SCORE and POINT in a slot
%define WS_BIAS_SZ          (W_MAX_BIAS * 8)

extern g_ctx
extern jg_vocab, jg_new, jg_compile, jg_mask, jg_check, jg_accept, jg_maskbuf
extern sys_openat_wr
%ifdef QWEN35
extern q35_moe_dump_fd
%endif
%if ARCH_GG
extern g_go_dump_fd
%endif
extern sys_close
extern sys_write_all
extern sys_clock_ns
extern q8_prompt
extern sys_exit_group
extern str_len
extern str_eq
extern parse_u64
extern parse_f32
extern write_cstr
extern g_mem_div
extern g_mem_low
extern write_u64
extern write_f64_2dp

extern argmax_f32
extern softmax_avx2
extern log_f64
extern sys_mmap_anon
extern sample_top_p
extern tp_init
extern tp_shutdown
extern tp_n_threads
extern tp_set_cpus
extern tp_set_sysfs_cpu
extern tp_place_report
extern tp_set_cgroup_root
extern tp_set_proc_cgroup
extern tok_build_chat_prompt
extern g_tok_pretok
extern tok_encode_bpe
extern tok_write_stdout
extern model_init
extern g_model_err
extern model_free
extern transformer_forward
extern transformer_prefill
extern g_prefill_batch
extern g_kv_f16
extern g_kv_f16_ok
extern g_prompt_cap
extern msg_err_kv16
extern msg_err_kvq8
extern matmul_isa_init
extern matmul_kernel_name
extern g_gg_q4any
extern g_q4kf_off
%if WS_ON
extern transformer_forward_batch
extern transformer_q4kf_ok
extern transformer_decode_batch
extern g_gm_on
extern g_gh_on
extern kv_reserve
extern kv_discard
%endif

; CPUID.1:ECX bits the build needs; OSXSAVE(27) and AVX(28) in both builds
%if AVX1
CPU_NEED_ECX equ 0x18080200             ; SSSE3(9) | SSE4.1(19) | OSXSAVE(27) | AVX(28)
%else
CPU_NEED_ECX equ 0x38001000             ; FMA(12) | OSXSAVE(27) | AVX(28) | F16C(29)
%endif

section .text

global _start
%if ARCH_GG
global g_chat_pos
global g_q6mode
extern tok_tpl_close
extern g_tok_tpl
extern g_tpl_seq
extern g_tpl_force
extern g_tie_date
%endif

_start:
    ; Linux x86-64 initial stack: [rsp] = argc, [rsp+8] = argv[0], ...
    mov     r12, [rsp]                  ; argc
    lea     r13, [rsp + 8]              ; argv
    and     rsp, -16                    ; 16-byte align stack for all calls
%if ARCH_GG
    lea     rsi, [r13 + r12*8 + 8]      ; envp: TIE_DATE=YYYY-MM-DD, gpt-oss's
.env_lp:                                ; system message date (tpl_date)
    mov     rdi, [rsi]
    test    rdi, rdi
    jz      .env_done
    add     rsi, 8
    lea     rdx, [rel env_date]
    xor     ecx, ecx
.env_c:
    movzx   eax, byte [rdx + rcx]
    test    eax, eax
    jz      .env_v
    cmp     al, [rdi + rcx]
    jne     .env_lp
    inc     ecx
    jmp     .env_c
.env_v:
    add     rdi, rcx                    ; the value: 10 bytes, then its end
    xor     ecx, ecx
.env_n:
    cmp     byte [rdi + rcx], 0
    je      .env_lp
    inc     ecx
    cmp     ecx, 10
    jb      .env_n
    cmp     byte [rdi + rcx], 0
    jne     .env_lp
    mov     [rel g_tie_date], rdi
    jmp     .env_lp
.env_done:
%endif

    ; Require the build's instruction sets with YMM state enabled by the OS
    ;   default: AVX2 + FMA + F16C      AVX1=1: AVX + SSSE3 + SSE4.1
    xor     eax, eax
    cpuid
%if AVX1
    test    eax, eax                    ; leaf 1 needed
    jz      .err_cpu
%else
    cmp     eax, 7                      ; leaf 7 needed for AVX2
    jb      .err_cpu
%endif
    mov     eax, 1
    cpuid
    and     ecx, CPU_NEED_ECX
    cmp     ecx, CPU_NEED_ECX
    jne     .err_cpu
    xor     ecx, ecx
    xgetbv                              ; XCR0: SSE(1) | AVX(2) state
    and     eax, 6
    cmp     eax, 6
    jne     .err_cpu
%if AVX1 == 0
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    test    ebx, 0x20                   ; AVX2(5)
    jz      .err_cpu
%endif

    ; Initialize default CLI options
    mov     dword [rel opt_fast], FAST_DEFAULT
    mov     dword [rel opt_cpuinfo], 0
    mov     qword [rel opt_model], 0
    lea     rax, [rel def_prompt]
    mov     [rel opt_prompt], rax
    mov     qword [rel opt_max_tok], 128
    mov     qword [rel opt_threads], 0  ; 0 = auto-detect available CPUs
    mov     qword [rel opt_ctx_len], 2048
    mov     dword [rel opt_think], 0
    mov     dword [rel opt_raw], 0
    mov     dword [rel opt_chat], 0
    mov     dword [rel opt_has_prompt], 0
    mov     dword [rel opt_print_toks], 0
    mov     dword [rel opt_worker], 0
    mov     qword [rel g_chat_pos], 0
    mov     qword [rel opt_tokens_csv], 0
    mov     qword [rel opt_dump_logits], 0
    mov     dword [rel opt_temp], 0     ; 0.0f = greedy argmax
    mov     eax, 0x3F733333             ; 0.95f
    mov     [rel opt_topp], eax
    mov     qword [rel opt_rng], 42

    ; Parse argv[1 .. argc-1]
    mov     rbx, 1
.arg_lp:
    cmp     rbx, r12
    jae     .args_done

    mov     r14, [r13 + rbx*8]          ; arg = argv[rbx]

    ; -m <model_path>
    mov     rdi, r14
    lea     rsi, [rel flg_m]
    call    str_eq
    test    eax, eax
    jz      .chk_p
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_model], rax
    jmp     .arg_next

.chk_p:
    mov     rdi, r14
    lea     rsi, [rel flg_p]
    call    str_eq
    test    eax, eax
    jz      .chk_n
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_prompt], rax
    mov     dword [rel opt_has_prompt], 1
    jmp     .arg_next

.chk_n:
    mov     rdi, r14
    lea     rsi, [rel flg_n]
    call    str_eq
    test    eax, eax
    jz      .chk_t
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     ecx, MAX_GEN_TOKENS         ; capacity of CTX_BUF_GEN
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel opt_max_tok], rax
    jmp     .arg_next

.chk_t:
    mov     rdi, r14
    lea     rsi, [rel flg_t]
    call    str_eq
    test    eax, eax
    jz      .chk_c
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel opt_threads], rax
    jmp     .arg_next

.chk_c:
    mov     rdi, r14
    lea     rsi, [rel flg_c]
    call    str_eq
    test    eax, eax
    jz      .chk_think
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel opt_ctx_len], rax
    jmp     .arg_next

.chk_think:
    mov     rdi, r14
    lea     rsi, [rel flg_think]
    call    str_eq
    test    eax, eax
    jz      .chk_raw
    mov     dword [rel opt_think], 1
    jmp     .arg_next

.chk_raw:
    mov     rdi, r14
    lea     rsi, [rel flg_raw]
    call    str_eq
    test    eax, eax
    jz      .chk_tokens
    mov     dword [rel opt_raw], 1
    jmp     .arg_next

.chk_tokens:
    mov     rdi, r14
    lea     rsi, [rel flg_tokens]
    call    str_eq
    test    eax, eax
    jz      .chk_temp
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_tokens_csv], rax
    jmp     .arg_next

.chk_temp:
    mov     rdi, r14
    lea     rsi, [rel flg_temp]
    call    str_eq
    test    eax, eax
    jz      .chk_topp
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_f32
    vmovss  [rel opt_temp], xmm0
    jmp     .arg_next

.chk_topp:
    mov     rdi, r14
    lea     rsi, [rel flg_topp]
    call    str_eq
    test    eax, eax
    jz      .chk_seed
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_f32
    vmovss  [rel opt_topp], xmm0
    jmp     .arg_next

.chk_seed:
    mov     rdi, r14
    lea     rsi, [rel flg_seed]
    call    str_eq
    test    eax, eax
    jz      .chk_dump
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    test    rax, rax
    jnz     .store_seed
    mov     rax, 1                      ; xorshift64* state must be non-zero
.store_seed:
    mov     [rel opt_rng], rax
    jmp     .arg_next

.chk_dump:
%ifdef QWEN35
    mov     rdi, r14                    ; test hook: the experts each token picks (moe.inc)
    lea     rsi, [rel flg_dump_exp]
    call    str_eq
    test    eax, eax
    jz      .chk_dump0
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    sys_openat_wr
    mov     [rel q35_moe_dump_fd], rax
    jmp     .arg_next
.chk_dump0:
%endif
%if ARCH_GG
    mov     rdi, r14                    ; test hook: the experts each token picks (gptoss.inc)
    lea     rsi, [rel flg_dump_exp]
    call    str_eq
    test    eax, eax
    jz      .chk_dumpgo
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    sys_openat_wr
    mov     [rel g_go_dump_fd], rax
    jmp     .arg_next
.chk_dumpgo:
%endif
    mov     rdi, r14
    lea     rsi, [rel flg_dump_all]
    call    str_eq
    test    eax, eax
    jz      .chk_dump1
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_dump_all], rax
    jmp     .arg_next

.chk_dump1:
    mov     rdi, r14
    lea     rsi, [rel flg_dump]
    call    str_eq
    test    eax, eax
    jz      .chk_embed
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_dump_logits], rax
    jmp     .arg_next

.chk_embed:
    mov     rdi, r14
    lea     rsi, [rel flg_embed]
    call    str_eq
    test    eax, eax
    jz      .chk_ptoks
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_embed], rax
    jmp     .arg_next

.chk_ptoks:
    mov     rdi, r14
    lea     rsi, [rel flg_ptoks]
    call    str_eq
    test    eax, eax
    jz      .chk_chat
    mov     dword [rel opt_print_toks], 1
    jmp     .arg_next

.chk_chat:
    mov     rdi, r14
    lea     rsi, [rel flg_chat]
    call    str_eq
    test    eax, eax
    jz      .chk_pretok
    mov     dword [rel opt_chat], 1
    jmp     .arg_next

.chk_pretok:
    mov     rdi, r14
    lea     rsi, [rel flg_pretok]
    call    str_eq
    test    eax, eax
    jz      .chk_nopretok
    mov     qword [rel g_tok_pretok], 1
    jmp     .arg_next

.chk_nopretok:
    mov     rdi, r14
    lea     rsi, [rel flg_nopretok]
    call    str_eq
    test    eax, eax
    jz      .chk_nobatch
    mov     qword [rel g_tok_pretok], 0
    jmp     .arg_next

.chk_nobatch:
    ; --no-batch (and the ARM engine's name, --no-batch-prompt): read the
    ; prompt one token at a time
    mov     rdi, r14
    lea     rsi, [rel flg_nobatch]
    call    str_eq
    test    eax, eax
    jnz     .nobatch
    mov     rdi, r14
    lea     rsi, [rel flg_nobatch_prompt]
    call    str_eq
    test    eax, eax
    jz      .chk_fast
.nobatch:
    mov     dword [rel g_prefill_batch], 1   ; per token
    jmp     .arg_next

.chk_fast:
    ; --fast: the ARM fast build's matmul arithmetic (matmul_fast.inc); --exact:
    ; the x86 recordings' (the default, FAST_DEFAULT); --fast-prompt: fast
    ; arithmetic while reading a prompt, exact while generating
    mov     rdi, r14
    lea     rsi, [rel flg_fast]
    call    str_eq
    test    eax, eax
    jz      .chk_fastp
    mov     dword [rel opt_fast], 1
    mov     dword [rel g_q6mode], 0
    jmp     .arg_next
.chk_fastp:
    mov     rdi, r14
    lea     rsi, [rel flg_fastp]
    call    str_eq
    test    eax, eax
    jz      .chk_fastn
    mov     dword [rel opt_fast], 2
    mov     dword [rel g_q6mode], 0
    jmp     .arg_next
.chk_fastn:
    ; --fast-native: --fast-prompt, and generating reads Q6_K matrices (and
    ; the q|k|v groups whose v is Q6_K) as the file's rows (gguf.asm)
    mov     rdi, r14
    lea     rsi, [rel flg_fastn]
    call    str_eq
    test    eax, eax
    jz      .chk_exact
    mov     dword [rel opt_fast], 2
    mov     dword [rel g_q6mode], 1
    jmp     .arg_next
.chk_exact:
    mov     rdi, r14
    lea     rsi, [rel flg_exact]
    call    str_eq
    test    eax, eax
    jz      .chk_noq4kb
    mov     dword [rel opt_fast], 0
    mov     dword [rel g_q6mode], 0
    jmp     .arg_next
.chk_noq4kb:
    ; --kv f16 | f32: the KV cache in 16-bit or 32-bit floats; without it,
    ; 16-bit with --fast / --fast-prompt and 32-bit with --exact
    mov     rdi, r14
    lea     rsi, [rel flg_kv]
    call    str_eq
    test    eax, eax
    jz      .chk_noq4kb2
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     dword [rel opt_kv], 2
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [rel kv_f16n]
    call    str_eq
    test    eax, eax
    jnz     .arg_next
    mov     dword [rel opt_kv], 1
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [rel kv_f32n]
    call    str_eq
    test    eax, eax
    jnz     .arg_next
    mov     dword [rel opt_kv], 3
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [rel kv_q8n]
    call    str_eq
    test    eax, eax
    jnz     .arg_next
    jmp     .usage
.chk_noq4kb2:
    ; --no-q4k-batch: prompt chunks read Q4_K matrices with the exact kernels
    ; (the bytes of one token at a time) also with --fast / --fast-prompt
    mov     rdi, r14
    lea     rsi, [rel flg_noq4kb]
    call    str_eq
    test    eax, eax
    jz      .chk_kernel
    mov     dword [rel g_q4kf_off], 1
    jmp     .arg_next

.chk_kernel:
    mov     rdi, r14
    lea     rsi, [rel flg_cpuinfo]
    call    str_eq
    test    eax, eax
    jz      .chk_kernel1
    mov     dword [rel opt_cpuinfo], 1
    jmp     .arg_next
.chk_kernel1:
    ; --kernel avx2: the AVX2 matmul kernels even where AVX-512 VNNI is
    ; there; --kernel vnni: both VNNI kernels wherever the CPU has them (the
    ; 1-token one is otherwise Intel only, matmul_isa_init); the ARM engine's
    ; kernel names keep the automatic choice; any other name is refused
    mov     rdi, r14
    lea     rsi, [rel flg_kernel]
    call    str_eq
    test    eax, eax
    jz      .chk_worker
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     dword [rel opt_isa_mode], 1
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [rel kn_avx2]
    call    str_eq
    test    eax, eax
    jnz     .arg_next
    mov     dword [rel opt_isa_mode], 2
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [rel kn_vnni]
    call    str_eq
    test    eax, eax
    jnz     .arg_next
    mov     dword [rel opt_isa_mode], 0
    lea     r14, [rel kn_arm]               ; the ARM engine's names: the automatic choice
.kn_arm_lp:
    cmp     byte [r14], 0
    je      .err_kname                      ; any other name: refused, as the ARM engine does
    mov     rdi, [r13 + rbx*8]
    mov     rsi, r14
    call    str_eq
    test    eax, eax
    jnz     .arg_next
.kn_arm_skip:
    inc     r14
    cmp     byte [r14 - 1], 0
    jne     .kn_arm_skip
    jmp     .kn_arm_lp

.chk_worker:
    mov     rdi, r14
    lea     rsi, [rel flg_worker]
    call    str_eq
    test    eax, eax
    jz      .chk_slots
    mov     dword [rel opt_worker], 1
    jmp     .arg_next

.chk_slots:
    ; --slots N: worker slots (ws_init); READY reports how many there are
    mov     rdi, r14
    lea     rsi, [rel flg_slots]
    call    str_eq
    test    eax, eax
    jz      .chk_memshare
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    cmp     rax, WS_MAX
    jbe     .slots_n
    mov     eax, WS_MAX
.slots_n:
    mov     [rel opt_slots], eax        ; 0: no --slots (no READY field)
    jmp     .arg_next

.chk_memshare:
    ; --mem-share N: N engines share the machine's memory (ctx_mem_cap)
    mov     rdi, r14
    lea     rsi, [rel flg_memshare]
    call    str_eq
    test    eax, eax
    jz      .chk_cpus
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel opt_mem_share], rax
    jmp     .arg_next

.chk_cpus:
    mov     rdi, r14
    lea     rsi, [rel flg_cpus]
    call    str_eq
    test    eax, eax
    jz      .chk_cg_root
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     rdi, rax
    call    tp_set_cpus
    jmp     .arg_next

.chk_cg_root:
    mov     rdi, r14
    lea     rsi, [rel flg_cg_root]
    call    str_eq
    test    eax, eax
    jz      .chk_proc_cg
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    tp_set_cgroup_root
    jmp     .arg_next

.chk_proc_cg:
    mov     rdi, r14
    lea     rsi, [rel flg_proc_cg]
    call    str_eq
    test    eax, eax
    jz      .chk_sysfs
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    tp_set_proc_cgroup
    jmp     .arg_next

.chk_sysfs:
    ; test hooks of the thread placement: --sysfs-cpu <dir/cpu>,
    ; --placement-test <n_cpus> (print the plan for -t over CPUs 0..n-1, exit)
    mov     rdi, r14
    lea     rsi, [rel flg_sysfs]
    call    str_eq
    test    eax, eax
    jz      .chk_ptest
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    tp_set_sysfs_cpu
    jmp     .arg_next
.chk_ptest:
    mov     rdi, r14
    lea     rsi, [rel flg_ptest]
    call    str_eq
    test    eax, eax
    jz      .chk_help
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel opt_ptest], rax
    jmp     .arg_next

.chk_help:
    mov     rdi, r14
    lea     rsi, [rel flg_h]
    call    str_eq
    test    eax, eax
    jnz     .help
    mov     rdi, r14
    lea     rsi, [rel flg_help]
    call    str_eq
    test    eax, eax
    jnz     .help
    lea     rsi, [rel msg_err_operand]
    cmp     byte [r14], '-'
    jne     .err_arg
    lea     rsi, [rel msg_err_option]
    jmp     .err_arg

.arg_next:
    inc     rbx
    jmp     .arg_lp

.args_done:
    mov     rdi, [rel opt_ptest]
    test    rdi, rdi
    jz      .no_ptest
    mov     rsi, [rel opt_threads]
    call    tp_place_report
    xor     edi, edi
    call    sys_exit_group
.no_ptest:
    mov     edi, [rel opt_isa_mode]
    mov     esi, [rel opt_fast]
    call    matmul_isa_init
    test    eax, eax
    js      .err_fast
    cmp     dword [rel opt_cpuinfo], 0      ; --cpu-info: the line on stdout, no model
    je      .no_cpuinfo
    mov     edi, 1
    call    cpu_line
    xor     edi, edi
    call    sys_exit_group
.no_cpuinfo:
    ; KV cache precision: --kv, else 16-bit in fast mode, 32-bit in exact
    ; (g_kv_f16: 0 f32, 1 f16 by default, 2 --kv f16; model_init settles it)
    mov     eax, [rel opt_kv]
    test    eax, eax
    jnz     .kv_set
    cmp     dword [rel opt_fast], 0
    setne   al
    and     eax, [rel g_kv_f16_ok]          ; builds without the 16-bit readers: 32
    jmp     .kv_go
.kv_set:
    cmp     eax, 2
    je      .kv_16
    ja      .kv_q8
    xor     eax, eax                        ; --kv f32
    jmp     .kv_go
.kv_16:
    cmp     dword [rel g_kv_f16_ok], 0
    jne     .kv_go
%ifdef QWEN35
    mov     edi, 2
    lea     rsi, [rel msg_err_kv16]
    jmp     .err_model_msg
%else
    jmp     .usage
%endif
.kv_q8:                                     ; --kv q8: the builds with the 16-bit
    cmp     dword [rel g_kv_f16_ok], 0      ; readers also have the 8-bit ones
    jne     .kv_go
%ifdef QWEN35
    mov     edi, 2
    lea     rsi, [rel msg_err_kvq8]
    jmp     .err_model_msg
%else
    jmp     .usage
%endif
.kv_go:
    mov     [rel g_kv_f16], rax
    mov     rdi, [rel opt_model]
    test    rdi, rdi
    jz      .usage


    ; KV cache memory check (ctx_mem_cap): every slot's copy, times
    ; --mem-share (engines sharing the machine)
    mov     eax, [rel opt_slots]
    mov     ecx, 1
    cmp     eax, 1
    cmovbe  eax, ecx
    mov     rdx, [rel opt_mem_share]
    cmp     rdx, 1
    cmovbe  rdx, rcx
    imul    rax, rdx
    mov     [rel g_mem_div], rax

    ; Load & mmap model
    mov     rsi, [rel opt_ctx_len]
    call    model_init
    test    rax, rax
    js      .err_model
    mov     edi, 2                          ; the cpu line, once the model is in
    call    cpu_line
    cmp     qword [rel g_mem_low], 0    ; the context lowered to what memory holds
    je      .mem_ok
    mov     edi, 2
    lea     rsi, [rel msg_memcap1]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel g_ctx + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_memcap2]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel g_mem_low]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_memcap3]
    call    write_cstr
.mem_ok:

    ; Start thread pool
    mov     rdi, [rel opt_threads]
    call    tp_init
    mov     [rel opt_threads], rax

    lea     rbp, [rel g_ctx]
    cmp     dword [rel opt_worker], 0
    jne     worker_main
    cmp     dword [rel opt_chat], 0
    jne     .enter_chat

    ; ========================================================================
    ; SINGLE-SHOT MODE (100% identical to original behavior)
    ; ========================================================================
    mov     rax, [rel opt_tokens_csv]
    test    rax, rax
    jnz     .parse_csv_toks

    mov     rdi, [rel opt_prompt]
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    mov     rdx, [rel g_prompt_cap]
    mov     ecx, [rel opt_raw]
    mov     r8d, [rel opt_think]
    call    tok_build_chat_prompt
    test    rax, rax
    js      .err_prompt_long            ; TOK_TOO_LONG
    mov     r12, rax                    ; r12 = n_prompt
    jmp     .have_prompt

.parse_csv_toks:
    mov     rsi, rax                    ; csv string ptr
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    xor     r12d, r12d                  ; count
.csv_lp:
    cmp     byte [rsi], 0
    je      .have_prompt
    cmp     r12, [rel g_prompt_cap]
    jae     .have_prompt
    xor     eax, eax
.csv_num:
    movzx   edx, byte [rsi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .csv_sep
    imul    rax, rax, 10
    add     rax, rdx
    inc     rsi
    jmp     .csv_num
.csv_sep:
    mov     [rdi + r12*4], eax
    inc     r12
    cmp     byte [rsi], ','
    jne     .csv_chk_end
    inc     rsi
    jmp     .csv_lp
.csv_chk_end:
    cmp     byte [rsi], 0
    je      .have_prompt
    inc     rsi
    jmp     .csv_lp

.have_prompt:
    test    r12, r12
    jz      .err_prompt
    mov     rdi, r12
    call    run_tokens
    jmp     .shutdown

    ; ========================================================================
    ; INTERACTIVE MULTI-TURN CHAT MODE (--chat, zero-libc raw stdin/stdout)
    ; ========================================================================
.enter_chat:
    mov     edi, 2
    lea     rsi, [rel msg_chat_help]
    call    write_cstr

    ; If user also passed -p "...", run it as Turn 1 and keep its KV-cache
    cmp     dword [rel opt_has_prompt], 0
    je      .chat_loop
    mov     rdi, [rel opt_prompt]
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    mov     rdx, [rel g_prompt_cap]
    mov     ecx, [rel opt_raw]
    mov     r8d, [rel opt_think]
    call    tok_build_chat_prompt
    test    rax, rax
    js      .err_prompt_long            ; TOK_TOO_LONG
    jz      .chat_loop
    mov     rdi, rax
    call    run_tokens

.chat_loop:
    mov     edi, 2
    lea     rsi, [rel msg_chat_prompt]
    call    write_cstr

    lea     rdi, [rel g_line_buf]
    mov     rsi, 4096
    call    read_stdin_line
    test    rax, rax
    js      .shutdown                   ; EOF / Ctrl-D

    ; Trim leading spaces/tabs
    lea     r12, [rel g_line_buf]
.trim_lead:
    mov     al, [r12]
    cmp     al, ' '
    je      .adv_lead
    cmp     al, 9
    je      .adv_lead
    jmp     .trim_tail
.adv_lead:
    inc     r12
    jmp     .trim_lead

.trim_tail:
    mov     rdi, r12
    call    str_len
    test    rax, rax
    jz      .chat_loop                  ; empty line
    lea     rcx, [r12 + rax - 1]
.tt_lp:
    cmp     rcx, r12
    jb      .chk_chat_cmd
    mov     al, [rcx]
    cmp     al, ' '
    je      .tt_chop
    cmp     al, 9
    je      .tt_chop
    jmp     .chk_chat_cmd
.tt_chop:
    mov     byte [rcx], 0
    dec     rcx
    jmp     .tt_lp

.chk_chat_cmd:
    ; /quit, /exit, exit
    mov     rdi, r12
    lea     rsi, [rel cmd_quit]
    call    str_eq
    test    eax, eax
    jnz     .shutdown

    mov     rdi, r12
    lea     rsi, [rel cmd_exit_slash]
    call    str_eq
    test    eax, eax
    jnz     .shutdown

    mov     rdi, r12
    lea     rsi, [rel cmd_exit]
    call    str_eq
    test    eax, eax
    jnz     .shutdown

    ; /clear, /new, /reset
    mov     rdi, r12
    lea     rsi, [rel cmd_clear]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    mov     rdi, r12
    lea     rsi, [rel cmd_new]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    mov     rdi, r12
    lea     rsi, [rel cmd_reset]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    ; /think
    mov     rdi, r12
    lea     rsi, [rel cmd_think]
    call    str_eq
    test    eax, eax
    jz      .chk_cmd_nothink
    mov     dword [rel opt_think], 1
    mov     edi, 2
    lea     rsi, [rel msg_think_on]
    call    write_cstr
    jmp     .chat_loop

.chk_cmd_nothink:
    mov     rdi, r12
    lea     rsi, [rel cmd_nothink]
    call    str_eq
    test    eax, eax
    jz      .chat_infer
    mov     dword [rel opt_think], 0
    mov     edi, 2
    lea     rsi, [rel msg_think_off]
    call    write_cstr
    jmp     .chat_loop

.do_clear:
    mov     qword [rel g_chat_pos], 0
    mov     edi, 2
    lea     rsi, [rel msg_chat_cleared]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbp + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_close_nl]
    call    write_cstr
    jmp     .chat_loop

.chat_infer:
    mov     rdi, r12
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    mov     rdx, [rel g_prompt_cap]
    mov     ecx, [rel opt_raw]
    mov     r8d, [rel opt_think]
    call    tok_build_chat_prompt
    test    rax, rax
    jz      .chat_loop
    js      .chat_long                  ; TOK_TOO_LONG (not with a line of g_line_buf)
    mov     rdi, rax
    call    run_tokens
    jmp     .chat_loop
.chat_long:
    mov     edi, 2
    lea     rsi, [rel msg_err_prompt_long]
    call    write_cstr
    jmp     .chat_loop

.shutdown:
    call    tp_shutdown
    call    model_free
    xor     edi, edi
    call    sys_exit_group

.err_missing_value:
    lea     rsi, [rel msg_err_missing_value]
.err_arg:
    mov     edi, 2
    call    write_cstr
    mov     edi, 2
    mov     rsi, r14
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
.usage:
    mov     edi, 2
    lea     rsi, [rel msg_usage]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.help:
    mov     edi, 1
    lea     rsi, [rel msg_usage]
    call    write_cstr
    xor     edi, edi
    call    sys_exit_group

.err_model:
    mov     edi, 2
    lea     rsi, [rel msg_err_model]
    cmp     rax, -5                     ; unsupported shape: model_check's own line
    jne     .err_model_msg
    mov     rsi, [rel g_model_err]
.err_model_msg:
    call    write_cstr
    mov     edi, 2
    call    sys_exit_group

.err_prompt:
    mov     edi, 2
    lea     rsi, [rel msg_err_prompt]
    call    write_cstr
    mov     edi, 3
    call    sys_exit_group

.err_prompt_long:
    mov     edi, 2
    lea     rsi, [rel msg_err_prompt_long]
    call    write_cstr
    mov     edi, 3
    call    sys_exit_group

.err_cpu:
    mov     edi, 2
    lea     rsi, [rel msg_err_cpu]
    call    write_cstr
    mov     edi, EXIT_CPU
    call    sys_exit_group
.err_fast:
    mov     edi, 2
    lea     rsi, [rel msg_err_fast]
    call    write_cstr
    mov     edi, EXIT_CPU
    call    sys_exit_group

.err_kname:
    mov     edi, 2
    lea     rsi, [rel msg_err_kname]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

; ============================================================================
; Worker mode (--worker). Entered from _start after model_init + tp_init with
; rbp = g_ctx; never returns. Serves one GENERATE request at a time through
; run_tokens (opt_chat = 1, so the KV cache persists between requests unless
; the request sets WF_RESET, exactly like the --chat REPL). Clean EOF on stdin
; between frames -> _start.shutdown (exit 0). Fatal protocol errors -> ERROR
; frame, exit EXIT_WORKER. Same protocol as aarch64/main.s.
; Registers: rbx = w_rx, r12 = payload length, r13 = payload offset,
; r14 = prompt token count, r15 = segments left.
; ============================================================================
worker_main:
    mov     dword [rel opt_chat], 1
    mov     dword [rel opt_print_toks], 0
    mov     qword [rel opt_dump_logits], 0
    mov     qword [rel opt_dump_all], 0
    mov     qword [rel g_chat_pos], 0
    mov     dword [rel w_nslots], 1
%if WS_ON
    call    ws_init
%endif

    ; READY: {u32 version, vocab, max_seq, max_prompt, max_gen, eos1, eos2,
    ;         threads (as threads=), pool threads}
    lea     rbx, [rel w_tx]
    mov     dword [rbx + 8], W_VERSION
    mov     rax, [rbp + CTX_VOCAB_SIZE]
    mov     [rbx + 12], eax
    mov     rax, [rbp + CTX_MAX_SEQ]
    mov     [rbx + 16], eax
    mov     eax, [rel g_prompt_cap]
    mov     [rbx + 20], eax
    mov     dword [rbx + 24], MAX_GEN_TOKENS
    mov     rax, [rbp + CTX_EOS_1]
    mov     [rbx + 28], eax
    mov     rax, [rbp + CTX_EOS_2]
    mov     [rbx + 32], eax
    mov     rax, [rel opt_threads]
    mov     [rbx + 36], eax
    mov     rax, [rel tp_n_threads]
    mov     [rbx + 40], eax
    mov     edi, WT_READY
%ifdef QWEN35
    ; .asmbin v3: 40 more bytes for a front end's chat template: ids of
    ; <|im_start|>, <|im_end|>, <think>, </think>, "user", "assistant", "\n",
    ; "\n\n", then the sampling limit and 1 if THINK appends "<think>\n"
    xor     ecx, ecx
.ready_ids:
    mov     rax, [rbp + CTX_TOK_IM_START + rcx*8]
    mov     [rbx + 44 + rcx*4], eax
    inc     ecx
    cmp     ecx, 8
    jb      .ready_ids
    mov     rax, [rbp + CTX_SAMPLE_N]
    mov     [rbx + 76], eax
    mov     rax, [rbp + CTX_TPL_THINK_NL]
    mov     [rbx + 80], eax
    mov     esi, 76
%else
    mov     esi, 36
%if ARCH_GG
    ; a llama / qwen2 GGUF file: 28 more bytes (64 in all), its chat
    ; template: the kind (gg_tpl_sniff), then its special-token ids in the
    ; order they first appear in g_tpl_seq, 0-padded to 6 (as aarch64/main.s)
    mov     rax, [rel g_tok_tpl]
    test    rax, rax
    jz      .ready_tpl_done
    mov     [rbx + 44], eax
    xor     eax, eax
    mov     [rbx + 48], rax
    mov     [rbx + 56], rax
    mov     [rbx + 64], rax
    lea     r8, [rel g_tpl_seq]
    xor     r9d, r9d                    ; ids written
    mov     r10d, TPL_SEQS * TPL_ITEMS  ; items in all (kind 0: none)
.ready_tpl_item:
    cmp     qword [r8], 1
    jne     .ready_tpl_next
    mov     r11, [r8 + 8]
    xor     ecx, ecx
.ready_tpl_seen:
    cmp     ecx, r9d
    jae     .ready_tpl_new
    cmp     [rbx + 48 + rcx*4], r11d
    je      .ready_tpl_next
    inc     ecx
    jmp     .ready_tpl_seen
.ready_tpl_new:
    cmp     r9d, 6
    jae     .ready_tpl_next
    mov     [rbx + 48 + r9*4], r11d
    inc     r9d
.ready_tpl_next:
    add     r8, 16
    dec     r10d
    jnz     .ready_tpl_item
    mov     esi, 64
.ready_tpl_done:
%endif
%endif
    cmp     dword [rel opt_slots], 0        ; --slots: one more u32, the slots
    je      .ready_send
    mov     eax, [rel w_nslots]
    mov     [rbx + 8 + rsi], eax
    add     esi, 4
    cmp     eax, 1                      ; more than one: the feature word,
    jbe     .ready_send                 ; SCORE and POINT run in a slot
    mov     dword [rbx + 8 + rsi], W_FEAT_SCORE_IN_SLOT
    add     esi, 4
.ready_send:
    call    w_send_tx

.loop:
%if WS_ON
    cmp     dword [rel w_active], 0     ; slots at work: step them until a
    je      .read                       ; frame comes in
    call    ws_pending
    test    eax, eax
    jnz     .read
    call    ws_step
    jmp     .loop
.read:
%endif
    mov     dword [rel w_tag], 0
    lea     rdi, [rel w_rx_hdr]
    mov     esi, 8
    call    w_read_exact
    test    eax, eax
    jz      .have_hdr
    cmp     eax, 1
    je      .eof                        ; EOF at a frame boundary
    mov     edi, WE_TRUNCATED
    jmp     .fatal
.have_hdr:
    lea     rax, [rel w_rx_hdr]
    mov     r12d, [rax]                 ; payload length
    cmp     byte [rax + 4], W_VERSION
    je      .ver_ok
    mov     edi, WE_VERSION
    jmp     .fatal
.ver_ok:
    cmp     r12d, W_MAX_REQUEST
    jbe     .len_ok
    mov     edi, WE_TOO_LARGE
    jmp     .fatal
.len_ok:
    test    r12d, r12d
    jz      .have_payload
    lea     rdi, [rel w_rx]
    mov     rsi, r12
    call    w_read_exact
    test    eax, eax
    jz      .have_payload
    mov     edi, WE_TRUNCATED
    jmp     .fatal
.have_payload:
    lea     rax, [rel w_rx_hdr]
    mov     edi, WE_FRAME
    movzx   ecx, word [rax + 6]         ; reserved: 0, or with slots the slot
    cmp     dword [rel w_nslots], 1
    ja      .slot_hdr
    test    ecx, ecx
    jnz     .err
    jmp     .slot_ok
.slot_hdr:
    cmp     ecx, [rel w_nslots]
    jae     .err
    mov     [rel w_tag], ecx            ; every frame sent for it carries it
.slot_ok:
    movzx   ecx, byte [rax + 5]         ; type
    cmp     ecx, WT_CANCEL
    jne     .not_cancel
    test    r12d, r12d
    jnz     .err                        ; CANCEL carries no payload
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .loop                       ; idle: nothing to cancel
    mov     edi, [rel w_tag]
    call    ws_cancel
%endif
    jmp     .loop
.not_cancel:
    cmp     ecx, WT_SPEC
    je      .spec
    mov     dword [rel w_mode], 1       ; 1 SCORE, 2 POINT: same fixed part and segment list
    cmp     ecx, WT_SCORE
    je      .score
    mov     dword [rel w_mode], 2
    cmp     ecx, WT_POINT
    je      .score
    mov     edi, WE_TYPE
    cmp     ecx, WT_GENERATE
    jne     .err
    mov     dword [rel w_mode], 0
    mov     dword [rel w_nbias], 0
    mov     qword [rel w_gram_new], 0
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .gen_fixed
    mov     edi, [rel w_tag]            ; slots: a free slot; the prompt goes
    call    ws_slot_ptr                 ; into its own buffer
    mov     edi, WE_BUSY
    cmp     dword [rax + SL_STATE], 0
    jne     .err
    mov     rcx, [rax + SL_PROMPT]
    mov     [rbp + CTX_BUF_PROMPT], rcx
.gen_fixed:
%endif

    ; ---- GENERATE: validate the fixed part ----
    mov     edi, WE_FIELD
    cmp     r12d, W_REQ_FIXED
    jb      .err
    lea     rbx, [rel w_rx]
    test    dword [rbx], ~(WF_RESET | WF_THINK | WF_SEED | WF_LOGPROBS | WF_BIAS | WF_GRAMMAR)
    jnz     .err
    cmp     dword [rbx + 4], MAX_GEN_TOKENS
    ja      .err
    vmovss  xmm0, [rbx + 8]             ; temperature: 0 <= t <= 100
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    jb      .err                        ; t < 0 or NaN (unordered sets CF)
    vucomiss xmm0, [rel w_temp_max]
    ja      .err
    vmovss  xmm0, [rbx + 12]            ; top_p: 0 < p <= 1
    vucomiss xmm0, xmm1
    jbe     .err                        ; p <= 0 or NaN
    vucomiss xmm0, [rel w_one]
    ja      .err
    mov     eax, [rbx + 28]             ; top_n with LOGPROBS, else 0
    test    dword [rbx], WF_LOGPROBS
    jnz     .top_n
    test    eax, eax
    jnz     .err
.top_n:
    cmp     eax, W_MAX_TOP
    ja      .err
    mov     edi, WE_SEGMENT
    mov     r15d, [rbx + 24]            ; n_segments
    test    r15d, r15d
    jz      .err
    cmp     r15d, W_MAX_SEGMENTS
    ja      .err

    ; ---- segments -> prompt tokens in CTX_BUF_PROMPT ----
    mov     r13d, W_REQ_FIXED
    xor     r14d, r14d
.seg:
    test    r15, r15
    jz      .seg_done
    mov     edi, WE_SEGMENT
    lea     rax, [r13 + 8]
    cmp     rax, r12
    ja      .err
    mov     ecx, [rbx + r13]            ; kind
    mov     edx, [rbx + r13 + 4]        ; count (tokens) or length (bytes)
    mov     r13, rax                    ; -> segment data
    cmp     ecx, SEG_GROUP
    jae     .seg_mark
    cmp     rdx, W_MAX_REQUEST
    ja      .err
    cmp     ecx, SEG_TOKENS
    jne     .seg_text
    lea     r8, [r13 + rdx*4]           ; end of data
    cmp     r8, r12
    ja      .err
    mov     edi, WE_PROMPT_LEN
    mov     rax, [rel g_prompt_cap]
    sub     rax, r14
    cmp     rdx, rax
    ja      .err
    mov     edi, WE_TOKEN
    mov     r9, [rbp + CTX_VOCAB_SIZE]
    mov     r10, [rbp + CTX_BUF_PROMPT]
    lea     rsi, [rbx + r13]
    xor     eax, eax
.seg_tok_lp:
    cmp     rax, rdx
    jae     .seg_tok_done
    mov     ecx, [rsi + rax*4]
    cmp     rcx, r9
    jae     .err
    mov     [r10 + r14*4], ecx
    inc     r14
    inc     rax
    jmp     .seg_tok_lp
.seg_tok_done:
    mov     r13, r8
    jmp     .seg_next

.seg_text:
    lea     r8, [r13 + rdx]             ; end of data
    cmp     r8, r12
    ja      .err
    cmp     ecx, SEG_TEXT
    jne     .seg_chat
    ; raw text: BPE without template, all of it in the free slots or
    ; WE_PROMPT_LEN (tok_encode_bpe: TOK_TOO_LONG)
    mov     rax, [rel g_prompt_cap]
    sub     rax, r14
    lea     rdi, [rbx + r13]
    mov     rsi, rdx
    mov     rcx, rax
    mov     rdx, [rbp + CTX_BUF_PROMPT]
    lea     rdx, [rdx + r14*4]
    mov     r13, r8
    call    tok_encode_bpe
    mov     edi, WE_PROMPT_LEN
    test    rax, rax
    js      .err
    add     r14, rax
    jmp     .seg_next

.seg_chat:
    cmp     ecx, SEG_CHAT
    jne     .err
    ; user turn through the CLI chat template (tok_build_chat_prompt): it
    ; reserves 16 slots and would silently truncate longer text.
    mov     edi, WE_PROMPT_LEN
    lea     rax, [rdx + r14 + 16]
    cmp     rax, [rel g_prompt_cap]
    ja      .err
    mov     edi, WE_FIELD               ; NUL bytes are not allowed
    lea     rsi, [rbx + r13]
    lea     r9, [rel w_text]
    xor     eax, eax
.seg_chat_cp:
    cmp     rax, rdx
    jae     .seg_chat_cp_done
    movzx   ecx, byte [rsi + rax]
    test    ecx, ecx
    jz      .err
    mov     [r9 + rax], cl
    inc     rax
    jmp     .seg_chat_cp
.seg_chat_cp_done:
    mov     byte [r9 + rax], 0
    mov     r13, r8
    mov     rdi, r9
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    lea     rsi, [rsi + r14*4]
    mov     rdx, [rel g_prompt_cap]
    sub     rdx, r14
%if ARCH_GG
    ; a GGUF template's start: the first segment of a new conversation
    ; (tok_tpl_chat): WF_RESET, position 0, or a slot (each request its own)
    xor     eax, eax
    test    r14, r14
    jnz     .seg_force
    mov     eax, [rbx]
    and     eax, WF_RESET
    cmp     qword [rel g_chat_pos], 0
    jne     .seg_force_slots
    mov     eax, 1
.seg_force_slots:
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .seg_force
    mov     eax, 1
%endif
.seg_force:
    mov     [rel g_tpl_force], rax
%endif
    xor     ecx, ecx                    ; raw = 0
    mov     r8d, [rbx]
    and     r8d, WF_THINK
    call    tok_build_chat_prompt
%if ARCH_GG
    mov     qword [rel g_tpl_force], -1
%endif
    mov     edi, WE_PROMPT_LEN          ; TOK_TOO_LONG: a GGUF template gives the
    test    rax, rax                    ; text less room than the 16 above
    js      .err
    add     r14, rax
    jmp     .seg_next
    ; SCORE: GROUP / CAND markers, kept with the token offset they stand at
.seg_mark:
    mov     eax, [rel w_mode]
    test    eax, eax
    jz      .err
    cmp     eax, 3                      ; SPEC: no markers
    je      .err
    cmp     ecx, SEG_GROUP              ; GROUP: both; CAND: SCORE; MARK: POINT
    je      .seg_mark_ok
    add     eax, SEG_CAND - 1
    cmp     ecx, eax
    jne     .err
.seg_mark_ok:
    test    edx, edx
    jnz     .err
    mov     eax, [rel w_nmarks]
    cmp     eax, W_MAX_MARKS
    jae     .err
    lea     rsi, [rel w_marks]
    mov     [rsi + rax*8], ecx
    mov     [rsi + rax*8 + 4], r14d
    inc     eax
    mov     [rel w_nmarks], eax
.seg_next:
    dec     r15
    jmp     .seg
.seg_done:
    ; GENERATE with BIAS: {u32 n, n x {u32 token id, f32 bias}} after the
    ; segments; |bias| <= 100. The entries stay in w_rx.
    cmp     dword [rel w_mode], 0
    jne     .bias_done
    test    dword [rbx], WF_BIAS
    jz      .bias_done
    mov     edi, WE_SEGMENT
    lea     rax, [r13 + 4]
    cmp     rax, r12
    ja      .err
    mov     edx, [rbx + r13]            ; n
    mov     r13, rax
    mov     edi, WE_FIELD
    test    edx, edx
    jz      .err
    cmp     edx, W_MAX_BIAS
    ja      .err
    mov     edi, WE_SEGMENT
    lea     rax, [r13 + rdx*8]
    cmp     rax, r12
    ja      .err
    lea     rsi, [rbx + r13]
    mov     [rel w_bias_ptr], rsi
    mov     r13, rax
    mov     r9, [rbp + CTX_VOCAB_SIZE]
    mov     r8d, edx
.bias_lp:
    mov     ecx, [rsi]
    mov     eax, [rsi + 4]
    add     rsi, 8
    mov     edi, WE_TOKEN
    cmp     rcx, r9
    jae     .err
    mov     edi, WE_FIELD
    and     eax, 0x7FFFFFFF             ; NaN and infinity are larger
    cmp     eax, 0x42C80000             ; 100.0f
    ja      .err
    dec     r8d
    jnz     .bias_lp
    mov     [rel w_nbias], edx
.bias_done:
    ; GENERATE with GRAMMAR: {u32 kind (1 any JSON object, 2 a JSON Schema),
    ; u32 n, n bytes of schema} after the segments and the bias block;
    ; compiled here (jgram.asm) into the slot's grammar
    cmp     dword [rel w_mode], 0
    jne     .gram_done
    test    dword [rbx], WF_GRAMMAR
    jz      .gram_done
    mov     edi, WE_SEGMENT
    lea     rax, [r13 + 8]
    cmp     rax, r12
    ja      .err
    mov     ecx, [rbx + r13]            ; kind
    mov     edx, [rbx + r13 + 4]        ; n
    mov     edi, WE_FIELD
    cmp     ecx, 1
    jne     .gram_k2
    test    edx, edx                    ; any object: no schema text
    jnz     .err
    jmp     .gram_n
.gram_k2:
    cmp     ecx, 2
    jne     .err
.gram_n:
    mov     edi, WE_SEGMENT
    lea     rsi, [rax + rdx]
    cmp     rsi, r12
    ja      .err
    mov     r13, rsi
    mov     edi, ecx
    lea     rsi, [rbx + rax]
    call    w_gram_compile
    mov     edi, WE_NOMEM
    cmp     rax, -2
    je      .err
    test    rax, rax
    js      .err_schema
.gram_done:
    mov     edi, WE_SEGMENT
    cmp     r13, r12                    ; no trailing bytes
    jne     .err
    cmp     dword [rel w_mode], 3
    je      .spec_run
    cmp     dword [rel w_mode], 0
    jne     .score_run
    mov     edi, WE_EMPTY
    test    r14, r14
    jz      .err
    mov     edi, WE_PROMPT_LEN
    cmp     r14, [rbp + CTX_MAX_SEQ]
    ja      .err
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .apply
    mov     edi, [rel w_tag]            ; slots: start it, back to the loop
    mov     rsi, r14
    call    ws_begin
    jmp     .loop
.apply:
%endif

    ; ---- apply the request and run it ----
    mov     eax, [rbx + 4]
    mov     [rel opt_max_tok], rax
    mov     eax, [rbx + 8]
    mov     [rel opt_temp], eax
    mov     eax, [rbx + 12]
    mov     [rel opt_topp], eax
    xor     eax, eax                    ; LOGPROBS: top_n + 1
    test    dword [rbx], WF_LOGPROBS
    jz      .lp_set
    mov     eax, [rbx + 28]
    inc     eax
.lp_set:
    mov     [rel w_lp_on], eax
    mov     rax, [rel w_gram_new]       ; its grammar, or none
    mov     [rel w_gram], rax
    test    dword [rbx], WF_SEED        ; reseed (0 -> 1, as --seed)
    jz      .no_seed
    mov     rax, [rbx + 16]
    test    rax, rax
    jnz     .store_seed
    mov     eax, 1
.store_seed:
    mov     [rel opt_rng], rax
.no_seed:
    test    dword [rbx], WF_RESET       ; new conversation
    jz      .no_reset
    mov     qword [rel g_chat_pos], 0
.no_reset:
    mov     dword [rel w_stop], 0
    mov     dword [rel w_flags], 0
    mov     dword [rel w_exit], 0
    mov     rdi, r14
    call    run_tokens
    mov     qword [rel w_gram], 0
.w_done:

    ; DONE: {u32 stop, flags, n_prompt, n_gen, u64 prefill_ns, decode_ns,
    ;        u32 ctx_pos, max_seq}
    lea     rbx, [rel w_tx]
    mov     eax, [rel w_stop]
    mov     [rbx + 8], eax
    mov     eax, [rel w_flags]
    mov     [rbx + 12], eax
    mov     rax, [rel w_n_prompt]
    mov     [rbx + 16], eax
    mov     rax, [rel w_n_gen]
    mov     [rbx + 20], eax
    mov     rax, [rel tm_prefill_end]
    sub     rax, [rel tm_prefill_start]
    mov     [rbx + 24], rax
    mov     rax, [rel tm_decode_end]
    sub     rax, [rel tm_decode_start]
    mov     [rbx + 32], rax
    mov     rax, [rel w_pos]
    mov     [rbx + 40], eax
    mov     rax, [rbp + CTX_MAX_SEQ]
    mov     [rbx + 44], eax
    mov     edi, WT_DONE
    mov     esi, 40
    call    w_send_tx
    mov     eax, [rel w_exit]
    test    eax, eax
    jz      .loop
    cmp     eax, 1
    je      _start.shutdown             ; stdin closed during generation
    mov     edi, WE_PROTOCOL
    jmp     .fatal

    ; ---- SCORE: {u32 flags (THINK only), u32 n_segments, u64 0}, then
    ; segments: the shared prefix, then per group a GROUP marker, the group's
    ; own prompt tokens, and per candidate a CAND marker and its tokens ----
.score:
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .score_fixed
    mov     edi, [rel w_tag]            ; slots: a free slot; the prompt goes
    call    ws_slot_ptr                 ; into its own buffer
    mov     edi, WE_BUSY
    cmp     dword [rax + SL_STATE], 0
    jne     .err
    mov     rcx, [rax + SL_PROMPT]
    mov     [rbp + CTX_BUF_PROMPT], rcx
.score_fixed:
%endif
    mov     edi, WE_FIELD
    cmp     r12d, W_SCORE_FIXED
    jb      .err
    lea     rbx, [rel w_rx]
    test    dword [rbx], ~WF_THINK
    jnz     .err
    cmp     qword [rbx + 8], 0          ; reserved
    jne     .err
    mov     edi, WE_SEGMENT
    mov     r15d, [rbx + 4]             ; n_segments
    test    r15d, r15d
    jz      .err
    cmp     r15d, W_MAX_SEGMENTS
    ja      .err
    mov     dword [rel w_nmarks], 0
    mov     r13d, W_SCORE_FIXED
    xor     r14d, r14d
    jmp     .seg
.score_run:
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .score_alone
    mov     rdi, r14                    ; slots: check it, start it in its
    cmp     dword [rel w_mode], 2       ; slot, back to the loop
    je      .score_chk_p
    call    rs_check
    jmp     .score_chk
.score_chk_p:
    call    rp_check
.score_chk:
    mov     edi, eax
    test    eax, eax
    jnz     .err
    mov     edi, [rel w_tag]
    mov     rsi, r14
    call    ws_dbegin
    jmp     .loop
.score_alone:
%endif
    mov     dword [rel w_stop], 0
    mov     dword [rel w_flags], 0
    mov     dword [rel w_exit], 0
    mov     rdi, r14
    cmp     dword [rel w_mode], 2
    je      .point_run
    call    run_score
    jmp     .score_ran
.point_run:
    call    run_point
.score_ran:
    test    eax, eax
    jz      .w_done
    mov     edi, eax
    jmp     .err                        ; request rejected

    ; ---- SPEC: {u32 flags, u32 max_tokens, u32 keep, u32 0, u64 0,
    ; u32 n_segments, u32 0}, then segments (run_spec) ----
.spec:
    mov     edi, WE_TYPE                ; one sequence: not with --slots
    cmp     dword [rel w_nslots], 1
    ja      .err
    mov     edi, WE_FIELD
    cmp     r12d, W_REQ_FIXED
    jb      .err
    lea     rbx, [rel w_rx]
    test    dword [rbx], ~(WF_RESET | WF_THINK | SF_PROMPT | SF_DRAFT)
    jnz     .err
    cmp     dword [rbx + 4], MAX_GEN_TOKENS
    ja      .err
    cmp     dword [rbx + 12], 0x3F800000 ; p_min: 0 <= p <= 1 (no NaN, no -0)
    ja      .err
    mov     rax, [rbx + 16]
    mov     ecx, [rbx + 28]
    or      rax, rcx
    jnz     .err
    mov     edi, WE_SEGMENT
    mov     r15d, [rbx + 24]            ; n_segments
    test    r15d, r15d
    jz      .err
    cmp     r15d, W_MAX_SEGMENTS
    ja      .err
    mov     dword [rel w_mode], 3
    mov     dword [rel w_nbias], 0
    mov     r13d, W_REQ_FIXED
    xor     r14d, r14d
    jmp     .seg
.spec_run:
    mov     dword [rel w_mode], 0
    mov     rdi, r14
    call    run_spec
    mov     edi, eax
    test    eax, eax
    jnz     .err
    mov     eax, [rel w_exit]
    test    eax, eax
    jz      .loop
    cmp     eax, 1
    je      _start.shutdown             ; stdin closed during the step
    mov     edi, WE_PROTOCOL
    jmp     .fatal

.err:                                   ; edi = code; request rejected
%if WS_ON
    mov     rax, [rel ws_prompt0]       ; slots: slot 0's prompt buffer back
    test    rax, rax
    jz      .err_send
    lea     rcx, [rel g_ctx]
    mov     [rcx + CTX_BUF_PROMPT], rax
.err_send:
%endif
    call    w_send_error
    jmp     .loop
.err_schema:                            ; the schema refused: its message
%if WS_ON
    mov     rax, [rel ws_prompt0]
    test    rax, rax
    jz      .err_schema_send
    lea     rcx, [rel g_ctx]
    mov     [rcx + CTX_BUF_PROMPT], rax
.err_schema_send:
%endif
    mov     edi, WE_SCHEMA
    mov     rsi, [rel w_gram_new]
    add     rsi, JG_ERR
    call    w_send_error_msg
    jmp     .loop
.eof:                                   ; stdin closed between frames
%if WS_ON
    call    ws_cancel_all               ; running slots end (DONE, cancelled)
%endif
    jmp     _start.shutdown
.fatal:                                 ; edi = code; cannot resync
    call    w_send_error
    mov     edi, EXIT_WORKER
    call    sys_exit_group

; ============================================================================
; void run_tokens(uint64 n_prompt in rdi)
; Runs prefill (from g_chat_pos) + streaming decode + optional KV-cache close
; ============================================================================
run_tokens:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret(8) = 64 -> 16B aligned

    mov     r12, rdi                    ; r12 = n_prompt
    lea     rbp, [rel g_ctx]

    ; --embed: the prompt ends with <|endoftext|>, whose final-norm vector
    ; is the embedding (Qwen3-Embedding's last-token pooling)
    cmp     qword [rel opt_embed], 0
    je      .embed_eos_done
    cmp     r12, [rel g_prompt_cap]
    jae     .embed_eos_done
    mov     rax, [rbp + CTX_BUF_PROMPT]
    mov     rcx, [rbp + CTX_EOS_2]
    mov     [rax + r12*4], ecx
    inc     r12
.embed_eos_done:

    ; Multi-turn KV-cache bounds check (chat mode only)
    cmp     dword [rel opt_chat], 0
    je      .ctx_room_ok
    mov     rax, [rel g_chat_pos]
    test    rax, rax
    jz      .ctx_room_ok
    lea     rcx, [rax + r12 + 64]
    cmp     rcx, [rbp + CTX_MAX_SEQ]
    jb      .ctx_room_ok
    mov     qword [rel g_chat_pos], 0
    mov     dword [rel w_flags], WD_CTX_RESET
    cmp     dword [rel opt_worker], 0
    jne     .ctx_room_ok
    mov     edi, 2
    lea     rsi, [rel msg_ctx_full]
    call    write_cstr
.ctx_room_ok:
    mov     rax, [rbp + CTX_MAX_SEQ]
    cmp     r12, rax
    jbe     .prompt_len_ok
    mov     r12, rax
.prompt_len_ok:

    ; Print PROMPT_TOKENS if requested
    cmp     dword [rel opt_print_toks], 0
    je      .do_prefill
    mov     edi, 2
    lea     rsi, [rel msg_ptoks]
    call    write_cstr
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    mov     rsi, r12
    call    write_tok_csv_stderr

    ; ========================================================================
    ; PREFILL PHASE
    ; ========================================================================
.do_prefill:
    call    sys_clock_ns
    mov     [rel tm_prefill_start], rax

    ; Optional: --dump-all-logits writes float32 logits for EVERY prompt position
    mov     qword [rel dump_all_fd], -1
    mov     rdi, [rel opt_dump_all]
    test    rdi, rdi
    jz      .prefill_init
    call    sys_openat_wr
    mov     [rel dump_all_fd], rax
.prefill_init:
    mov     edi, 1
    call    q8_prompt                   ; --fast-prompt: fast kernels while reading
    mov     r13, [rel g_chat_pos]       ; pos = g_chat_pos
    xor     ebx, ebx                    ; i = 0
    mov     r14, [rbp + CTX_BUF_PROMPT]
    cmp     qword [rel opt_embed], 0
    jne     .embed_run
    ; --dump-all-logits needs logits at every position: token by token
    cmp     qword [rel dump_all_fd], 0
    jge     .prefill_lp
    ; Batched prefill (chunks of g_prefill_batch tokens, bit-identical to the
    ; per-token path); logits of the last prompt token in CTX_BUF_LOGITS.
    ; Worker mode reads the prompt in slices of PREFILL_SLICE tokens with a
    ; cancel poll before each.
    cmp     dword [rel opt_worker], 0
    jne     .pf_slice
    mov     rdi, r14
    mov     rsi, r12
    mov     rdx, r13
    call    transformer_prefill
    mov     rbx, r12                    ; i = n_prompt
    add     r13, r12                    ; pos = g_chat_pos + n_prompt
    jmp     .prefill_done
.pf_slice:
    cmp     rbx, r12
    jae     .prefill_done
    call    w_poll_cancel
    test    eax, eax
    jnz     .rt_prefill_cancel
    mov     rsi, r12
    sub     rsi, rbx
    cmp     rsi, PREFILL_SLICE
    jbe     .pf_slice_n
    mov     esi, PREFILL_SLICE
.pf_slice_n:
    lea     rdi, [r14 + rbx*4]
    mov     rdx, r13
    push    rsi
    sub     rsp, 8
    call    transformer_prefill
    add     rsp, 8
    pop     rsi
    add     rbx, rsi
    add     r13, rsi
    jmp     .pf_slice
.prefill_lp:
    cmp     rbx, r12
    jae     .prefill_done
    cmp     dword [rel opt_worker], 0
    je      .prefill_tok
    call    w_poll_cancel
    test    eax, eax
    jnz     .rt_prefill_cancel
.prefill_tok:
    mov     edi, [r14 + rbx*4]          ; token_id
    mov     rsi, r13                    ; pos
    lea     rax, [rbx + 1]
    xor     edx, edx
    cmp     rax, r12
    sete    dl                          ; compute_logits = (i == n_prompt - 1)
    cmp     qword [rel dump_all_fd], 0
    jl      .pf_fwd
    mov     edx, 1                      ; dump-all: logits at every position
.pf_fwd:
    call    transformer_forward
    mov     rdi, [rel dump_all_fd]
    test    rdi, rdi
    js      .pf_next
    mov     rsi, [rbp + CTX_BUF_LOGITS]
    mov     rdx, [rbp + CTX_VOCAB_SIZE]
    shl     rdx, 2
    call    sys_write_all
.pf_next:
    inc     rbx
    inc     r13
    jmp     .prefill_lp

    ; --embed <path>: all but the last token through the prefill path, the
    ; last one stopping at the final RMSNorm; buf_x L2-normalised and
    ; written as dim float32 values; no generation
.embed_run:
    lea     rsi, [r12 - 1]
    test    rsi, rsi
    jz      .embed_last
    mov     rdi, r14
    mov     rdx, r13
    call    transformer_prefill
.embed_last:
    mov     edi, [r14 + r12*4 - 4]
    lea     rsi, [r13 + r12 - 1]
    mov     edx, 2
    call    transformer_forward
    mov     rsi, [rbp + CTX_BUF_X]
    mov     rdx, [rbp + CTX_DIM]
    xorps   xmm0, xmm0
    xor     ecx, ecx
.embed_ss:
    movss   xmm1, [rsi + rcx*4]
    mulss   xmm1, xmm1
    addss   xmm0, xmm1
    inc     rcx
    cmp     rcx, rdx
    jb      .embed_ss
    sqrtss  xmm0, xmm0
    xorps   xmm2, xmm2
    ucomiss xmm0, xmm2
    je      .embed_write
    mov     eax, 0x3f800000
    movd    xmm2, eax
    divss   xmm2, xmm0
    xor     ecx, ecx
.embed_scale:
    movss   xmm1, [rsi + rcx*4]
    mulss   xmm1, xmm2
    movss   [rsi + rcx*4], xmm1
    inc     rcx
    cmp     rcx, rdx
    jb      .embed_scale
.embed_write:
    mov     rdi, [rel opt_embed]
    call    sys_openat_wr
    test    rax, rax
    js      .embed_err
    mov     r15, rax
    mov     edi, r15d
    mov     rsi, [rbp + CTX_BUF_X]
    mov     rdx, [rbp + CTX_DIM]
    shl     rdx, 2
    call    sys_write_all
    mov     rdi, r15
    call    sys_close
    xor     edi, edi
    call    sys_exit_group
.embed_err:
    mov     edi, 2
    lea     rsi, [rel msg_embed_open]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.prefill_done:
    xor     edi, edi
    call    q8_prompt                   ; exact kernels for generating
    call    sys_clock_ns
    mov     [rel tm_prefill_end], rax

    ; Optional: dump raw float32 logits after prefill for exact verification
    mov     rdi, [rel opt_dump_logits]
    test    rdi, rdi
    jz      .sample_first
    call    sys_openat_wr
    test    rax, rax
    js      .sample_first
    mov     r15, rax                    ; dump fd
    mov     edi, r15d
    mov     rsi, [rbp + CTX_BUF_LOGITS]
    mov     rdx, [rbp + CTX_VOCAB_SIZE]
    shl     rdx, 2
    call    sys_write_all
    mov     rdi, r15
    call    sys_close

    ; Sample first generated token from prefill logits
.sample_first:
    call    pick_next_token
    mov     r14, rax                    ; r14 = next_tok

    ; ========================================================================
    ; DECODE PHASE
    ; ========================================================================
    call    sys_clock_ns
    mov     [rel tm_decode_start], rax

    mov     dword [rsp], 0              ; last_tok_unfed = 0
%if ARCH_GG
    mov     qword [rel go_state], 0     ; gpt-oss: a reply starts outside any message
%endif
    xor     r15d, r15d                  ; n_gen = 0
    mov     rbx, [rel opt_max_tok]
.decode_lp:
    cmp     r15, rbx
    jae     .stop_max
    ; Stop on EOS (<|im_end|> or <|endoftext|>)
    cmp     r14, [rbp + CTX_EOS_1]
    je      .stop_eos
    cmp     r14, [rbp + CTX_EOS_2]
    je      .stop_eos

    ; Record & stream token to stdout immediately (worker: TOKEN frame, then
    ; cancel poll)
    mov     rax, [rbp + CTX_BUF_GEN]
    mov     [rax + r15*4], r14d
    inc     r15

    mov     rdi, r14
    cmp     dword [rel opt_worker], 0
    jne     .emit_worker
%if ARCH_GG
    call    go_emit
%else
    call    tok_write_stdout
%endif
    jmp     .emitted
.emit_worker:
    cmp     dword [rel w_lp_on], 0
    je      .emit_tok
    call    w_emit_logprobs
    mov     rdi, r14
.emit_tok:
    call    w_emit_token
    test    eax, eax
    jnz     .decode_done_unfed          ; cancelled; w_stop already set
.emitted:

    ; Check if we reached max_tok or max_seq
    cmp     r15, rbx
    jae     .stop_max_unfed
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .stop_ctx

    ; Forward pass for generated token at position r13
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, 1                      ; compute_logits = 1
    call    transformer_forward
    inc     r13

    call    pick_next_token
    mov     r14, rax
    jmp     .decode_lp

.stop_max_unfed:
    mov     dword [rel w_stop], WS_MAX_TOKENS
    jmp     .decode_done_unfed
.stop_max:
    mov     dword [rel w_stop], WS_MAX_TOKENS
    jmp     .decode_done
.stop_eos:
    mov     dword [rel w_stop], WS_EOS
    jmp     .decode_done
.stop_ctx:
    mov     dword [rel w_stop], WS_CTX_FULL
    jmp     .decode_done
.decode_done_unfed:
    mov     dword [rsp], 1
.decode_done:
    mov     [rel w_next], r14           ; SPEC: the next token, not fed
    call    sys_clock_ns
    mov     [rel tm_decode_end], rax

    ; Trailing newline on stdout (not in worker mode)
    cmp     dword [rel opt_worker], 0
    jne     .nl_done
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
.nl_done:

    ; In --chat mode, close assistant turn in KV-cache with <|im_end|> + \n
    cmp     dword [rel opt_chat], 0
    je      .after_kv_close

    cmp     dword [rsp], 0
    je      .close_eot
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
    mov     rdi, r14
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13

.close_eot:
    cmp     dword [rel opt_raw], 0
    jne     .save_chat_pos
%if ARCH_GG
    cmp     qword [rel g_tok_tpl], 0    ; a llama / qwen2 GGUF file: its template's
    jne     .close_tpl                  ; end of an assistant turn
%endif
    lea     rax, [r13 + 2]
    cmp     rax, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
%ifdef QWEN35
    mov     edi, [rbp + CTX_TOK_IM_END]
%else
    mov     edi, TOK_IM_END
%endif
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13
%ifdef QWEN35
    mov     edi, [rbp + CTX_TOK_NL]
%else
    mov     edi, TOK_NL
%endif
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13
%if ARCH_GG
    jmp     .save_chat_pos
.close_tpl:
    lea     rdi, [rel w_close_toks]
    mov     esi, 16
    call    tok_tpl_close
    test    rax, rax                    ; TOK_TOO_LONG: not with the built-in
    jns     .close_n                    ; templates (arch.asm), whose ends fit in 16
    xor     eax, eax
.close_n:
    mov     [rel w_close_n], rax
    mov     qword [rel w_close_i], 0
.close_tpl_lp:
    mov     rax, [rel w_close_i]
    cmp     rax, [rel w_close_n]
    jae     .save_chat_pos
    lea     rcx, [r13 + 1]
    cmp     rcx, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
    lea     rcx, [rel w_close_toks]
    mov     edi, [rcx + rax*4]
    inc     rax
    mov     [rel w_close_i], rax
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13
    jmp     .close_tpl_lp
%endif
.save_chat_pos:
    mov     [rel g_chat_pos], r13
.after_kv_close:
    cmp     dword [rel opt_worker], 0
    jne     .rt_worker_ret

    ; Print GEN_TOKENS if requested
    cmp     dword [rel opt_print_toks], 0
    je      .print_stats
    mov     edi, 2
    lea     rsi, [rel msg_gtoks]
    call    write_cstr
    mov     rdi, [rbp + CTX_BUF_GEN]
    mov     rsi, r15
    call    write_tok_csv_stderr

    ; Print performance summary to stderr
.print_stats:
    ; Prefill stats
    mov     edi, 2
    lea     rsi, [rel msg_prefill]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r12
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_in]
    call    write_cstr

    mov     rax, [rel tm_prefill_end]
    sub     rax, [rel tm_prefill_start]
    test    rax, rax
    jnz     .pf_nz
    mov     rax, 1
.pf_nz:
    vcvtsi2sd xmm0, xmm0, rax           ; dt_ns
    vdivsd  xmm1, xmm0, [rel d_1e6]     ; ms
    vmovsd  [rel tm_tmp], xmm0
    mov     edi, 2
    vmovapd xmm0, xmm1
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_ms_open]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, r12
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vdivsd  xmm0, xmm0, [rel tm_tmp]    ; tok/s
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_tps_end]
    call    write_cstr

    ; Decode stats
    mov     edi, 2
    lea     rsi, [rel msg_decode]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r15
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_in]
    call    write_cstr

    mov     rax, [rel tm_decode_end]
    sub     rax, [rel tm_decode_start]
    test    rax, rax
    jnz     .dec_nz
    mov     rax, 1
.dec_nz:
    vcvtsi2sd xmm0, xmm0, rax           ; dt_ns
    vmovsd  [rel tm_tmp], xmm0
    vdivsd  xmm0, xmm0, [rel d_1e6]     ; ms
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_ms_open]
    call    write_cstr
    mov     rax, r15
    cmp     rax, 1
    jbe     .dec_cnt_ok
    dec     rax                         ; exact number of decode forward passes
.dec_cnt_ok:
    vcvtsi2sd xmm0, xmm0, rax
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vdivsd  xmm0, xmm0, [rel tm_tmp]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_tps_thr]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel opt_threads]
    call    write_u64
    mov     edi, 2                          ; ", kernel=<name>", as the ARM engine
    lea     rsi, [rel msg_kernel_lbl]
    call    write_cstr
    call    matmul_kernel_name
    mov     edi, 2
    mov     rsi, rax
    call    write_cstr

    cmp     dword [rel opt_chat], 0
    je      .stats_close_single
    mov     edi, 2
    lea     rsi, [rel msg_ctx_lbl]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r13
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_slash]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbp + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
    jmp     .rt_done

.stats_close_single:
    mov     edi, 2
    lea     rsi, [rel msg_close_nl]
    call    write_cstr

.rt_done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

    ; Worker mode: cancel (or EOF on stdin) during prefill. The KV cache holds
    ; a partial prompt, so it is discarded (g_chat_pos = 0).
.rt_prefill_cancel:
    xor     edi, edi
    call    q8_prompt
    call    sys_clock_ns
    mov     [rel tm_prefill_end], rax
    mov     [rel tm_decode_start], rax
    mov     [rel tm_decode_end], rax
    mov     r12, rbx                    ; prompt tokens processed
    xor     r15d, r15d
    xor     r13d, r13d
    mov     qword [rel g_chat_pos], 0
    or      dword [rel w_flags], WD_KV_DISCARDED
    ; fall through
.rt_worker_ret:
    mov     [rel w_n_prompt], r12
    mov     [rel w_n_gen], r15
    mov     [rel w_pos], r13
    jmp     .rt_done

; ----------------------------------------------------------------------------
; uint32 run_spec(uint64 n in rdi) -> 0, or an ERROR code (nothing sent). A
; SPEC frame (worker mode, one slot), its n tokens in CTX_BUF_PROMPT, the
; fixed part in w_rx. Greedy only. The ARM engine's run_spec (aarch64/main.s)
; step for step; see aarch64/DESIGN.md "Speculative decoding".
;   PROMPT (with RESET): the tokens are a prompt, read as run_tokens reads one.
;   target (no DRAFT): PROMPT starts a sequence of at most max_tokens tokens;
;     without PROMPT the tokens are drafts d1..dk after the pending token g,
;     read with g in one pass with logits at each (transformer_decode_batch,
;     every row the bytes of transformer_forward), and the target's own tokens
;     are emitted while the drafts agree with them, with run_tokens' stops.
;   DRAFT: without PROMPT back to KV position keep, the tokens fed; then
;     max_tokens (1..16) greedy tokens, each but the last fed, listed in SPECD.
; SPECD: {u32 stop (0: the sequence goes on), u32 tokens emitted / listed,
; u32 drafts accepted, u32 KV position, u32 pending token, u32 generated in
; the sequence, then the listed ids}.
; Frame: [rsp] saved opt_raw, [rsp + 8] ids listed, [rsp + 16] tokens read.
; ----------------------------------------------------------------------------
%ifdef QWEN35
%define SPEC_LIMIT CTX_SAMPLE_N
%else
%define SPEC_LIMIT CTX_VOCAB_SIZE
%endif
run_spec:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes + 24 + ret = 80
    mov     r12, rdi                    ; n
    lea     rbx, [rel w_rx]
    lea     rbp, [rel g_ctx]
    xor     eax, eax
    mov     [rel w_stop], eax
    mov     [rel w_flags], eax
    mov     [rel w_exit], eax
    mov     [rel w_lp_on], eax
    mov     [rel opt_temp], eax         ; greedy
    mov     [rel w_gram], rax           ; no grammar
    mov     [rel spec_nemit], rax
    mov     [rel spec_acc], rax
    mov     [rsp + 8], rax
%if ARCH_GG
    mov     eax, WE_TYPE                ; Granite 4.0-H: no speculative steps (the
    cmp     qword [rel g_gh_on], 0      ; Mamba-2 state cannot go back to a KV position)
    jne     .err
%endif
    test    dword [rbx], SF_PROMPT
    jz      .cont

    ; ---- a prompt ----
    mov     eax, WE_FIELD
    test    dword [rbx], WF_RESET       ; with RESET only
    jz      .err
    mov     eax, WE_EMPTY
    test    r12, r12
    jz      .err
    mov     eax, WE_PROMPT_LEN
    cmp     r12, [rbp + CTX_MAX_SEQ]
    ja      .err
    xor     eax, eax
    mov     [rel spec_on], rax
    mov     [rel g_chat_pos], rax
    mov     [rel opt_max_tok], rax      ; prefill and the first pick only
    mov     eax, [rel opt_raw]          ; nothing fed after it
    mov     [rsp], eax
    mov     dword [rel opt_raw], 1
    mov     rdi, r12
    call    run_tokens
    mov     eax, [rsp]
    mov     [rel opt_raw], eax
    mov     eax, [rel w_stop]           ; cancelled / EOF during the prompt
    cmp     eax, WS_MAX_TOKENS
    jne     .stopped
    mov     dword [rel w_stop], 0
    mov     r14, [rel w_next]
    mov     r13, [rel g_chat_pos]
    test    dword [rbx], SF_DRAFT
    jnz     .gen
    mov     eax, [rbx + 4]
    mov     [rel spec_max], rax
    mov     qword [rel spec_ngen], 0
    mov     rdi, r14
    mov     rsi, r13
    call    spec_emit
    test    eax, eax
    jnz     .stopped
    mov     [rel spec_pend], r14
    mov     qword [rel spec_on], 1
    ; SPECD's accepted field of a prompt: the drafts one pass can check (0:
    ; none; a recurrent state, or no batched path, which would make a pass
    ; cost a token each)
    xor     eax, eax
%if WS_ON
    call    spec_batch_ok
    test    rax, rax
    jz      .kmax
    mov     eax, W_SPEC_MAX - 1
.kmax:
%endif
    mov     [rel spec_acc], rax
    jmp     .reply

.cont:
    test    dword [rbx], SF_DRAFT
    jnz     .dcont

    ; ---- target: verify drafts d1..dk after the pending token g ----
    mov     eax, WE_FIELD
    cmp     qword [rel spec_on], 0
    je      .err
    mov     r13, [rel g_chat_pos]       ; pos (< max_seq)
    mov     r14, [rel spec_pend]        ; g
    mov     r15, r12                    ; k = min(n, 15, max_seq - 1 - pos)
    cmp     r15, W_SPEC_MAX - 1
    jbe     .k1
    mov     r15d, W_SPEC_MAX - 1
.k1:
    mov     rax, [rbp + CTX_MAX_SEQ]
    sub     rax, r13
    dec     rax
    cmp     r15, rax
    jbe     .k2
    mov     r15, rax
.k2:
%ifdef QWEN35
    xor     r15d, r15d                  ; recurrent state: no way back yet
%endif
    lea     rdi, [rel spec_tok]
    mov     [rdi], r14d
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    xor     ecx, ecx
.cp:
    cmp     rcx, r15
    jae     .cp_done
    mov     eax, [rsi + rcx*4]
    mov     [rdi + rcx*4 + 4], eax
    inc     rcx
    jmp     .cp
.cp_done:
    lea     rax, [r15 + 1]              ; tokens read: g, d1..dk
    mov     [rsp + 16], rax
%if WS_ON
    cmp     rax, 2
    jb      .one
    call    spec_batch_ok
    test    rax, rax
    jz      .one
    mov     rcx, [rsp + 16]             ; rows: positions, g_ctx's block table
    lea     rdi, [rel spec_rpos]
    lea     rsi, [rel spec_rkv]
    mov     rdx, [rbp + CTX_KV_TABLE]
    xor     r8d, r8d
.rows:
    lea     r9, [r13 + r8]
    mov     [rdi + r8*8], r9
    mov     [rsi + r8*8], rdx
    inc     r8
    cmp     r8, rcx
    jb      .rows
    lea     rdi, [rel spec_tok]
    lea     rsi, [rel spec_rpos]
    mov     rdx, rcx
    lea     rcx, [rel spec_rkv]
    mov     r8, rax                     ; logits rows
    call    transformer_decode_batch
    xor     r15d, r15d
.pick_rows:
    mov     rdi, [rbp + CTX_VOCAB_SIZE]
    shl     rdi, 2
    imul    rdi, r15
    add     rdi, [rel spec_lbuf]
    mov     rsi, [rbp + SPEC_LIMIT]
    call    argmax_f32
    lea     rcx, [rel spec_ids]
    mov     [rcx + r15*4], eax
    inc     r15
    cmp     r15, [rsp + 16]
    jb      .pick_rows
    jmp     .acc
%endif
.one:
    xor     r15d, r15d
.one_lp:
    lea     rax, [rel spec_tok]
    mov     edi, [rax + r15*4]
    lea     rsi, [r13 + r15]
    mov     edx, 1
    call    transformer_forward
    mov     rdi, [rbp + CTX_BUF_LOGITS]
    mov     rsi, [rbp + SPEC_LIMIT]
    call    argmax_f32
    lea     rcx, [rel spec_ids]
    mov     [rcx + r15*4], eax
    inc     r15
    cmp     r15, [rsp + 16]
    jb      .one_lp
.acc:
    ; generating alone would take ids[0]; then while the token it takes is
    ; the next draft, the logits after that draft are ids[i]
    mov     r14d, [rel spec_ids]
    mov     r15d, 1                     ; i
.acc_lp:
    mov     rdi, r14
    lea     rsi, [r13 + r15]
    call    spec_emit
    test    eax, eax
    jnz     .acc_stop
    cmp     r15, [rsp + 16]
    jae     .acc_end
    lea     rcx, [rel spec_tok]
    cmp     [rcx + r15*4], r14d
    jne     .acc_end
    lea     rcx, [rel spec_ids]
    mov     r14d, [rcx + r15*4]
    inc     r15
    jmp     .acc_lp
.acc_stop:
    add     r13, r15
    mov     [rel g_chat_pos], r13
    dec     r15
    mov     [rel spec_acc], r15
    jmp     .stopped
.acc_end:
    add     r13, r15
    mov     [rel g_chat_pos], r13
    dec     r15
    mov     [rel spec_acc], r15
    mov     [rel spec_pend], r14
    jmp     .reply

    ; ---- draft: back to keep, feed the tokens, then generate ----
.dcont:
    mov     eax, WE_EMPTY
    test    r12, r12
    jz      .err
    mov     eax, WE_FIELD
    mov     r13d, [rbx + 8]             ; keep
    cmp     r13, [rel g_chat_pos]
    ja      .err
%ifdef QWEN35
    jb      .err                        ; recurrent state: no way back yet
%endif
    mov     eax, WE_PROMPT_LEN
    lea     rcx, [r13 + r12]
    cmp     rcx, [rbp + CTX_MAX_SEQ]
    ja      .err
%ifndef QWEN35
    ; the tokens in prompt chunks, logits at the last one (catching up costs
    ; about a step)
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    mov     rsi, r12
    mov     rdx, r13
    call    transformer_prefill
    xor     edi, edi
    call    q8_prompt                   ; the generating kernels again
    add     r13, r12
    jmp     .fed
%endif
    xor     r15d, r15d
.feed:
    lea     rax, [r15 + 1]
    xor     edx, edx
    cmp     rax, r12
    sete    dl                          ; logits at the last one
    mov     rax, [rbp + CTX_BUF_PROMPT]
    mov     edi, [rax + r15*4]
    mov     rsi, r13
    call    transformer_forward
    inc     r13
    inc     r15
    cmp     r15, r12
    jb      .feed
.fed:
    mov     rdi, [rbp + CTX_BUF_LOGITS]
    mov     rsi, [rbp + SPEC_LIMIT]
    call    argmax_f32
    mov     r14, rax
.gen:
    mov     r12d, [rbx + 4]             ; tokens to list, 1..16
    cmp     r12, W_SPEC_MAX
    jbe     .g1
    mov     r12d, W_SPEC_MAX
.g1:
    test    r12, r12
    jnz     .g2
    mov     r12d, 1
.g2:
    xor     r15d, r15d
.gen_lp:
    ; r14: the next token, picked from the logits in CTX_BUF_LOGITS. With
    ; p_min, a token the draft gives a probability below it ends the list
    ; (llama.cpp's --draft-p-min): softmax in place.
    cmp     dword [rbx + 12], 0
    je      .gen_take
    mov     rdi, [rbp + CTX_BUF_LOGITS]
    mov     rsi, [rbp + SPEC_LIMIT]
    call    softmax_avx2
    mov     rax, [rbp + CTX_BUF_LOGITS]
    vmovss  xmm0, [rax + r14*4]
    vucomiss xmm0, [rbx + 12]
    jb      .gen_done
.gen_take:
    lea     rax, [rel spec_ids]
    mov     [rax + r15*4], r14d
    inc     r15
    cmp     r15, r12
    jae     .gen_done
    cmp     r14, [rbp + CTX_EOS_1]
    je      .gen_done
    cmp     r14, [rbp + CTX_EOS_2]
    je      .gen_done
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .gen_done
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, 1
    call    transformer_forward
    inc     r13
    mov     rdi, [rbp + CTX_BUF_LOGITS]
    mov     rsi, [rbp + SPEC_LIMIT]
    call    argmax_f32
    mov     r14, rax
    jmp     .gen_lp
.gen_done:
    mov     [rel g_chat_pos], r13
    mov     [rsp + 8], r15
    xor     r14d, r14d
    jmp     .reply

.stopped:                               ; eax = stop reason
    mov     qword [rel spec_on], 0
    mov     r13, [rel g_chat_pos]
    xor     r14d, r14d
    jmp     .send
.reply:
    xor     eax, eax
.send:
    lea     rdi, [rel w_tx]
    mov     [rdi + 8], eax
    mov     rax, [rel spec_nemit]
    mov     rcx, [rsp + 8]
    test    rcx, rcx
    cmovnz  rax, rcx
    mov     [rdi + 12], eax
    mov     rax, [rel spec_acc]
    mov     [rdi + 16], eax
    mov     [rdi + 20], r13d
    mov     [rdi + 24], r14d
    mov     rax, [rel spec_ngen]
    mov     [rdi + 28], eax
    lea     rsi, [rel spec_ids]
    xor     edx, edx
.ids:
    cmp     rdx, rcx
    jae     .ids_done
    mov     eax, [rsi + rdx*4]
    mov     [rdi + 32 + rdx*4], eax
    inc     rdx
    jmp     .ids
.ids_done:
    mov     edi, WT_SPECD
    lea     rsi, [rcx*4 + 24]
    call    w_send_tx
    xor     eax, eax
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.err:
    mov     qword [rel spec_on], 0
    jmp     .ret

; uint32 spec_emit(uint64 token in rdi, uint64 the position it would be fed
; at in rsi) -> 0, or the stop reason: run_tokens' checks around one generated
; token, in its order (max_tokens, EOS, TOKEN frame and cancel poll,
; max_tokens, context).
spec_emit:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + 8 + ret = 32
    mov     rbx, rdi
    mov     r12, rsi
    lea     rcx, [rel g_ctx]
    mov     eax, WS_MAX_TOKENS
    mov     rdx, [rel spec_ngen]
    cmp     rdx, [rel spec_max]
    jae     .r
    mov     eax, WS_EOS
    cmp     rbx, [rcx + CTX_EOS_1]
    je      .r
    cmp     rbx, [rcx + CTX_EOS_2]
    je      .r
    mov     rdi, rbx
    call    w_emit_token
    test    eax, eax
    jz      .sent
    mov     eax, [rel w_stop]           ; cancelled, EOF or another frame
    jmp     .r
.sent:
    inc     qword [rel spec_ngen]
    inc     qword [rel spec_nemit]
    mov     eax, WS_MAX_TOKENS
    mov     rdx, [rel spec_ngen]
    cmp     rdx, [rel spec_max]
    jae     .r
    lea     rcx, [rel g_ctx]
    mov     eax, WS_CTX_FULL
    cmp     r12, [rcx + CTX_MAX_SEQ]
    jae     .r
    xor     eax, eax
.r:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

%if WS_ON
; void *spec_batch_ok(void) -> the logits rows of a verify pass (W_SPEC_MAX
; rows, mapped at the first call), or 0 when it runs token by token: no
; batched buffers, --no-batch, or a Q4 LM head (transformer_decode_batch
; reads the LM head as Q8_0).
spec_batch_ok:
    sub     rsp, 8
    lea     rcx, [rel g_ctx]
    xor     eax, eax
%if ARCH_GG
    cmp     qword [rel g_gm_on], 0      ; Gemma 4: its prompt chunks keep no logits but the last
    jne     .r
    cmp     qword [rel g_gh_on], 0      ; Granite 4.0-H: no speculative steps
    jne     .r
%endif
    cmp     qword [rcx + CTX_BB_X], 0
    je      .r
    cmp     dword [rel g_prefill_batch], 1
    je      .r
    cmp     dword [rcx + CTX_Q4_EMBED], 0
    jne     .r
    mov     rax, [rel spec_lbuf]
    test    rax, rax
    jnz     .r
    mov     rdi, [rcx + CTX_VOCAB_SIZE]
    shl     rdi, 2
    imul    rdi, rdi, W_SPEC_MAX
    call    sys_mmap_anon
    test    rax, rax
    jns     .map_ok
    xor     eax, eax
    jmp     .r
.map_ok:
    mov     [rel spec_lbuf], rax
.r:
    add     rsp, 8
    ret
%endif

%if ARCH_GG
; ----------------------------------------------------------------------------
; go_emit(rdi token): a generated token to stdout. A gpt-oss chat reply (the
; harmony template, not --raw) is messages: <|channel|> NAME <|message|>
; TEXT <|end|> <|start|> assistant ...; only the text of the final channel
; is written, and with --think the other channels' text too, each between
; "<think>\n" and "\n</think>\n\n" (the shape a Qwen3 reply with thinking
; has). Control tokens are never written. Every other reply:
; tok_write_stdout. go_state: 0 outside a message, 1 after <|channel|> (its
; first token names the channel), 2 writing a message, 3 a message not
; written; go_fin: the channel is final (2: its name not seen yet). Ids from
; g_tpl_seq (arch.asm template 13). aarch64/main.s go_emit.
; ----------------------------------------------------------------------------
%define GO_SEQ (TPL_ITEMS * 16)         ; bytes of a g_tpl_seq sequence
go_emit:
    cmp     qword [rel g_tok_tpl], 13
    jne     tok_write_stdout
    cmp     dword [rel opt_raw], 0
    jne     tok_write_stdout
    push    rbx
    mov     rbx, rdi
    lea     rcx, [rel g_tpl_seq]
    cmp     rbx, [rcx + 4 * GO_SEQ + 8] ; <|channel|>
    je      .chan
    cmp     rbx, [rcx + 1 * GO_SEQ + 40] ; <|message|>
    je      .msg
    cmp     rbx, [rcx + 3 * GO_SEQ + 8] ; <|end|>
    je      .end
    cmp     rbx, [rcx + 1 * GO_SEQ + 8] ; <|start|>
    je      .end
    mov     rax, [rel go_state]
    cmp     rax, 1
    je      .name
    cmp     rax, 2
    jne     .ret
    mov     rdi, rbx
    call    tok_write_stdout
    jmp     .ret
.chan:
    mov     qword [rel go_state], 1
    mov     qword [rel go_fin], 2       ; 2: the name's first token not seen yet
    jmp     .ret
.name:                                  ; the channel's first token: "final"?
    cmp     qword [rel go_fin], 2
    jne     .ret
    lea     rax, [rel g_ctx]
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rbx*4]
    mov     r8d, [rcx + rbx*4 + 4]
    sub     r8, rdx
    xor     r9d, r9d
    cmp     r8, 5
    jne     .fin
    mov     rcx, [rax + CTX_TOK_BYTES_PTR]
    add     rcx, rdx
    cmp     dword [rcx], 0x616e6966     ; "fina"
    jne     .fin
    cmp     byte [rcx + 4], 'l'
    sete    r9b
.fin:
    mov     [rel go_fin], r9
    jmp     .ret
.msg:
    cmp     qword [rel go_state], 1
    jne     .ret
    mov     eax, 2
    cmp     qword [rel go_fin], 1
    je      .msg_set
    mov     eax, 3
    cmp     dword [rel opt_think], 0
    je      .msg_set
    mov     edi, 1                      ; --think: an analysis message, framed
    lea     rsi, [rel go_think_open]
    mov     edx, 8
    call    sys_write_all
    mov     eax, 2
.msg_set:
    mov     [rel go_state], rax
    jmp     .ret
.end:
    cmp     qword [rel go_state], 2
    jne     .end_set
    cmp     qword [rel go_fin], 1
    je      .end_set
    mov     edi, 1                      ; the end of a written analysis message
    lea     rsi, [rel go_think_close]
    mov     edx, 11
    call    sys_write_all
.end_set:
    mov     qword [rel go_state], 0
.ret:
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; int64 read_stdin_line(char *buf in rdi, uint64 max_len in rsi)
; Raw Linux SYS_read(0, ...) line reader. Returns len >= 0, or -1 on EOF.
; ----------------------------------------------------------------------------
read_stdin_line:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                     ; 3 pushes (24) + 16 + ret(8) = 48 -> 16B aligned
    mov     r12, rdi
    lea     r13, [rsi - 1]
    xor     ebx, ebx
.rd_lp:
    xor     edi, edi                    ; fd = 0 (stdin)
    mov     rsi, rsp
    mov     edx, 1
    mov     eax, SYS_read
    syscall
    cmp     rax, -4                     ; EINTR
    je      .rd_lp
    test    rax, rax
    jle     .rd_eof
    movzx   eax, byte [rsp]
    cmp     al, 10                      ; '\n'
    je      .rd_done
    cmp     al, 13                      ; '\r'
    je      .rd_lp
    cmp     rbx, r13
    jae     .rd_lp
    mov     [r12 + rbx], al
    inc     rbx
    jmp     .rd_lp
.rd_eof:
    test    rbx, rbx
    jnz     .rd_done
    mov     rax, -1
    jmp     .rd_ret
.rd_done:
    mov     byte [r12 + rbx], 0
    mov     rax, rbx
.rd_ret:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 pick_next_token(void) -> rax
; Greedy argmax when opt_temp <= 0.0f, else temperature + top-p sampling.
; ----------------------------------------------------------------------------
pick_next_token:
    lea     rax, [rel g_ctx]
    mov     ecx, [rel w_nbias]          ; worker requests with a logit bias
    test    ecx, ecx
    jz      .nobias
    mov     rsi, [rel w_bias_ptr]
    mov     rdi, [rax + CTX_BUF_LOGITS]
.bias:
    mov     edx, [rsi]
    vmovss  xmm0, [rdi + rdx*4]
    vaddss  xmm0, xmm0, [rsi + 4]
    vmovss  [rdi + rdx*4], xmm0
    add     rsi, 8
    dec     ecx
    jnz     .bias
.nobias:
    cmp     qword [rel w_gram], 0       ; a worker request with a grammar
    jne     pick_gram
    vmovss  xmm0, [rel opt_temp]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    ja      .sample
    mov     rdi, [rax + CTX_BUF_LOGITS]
%ifdef QWEN35
    mov     rsi, [rax + CTX_SAMPLE_N]   ; ids below the header's argmax_limit
%else
    mov     rsi, [rax + CTX_VOCAB_SIZE]
%endif
    jmp     argmax_f32
.sample:
    mov     rdi, [rax + CTX_BUF_LOGITS]
    mov     rsi, [rax + CTX_BUF_PROBS]
%ifdef QWEN35
    mov     rdx, [rax + CTX_SAMPLE_N]
%else
    mov     rdx, [rax + CTX_VOCAB_SIZE]
%endif
    vmovss  xmm1, [rel opt_topp]
    lea     rcx, [rel opt_rng]
    jmp     sample_top_p

; ----------------------------------------------------------------------------
; void write_tok_csv_stderr(const uint32 *toks, uint64 count)
; ----------------------------------------------------------------------------
write_tok_csv_stderr:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    xor     ebx, ebx
.lp:
    cmp     rbx, r13
    jae     .done
    test    rbx, rbx
    jz      .num
    mov     edi, 2
    lea     rsi, [rel msg_comma]
    mov     edx, 1
    call    sys_write_all
.num:
    mov     edi, 2
    mov     esi, [r12 + rbx*4]
    call    write_u64
    inc     rbx
    jmp     .lp
.done:
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int64 w_read_exact(void *buf in rdi, uint64 n in rsi) -> rax
; Reads exactly n bytes from fd 0 (retries short reads and EINTR).
; 0 = done, 1 = EOF/error before the first byte, 2 = EOF/error after it.
; ----------------------------------------------------------------------------
w_read_exact:
    mov     r8, rdi
    mov     r9, rsi
    xor     r10d, r10d                  ; got
.lp:
    cmp     r10, r9
    jae     .ok
    xor     edi, edi                    ; fd = 0 (stdin)
    lea     rsi, [r8 + r10]
    mov     rdx, r9
    sub     rdx, r10
    mov     eax, SYS_read
    syscall
    cmp     rax, -4                     ; EINTR
    je      .lp
    test    rax, rax
    jle     .eof
    add     r10, rax
    jmp     .lp
.eof:
    mov     eax, 1
    test    r10, r10
    jz      .ret
    mov     eax, 2                      ; some bytes were read
.ret:
    ret
.ok:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; void w_send_tx(uint32 type in edi, uint64 payload_len in rsi)
; Sends the frame whose payload the caller put at w_tx + 8. Exits on a write
; error (front end gone).
; ----------------------------------------------------------------------------
w_send_tx:
    sub     rsp, 8
    lea     rax, [rel w_tx]
    mov     [rax], esi
    shl     edi, 8
    or      edi, W_VERSION              ; u8 version, u8 type, u16 slot
    mov     ecx, [rel w_tag]
    shl     ecx, 16
    or      edi, ecx
    mov     [rax + 4], edi
    lea     rdx, [rsi + 8]
    mov     rsi, rax
    mov     edi, 1
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    add     rsp, 8
    ret

w_write_failed:
    mov     edi, EXIT_WORKER
    call    sys_exit_group

; ----------------------------------------------------------------------------
; pick_gram (the bias already added): the next token under the request's
; grammar (jgram.asm), as aarch64/main.s does it. Greedy without LOGPROBS:
; the model's own pick when the grammar allows it (the argmax of the masked
; logits is then the same id), else the mask; otherwise the mask first (the
; logits of refused ids -> -inf), then the usual pick. The token is fed to
; the grammar. rax = the token.
; ----------------------------------------------------------------------------
pick_gram:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, [rel w_gram]
    lea     r12, [rel g_ctx]
    xor     r14d, r14d                  ; sampling
    vmovss  xmm0, [rel opt_temp]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    seta    r14b
    mov     eax, [rel w_lp_on]
    or      eax, r14d
    jnz     .mask
    mov     rdi, [r12 + CTX_BUF_LOGITS]
    mov     rsi, [r12 + CTX_SCORE_N]
    call    argmax_f32
    mov     r13, rax
    mov     rdi, rbx
    mov     esi, r13d
    call    jg_check
    test    eax, eax
    jnz     .accept
.mask:
    call    jg_maskbuf
    mov     r15, rax
    mov     rdi, rbx
    mov     rsi, rax
    call    jg_mask
    mov     rdi, [r12 + CTX_BUF_LOGITS] ; refused ids: -inf
    mov     rsi, [r12 + CTX_SCORE_N]
    xor     ecx, ecx                    ; first id of the word
    vbroadcastss ymm0, [rel gram_ninf]
.w: cmp     rcx, rsi
    jae     .pick
    mov     rdx, [r15]
    add     r15, 8
    not     rdx
    cmp     rdx, -1                     ; 64 refused ids: 8 stores
    jne     .b
    lea     rax, [rcx + 64]
    cmp     rax, rsi
    ja      .b
    lea     rax, [rdi + rcx*4]
%assign i 0
%rep 8
    vmovups [rax + i], ymm0
%assign i i+32
%endrep
    jmp     .wn
.b: test    rdx, rdx
    jz      .wn
    bsf     rax, rdx
    add     rax, rcx
    cmp     rax, rsi
    jae     .wn
    mov     dword [rdi + rax*4], 0xFF800000
    lea     rax, [rdx - 1]
    and     rdx, rax
    jmp     .b
.wn:
    add     rcx, 64
    jmp     .w
.pick:
    mov     rdi, [r12 + CTX_BUF_LOGITS]
    test    r14d, r14d
    jnz     .sample
    mov     rsi, [r12 + CTX_SCORE_N]
    call    argmax_f32
    jmp     .picked
.sample:
    mov     rsi, [r12 + CTX_BUF_PROBS]
    mov     rdx, [r12 + CTX_SCORE_N]
    vmovss  xmm0, [rel opt_temp]
    vmovss  xmm1, [rel opt_topp]
    lea     rcx, [rel opt_rng]
    call    sample_top_p
.picked:
    mov     r13, rax
.accept:
    mov     rdi, rbx
    mov     esi, r13d
    call    jg_accept
    mov     rax, r13
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int64 w_gram_compile(edi = kind, rsi = schema text, rdx = length) -> rax = 0
; (w_gram_new = the grammar), -1 (the schema refused: its message at
; w_gram_new + JG_ERR) or -2 (no memory). The grammar lives in the request's
; slot's arena, made the first time; jgram.asm's vocabulary tables are made
; with the first grammar of the process.
; ----------------------------------------------------------------------------
w_gram_compile:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 88
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx
    lea     rcx, [rel g_ctx]            ; the vocabulary descriptor
    mov     rax, [rcx + CTX_TOK_OFFS_PTR]
    mov     [rsp], rax
    mov     rax, [rcx + CTX_TOK_BYTES_PTR]
    mov     [rsp + 8], rax
    mov     rax, [rcx + CTX_VOCAB_SIZE]
    mov     [rsp + 16], rax
    mov     rax, [rcx + CTX_SCORE_N]
    mov     [rsp + 24], rax
    mov     rax, [rcx + CTX_EOS_1]
    mov     [rsp + 32], rax
    mov     [rsp + 48], rax             ; no more excluded ids: eos1 again
    mov     [rsp + 56], rax
    mov     [rsp + 64], rax
    mov     [rsp + 72], rax
    mov     rax, [rcx + CTX_EOS_2]
    mov     [rsp + 40], rax
    mov     rdi, rsp
    call    jg_vocab
    test    rax, rax
    js      .nomem
    xor     ebx, ebx                    ; the slot's arena
%if WS_ON
    cmp     dword [rel w_nslots], 1
    jbe     .slot
    mov     ebx, [rel w_tag]
.slot:
%endif
    lea     rcx, [rel w_gram_arenas]
    mov     rax, [rcx + rbx*8]
    test    rax, rax
    jnz     .have
    call    jg_new
    test    rax, rax
    jz      .nomem
    lea     rcx, [rel w_gram_arenas]
    mov     [rcx + rbx*8], rax
.have:
    mov     [rel w_gram_new], rax
    mov     rdi, rax
    mov     esi, r12d
    mov     rdx, r13
    mov     rcx, r14
    call    jg_compile
    jmp     .ret
.nomem:
    mov     rax, -2
.ret:
    add     rsp, 88
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void w_send_error(uint32 code in edi): ERROR {u32 code, u32 len, msg}
; w_send_error_msg(edi = code, rsi = NUL-terminated message, cut to 239 bytes)
; ----------------------------------------------------------------------------
w_send_error:
    lea     rcx, [rel w_err_tab]
    mov     eax, edi
    mov     rsi, [rcx + rax*8]          ; message (code < table size)
w_send_error_msg:
    push    rbx
    lea     rax, [rel w_tx]
    mov     [rax + 8], edi
    mov     rbx, rsi
    mov     rdi, rbx
    call    str_len
    mov     ecx, 239                    ; what w_tx holds
    cmp     rax, rcx
    cmova   rax, rcx
    lea     rdx, [rel w_tx]
    mov     [rdx + 12], eax
    xor     ecx, ecx                    ; copy message after the code
.cp:
    cmp     rcx, rax
    jae     .send
    movzx   esi, byte [rbx + rcx]
    mov     [rdx + rcx + 16], sil
    inc     rcx
    jmp     .cp
.send:
    lea     rsi, [rax + 8]
    mov     edi, WT_ERROR
    call    w_send_tx
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 w_emit_token(uint64 token in rdi) -> rax = 1 to stop generation
; TOKEN frame {u32 id, u32 nbytes, bytes}, then w_poll_cancel.
; ----------------------------------------------------------------------------
w_emit_token:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes -> 16B aligned
    mov     rbx, rdi
    xor     r12d, r12d                  ; byte offset
    xor     r13d, r13d                  ; byte count
    lea     rax, [rel g_ctx]
    cmp     rbx, [rax + CTX_VOCAB_SIZE]
    jae     .hdr
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rbx*4]          ; start offset
    mov     esi, [rcx + rbx*4 + 4]      ; end offset
    cmp     esi, edx
    jbe     .hdr
    mov     r12d, edx
    sub     esi, edx
    mov     r13d, esi
.hdr:
    lea     rsi, [rel w_tx]
    lea     eax, [r13 + 8]
    mov     [rsi], eax
    mov     eax, [rel w_tag]
    shl     eax, 16
    or      eax, W_VERSION | (WT_TOKEN << 8)
    mov     [rsi + 4], eax
    mov     [rsi + 8], ebx
    mov     [rsi + 12], r13d
    mov     edi, 1
    mov     edx, 16
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    test    r13, r13
    jz      .poll
    lea     rax, [rel g_ctx]
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, r12
    mov     rdx, r13
    mov     edi, 1
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
.poll:
    xor     eax, eax
    cmp     dword [rel w_nslots], 1     ; slots: the scheduler reads stdin
    ja      .ret
    call    w_poll_cancel
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 w_poll_cancel(void) -> rax = 1 to stop generation
; Non-blocking check of stdin between tokens (ppoll, zero timeout). A CANCEL
; frame stops with WS_CANCELLED; EOF stops with WS_CANCELLED and w_exit = 1
; (shut down after DONE); any other frame stops with WS_ERROR and w_exit = 2
; (DONE, then ERROR WE_PROTOCOL, then exit). Frame: [rsp] timespec {0, 0},
; [rsp+16] struct pollfd {fd 0, POLLIN}.
; ----------------------------------------------------------------------------
w_poll_cancel:
    sub     rsp, 40                     ; 40 + ret(8) = 48 -> 16B aligned
    xor     eax, eax
    mov     [rsp], rax
    mov     [rsp + 8], rax
    mov     rax, 1 << 32                ; fd = 0, events = POLLIN, revents = 0
    mov     [rsp + 16], rax
    lea     rdi, [rsp + 16]
    mov     esi, 1
    mov     rdx, rsp
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_ppoll
    syscall
    test    rax, rax
    jle     .none                       ; nothing pending (or EINTR / error)
    lea     rdi, [rel w_rx_hdr]
    mov     esi, 8
    call    w_read_exact
    test    eax, eax
    jz      .got_hdr
    mov     dword [rel w_exit], 1       ; EOF: front end gone
    mov     eax, WS_CANCELLED
    jmp     .stop
.got_hdr:
    mov     rax, [rel w_rx_hdr]
    mov     ecx, [rel w_tag]
    shl     ecx, 16
    or      ecx, W_VERSION | (WT_CANCEL << 8)
    shl     rcx, 32
    cmp     rax, rcx                    ; len 0, version 1, CANCEL, this slot
    mov     eax, WS_CANCELLED
    je      .stop
    mov     dword [rel w_exit], 2
    mov     eax, WS_ERROR
.stop:
    mov     [rel w_stop], eax
    mov     eax, 1
    add     rsp, 40
    ret
.none:
    xor     eax, eax
    add     rsp, 40
    ret

; uint32 rs_check(uint64 n_tokens in rdi) -> eax = 0, or the WE_* code that
; refuses the SCORE in w_marks / the prompt buffer (sets rs_plen)
rs_check:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret(8) = 64 -> 16B aligned
    mov     r12, rdi
    lea     rbp, [rel g_ctx]
    mov     r14, [rbp + CTX_BUF_PROMPT]
    lea     r8, [rel w_marks]
    mov     r9d, [rel w_nmarks]

    ; ---- validation: GROUP (CAND+) (GROUP (CAND+))* ----
    mov     eax, WE_SEGMENT
    cmp     r9, 2
    jb      .ret
    cmp     dword [r8], SEG_GROUP
    jne     .ret
    mov     r10d, [r8 + 4]              ; prefix length
    mov     [rel rs_plen], r10
    xor     ebx, ebx
    xor     r11d, r11d                  ; prefix + the group's own tokens
.v:
    cmp     rbx, r9
    jae     .v_done
    mov     ecx, [r8 + rbx*8]           ; kind
    mov     esi, [r8 + rbx*8 + 4]       ; first token
    mov     rdx, r12                    ; end of its tokens
    lea     rdi, [rbx + 1]
    cmp     rdi, r9
    jae     .v_end
    mov     edx, [r8 + rbx*8 + 12]
.v_end:
    mov     r15, rdx
    sub     r15, rsi                    ; token count
    cmp     ecx, SEG_GROUP
    jne     .v_cand
    mov     eax, WE_SEGMENT
    cmp     rdi, r9                     ; a group needs a candidate
    jae     .ret
    cmp     dword [r8 + rbx*8 + 8], SEG_CAND
    jne     .ret
    lea     r11, [r10 + r15]
    test    r15, r15
    jnz     .v_group_ok
    test    rbx, rbx                    ; only the first group may add nothing
    jnz     .ret
.v_group_ok:
    mov     eax, WE_EMPTY
    test    r11, r11
    jz      .ret
    mov     eax, WE_PROMPT_LEN
    cmp     r11, [rbp + CTX_MAX_SEQ]
    ja      .ret
    jmp     .v_next
.v_cand:
    mov     eax, WE_EMPTY
    test    r15, r15
    jz      .ret
    mov     eax, WE_PROMPT_LEN          ; all but its last token are fed
    lea     rcx, [r11 + r15 - 1]
    cmp     rcx, [rbp + CTX_MAX_SEQ]
    ja      .ret
    mov     eax, WE_TOKEN               ; ids the engine can generate
    mov     rcx, [rbp + CTX_SCORE_N]
.v_tok:
    cmp     rsi, rdx
    jae     .v_next
    mov     edi, [r14 + rsi*4]
    cmp     rdi, rcx
    jae     .ret
    inc     rsi
    jmp     .v_tok
.v_next:
    inc     rbx
    jmp     .v
.v_done:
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

; uint32 rp_check(uint64 n_tokens in rdi) -> eax = 0, or the WE_* code that
; refuses the POINT in w_marks / the prompt buffer (sets rs_plen)
rp_check:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret(8) = 64 -> 16B aligned
    mov     r12, rdi
    lea     rbp, [rel g_ctx]
    mov     r14, [rbp + CTX_BUF_PROMPT]
    lea     r8, [rel w_marks]
    mov     r9d, [rel w_nmarks]

    mov     eax, WE_FIELD               ; a HIDDEN frame must fit
    mov     rcx, [rbp + CTX_DIM]
    lea     rcx, [rcx*4 + 16]
    cmp     rcx, W_MAX_PAYLOAD
    ja      .ret
    mov     eax, WE_SEGMENT
    cmp     r9, 2
    jb      .ret
    cmp     dword [r8], SEG_GROUP
    jne     .ret
    mov     r10d, [r8 + 4]              ; prefix length
    mov     [rel rs_plen], r10
    mov     eax, WE_PROMPT_LEN          ; the prefix leaves room for a token
    cmp     r10, [rbp + CTX_MAX_SEQ]
    jae     .ret
    xor     ebx, ebx
    mov     r11, r10                    ; token offset of the marker before
    mov     r13, r10                    ; token offset of the group
    mov     edx, SEG_MARK               ; kind of the marker before
.v:
    cmp     rbx, r9
    jae     .v_done
    mov     ecx, [r8 + rbx*8]           ; kind
    mov     esi, [r8 + rbx*8 + 4]       ; token offset
    mov     eax, WE_SEGMENT
    cmp     ecx, SEG_GROUP
    jne     .v_mark
    cmp     edx, SEG_MARK               ; the group before ended with a MARK
    jne     .ret
    cmp     rsi, r11                    ; and has no token after it
    jne     .ret
    mov     r13, rsi
    jmp     .v_next
.v_mark:
    cmp     rsi, r11                    ; a MARK reports a token of its own
    jbe     .ret
    mov     eax, WE_PROMPT_LEN          ; prefix + the group's tokens fit
    mov     rdi, rsi
    sub     rdi, r13
    add     rdi, r10
    cmp     rdi, [rbp + CTX_MAX_SEQ]
    ja      .ret
.v_next:
    mov     r11, rsi
    mov     edx, ecx
    inc     rbx
    jmp     .v
.v_done:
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

; ----------------------------------------------------------------------------
; uint64 run_score(uint64 n_tokens in rdi) -> eax = 0 (ran, DONE fields
; stored) or a WE_* code (nothing ran).
; SCORE: one forward pass per prompt token, no generation. The prompt buffer
; holds the shared prefix, then per group its own prompt tokens and its
; candidates' tokens; w_marks says where each starts. Per candidate the
; log-probabilities of its tokens are summed; a candidate of one token costs
; no pass of its own. Always starts at KV position 0 and leaves it there.
; Same arithmetic, in the same order, as aarch64/main.s.
; rbx = mark index, rbp = g_ctx, r12 = n_tokens, r13 = pos, r14 = prompt
; buffer, r15 = token index
; ----------------------------------------------------------------------------
run_score:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret(8) = 64 -> 16B aligned
    mov     r12, rdi
    lea     rbp, [rel g_ctx]
    mov     r14, [rbp + CTX_BUF_PROMPT]
    lea     r8, [rel w_marks]
    mov     r9d, [rel w_nmarks]

    mov     rdi, r12
    call    rs_check
    test    eax, eax
    jnz     .ret
.v_done:
%ifdef QWEN35
    ; DeltaNet layers: room for two copies of the recurrent state
    mov     rdi, [rbp + CTX_DN_ZERO_BYTES]
    test    rdi, rdi
    jz      .snap_ok
    cmp     qword [rel w_snap], 0
    jne     .snap_ok
    shl     rdi, 1
    call    sys_mmap_anon
    mov     rcx, rax
    mov     eax, WE_NOMEM
    test    rcx, rcx
    js      .ret
    mov     [rel w_snap], rcx
.snap_ok:
%endif
    call    sys_clock_ns
    mov     [rel tm_prefill_start], rax
    mov     [rel tm_prefill_end], rax
    mov     [rel tm_decode_start], rax
    mov     qword [rel w_n_prompt], 0
    mov     qword [rel w_n_gen], 0
    mov     dword [rel rs_gidx], -1

    ; ---- shared prefix; logits only if the first group adds nothing ----
    lea     r8, [rel w_marks]
    mov     eax, [r8 + 4]
    cmp     eax, [r8 + 12]
    sete    al
    movzx   eax, al
    mov     [rel rs_g0e], eax
    xor     r15d, r15d
.pfx:
    cmp     r15, [rel rs_plen]
    jae     .pfx_done
    mov     rax, [rel rs_plen]
    sub     rax, r15
    sub     rax, 1
    cmp     rax, 2
    jb      .pfx_one
    cmp     rax, PREFILL_SLICE
    jbe     .pfx_one_n
    mov     eax, PREFILL_SLICE
.pfx_one_n:
    lea     rdi, [r14 + r15*4]
    mov     rsi, rax
    mov     rdx, r15
    call    rs_chunk
    test    eax, eax
    jnz     .cancel
    add     r15, rdx
    jmp     .pfx
.pfx_one:
    lea     rax, [r15 + 1]
    xor     edx, edx
    cmp     rax, [rel rs_plen]
    sete    dl
    and     edx, [rel rs_g0e]
    mov     edi, [r14 + r15*4]
    mov     rsi, r15
    call    rs_forward
    test    eax, eax
    jnz     .cancel
    inc     r15
    jmp     .pfx
.pfx_done:
    call    sys_clock_ns
    mov     [rel tm_prefill_end], rax
    mov     [rel tm_decode_start], rax
    xor     edi, edi
    xor     esi, esi
    call    rs_state_copy

    xor     ebx, ebx
.m:
    cmp     ebx, [rel w_nmarks]
    jae     .finish_ok
    lea     r8, [rel w_marks]
    mov     ecx, [r8 + rbx*8]           ; kind
    mov     r15d, [r8 + rbx*8 + 4]      ; first token
    mov     rdx, r12
    lea     rax, [rbx + 1]
    cmp     eax, [rel w_nmarks]
    jae     .m_end
    mov     edx, [r8 + rbx*8 + 12]
.m_end:
    mov     [rel rs_end], rdx
    cmp     ecx, SEG_GROUP
    jne     .cand

    ; ---- group: back to the end of the prefix, then its own tokens ----
    inc     dword [rel rs_gidx]
    mov     dword [rel rs_cidx], 0
    cmp     dword [rel rs_gidx], 0
    je      .g_tok
    xor     edi, edi
    mov     esi, 1
    call    rs_state_copy
.g_tok:
    mov     r13, [rel rs_plen]
.g_lp:
    cmp     r15, [rel rs_end]
    jae     .g_done
    mov     rax, [rel rs_end]
    sub     rax, r15
    sub     rax, 1
    cmp     rax, 2
    jb      .g_one
    cmp     rax, PREFILL_SLICE
    jbe     .g_one_n
    mov     eax, PREFILL_SLICE
.g_one_n:
    lea     rdi, [r14 + r15*4]
    mov     rsi, rax
    mov     rdx, r13
    call    rs_chunk
    test    eax, eax
    jnz     .cancel
    add     r15, rdx
    add     r13, rdx
    jmp     .g_lp
.g_one:
    lea     rax, [r15 + 1]
    xor     edx, edx
    cmp     rax, [rel rs_end]
    sete    dl
    mov     edi, [r14 + r15*4]
    mov     rsi, r13
    call    rs_forward
    test    eax, eax
    jnz     .cancel
    inc     r15
    inc     r13
    jmp     .g_lp
.g_done:
    mov     [rel rs_gpos], r13
    call    rs_prep
    ; first token of every candidate of the group, from these logits
    lea     r15, [rbx + 1]
    mov     dword [rel rs_multi], 0     ; candidates of more than one token
.g_first:
    cmp     r15d, [rel w_nmarks]
    jae     .g_first_done
    lea     r8, [rel w_marks]
    cmp     dword [r8 + r15*8], SEG_CAND
    jne     .g_first_done
    mov     esi, [r8 + r15*8 + 4]
    mov     rdx, r12
    lea     rax, [r15 + 1]
    cmp     eax, [rel w_nmarks]
    jae     .g_first_end
    mov     edx, [r8 + r15*8 + 12]
.g_first_end:
    sub     rdx, rsi
    cmp     rdx, 1
    jbe     .g_first_one
    inc     dword [rel rs_multi]
.g_first_one:
    mov     edi, [r14 + rsi*4]
    call    rs_lp
    lea     rax, [rel w_lps]
    vmovsd  [rax + r15*8], xmm0
    inc     r15
    jmp     .g_first
.g_first_done:
    cmp     dword [rel rs_multi], 0
    je      .m_next
    mov     edi, 1
    xor     esi, esi
    call    rs_state_copy
    jmp     .m_next

    ; ---- candidate: its further tokens, one pass each ----
.cand:
    mov     rax, [rel rs_end]
    sub     rax, r15
    cmp     rax, 1
    jbe     .send
    mov     edi, 1
    mov     esi, 1
    call    rs_state_copy
    mov     r13, [rel rs_gpos]
.c_lp:
    lea     rax, [r15 + 1]
    cmp     rax, [rel rs_end]           ; the last token is not fed
    jae     .send
    mov     edi, [r14 + r15*4]
    mov     rsi, r13
    mov     edx, 1
    call    rs_forward
    test    eax, eax
    jnz     .cancel
    inc     r13
    call    rs_prep
    inc     r15
    mov     edi, [r14 + r15*4]
    call    rs_lp
    lea     rax, [rel w_lps]
    vmovsd  xmm1, [rax + rbx*8]
    vaddsd  xmm1, xmm1, xmm0
    vmovsd  [rax + rbx*8], xmm1
    jmp     .c_lp
.send:
    ; SCORED {u32 group, u32 candidate, u32 n_tokens, u32 first token, f64 log-probability}
    lea     r8, [rel w_marks]
    mov     esi, [r8 + rbx*8 + 4]
    lea     rcx, [rel w_tx]
    mov     eax, [rel rs_gidx]
    mov     [rcx + 8], eax
    mov     eax, [rel rs_cidx]
    mov     [rcx + 12], eax
    inc     dword [rel rs_cidx]
    mov     rax, [rel rs_end]
    sub     rax, rsi
    mov     [rcx + 16], eax
    mov     eax, [r14 + rsi*4]
    mov     [rcx + 20], eax
    lea     rax, [rel w_lps]
    mov     rax, [rax + rbx*8]
    mov     [rcx + 24], rax
    mov     edi, WT_SCORED
    mov     esi, 24
    call    w_send_tx
    inc     qword [rel w_n_gen]
.m_next:
    inc     rbx
    jmp     .m

.cancel:                                ; w_stop is set
    or      dword [rel w_flags], WD_KV_DISCARDED
    jmp     .finish
.finish_ok:
    mov     dword [rel w_stop], WS_SCORED
.finish:
    call    sys_clock_ns
    mov     [rel tm_decode_end], rax
    mov     qword [rel w_pos], 0
    mov     qword [rel g_chat_pos], 0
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


; ----------------------------------------------------------------------------
; uint64 run_point(uint64 n_tokens in rdi) -> eax = 0 (ran, DONE fields
; stored) or a WE_* code (nothing ran).
; POINT: the shared prefix once from KV position 0, then per GROUP its
; tokens after the prefix; after every token that a MARK follows, the
; final-norm hidden vector goes out in a HIDDEN frame. No LM head, no logits.
; Marks: GROUP (MARK+) (GROUP (MARK+))*; every MARK has at least one token
; since the marker before it, and a group's last token carries a MARK.
; Same checks and passes, in the same order, as aarch64/main.s.
; rbx = mark index, rbp = g_ctx, r12 = n_tokens, r13 = pos, r14 = prompt
; buffer, r15 = token index
; ----------------------------------------------------------------------------
run_point:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret(8) = 64 -> 16B aligned
    mov     r12, rdi
    lea     rbp, [rel g_ctx]
    mov     r14, [rbp + CTX_BUF_PROMPT]
    lea     r8, [rel w_marks]
    mov     r9d, [rel w_nmarks]

    mov     rdi, r12
    call    rp_check
    test    eax, eax
    jnz     .ret
.v_done:
    mov     eax, WE_SEGMENT
    cmp     edx, SEG_MARK
    jne     .ret
    cmp     r11, r12                    ; no token after the last MARK
    jne     .ret
%ifdef QWEN35
    ; DeltaNet layers: room for the copies of the recurrent state
    mov     rdi, [rbp + CTX_DN_ZERO_BYTES]
    test    rdi, rdi
    jz      .snap_ok
    cmp     qword [rel w_snap], 0
    jne     .snap_ok
    shl     rdi, 1
    call    sys_mmap_anon
    mov     rcx, rax
    mov     eax, WE_NOMEM
    test    rcx, rcx
    js      .ret
    mov     [rel w_snap], rcx
.snap_ok:
%endif
    call    sys_clock_ns
    mov     [rel tm_prefill_start], rax
    mov     [rel tm_prefill_end], rax
    mov     [rel tm_decode_start], rax
    mov     qword [rel w_n_prompt], 0
    mov     qword [rel w_n_gen], 0
    mov     dword [rel rs_gidx], -1

    xor     r15d, r15d                  ; ---- shared prefix ----
.pfx:
    cmp     r15, [rel rs_plen]
    jae     .pfx_done
    mov     rax, [rel rs_plen]
    sub     rax, r15
    sub     rax, 1
    cmp     rax, 2
    jb      .pfx_one
    cmp     rax, PREFILL_SLICE
    jbe     .pfx_one_n
    mov     eax, PREFILL_SLICE
.pfx_one_n:
    lea     rdi, [r14 + r15*4]
    mov     rsi, rax
    mov     rdx, r15
    call    rs_chunk
    test    eax, eax
    jnz     .cancel
    add     r15, rdx
    jmp     .pfx
.pfx_one:
    mov     edi, [r14 + r15*4]
    mov     rsi, r15
    xor     edx, edx
    call    rs_forward
    test    eax, eax
    jnz     .cancel
    inc     r15
    jmp     .pfx
.pfx_done:
    call    sys_clock_ns
    mov     [rel tm_prefill_end], rax
    mov     [rel tm_decode_start], rax
    xor     edi, edi
    xor     esi, esi
    call    rs_state_copy

    xor     ebx, ebx
.m:
    cmp     ebx, [rel w_nmarks]
    jae     .finish_ok
    lea     r8, [rel w_marks]
    mov     ecx, [r8 + rbx*8]           ; kind
    mov     eax, [r8 + rbx*8 + 4]       ; token offset
    mov     [rel rs_end], rax
    cmp     ecx, SEG_GROUP
    jne     .mark
    ; ---- group: back to the end of the prefix ----
    inc     dword [rel rs_gidx]
    mov     dword [rel rs_cidx], 0
    cmp     dword [rel rs_gidx], 0
    je      .g_first
    xor     edi, edi
    mov     esi, 1
    call    rs_state_copy
.g_first:
    mov     r13, [rel rs_plen]
    mov     r15, [rel rs_end]
    jmp     .m_next
    ; ---- mark: the tokens up to it; the last one through the final norm ----
.mark:
    cmp     r15, [rel rs_end]
    jae     .send
    mov     rax, [rel rs_end]
    sub     rax, r15
    sub     rax, 1
    cmp     rax, 2
    jb      .mark_one
    cmp     rax, PREFILL_SLICE
    jbe     .mark_one_n
    mov     eax, PREFILL_SLICE
.mark_one_n:
    lea     rdi, [r14 + r15*4]
    mov     rsi, rax
    mov     rdx, r13
    call    rs_chunk
    test    eax, eax
    jnz     .cancel
    add     r15, rdx
    add     r13, rdx
    jmp     .mark
.mark_one:
    lea     rax, [r15 + 1]
    xor     edx, edx
    cmp     rax, [rel rs_end]
    sete    dl
    shl     edx, 1
    mov     edi, [r14 + r15*4]
    mov     rsi, r13
    call    rs_forward
    test    eax, eax
    jnz     .cancel
    inc     r15
    inc     r13
    jmp     .mark
.send:
    ; HIDDEN {u32 group, u32 mark, u32 dim, u32 position, dim x f32}
    lea     rsi, [rel w_tx]
    mov     rcx, [rbp + CTX_DIM]
    lea     eax, [rcx*4 + 16]
    mov     [rsi], eax
    mov     eax, [rel w_tag]
    shl     eax, 16
    or      eax, W_VERSION | (WT_HIDDEN << 8)
    mov     [rsi + 4], eax
    mov     eax, [rel rs_gidx]
    mov     [rsi + 8], eax
    mov     eax, [rel rs_cidx]
    mov     [rsi + 12], eax
    inc     dword [rel rs_cidx]
    mov     [rsi + 16], ecx
    lea     rax, [r13 - 1]
    mov     [rsi + 20], eax
    mov     edi, 1
    mov     edx, 24
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    mov     edi, 1
    mov     rsi, [rbp + CTX_BUF_X]
    mov     rdx, [rbp + CTX_DIM]
    shl     rdx, 2
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    inc     qword [rel w_n_gen]
.m_next:
    inc     ebx
    jmp     .m

.cancel:                                ; w_stop is set
    or      dword [rel w_flags], WD_KV_DISCARDED
    jmp     .finish
.finish_ok:
    mov     dword [rel w_stop], WS_POINTED
.finish:
    call    sys_clock_ns
    mov     [rel tm_decode_end], rax
    mov     qword [rel w_pos], 0
    mov     qword [rel g_chat_pos], 0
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

; uint64 rs_forward(token in edi, pos in rsi, compute_logits in edx) -> eax = 1
; when a CANCEL (or the end of stdin) arrived instead; counts the pass.
; uint64 rs_chunk(tokens in rdi, n in rsi, pos in rdx) -> eax = 0 and rdx = n
; (fed through transformer_prefill: the batched prompt path, the same bytes
; as one token at a time), or eax = the cancel code (nothing fed)
rs_chunk:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret(8) = 32 -> 16B aligned
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    call    w_poll_cancel
    test    eax, eax
    jnz     .out
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    call    transformer_prefill
    add     [rel w_n_prompt], r12
    mov     rdx, r12
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

rs_forward:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret(8) = 32 -> 16B aligned
    mov     ebx, edi
    mov     r12, rsi
    mov     r13d, edx
    call    w_poll_cancel
    test    eax, eax
    jnz     .out
    mov     edi, ebx
    mov     rsi, r12
    mov     edx, r13d
    call    transformer_forward
    inc     qword [rel w_n_prompt]
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; void rs_prep(void): from the logits of the last pass, over the ids the
; engine can generate: rs_lmax = the largest logit, rs_logz = ln of its
; probability (softmax_avx2 on a copy in the probability buffer), so that
; ln p(t) = (logit[t] - rs_lmax) + rs_logz.
rs_prep:
    push    rbx                         ; 1 push + ret(8) = 16 -> 16B aligned
    lea     rbx, [rel g_ctx]
    mov     rsi, [rbx + CTX_BUF_LOGITS]
    mov     rdi, [rbx + CTX_BUF_PROBS]
    mov     rcx, [rbx + CTX_SCORE_N]
    cld
    rep movsd
    mov     rdi, [rbx + CTX_BUF_PROBS]
    mov     rsi, [rbx + CTX_SCORE_N]
    call    softmax_avx2
    mov     rdi, [rbx + CTX_BUF_LOGITS]
    mov     rsi, [rbx + CTX_SCORE_N]
    call    argmax_f32
    mov     rcx, [rbx + CTX_BUF_LOGITS]
    mov     edx, [rcx + rax*4]
    mov     [rel rs_lmax], edx
    mov     rcx, [rbx + CTX_BUF_PROBS]
    vmovss  xmm0, [rcx + rax*4]
    vcvtss2sd xmm0, xmm0, xmm0
    call    log_f64
    vmovsd  [rel rs_logz], xmm0
    pop     rbx
    ret

; double rs_lp(token in edi) -> xmm0 = ln p(token), after rs_prep.
; Clobbers only rax, rdi, xmm0, xmm1.
rs_lp:
    lea     rax, [rel g_ctx]
    mov     rax, [rax + CTX_BUF_LOGITS]
    mov     edi, edi
    vmovss  xmm0, [rax + rdi*4]
    vcvtss2sd xmm0, xmm0, xmm0
    vmovss  xmm1, [rel rs_lmax]
    vcvtss2sd xmm1, xmm1, xmm1
    vsubsd  xmm0, xmm0, xmm1
    vaddsd  xmm0, xmm0, [rel rs_logz]
    ret

; void w_emit_logprobs(token in rdi): LOGPROBS frame for the token about to be
; sent: {f64 ln p(token), u32 n, u32 0, n x {u32 id, u32 nbytes, f64 ln p,
; bytes}}, the n = top_n most likely ids in falling order (argmax_f32 with the
; ids already listed masked out, so ties go to the lower id). Over the ids the
; engine can generate, from the logits the token was picked from (after the
; bias, before the temperature). A token text over W_LP_BYTES bytes is sent
; as 0 bytes. Frame: [rsp] = top_n x {u32 id, u32 logit}.
w_emit_logprobs:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 168                    ; 6 pushes + 168 + ret(8) = 224 -> 16B aligned
    mov     r12, rdi
    lea     rbp, [rel g_ctx]
    lea     rbx, [rel w_lpb]
    call    rs_prep
    mov     edi, r12d
    call    rs_lp
    vmovsd  [rbx + 8], xmm0
    mov     r13d, [rel w_lp_on]
    dec     r13d                        ; top_n
    mov     [rbx + 16], r13d
    mov     dword [rbx + 20], 0
    mov     r14d, 24                    ; bytes in w_lpb
    xor     r15d, r15d
.top:
    cmp     r15, r13
    jae     .restore
    mov     rdi, [rbp + CTX_BUF_LOGITS]
    mov     rsi, [rbp + CTX_SCORE_N]
    call    argmax_f32
    mov     rcx, [rbp + CTX_BUF_LOGITS]
    mov     edx, [rcx + rax*4]
    mov     [rsp + r15*8], eax
    mov     [rsp + r15*8 + 4], edx
    lea     r8, [rbx + r14]             ; entry
    mov     [r8], eax
    mov     rcx, [rbp + CTX_TOK_OFFS_PTR]
    mov     esi, [rcx + rax*4]          ; text offset
    mov     ecx, [rcx + rax*4 + 4]
    xor     edx, edx                    ; text length
    cmp     ecx, esi
    jbe     .text
    mov     edx, ecx
    sub     edx, esi
    cmp     edx, W_LP_BYTES
    jbe     .text
    xor     edx, edx
.text:
    mov     [r8 + 4], edx
    add     rsi, [rbp + CTX_TOK_BYTES_PTR]
    lea     rdi, [r8 + 16]
    mov     ecx, edx
    cld
    rep movsb
    lea     r14, [r14 + rdx + 16]
    mov     edi, eax
    call    rs_lp                       ; keeps r8
    vmovsd  [r8 + 8], xmm0
    mov     eax, [rsp + r15*8]
    mov     rcx, [rbp + CTX_BUF_LOGITS]
    mov     dword [rcx + rax*4], 0xFF800000     ; -inf: not picked again
    inc     r15
    jmp     .top
.restore:
    mov     rcx, [rbp + CTX_BUF_LOGITS] ; put the logits back, last first
.restore_lp:
    test    r15, r15
    jz      .send
    dec     r15
    mov     eax, [rsp + r15*8]
    mov     edx, [rsp + r15*8 + 4]
    mov     [rcx + rax*4], edx
    jmp     .restore_lp
.send:
    lea     eax, [r14 - 8]
    mov     [rbx], eax
    mov     eax, [rel w_tag]
    shl     eax, 16
    or      eax, W_VERSION | (WT_LOGPROBS << 8)
    mov     [rbx + 4], eax
    mov     edi, 1
    mov     rsi, rbx
    mov     rdx, r14
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    add     rsp, 168
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void rs_state_copy(slot in edi, restore in esi): the DeltaNet state and conv
; history to (0) or from (1) copy `slot` of w_snap. Nothing to do for a model
; without DeltaNet layers: its only state is the KV cache, indexed by position.
rs_state_copy:
%ifdef QWEN35
    lea     rax, [rel g_ctx]
    mov     rcx, [rax + CTX_DN_ZERO_BYTES]  ; multiple of 64
    test    rcx, rcx
    jz      .out
    mov     rdx, [rax + CTX_BUF_DN_STATE]
    mov     eax, edi
    imul    rax, rcx
    add     rax, [rel w_snap]
    test    esi, esi
    jnz     .restore
    mov     rsi, rdx
    mov     rdi, rax
    jmp     .copy
.restore:
    mov     rsi, rax
    mov     rdi, rdx
.copy:
    shr     rcx, 3
    cld
    rep movsq
.out:
%endif
    ret

%if WS_ON
; ============================================================================
; Worker slots (--slots N, 2..16): N requests side by side. A slot is a
; request (its prompt buffer, positions, counts, DONE fields), its sampler
; state and its own KV block table; nothing else in g_ctx is per sequence
; between forward passes. Frames carry the slot in the header's reserved
; field. Every step (ws_step), each slot reading its prompt reads up to
; WS_PF tokens of it, then every generating slot advances one token, all of
; them in one transformer_decode_batch (each weight matrix read once). Every
; GENERATE starts at KV position 0, and nothing is fed after its last token.
; The slot's sampling state is put into the globals that pick_next_token
; and w_emit_logprobs read, around each call.
; ============================================================================

; void ws_init(void): w_nslots = the slots --slots asks for, or 1 where
; batched decode does not apply (Q4 weights, no batched buffers) or the
; slots' buffers cannot be mapped. Slot 0 is g_ctx's own KV cache and
; prompt buffer; slots 1.. get a block table, a prompt buffer and, as
; model_init does for g_ctx, KV blocks for the whole context (kv_reserve:
; address space, pages as positions are written).
ws_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret = 64
    lea     rbx, [rel g_ctx]
    mov     r12d, [rel opt_slots]
    cmp     r12d, 2
    jb      .out
    cmp     qword [rel g_gm_on], 0      ; Gemma 4: one sequence (gemma.inc)
    jne     .out
    cmp     qword [rel g_gh_on], 0      ; Granite 4.0-H: one sequence (one Mamba-2 state)
    jne     .out
    cmp     qword [rbx + CTX_BB_X], 0   ; batched buffers (transformer_forward_batch)
    je      .out
    mov     eax, [rbx + CTX_Q4_LAYERS]  ; the batched matmul is Q8_0 only (and the
    test    eax, eax                    ; Q6_K copies of fast mode, whose Q8_0 slots
    jz      .q8only                     ; make a Q4-free file per-layer: gguf.asm)
    cmp     eax, Q4C_PL
    jne     .out
    cmp     dword [rel g_gg_q4any], 0
    jne     .out
.q8only:
    cmp     dword [rbx + CTX_Q4_EMBED], 0
    jne     .out
    ; one mapping: n logits rows, then per slot 1.. a block table and a
    ; prompt buffer
    mov     r13, [rbx + CTX_VOCAB_SIZE]
    shl     r13, 2
    imul    r13, r12
    add     r13, 63
    and     r13, -64                    ; logits rows
    mov     r14, [rbx + CTX_KV_MAX_BLOCKS]
    shl     r14, 3
    add     r14, 63
    and     r14, -64                    ; block table
    mov     r15, [rel g_prompt_cap]
    lea     r15, [r14 + r15*4]          ; per slot
    lea     rdi, [r12 - 1]
    imul    rdi, r15
    add     rdi, r13
    call    sys_mmap_anon
    test    rax, rax
    js      .out
    mov     [rel ws_logits], rax
    lea     rbp, [rax + r13]            ; cursor
    lea     r8, [rel sl_tab]
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     [r8 + SL_KVTAB], rax
    mov     rax, [rbx + CTX_KV_NBLK]
    mov     [r8 + SL_KVNBLK], rax
    mov     rax, [rbx + CTX_BUF_PROMPT]
    mov     [r8 + SL_PROMPT], rax
    mov     [rel ws_prompt0], rax
    mov     r13d, 1                     ; slot
.slot:
    cmp     r13d, r12d
    jae     .slots_done
    mov     edi, r13d
    call    ws_slot_ptr
    mov     [rax + SL_KVTAB], rbp
    mov     qword [rax + SL_KVNBLK], 0
    lea     rcx, [rbp + r14]
    mov     [rax + SL_PROMPT], rcx
    add     rbp, r15
    mov     edi, r13d
    call    ws_kv_in
    mov     rdi, [rbx + CTX_MAX_SEQ]
    call    kv_reserve
    push    rax
    sub     rsp, 8
    mov     edi, r13d
    call    ws_slot_ptr
    mov     rcx, [rbx + CTX_KV_NBLK]
    mov     [rax + SL_KVNBLK], rcx
    xor     edi, edi
    call    ws_kv_in
    add     rsp, 8
    pop     rax
    test    rax, rax
    js      .slots_done                 ; no KV blocks: fewer slots
    inc     r13d
    jmp     .slot
.slots_done:
    cmp     r13d, 2
    jb      .out
    mov     [rel w_nslots], r13d
    lea     r8, [rel sl_tab]
    mov     rax, [rel opt_rng]
    xor     ecx, ecx
.st:
    mov     dword [r8 + SL_STATE], 0
    mov     [r8 + SL_RNG], rax
    add     r8, SL_SZ
    inc     ecx
    cmp     ecx, r13d
    jb      .st
.out:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; rax = &sl_tab[edi] (leaf; rcx)
ws_slot_ptr:
    mov     eax, edi
    imul    eax, eax, SL_SZ
    lea     rcx, [rel sl_tab]
    add     rax, rcx
    ret

; void ws_kv_in(edi slot): the slot's KV block table into g_ctx, where
; transformer_forward and transformer_forward_batch read it (leaf)
ws_kv_in:
    mov     eax, edi
    imul    eax, eax, SL_SZ
    lea     rcx, [rel sl_tab]
    add     rcx, rax
    lea     rdx, [rel g_ctx]
    mov     rax, [rcx + SL_KVTAB]
    mov     [rdx + CTX_KV_TABLE], rax
    mov     rax, [rcx + SL_KVNBLK]
    mov     [rdx + CTX_KV_NBLK], rax
    ret

; eax = 1 if stdin has a frame (or EOF) waiting (ppoll, zero timeout).
; Frame: [rsp] timespec {0, 0}, [rsp + 16] struct pollfd {fd 0, POLLIN}.
ws_pending:
    sub     rsp, 40
    xor     eax, eax
    mov     [rsp], rax
    mov     [rsp + 8], rax
    mov     rax, 1 << 32
    mov     [rsp + 16], rax
    lea     rdi, [rsp + 16]
    mov     esi, 1
    mov     rdx, rsp
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_ppoll
    syscall
    xor     ecx, ecx
    test    rax, rax
    setg    cl
    mov     eax, ecx
    add     rsp, 40
    ret

; void ws_begin(edi slot, rsi prompt tokens): the GENERATE in w_rx
; (validated, its prompt in the slot's buffer) becomes the slot's request.
ws_begin:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret = 32
    mov     r12d, edi
    mov     r13, rsi
    call    ws_slot_ptr
    mov     rbx, rax
    lea     r9, [rel w_rx]
    mov     eax, [r9 + 4]
    mov     [rbx + SL_MAXTOK], rax
    mov     eax, [r9 + 8]
    mov     [rbx + SL_TEMP], eax
    mov     eax, [r9 + 12]
    mov     [rbx + SL_TOPP], eax
    xor     eax, eax                    ; LOGPROBS: top_n + 1
    test    dword [r9], WF_LOGPROBS
    jz      .lp
    mov     eax, [r9 + 28]
    inc     eax
.lp:
    mov     [rbx + SL_LP], eax
    test    dword [r9], WF_SEED         ; reseed (0 -> 1, as --seed)
    jz      .seeded
    mov     rax, [r9 + 16]
    test    rax, rax
    jnz     .seed
    mov     eax, 1
.seed:
    mov     [rbx + SL_RNG], rax
.seeded:
    mov     ecx, [rel w_nbias]          ; the bias entries, out of w_rx
    mov     [rbx + SL_NBIAS], ecx
    mov     eax, r12d
    imul    eax, eax, WS_BIAS_SZ
    lea     rdi, [rel sl_bias]
    add     rdi, rax
    mov     rsi, [rel w_bias_ptr]
    cld
    rep movsq
    mov     rax, [rel w_gram_new]
    mov     [rbx + SL_GRAM], rax
    mov     [rbx + SL_NPROMPT], r13
    xor     eax, eax
    mov     [rbx + SL_DONEP], rax
    mov     [rbx + SL_POS], rax
    mov     [rbx + SL_NGEN], rax
    mov     [rbx + SL_HW], rax
    mov     [rbx + SL_FLAGS], eax
    call    sys_clock_ns
    mov     [rbx + SL_T0], rax
    mov     [rbx + SL_T1], rax
    mov     dword [rbx + SL_STATE], 1
    inc     dword [rel w_active]
    mov     rax, [rel ws_prompt0]       ; slot 0's prompt buffer back
    lea     rcx, [rel g_ctx]
    mov     [rcx + CTX_BUF_PROMPT], rax
    pop     r13
    pop     r12
    pop     rbx
    ret

; rax = the next token of slot edi from the logits in CTX_BUF_LOGITS, with
; the slot's sampling settings and generator
ws_pick:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + 8 + ret = 32
    mov     r12d, edi
    call    ws_slot_ptr
    mov     rbx, rax
    mov     eax, [rbx + SL_TEMP]
    mov     [rel opt_temp], eax
    mov     eax, [rbx + SL_TOPP]
    mov     [rel opt_topp], eax
    mov     rax, [rbx + SL_RNG]
    mov     [rel opt_rng], rax
    mov     eax, [rbx + SL_NBIAS]
    mov     [rel w_nbias], eax
    mov     eax, r12d
    imul    eax, eax, WS_BIAS_SZ
    lea     rcx, [rel sl_bias]
    add     rax, rcx
    mov     [rel w_bias_ptr], rax
    mov     rax, [rbx + SL_GRAM]
    mov     [rel w_gram], rax
    mov     eax, [rbx + SL_LP]
    mov     [rel w_lp_on], eax
    call    pick_next_token
    mov     qword [rel w_gram], 0
    mov     rcx, [rel opt_rng]
    mov     [rbx + SL_RNG], rcx
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; void ws_after(edi slot, rsi token just picked from CTX_BUF_LOGITS): what
; run_tokens does with a picked token: stop (max_tokens, EOS), or send it
; (LOGPROBS, TOKEN) and stop at max_tokens or a full context, or keep it to
; feed at the next step.
ws_after:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret = 32
    mov     r12d, edi
    mov     r13, rsi
    call    ws_slot_ptr
    mov     rbx, rax
    mov     [rel w_tag], r12d
    mov     [rbx + SL_TOK], r13
    mov     esi, WS_MAX_TOKENS
    mov     rax, [rbx + SL_NGEN]
    cmp     rax, [rbx + SL_MAXTOK]
    jae     .fin
    lea     rcx, [rel g_ctx]
    mov     esi, WS_EOS
    cmp     r13, [rcx + CTX_EOS_1]
    je      .fin
    cmp     r13, [rcx + CTX_EOS_2]
    je      .fin
    mov     eax, [rbx + SL_LP]
    mov     [rel w_lp_on], eax
    test    eax, eax
    jz      .tok
    mov     rdi, r13
    call    w_emit_logprobs
.tok:
    mov     rdi, r13
    call    w_emit_token
    inc     qword [rbx + SL_NGEN]
    mov     esi, WS_MAX_TOKENS
    mov     rax, [rbx + SL_NGEN]
    cmp     rax, [rbx + SL_MAXTOK]
    jae     .fin
    lea     rcx, [rel g_ctx]
    mov     esi, WS_CTX_FULL
    mov     rax, [rbx + SL_POS]
    cmp     rax, [rcx + CTX_MAX_SEQ]
    jae     .fin
    mov     dword [rbx + SL_STATE], 2
    jmp     .ret
.fin:
    mov     edi, r12d
    call    ws_finish
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; void ws_finish(edi slot, esi stop reason): DONE for the slot, the pages of
; the KV blocks it wrote given back (madvise MADV_DONTNEED: the next request
; reads zeros), the slot free.
ws_finish:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                      ; 4 pushes + 8 + ret = 48
    mov     r12d, edi
    mov     r13d, esi
    call    ws_slot_ptr
    mov     rbx, rax
    mov     [rel w_tag], r12d
    call    sys_clock_ns
    ; DONE: {u32 stop, flags, n_prompt, n_gen, u64 prefill_ns, decode_ns,
    ;        u32 ctx_pos, max_seq}
    lea     r9, [rel w_tx]
    mov     [r9 + 8], r13d
    mov     ecx, [rbx + SL_FLAGS]
    mov     [r9 + 12], ecx
    mov     rcx, [rbx + SL_DONEP]
    mov     [r9 + 16], ecx
    mov     rcx, [rbx + SL_NGEN]
    mov     [r9 + 20], ecx
    mov     rcx, [rbx + SL_T1]
    sub     rax, rcx
    mov     [r9 + 32], rax
    sub     rcx, [rbx + SL_T0]
    mov     [r9 + 24], rcx
    mov     rax, [rbx + SL_POS]
    test    dword [rbx + SL_FLAGS], WD_KV_DISCARDED
    jz      .pos
    xor     eax, eax                    ; cancelled during its prompt
.pos:
    mov     [r9 + 40], eax
    lea     rcx, [rel g_ctx]
    mov     rax, [rcx + CTX_MAX_SEQ]
    mov     [r9 + 44], eax
    mov     edi, WT_DONE
    mov     esi, 40
    call    w_send_tx
    mov     rsi, [rbx + SL_POS]         ; blocks written: the highest
    cmp     rsi, [rbx + SL_HW]          ; position a SCORE / POINT reached
    jae     .blocks
    mov     rsi, [rbx + SL_HW]
.blocks:
    add     rsi, KV_BLOCK_MASK
    shr     rsi, KV_BLOCK_SHIFT
    mov     rdi, [rbx + SL_KVTAB]
    xor     edx, edx
    call    kv_discard
    mov     dword [rbx + SL_STATE], 0
    dec     dword [rel w_active]
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; void ws_cancel(edi slot): CANCEL; during the prompt its KV cache is
; discarded (DONE flag bit 1, position 0), as in run_tokens. A free slot:
; nothing to do.
ws_cancel:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12d, edi
    call    ws_slot_ptr
    mov     rbx, rax
    mov     eax, [rbx + SL_STATE]
    test    eax, eax
    jz      .ret
    cmp     eax, 2
    je      .fin
    or      dword [rbx + SL_FLAGS], WD_KV_DISCARDED
    cmp     eax, 3                      ; SCORE / POINT: its prefix time stays
    je      .fin
    call    sys_clock_ns
    mov     [rbx + SL_T1], rax
.fin:
    mov     edi, r12d
    mov     esi, WS_CANCELLED
    call    ws_finish
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; void ws_cancel_all(void): stdin closed; every running slot ends
ws_cancel_all:
    push    rbx
    xor     ebx, ebx
.lp:
    cmp     ebx, [rel w_nslots]
    jae     .ret
    mov     edi, ebx
    call    ws_cancel
    inc     ebx
    jmp     .lp
.ret:
    pop     rbx
    ret

; void ws_dbegin(edi slot, rsi prompt tokens): the SCORE or POINT of w_mode
; and w_marks (checked; its tokens in the slot's prompt buffer) becomes the
; slot's request. Its first run is the shared prefix from KV position 0;
; that run's last pass gives logits when the first group of a SCORE adds no
; tokens (as run_score).
ws_dbegin:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret = 32
    mov     r12d, edi
    mov     r13, rsi
    call    ws_slot_ptr
    mov     rbx, rax
    mov     ecx, [rel w_nmarks]         ; the markers, out of w_marks (2 or more)
    mov     [rbx + SL_NMARKS], ecx
    mov     eax, r12d
    imul    eax, eax, WS_MARKS_SZ
    lea     rdi, [rel sl_marks]
    add     rdi, rax
    lea     rsi, [rel w_marks]
    cld
    rep movsq
    mov     eax, [rel w_mode]
    mov     [rbx + SL_MODE], eax
    lea     r8, [rel w_marks]
    mov     ecx, [r8 + 4]               ; prefix length
    mov     [rbx + SL_PFX], rcx
    mov     [rbx + SL_TEND], rcx
    xor     edx, edx
    mov     [rbx + SL_TI], rdx
    cmp     ecx, [r8 + 12]              ; SCORE whose first group adds nothing:
    sete    dl                          ; logits at the prefix's last pass
    cmp     eax, 1
    je      .out
    xor     edx, edx
.out:
    mov     [rbx + SL_OUT], edx
    mov     dword [rbx + SL_PHASE], WD_PFX
    mov     dword [rbx + SL_GIDX], -1
    xor     eax, eax
    mov     [rbx + SL_CIDX], eax
    mov     [rbx + SL_FLAGS], eax
    mov     [rbx + SL_MI], rax
    mov     [rbx + SL_GPOS], rax
    mov     [rbx + SL_DONEP], rax
    mov     [rbx + SL_POS], rax
    mov     [rbx + SL_NGEN], rax
    mov     [rbx + SL_HW], rax
    mov     [rbx + SL_NPROMPT], r13
    call    sys_clock_ns
    mov     [rbx + SL_T0], rax
    mov     [rbx + SL_T1], rax
    mov     dword [rbx + SL_STATE], 3
    inc     dword [rel w_active]
    mov     rax, [rel ws_prompt0]       ; slot 0's prompt buffer back
    lea     rcx, [rel g_ctx]
    mov     [rcx + CTX_BUF_PROMPT], rax
    pop     r13
    pop     r12
    pop     rbx
    ret

; eax = 1 when the run of slot edi (its KV table in g_ctx) is done, the
; output of its last pass in g_ctx; 0 after one chunk of it. As a slot's
; prompt in ws_step: the run's tokens but the last in chunks of up to WS_PF
; while there are two or more of them, the rest one pass each (SL_OUT at
; the last).
wd_feed:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes + ret = 48
    call    ws_slot_ptr
    mov     rbx, rax
    mov     r15, [rbx + SL_PROMPT]
.lp:
    mov     r12, [rbx + SL_TI]
    mov     r13, [rbx + SL_TEND]
    cmp     r12, r13
    jae     .done
    mov     r14, r13
    sub     r14, r12
    sub     r14, 1                      ; all but the last
    cmp     r14, 2
    jb      .one
    cmp     r14, WS_PF
    jbe     .chunk
    mov     r14d, WS_PF
.chunk:
    lea     rdi, [r15 + r12*4]
    mov     rsi, r14
    mov     rdx, [rbx + SL_POS]
    call    transformer_prefill
    add     [rbx + SL_TI], r14
    add     [rbx + SL_POS], r14
    add     [rbx + SL_DONEP], r14
    call    .hw
    xor     eax, eax
    jmp     .ret
.one:
    mov     edi, [r15 + r12*4]
    mov     rsi, [rbx + SL_POS]
    lea     rax, [r12 + 1]
    xor     edx, edx
    cmp     rax, r13
    jne     .one_out
    mov     edx, [rbx + SL_OUT]
.one_out:
    call    transformer_forward
    inc     qword [rbx + SL_TI]
    inc     qword [rbx + SL_POS]
    inc     qword [rbx + SL_DONEP]
    call    .hw
    jmp     .lp
.done:
    mov     eax, 1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.hw:                                    ; SL_HW = max(SL_HW, SL_POS) (local)
    mov     rax, [rbx + SL_POS]
    cmp     rax, [rbx + SL_HW]
    jbe     .hw_r
    mov     [rbx + SL_HW], rax
.hw_r:
    ret

; void wd_step(edi slot; its KV table in g_ctx): one step of a SCORE or
; POINT in a slot. A chunk of its run, or the rest of the run and then what
; the run's last pass is for, in run_score's and run_point's order and
; arithmetic, and the markers after it up to the next run (or DONE).
; rbx = slot entry, rbp = marker index, r12 = slot, r13 = its markers,
; r14 = its prompt buffer, r15 = its log-probabilities; [rsp] q8_prompt's
; state, [rsp + 8] token offset, [rsp + 16] end of the marker's tokens,
; [rsp + 24] kind / candidate index
wd_step:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes + 40 + ret = 96
    mov     r12d, edi
    call    ws_slot_ptr
    mov     rbx, rax
    mov     eax, r12d
    imul    eax, eax, WS_MARKS_SZ
    lea     r13, [rel sl_marks]
    add     r13, rax
    lea     r15, [rel sl_lps]
    add     r15, rax
    mov     r14, [rbx + SL_PROMPT]
    mov     [rel w_tag], r12d
    xor     edi, edi                    ; as run_score: single passes exact,
    call    q8_prompt                   ; chunks as transformer_prefill reads them
    mov     [rsp], eax
    mov     edi, r12d
    call    wd_feed
    test    eax, eax
    jz      .ret
    mov     rbp, [rbx + SL_MI]
    mov     eax, [rbx + SL_PHASE]
    cmp     eax, WD_GROUP
    je      .group
    cmp     eax, WD_CAND
    je      .cand
    cmp     eax, WD_MARK
    je      .mark
    call    sys_clock_ns                ; the prefix is read
    mov     [rbx + SL_T1], rax
    jmp     .enter

    ; ---- SCORE group read: every candidate's first token from its logits ----
.group:
    mov     rax, [rbx + SL_POS]
    mov     [rbx + SL_GPOS], rax
    call    rs_prep
    lea     rcx, [rbp + 1]
    mov     [rsp + 24], rcx
.g_lp:
    mov     rcx, [rsp + 24]
    cmp     ecx, [rbx + SL_NMARKS]
    jae     .g_done
    cmp     dword [r13 + rcx*8], SEG_CAND
    jne     .g_done
    mov     eax, [r13 + rcx*8 + 4]
    mov     edi, [r14 + rax*4]
    call    rs_lp
    mov     rcx, [rsp + 24]
    vmovsd  [r15 + rcx*8], xmm0
    inc     qword [rsp + 24]
    jmp     .g_lp
.g_done:
    inc     rbp
    jmp     .enter

    ; ---- SCORE candidate pass at token t: ln p of token t + 1 ----
.cand:
    call    rs_prep
    mov     rax, [rbx + SL_TI]
    mov     [rsp + 8], rax
    mov     edi, [r14 + rax*4]
    call    rs_lp
    vmovsd  xmm1, [r15 + rbp*8]
    vaddsd  xmm1, xmm1, xmm0
    vmovsd  [r15 + rbp*8], xmm1
    call    .end_of
    mov     rcx, [rsp + 8]
    inc     rcx
    cmp     rcx, rax
    jae     .c_last
    mov     [rbx + SL_TEND], rcx        ; the next token, one pass
    jmp     .ret
.c_last:
    call    .send_scored                ; its last token is not fed
    inc     rbp
    jmp     .enter

    ; ---- POINT: the vector at the token before the MARK ----
    ; HIDDEN {u32 group, u32 mark, u32 dim, u32 position, dim x f32}
.mark:
    lea     rsi, [rel w_tx]
    lea     r9, [rel g_ctx]
    mov     rcx, [r9 + CTX_DIM]
    lea     eax, [rcx*4 + 16]
    mov     [rsi], eax
    mov     eax, r12d
    shl     eax, 16
    or      eax, W_VERSION | (WT_HIDDEN << 8)
    mov     [rsi + 4], eax
    mov     eax, [rbx + SL_GIDX]
    mov     [rsi + 8], eax
    mov     eax, [rbx + SL_CIDX]
    mov     [rsi + 12], eax
    inc     dword [rbx + SL_CIDX]
    mov     [rsi + 16], ecx
    mov     rax, [rbx + SL_POS]
    dec     rax
    mov     [rsi + 20], eax
    mov     edi, 1
    mov     edx, 24
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    mov     edi, 1
    lea     r9, [rel g_ctx]
    mov     rsi, [r9 + CTX_BUF_X]
    mov     rdx, [r9 + CTX_DIM]
    shl     rdx, 2
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    inc     qword [rbx + SL_NGEN]
    inc     rbp

    ; ---- marker rbp: set up its run, or answer it from what is there ----
.enter:
    mov     [rbx + SL_MI], rbp
    cmp     ebp, [rbx + SL_NMARKS]
    jae     .end
    mov     ecx, [r13 + rbp*8]          ; kind
    mov     eax, [r13 + rbp*8 + 4]      ; token offset
    mov     [rsp + 24], rcx
    mov     [rsp + 8], rax
    call    .end_of
    mov     [rsp + 16], rax
    cmp     dword [rbx + SL_MODE], 2
    je      .enter_p
    cmp     dword [rsp + 24], SEG_GROUP
    jne     .enter_c
    inc     dword [rbx + SL_GIDX]       ; group: its own tokens after the
    mov     dword [rbx + SL_CIDX], 0    ; prefix, logits at the last
    mov     rax, [rbx + SL_PFX]
    mov     [rbx + SL_POS], rax
    mov     rax, [rsp + 8]
    mov     [rbx + SL_TI], rax
    mov     rcx, [rsp + 16]
    mov     [rbx + SL_TEND], rcx
    mov     dword [rbx + SL_OUT], 1
    mov     dword [rbx + SL_PHASE], WD_GROUP
    cmp     rax, rcx                    ; none (the first group only): the
    je      .group                      ; prefix's last pass gave them
    jmp     .ret
.enter_c:
    mov     rax, [rsp + 16]             ; candidate of one token: its score
    sub     rax, [rsp + 8]              ; is there already
    cmp     rax, 1
    ja      .c_more
    call    .send_scored
    inc     rbp
    jmp     .enter
.c_more:
    mov     rax, [rbx + SL_GPOS]        ; more: one pass per token but the
    mov     [rbx + SL_POS], rax         ; last, from the end of the group
    mov     rax, [rsp + 8]
    mov     [rbx + SL_TI], rax
    inc     rax
    mov     [rbx + SL_TEND], rax
    mov     dword [rbx + SL_OUT], 1
    mov     dword [rbx + SL_PHASE], WD_CAND
    jmp     .ret
.enter_p:
    cmp     dword [rsp + 24], SEG_GROUP
    jne     .p_mark
    inc     dword [rbx + SL_GIDX]       ; group: back to the end of the prefix
    mov     dword [rbx + SL_CIDX], 0
    mov     rax, [rbx + SL_PFX]
    mov     [rbx + SL_POS], rax
    mov     rax, [rsp + 8]
    mov     [rbx + SL_TI], rax
    inc     rbp
    jmp     .enter
.p_mark:
    mov     rax, [rsp + 8]              ; MARK: the tokens up to it, the
    mov     [rbx + SL_TEND], rax        ; last through the final norm
    mov     dword [rbx + SL_OUT], 2
    mov     dword [rbx + SL_PHASE], WD_MARK
    jmp     .ret

.end:                                   ; all answered: DONE, KV position 0
    mov     qword [rbx + SL_POS], 0
    mov     esi, WS_SCORED
    cmp     dword [rbx + SL_MODE], 2
    jne     .fin
    mov     esi, WS_POINTED
.fin:
    mov     edi, r12d
    call    ws_finish
.ret:
    mov     edi, [rsp]
    call    q8_prompt
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; rax = end of marker rbp's tokens: the next marker's offset, or the last
; token (local to wd_step; rcx)
.end_of:
    mov     rax, [rbx + SL_NPROMPT]
    lea     rcx, [rbp + 1]
    cmp     ecx, [rbx + SL_NMARKS]
    jae     .end_of_r
    mov     eax, [r13 + rcx*8 + 4]
.end_of_r:
    ret

; SCORED for candidate marker rbp (local to wd_step)
; {u32 group, u32 candidate, u32 n_tokens, u32 first token, f64 log-probability}
.send_scored:
    sub     rsp, 8
    call    .end_of
    mov     ecx, [r13 + rbp*8 + 4]      ; first token
    lea     r9, [rel w_tx]
    mov     edx, [rbx + SL_GIDX]
    mov     [r9 + 8], edx
    mov     edx, [rbx + SL_CIDX]
    mov     [r9 + 12], edx
    inc     dword [rbx + SL_CIDX]
    sub     rax, rcx
    mov     [r9 + 16], eax
    mov     edx, [r14 + rcx*4]
    mov     [r9 + 20], edx
    mov     rax, [r15 + rbp*8]
    mov     [r9 + 24], rax
    mov     edi, WT_SCORED
    mov     esi, 24
    call    w_send_tx
    inc     qword [rbx + SL_NGEN]
    add     rsp, 8
    ret

; void ws_step(void): every slot reading its prompt reads up to WS_PF tokens
; of it (a transformer_forward_batch chunk of all but its last token, or one
; token at a time with --no-batch); its last token goes through
; transformer_forward for logits, then the first token is picked. Then every
; generating slot advances one token: one alone through transformer_forward,
; two or more in one transformer_decode_batch.
; rbx = slot entry, rbp = g_ctx, r12 = slot, r13 = tokens left / rows,
; r14 = chunk / row, r15 = saved CTX_BUF_LOGITS
ws_step:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret = 64
    lea     rbp, [rel g_ctx]
    mov     edi, 1
    call    q8_prompt                   ; --fast-prompt: slots reading prompts
    xor     r12d, r12d
.pf:
    cmp     r12d, [rel w_nslots]
    jae     .dec
    mov     edi, r12d
    call    ws_slot_ptr
    mov     rbx, rax
    cmp     dword [rbx + SL_STATE], 3
    jne     .pf_gen
    mov     edi, r12d                   ; SCORE / POINT: one step of it
    call    ws_kv_in
    mov     edi, r12d
    call    wd_step
    xor     edi, edi
    call    ws_kv_in
    jmp     .pf_next
.pf_gen:
    cmp     dword [rbx + SL_STATE], 1
    jne     .pf_next
    mov     edi, r12d
    call    ws_kv_in
    mov     r13d, WS_PF
.pf_tok:
    mov     rax, [rbx + SL_NPROMPT]
    sub     rax, [rbx + SL_DONEP]       ; >= 1
    cmp     rax, 1
    je      .pf_last
    test    r13, r13
    jz      .pf_swap                    ; this step's share read
    lea     r14, [rax - 1]              ; all but the last prompt token
    cmp     r14, r13
    jbe     .pf_c
    mov     r14, r13
.pf_c:
    cmp     dword [rel g_prefill_batch], 1  ; --no-batch: one at a time
    je      .pf_one
    cmp     r14, 2
    jae     .pf_b
    call    transformer_q4kf_ok         ; q4kf: a lone token as a chunk too,
    test    eax, eax                    ; so the bytes do not depend on how
    jz      .pf_one                     ; the prompt was split
.pf_b:
    mov     rdi, [rbx + SL_PROMPT]
    mov     rax, [rbx + SL_DONEP]
    lea     rdi, [rdi + rax*4]
    mov     rsi, [rbx + SL_POS]
    mov     rdx, r14
    xor     ecx, ecx                    ; no logits
    call    transformer_forward_batch
    jmp     .pf_adv
.pf_one:
    mov     r14d, 1
    mov     rax, [rbx + SL_PROMPT]
    mov     rcx, [rbx + SL_DONEP]
    mov     edi, [rax + rcx*4]
    mov     rsi, [rbx + SL_POS]
    xor     edx, edx
    call    transformer_forward
.pf_adv:
    add     [rbx + SL_DONEP], r14
    add     [rbx + SL_POS], r14
    sub     r13, r14
    jmp     .pf_tok
.pf_last:
    mov     rax, [rbx + SL_PROMPT]
    mov     rcx, [rbx + SL_DONEP]
    mov     edi, [rax + rcx*4]
    mov     rsi, [rbx + SL_POS]
    mov     edx, 1                      ; logits at the last prompt token
    call    transformer_forward
    inc     qword [rbx + SL_DONEP]
    inc     qword [rbx + SL_POS]
    call    sys_clock_ns                ; prompt read: the first token
    mov     [rbx + SL_T1], rax
    mov     edi, r12d
    call    ws_pick
    mov     edi, r12d
    mov     rsi, rax
    call    ws_after
.pf_swap:
    xor     edi, edi
    call    ws_kv_in
.pf_next:
    inc     r12d
    jmp     .pf

.dec:
    xor     edi, edi
    call    q8_prompt                   ; generating slots: exact kernels
    xor     r12d, r12d
    xor     r13d, r13d                  ; rows
.dc:
    cmp     r12d, [rel w_nslots]
    jae     .dc_done
    mov     edi, r12d
    call    ws_slot_ptr
    cmp     dword [rax + SL_STATE], 2
    jne     .dc_next
    lea     rcx, [rel ws_rows]
    mov     [rcx + r13*8], r12
    lea     rcx, [rel ws_tok]
    mov     edx, [rax + SL_TOK]
    mov     [rcx + r13*4], edx
    lea     rcx, [rel ws_pos]
    mov     rdx, [rax + SL_POS]
    mov     [rcx + r13*8], rdx
    lea     rcx, [rel ws_kv]
    mov     rdx, [rax + SL_KVTAB]
    mov     [rcx + r13*8], rdx
    inc     r13
.dc_next:
    inc     r12d
    jmp     .dc
.dc_done:
    test    r13, r13
    jz      .ret
    cmp     r13, 1
    jne     .batch
    mov     r12, [rel ws_rows]          ; one: the single-sequence pass
    mov     edi, r12d
    call    ws_slot_ptr
    mov     rbx, rax
    mov     edi, r12d
    call    ws_kv_in
    mov     edi, [rbx + SL_TOK]
    mov     rsi, [rbx + SL_POS]
    mov     edx, 1
    call    transformer_forward
    inc     qword [rbx + SL_POS]
    mov     edi, r12d
    call    ws_pick
    mov     edi, r12d
    mov     rsi, rax
    call    ws_after
    xor     edi, edi
    call    ws_kv_in
    jmp     .ret
.batch:
    lea     rdi, [rel ws_tok]
    lea     rsi, [rel ws_pos]
    mov     rdx, r13
    lea     rcx, [rel ws_kv]
    mov     r8, [rel ws_logits]
    call    transformer_decode_batch
    mov     r15, [rbp + CTX_BUF_LOGITS]
    xor     r14d, r14d
.br:
    cmp     r14, r13
    jae     .br_done
    lea     rax, [rel ws_rows]
    mov     r12, [rax + r14*8]
    mov     edi, r12d
    call    ws_slot_ptr
    inc     qword [rax + SL_POS]
    mov     rax, [rbp + CTX_VOCAB_SIZE] ; its logits row
    shl     rax, 2
    imul    rax, r14
    add     rax, [rel ws_logits]
    mov     [rbp + CTX_BUF_LOGITS], rax
    mov     edi, r12d
    call    ws_pick
    mov     edi, r12d
    mov     rsi, rax
    call    ws_after
    inc     r14
    jmp     .br
.br_done:
    mov     [rbp + CTX_BUF_LOGITS], r15
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif


; ============================================================================
; The cpu line (docs/USAGE.md "The cpu line"), the ARM engine's grammar:
;   cpu: x86-64 · <maker> (fam <F> model <M>) · <features> · kernel <name> (<why>)
; <maker>: Intel, AMD, Hygon, else unknown; F and M as /proc/cpuinfo prints
; them (decimal, extended fields added). <features>: avx2 avx512 avx512vnni
; amx (CPUID with the OS state enabled), or none. <name>: matmul_kernel_name.
; <why>: features; forced (--kernel avx2|vnni); fallback: no avx512vnni
; (--kernel vnni on a CPU without it); build (no run-time choice). Startup
; only: nothing here runs per token.
; ============================================================================

; cl_cat(rdi = dst, rsi = NUL-terminated src) -> rax = dst past the copy.
cl_cat:
    mov     rax, rdi
.lp:
    mov     cl, [rsi]
    test    cl, cl
    jz      .done
    mov     [rax], cl
    inc     rax
    inc     rsi
    jmp     .lp
.done:
    ret

; cl_dec(rdi = dst, esi = value) -> rax = dst past its decimal digits.
cl_dec:
    mov     eax, esi
    mov     r8d, 10
    xor     ecx, ecx
.div:
    xor     edx, edx
    div     r8d
    add     dl, '0'
    push    rdx
    inc     ecx
    test    eax, eax
    jnz     .div
    mov     rax, rdi
.out:
    pop     rdx
    mov     [rax], dl
    inc     rax
    dec     ecx
    jnz     .out
    ret

; cpu_line(edi = fd): the line, in one write.
cpu_line:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15d, edi
    lea     rdi, [rel cl_buf]
    lea     rsi, [rel cl_s_head]
    call    cl_cat
    mov     r12, rax                    ; write position
    xor     eax, eax
    cpuid
    mov     r13d, eax                   ; highest leaf
    lea     rsi, [rel cl_s_unknown]
    cmp     ebx, 'Genu'
    jne     .not_intel
    cmp     edx, 'ineI'
    jne     .not_intel
    cmp     ecx, 'ntel'
    jne     .not_intel
    lea     rsi, [rel cl_s_intel]
    jmp     .maker
.not_intel:
    cmp     ebx, 'Auth'
    jne     .not_amd
    cmp     edx, 'enti'
    jne     .not_amd
    cmp     ecx, 'cAMD'
    jne     .not_amd
    lea     rsi, [rel cl_s_amd]
    jmp     .maker
.not_amd:
    cmp     ebx, 'Hygo'
    jne     .maker
    cmp     edx, 'nGen'
    jne     .maker
    cmp     ecx, 'uine'
    jne     .maker
    lea     rsi, [rel cl_s_hygon]
.maker:
    mov     rdi, r12
    call    cl_cat
    mov     rdi, rax
    lea     rsi, [rel cl_s_fam]
    call    cl_cat
    mov     r12, rax
    mov     eax, 1
    cpuid
    mov     r14d, ecx                   ; leaf 1 ecx: OSXSAVE
    mov     ebx, eax
    shr     ebx, 8
    and     ebx, 0xF                    ; family
    mov     ecx, eax
    shr     ecx, 4
    and     ecx, 0xF                    ; model
    mov     edx, eax
    shr     edx, 16
    and     edx, 0xF                    ; extended model
    shr     eax, 20
    and     eax, 0xFF                   ; extended family
    cmp     ebx, 0xF
    jne     .fam_ok
    add     ebx, eax
    shl     edx, 4
    add     ecx, edx
    jmp     .fm_done
.fam_ok:
    cmp     ebx, 6
    jne     .fm_done
    shl     edx, 4
    add     ecx, edx
.fm_done:
    push    rcx
    mov     rdi, r12
    mov     esi, ebx
    call    cl_dec
    mov     rdi, rax
    lea     rsi, [rel cl_s_model]
    call    cl_cat
    mov     rdi, rax
    pop     rsi
    call    cl_dec
    mov     rdi, rax
    lea     rsi, [rel cl_s_id2]
    call    cl_cat
    mov     r12, rax
    mov     rbx, rax                    ; start of the features
    ; features: leaf 7 and the OS state in XCR0
    cmp     r13d, 7
    jb      .feat_end
    test    r14d, 1 << 27               ; OSXSAVE
    jz      .feat_end
    xor     ecx, ecx
    xgetbv
    mov     r13d, eax                   ; XCR0 (low)
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    mov     r14d, ebx
    push    rcx
    push    rdx
    mov     eax, r13d
    and     eax, 6                      ; SSE, AVX state
    cmp     eax, 6
    jne     .feat_pop
    test    r14d, 1 << 5                ; AVX2
    jz      .f_512
    mov     rdi, r12
    lea     rsi, [rel cl_f_avx2]
    call    cl_cat
    mov     r12, rax
.f_512:
    mov     eax, r14d
    and     eax, 0xC0030000             ; AVX512F DQ BW VL
    cmp     eax, 0xC0030000
    jne     .f_amx
    mov     eax, r13d
    and     eax, 0xE6                   ; opmask, ZMM_Hi256, Hi16_ZMM state
    cmp     eax, 0xE6
    jne     .f_amx
    mov     rdi, r12
    lea     rsi, [rel cl_f_avx512]
    call    cl_cat
    mov     r12, rax
    test    dword [rsp + 8], 1 << 11    ; leaf 7 ecx: AVX512_VNNI
    jz      .f_amx
    mov     rdi, r12
    lea     rsi, [rel cl_f_vnni]
    call    cl_cat
    mov     r12, rax
.f_amx:
    mov     eax, [rsp]                  ; leaf 7 edx: AMX-TILE (24), AMX-INT8 (25)
    and     eax, 3 << 24
    cmp     eax, 3 << 24
    jne     .feat_pop
    mov     eax, r13d
    and     eax, 3 << 17                ; XTILECFG, XTILEDATA state
    cmp     eax, 3 << 17
    jne     .feat_pop
    mov     rdi, r12
    lea     rsi, [rel cl_f_amx]
    call    cl_cat
    mov     r12, rax
.feat_pop:
    add     rsp, 16
.feat_end:
    cmp     r12, rbx
    jne     .feat_trim
    mov     rdi, r12
    lea     rsi, [rel cl_f_none]
    call    cl_cat
    mov     r12, rax
.feat_trim:
    dec     r12                         ; the last feature's blank
    mov     rdi, r12
    lea     rsi, [rel cl_s_kernel]
    call    cl_cat
    mov     r12, rax
    call    matmul_kernel_name
    mov     r13d, edx                   ; 1: no run-time choice in this build
    mov     rdi, r12
    mov     rsi, rax
    call    cl_cat
    mov     r12, rax
    lea     rsi, [rel cl_w_build]
    test    r13d, r13d
    jnz     .why
    lea     rsi, [rel cl_w_features]
    mov     eax, [rel opt_isa_mode]
    test    eax, eax
    jz      .why
    lea     rsi, [rel cl_w_forced]
    cmp     eax, 2                      ; --kernel vnni: did it take?
    jne     .why
    call    matmul_kernel_name
    lea     rsi, [rel cl_w_forced]
    cmp     byte [rax], 'v'             ; vnni
    je      .why
    lea     rsi, [rel cl_w_novnni]
.why:
    mov     rdi, r12
    call    cl_cat
    mov     edi, r15d
    lea     rsi, [rel cl_buf]
    mov     rdx, rax
    sub     rdx, rsi
    call    sys_write_all
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
cl_s_head:      db "cpu: x86-64 ", 0xC2, 0xB7, " ", 0
cl_s_intel:     db "Intel", 0
cl_s_amd:       db "AMD", 0
cl_s_hygon:     db "Hygon", 0
cl_s_unknown:   db "unknown", 0
cl_s_fam:       db " (fam ", 0
cl_s_model:     db " model ", 0
cl_s_id2:       db ") ", 0xC2, 0xB7, " ", 0
cl_f_avx2:      db "avx2 ", 0
cl_f_avx512:    db "avx512 ", 0
cl_f_vnni:      db "avx512vnni ", 0
cl_f_amx:       db "amx ", 0
cl_f_none:      db "none ", 0
cl_s_kernel:    db " ", 0xC2, 0xB7, " kernel ", 0
cl_w_features:  db " (features)", 10, 0
cl_w_forced:    db " (forced)", 10, 0
cl_w_novnni:    db " (fallback: no avx512vnni)", 10, 0
cl_w_build:     db " (build)", 10, 0
align 8
d_1e6:          dq 1000000.0
d_1e9:          dq 1000000000.0
w_err_tab:
    dq      w_e0, w_e1, w_e2, w_e3, w_e4, w_e5, w_e6, w_e7, w_e8, w_e9, w_e10, w_e11, w_e12, w_e13
    dq      w_e14
w_temp_max:     dd 100.0                ; max temperature
gram_ninf:      dd 0xFF800000           ; -inf: refused ids (pick_gram)
w_one:          dd 1.0
w_e0:           db "ok", 0
w_e1:           db "bad frame header", 0
w_e2:           db "unsupported protocol version", 0
w_e3:           db "frame too large", 0
w_e4:           db "unknown frame type", 0
w_e5:           db "invalid request field", 0
w_e6:           db "malformed segment list", 0
w_e7:           db "token id out of range", 0
w_e8:           db "prompt too long", 0
w_e9:           db "empty prompt", 0
w_e10:          db "unexpected frame during generation", 0
w_e11:          db "truncated frame", 0
w_e12:          db "out of memory", 0
w_e13:          db "slot busy", 0
w_e14:          db "invalid schema", 0


flg_m:          db "-m", 0
flg_p:          db "-p", 0
flg_n:          db "-n", 0
flg_t:          db "-t", 0
flg_c:          db "-c", 0
flg_think:      db "--think", 0
flg_raw:        db "--raw", 0
flg_tokens:     db "--tokens", 0
flg_temp:       db "--temp", 0
flg_topp:       db "--topp", 0
flg_seed:       db "--seed", 0
flg_dump:       db "--dump-logits", 0
flg_embed:      db "--embed", 0
msg_embed_open: db "error: cannot open the --embed output file", 10, 0
flg_dump_all:   db "--dump-all-logits", 0
%ifdef QWEN35
flg_dump_exp:   db "--dump-experts", 0
%elif ARCH_GG
flg_dump_exp:   db "--dump-experts", 0
%endif
flg_ptoks:      db "--print-tokens", 0
flg_chat:       db "--chat", 0
flg_worker:     db "--worker", 0
flg_slots:      db "--slots", 0
flg_memshare:   db "--mem-share", 0
msg_memcap1:    db "[asm-llm] context: ", 0
msg_memcap2:    db " tokens, what the memory available holds of the KV cache (asked for ", 0
msg_memcap3:    db ")", 10, 0
flg_pretok:     db "--pretok", 0
flg_nopretok:   db "--no-pretok", 0
flg_nobatch:    db "--no-batch", 0
flg_kernel:     db "--kernel", 0
flg_cpuinfo:    db "--cpu-info", 0
msg_kernel_lbl: db ", kernel=", 0
kn_avx2:        db "avx2", 0
kn_vnni:        db "vnni", 0
kn_arm:         db "r1legacy", 0, "r1none", 0, "r2pf512", 0, "il16sdot", 0, "il8mmla", 0, "il4sdot", 0, 0
msg_err_kname:  db "error: unknown --kernel name; one of: r1legacy r1none r2pf512 il16sdot il8mmla il4sdot (ARM), avx2 vnni (x86)", 10, 0
flg_fast:       db "--fast", 0
flg_fastp:      db "--fast-prompt", 0
flg_fastn:      db "--fast-native", 0
flg_exact:      db "--exact", 0
flg_kv:         db "--kv", 0
kv_f16n:        db "f16", 0
kv_f32n:        db "f32", 0
kv_q8n:         db "q8", 0
flg_noq4kb:     db "--no-q4k-batch", 0
msg_err_fast:   db "error: --fast, --fast-prompt and --fast-native need AVX-512 VNNI (AVX512F, DQ, BW, VL and AVX512_VNNI) and no --kernel avx2", 10, 0
flg_nobatch_prompt: db "--no-batch-prompt", 0
flg_h:          db "-h", 0
flg_help:       db "--help", 0
flg_cpus:       db "--cpus", 0
flg_cg_root:    db "--cgroup-root", 0
flg_proc_cg:    db "--proc-cgroup", 0
flg_sysfs:      db "--sysfs-cpu", 0
flg_ptest:      db "--placement-test", 0

cmd_quit:       db "/quit", 0
cmd_exit_slash: db "/exit", 0
cmd_exit:       db "exit", 0
cmd_clear:      db "/clear", 0
cmd_new:        db "/new", 0
cmd_reset:      db "/reset", 0
cmd_think:      db "/think", 0
cmd_nothink:    db "/nothink", 0

def_prompt:     db "Hello!", 0
%if ARCH_GG
env_date:       db "TIE_DATE=", 0
go_think_open:  db "<think>", 10
go_think_close: db 10, "</think>", 10, 10
%endif
msg_nl:         db 10
msg_comma:      db ","
msg_slash:      db "/", 0
msg_ptoks:      db "PROMPT_TOKENS:", 0
msg_gtoks:      db "GEN_TOKENS:", 0
msg_prefill:    db "[asm-llm] prefill: ", 0
msg_decode:     db "[asm-llm] decode : ", 0
msg_in:         db " tok in ", 0
msg_ms_open:    db " ms (", 0
msg_tps_end:    db " tok/s)", 10, 0
msg_tps_thr:    db " tok/s, threads=", 0
msg_ctx_lbl:    db ") ctx=", 0
msg_close_nl:   db ")", 10, 0
msg_chat_help:  db "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)", 10, 0
msg_chat_prompt: db 10, "asm-llm> ", 0
msg_chat_cleared: db "[chat] history cleared (ctx=0/", 0
msg_ctx_full:   db "[chat] context full, resetting KV-cache", 10, 0
msg_think_on:   db "[mode] think=1", 10, 0
msg_think_off:  db "[mode] think=0", 10, 0
msg_err_option: db "error: unknown option: ", 0
msg_err_operand: db "error: unexpected argument: ", 0
msg_err_missing_value: db "error: missing value for ", 0
msg_err_model:  db "error: failed to load .asmbin model", 10, 0
msg_err_prompt: db "error: empty prompt", 10, 0
msg_err_prompt_long: db "error: prompt too long: its tokens do not fit in the prompt buffer (the larger of 8192 and -c)", 10, 0
%if AVX1
msg_err_cpu:    db "error: CPU lacks AVX, SSSE3 or SSE4.1 support", 10, 0
%else
msg_err_cpu:    db "error: CPU lacks AVX2, FMA or F16C support", 10, 0
%endif
msg_usage:
%if AVX1
    db "asm-llm (pure x86-64 AVX1 Qwen3-0.6B Q8_0, zero libc)", 10
%else
    db "asm-llm (pure x86-64 AVX2/FMA Qwen3-0.6B Q8_0, zero libc)", 10
%endif
    db "Usage: asm-llm -m <model.asmbin> [options]", 10
    db "  -m <path>            Path to .asmbin model (required)", 10
    db "  -p <prompt>          Prompt text (default: Hello!)", 10
    db "  -n <max_tokens>      Max generated tokens (default: 128)", 10
    db "  -t <threads>         Thread count (default: auto)", 10
    db "  -c <ctx_len>         Max context / KV cache length (default: 2048; auto: the model's),", 10
    db "                       lowered to what the memory available holds of the KV cache", 10
    db "  --chat               Interactive multi-turn chat (preserves KV-cache)", 10
    db "  --think              Enable Qwen3 <think> reasoning mode", 10
    db "  --raw                Do not wrap prompt in Qwen3 chat template", 10
    db "  --tokens <csv>       Pass exact comma-separated token IDs", 10
    db "  --temp <float>       Temperature (0.0 = greedy, default: 0.0)", 10
    db "  --topp <float>       Top-p threshold when temp > 0 (default: 0.95)", 10
    db "  --seed <uint>        PRNG seed for sampling (default: 42)", 10
    db "  --dump-logits <path> Dump float32 prefill logits to file", 10
    db "  --print-tokens       Print prompt & generated token IDs to stderr", 10
    db "  --exact              Exact arithmetic: the same bytes on every machine (default)", 10
    db "  --fast               Faster Q4_K prompts (8-bit blocks of 256), not exact", 10
    db "  --fast-prompt        The same as --fast", 10
    db "  --fast-native        --fast-prompt, and generating reads Q6_K rows as the file has them", 10
    db "  --kv f16|f32|q8      KV cache in 16- or 32-bit floats or 8-bit blocks (default: f16 with --fast, f32 with --exact)", 10
    db "  -h, --help           Show this help", 10, 0

section .bss
alignb 8
opt_model:        resq 1
opt_prompt:       resq 1
opt_max_tok:      resq 1
opt_threads:      resq 1
opt_ptest:        resq 1
opt_ctx_len:      resq 1
opt_tokens_csv:   resq 1
opt_dump_logits:  resq 1
opt_embed:        resq 1
opt_dump_all:     resq 1
dump_all_fd:      resq 1
opt_rng:          resq 1
g_chat_pos:       resq 1
%if ARCH_GG
w_close_n:        resq 1                ; --chat: tokens that end an assistant turn (tok_tpl_close)
w_close_i:        resq 1
w_close_toks:     resd 16
%endif
opt_temp:         resd 1
opt_topp:         resd 1
opt_think:        resd 1
%if ARCH_GG
alignb 8
go_state:         resq 1                ; go_emit
go_fin:           resq 1
%endif
opt_raw:          resd 1
opt_chat:         resd 1
opt_has_prompt:   resd 1
opt_print_toks:   resd 1
opt_worker:       resd 1
opt_isa_mode:     resd 1                  ; --kernel: 0 auto, 1 avx2, 2 vnni
opt_cpuinfo:      resd 1                  ; --cpu-info
cl_buf:           resb 256                ; cpu_line
opt_fast:         resd 1                  ; 0 --exact, 1 --fast, 2 --fast-prompt (FAST_DEFAULT)
opt_kv:           resd 1                  ; 0 default, 1 --kv f32, 2 --kv f16, 3 --kv q8
opt_slots:        resd 1
                  resd 1
opt_mem_share:    resq 1
w_nslots:         resd 1                ; worker slots (1 without --slots)
w_active:         resd 1                ; slots with a request
w_tag:            resd 1                ; slot in the header of every frame sent
alignb 8
tm_prefill_start: resq 1
tm_prefill_end:   resq 1
tm_decode_start:  resq 1
tm_decode_end:    resq 1
tm_tmp:           resq 1
w_n_prompt:       resq 1
w_n_gen:          resq 1
w_next:           resq 1                ; run_tokens: the token after the last one fed
spec_on:          resq 1                ; SPEC: a target sequence is running
spec_pend:        resq 1                ; its pending token (emitted, not fed)
spec_max:         resq 1                ; its max_tokens
spec_ngen:        resq 1                ; tokens it emitted
spec_nemit:       resq 1                ; tokens this step emitted
spec_acc:         resq 1                ; drafts this step accepted
spec_lbuf:        resq 1                ; logits rows of a verify pass
spec_rpos:        resq W_SPEC_MAX       ; positions of its rows
spec_rkv:         resq W_SPEC_MAX       ; their block tables
spec_tok:         resd W_SPEC_MAX       ; g, d1..dk
spec_ids:         resd W_SPEC_MAX       ; the pick after each
w_pos:            resq 1
w_stop:           resd 1
w_flags:          resd 1
w_exit:           resd 1
w_mode:           resd 1                ; 0 GENERATE, 1 SCORE, 2 POINT
w_nmarks:         resd 1
w_nbias:          resd 1
w_lp_on:          resd 1                ; 0, or top_n + 1 of the running GENERATE
alignb 8
w_gram:           resq 1                ; the grammar pick_next_token follows, or 0
w_gram_new:       resq 1                ; the grammar of the GENERATE being read
w_gram_arenas:    resq 16               ; each slot's grammar arena (jgram.asm), made at its first
rs_gidx:          resd 1
rs_cidx:          resd 1
rs_lmax:          resd 1
rs_g0e:           resd 1
rs_multi:         resd 1
alignb 8
w_bias_ptr:       resq 1
w_lpb:            resb 8192             ; LOGPROBS frame
w_snap:           resq 1                ; 2 x CTX_DN_ZERO_BYTES, mapped at the first SCORE
rs_plen:          resq 1
rs_end:           resq 1
rs_gpos:          resq 1
rs_logz:          resq 1
w_marks:          resb W_MAX_MARKS * 8  ; {u32 kind, u32 token offset}
w_lps:            resb W_MAX_MARKS * 8  ; f64 log-probability per CAND mark
alignb 16
w_rx_hdr:         resb 16
w_tx:             resb 256
w_rx:             resb W_MAX_REQUEST
w_text:           resb W_MAX_REQUEST + 16
g_line_buf:       resb 4096
%if WS_ON
alignb 8
ws_prompt0:       resq 1                ; slot 0's prompt buffer (g_ctx's)
ws_logits:        resq 1                ; logits rows of a batched step
ws_rows:          resq WS_MAX           ; batched step: slot of each row
ws_pos:           resq WS_MAX           ; ... position of each row
ws_kv:            resq WS_MAX           ; ... KV block table of each row
ws_tok:           resd WS_MAX           ; ... token of each row
sl_tab:           resb WS_MAX * SL_SZ
sl_bias:          resb WS_MAX * WS_BIAS_SZ
sl_marks:         resb WS_MAX * WS_MARKS_SZ ; a SCORE's or POINT's w_marks, per slot
sl_lps:           resb WS_MAX * WS_MARKS_SZ ; its w_lps
%endif

section .bss
alignb 4
g_q6mode:         resd 1                  ; 1: --fast-native (transformer.asm model_init)
