; ============================================================================
; gguf.asm -- GGUF files (container version 3) for the x86-64 engine.
;
; model_init maps the file it is given; when the file starts with "GGUF" it
; calls gguf_load, which builds the .asmbin of the same model in anonymous
; memory, byte for byte the file `scripts/gguf_to_asmbin.py --widen` writes,
; and model_init carries on with that image as if it were the mapped file.
; Everything after this point (checks, pointers, kernels) is the .asmbin path.
;
;   gg_parse    header (another version than 3 is "not a model file"),
;               metadata key / value table, tensor table: the keys, checks,
;               known chat templates and messages of aarch64/gguf.s
;   gg_header   the .asmbin header of the model; dimensions model_check
;               refuses (or a file for the other build) give an image of the
;               header alone, which model_init then refuses with its own line
;   gg_walk     the layout of scripts/gguf_to_asmbin.py, twice: once to check
;               every tensor (type, shape, place in the file) and size the
;               image, once to write it: the tokenizer tables built from
;               tokenizer.ggml.tokens / token_type / merges, the matrices in
;               the engine's row layouts, the norm vectors
;
; A Qwen3 file with output.weight (an untied LM head, Qwen3-8B and larger),
; default build only: the .asmbin of an untied model, output.weight as Q8_0
; rows after the final norm (gg_walk_lm), its offset at header offset 112 and
; the tied flag clear; with Q4_K groups, version 4 (the mask at 120).
;
; A Llama 3.x (llama) or Qwen2 / Qwen2.5 (qwen2) file, default build only:
; the Qwen3 image of the model (no QK-norm vectors: zeros in their places),
; then past its end what the .asmbin format has no place for: q / k / v
; biases, rope_freqs.weight, output.weight (an untied LM head), the
; whole-token hash of llama-bpe; the chat template's special tokens found by
; text (gg_tpl_compile). gg_publish hands their addresses to arch.asm. The
; keys, checks and lines of aarch64/gguf.s.
;
; Matrix types: Q8_0 and Q4_K are moved (no arithmetic); Q6_K, Q3_K, Q5_K,
; Q2_K, F32, F16 and BF16 become Q8_0 by the rules of aarch64/gguf.s. A
; projection group (q|k|v, o, gate|up, down) that is Q4_K in some layers
; only (a Q4_K_M file's attn_v and ffn_down) gets the Q8_0 slot in every
; layer: Q4_K rows from its start in the layers where all the group's
; tensors are Q4_K, the file's Q6_K rows where all are Q6_K, Q8_0 in the
; others (their Q4_K tensors through float32 as Q5_K does), and a word at
; the end of each layer says which
; (HDR_FLAG_Q4_PL; the ARM64 engine keeps every tensor's type per layer); in a Qwen3.5 file every matrix
; is Q8_0 (the x86 Qwen3.5 build has no Q4 kernels). Integer steps and single
; correctly rounded float operations only, no FMA, software fp16: the bytes
; of the Python reference on any x86-64 CPU.
;
; Every length and offset read from the file is checked against the file
; size before it is used. A failure anywhere unwinds to gguf_load (gg_fail)
; with one "error: ...\n" line; memory taken so far is given back.
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern sys_mmap_anon
extern sys_munmap
%if ARCH_GG
extern arch_tpls
extern g_arch_flags
extern g_arch_bias
extern g_arch_ropeff
extern g_arch_lm
extern g_tok_whole
extern g_tok_tpl
extern g_tpl_seq
extern g_spm
extern g_tok_num3
extern g_tok_gpt2
extern g_tok_gpt4o
extern g_bpe_bos
extern g_arch_rot
extern g_arch_af
extern g_arch_ys
extern g_arch_yoctx
extern g_arch_emb
extern g_arch_attsc
extern g_arch_logit
extern g_gm_on
extern g_gm_lt
extern g_gm_hdg
extern g_gm_kvg
extern g_gm_win
extern g_gm_softcap
extern g_gm_thetag
extern g_gm_ropeff
extern g_gm_emb
extern g_gm_embq4
extern g_gm_ready
extern g_gm_s
extern g_gm_kva
extern g_gm_ne
extern g_gm_nk
extern g_gm_nf
extern g_gm_ple
extern g_gm_plemb
extern g_gm_plprj
extern g_gm_plnrm
extern g_go_lt
extern g_go_win
extern g_go_yarn
extern g_go_lm
extern g_go_ready
extern g_go_e
extern g_go_k
global g_gh_on
global g_gh_lt
global g_gh_nssm
global g_gh_ready
global g_gh_h
global g_gh_p
global g_gh_n
global g_gh_g
global g_gh_inner
global g_gh_c
global g_gh_gsize
global g_gh_eps
%endif

global gguf_load
global g_gg_q6
global g_gg_embq6
global g_gg_lmq6
global g_gg_q6grp
global g_gg_q4any
global g_gg_q6r
global g_gg_qkvmix
global g_gg_mixa
global g_gg_mixr
global g_gg_cstride
global g_gg_cdelta
global g_gg_coff
%ifdef QWEN35
extern q35_lt
extern q35_moe_e                        ; transformer.asm (moe.inc): the experts' shape,
extern q35_moe_k                        ; their weight types per layer, the tiled value-head
extern q35_moe_f                        ; order
extern q35_moe_wt
extern q35_tiled
extern pt_nomarks                       ; pretok.asm: a qwen3next file takes Qwen3's expression
%endif

%define GG_MAX_STR      0x100000        ; longest string taken from the file
%define GG_SYS_MADVISE  28              ; Linux x86-64 (gg_unmap)
%define GG_MADV_HUGEPAGE 14             ; the image (gguf_load)
%define GG_MADV_DONTNEED 4
%define GG_HASH_BITS    21              ; token text -> id (working memory)
%define GG_MAX_VOCAB    (1 << 20)       ; the hash stays half empty
%define GG_MAX_MERGES   ((MODEL_HT_MASK + 1) / 8 * 7) ; Llama 3: 280,147 merges, 53%; gpt-oss: 446,189, 85%
%define GG_TOK_NORMAL   1
%define GG_TOK_UNUSED   5
%define GG_TOK_BYTE     6
%define GT_F32          0
%define GT_F16          1
%define GT_Q8_0         8
%define GT_Q5_0         6
%define GT_Q2_K         10
%define GT_Q3_K         11
%define GT_Q4_K         12
%define GT_Q5_K         13
%define GT_Q6_K         14
%define GT_BF16         30
%define ET_Q8           0               ; engine row types
%define ET_Q4K          2
%define ET_Q6K          3               ; Q6_K rows as in the file (HDR_FLAG_Q4_PL layers)

; tensor records (gg_tens): layer * TN_PER_LAYER + kind, then the embedding, the final norm
%define TN_OFF          0               ; offset in the data section
%define TN_TYPE         8
%define TN_D0           16
%define TN_D1           24
%define TN_SEEN         32              ; 1 + number of dimensions
%define TN_PTR          40              ; address of the data (set by gg_tensor)
%define TN_SRS          48              ; bytes of a row in the file (set by gg_tensor)
%ifdef QWEN35
%define TN_D2           56              ; third dimension (qwen35moe's stacked experts), 0: none
%define TN_SIZE         64
%define TN_PER_LAYER    34
%else
%define TN_D2           56              ; third dimension (gemma4 26B-A4B's stacked experts), 0: none
%define TN_SIZE         64
%define TN_PER_LAYER    48
%endif
%ifdef QWEN35
%define GG_D2           1               ; stacked matrices (TN_D2): qwen35moe, gemma4 26B-A4B
%else
%define GG_D2           ARCH_GG
%endif
%define TN_EMB          (MODEL_MAX_LAYERS * TN_PER_LAYER)
%define TN_ONORM        (TN_EMB + 1)
%define TN_OUT          (TN_EMB + 2)    ; output.weight (qwen3, llama, qwen2: an untied LM head)
%define TN_ROPEF        (TN_EMB + 3)    ; rope_freqs.weight (Llama 3 frequency divisors)
%define TN_ROPES        (TN_EMB + 4)    ; rope_factors_short.weight (phi3 LongRoPE, short context)
%define TN_PLE          (TN_EMB + 5)    ; gemma4 E2B / E4B: per_layer_token_embd.weight,
%define TN_PLEP         (TN_EMB + 6)    ; per_layer_model_proj.weight, per_layer_proj_norm.weight
%define TN_PLEN         (TN_EMB + 7)
%define TN_COUNT        (TN_EMB + 8)
%define K_ATTN_NORM     0
%define K_Q_NORM        1
%define K_K_NORM        2
%define K_FFN_NORM      3
%define K_Q             4
%define K_K             5
%define K_V             6
%define K_O             7
%define K_GATE          8
%define K_UP            9
%define K_DOWN          10
%define K_POST_NORM     11
%define K_QKV           12
%define K_AGATE         13
%define K_SSM_OUT       14
%define K_CONV          15
%define K_SSM_A         16
%define K_DT            17
%define K_SSM_NORM      18
%define K_BETA          19
%define K_ALPHA         20
%define K_BQ            21              ; llama, qwen2: attn_q.bias, attn_k.bias, attn_v.bias
%define K_BK            22
%define K_BV            23
%ifdef QWEN35
%define K_ROUTER        24              ; qwen35moe: ffn_gate_inp (F32 [dim, E])
%define K_GATE_EXPS     25              ; the experts, stacked [dim, F, E] / [F, dim, E]
%define K_UP_EXPS       26
%define K_DOWN_EXPS     27
%define K_GATE_SH       28              ; the shared expert (the layer's dense FFN)
%define K_UP_SH         29
%define K_DOWN_SH       30
%define K_SHG           31              ; ffn_gate_inp_shexp: F32 [dim] (qwen3next: F16, BF16 too)
%define K_BA            32              ; qwen3next: ssm_ba [dim, 2 Hv]
%define K_SSMIN         33              ; qwen3next (older files): ssm_in [dim, conv + value width]
%define KEY_MOE         84              ; 84..90: keys 16..22, 91..99: keys 1..9 under the qwen35moe prefix
%define KEY_MOE_X       100             ; 100..103: the qwen35moe expert keys (gg_moev)
%define MOE_MAX_E       512             ; limits of moe.inc (aarch64/gguf.s refuses the same)
%define MOE_MAX_K       16
%define MOE_MAX_F       2048
%else
%define K_POST_FFW      24              ; gemma4: post_ffw_norm, layer_output_scale
%define K_OSCALE        25              ; (post_attention_norm is K_POST_NORM)
%define K_GROUTER       26              ; 26B-A4B: ffn_gate_inp (F32 [dim, E]) and its input scale
%define K_GRSCALE       27
%define K_GU_EXPS       28              ; the experts, stacked: gate | up [dim, 2F, E], down [F, dim, E]
%define K_DN_EXPS       29
%define K_DSCALE        30              ; ffn_down_exps.scale [E]
%define K_PRE2          31              ; pre_ffw_norm_2, post_ffw_norm_1, post_ffw_norm_2
%define K_POST1         32
%define K_POST2         33
%define K_PGATE         34              ; E2B / E4B: inp_gate [dim, ple], proj [ple, dim], post_norm
%define K_PPROJ         35
%define K_PNORM         36
%define KEY_GEMMA       83              ; key 83 + i is key i (1..9) under the gemma4 prefix
%define KEY_GEMMAX      93              ; 93..106: gemma4's own keys (gg_gm)
%define GG_NGM          14
%define K_OBIAS         37              ; gpt-oss: attn_output.bias, attn_sinks.weight, the
%define K_SINKS         38              ; router's bias (the router is K_GROUTER), the experts
%define K_RBIAS         39              ; stacked [K, F, E] (gate, up; down is K_DN_EXPS) and
%define K_GEXPS         40              ; their biases
%define K_UEXPS         41
%define K_DEXPS         K_DN_EXPS
%define K_GBIAS         42
%define K_UBIAS         43
%define K_DBIAS         44
%define KEY_GO          106             ; key 106 + i is key i (1..9) under the gpt-oss prefix
%define KEY_GOX         116             ; 116..125: gpt-oss's own keys (gg_go)
%define GG_NGO          10
%define GO_MAX_E        256             ; gpt-oss's experts: the limits of aarch64/gguf.s
%define GO_MAX_K        16
%define GO_MAX_F        4096
%define K_SSM_IN        45              ; granitehybrid: Mamba-2 ssm_in, ssm_conv1d.bias, ssm_d
%define K_CONV_B        46
%define K_SSM_D         47
%define KEY_GH          126             ; 126..134: keys 1..9 under the granitehybrid prefix,
                                        ; 135..138 its scales (58..61), 139..143 its ssm keys
                                        ; (16..20), 144 expert_count, 145 rope.scaling.finetuned
%define GA_GRANITEH     9               ; granitehybrid (Granite 4.0-H: Mamba-2 and attention)
%endif

%define KEY_YARN        146             ; default build: 146..148, qwen3 rope.scaling.type, factor,
                                        ; original_context_length (gg_yarn)
%define KEY_REQUIRED    0x7FFF          ; keys 0..14
%define KEY_Q35_FIRST   16              ; keys 16..22: qwen35 only
%define KEY_ALIAS       22              ; key 22 + i is key i (1..9) under the qwen35 prefix
%define KEY_LLAMA       31              ; key 31 + i is key i (1..9) under the llama prefix
%define KEY_QWEN2       40              ; key 40 + i is key i (1..9) under the qwen2 prefix
%define KEY_PRE         50              ; tokenizer.ggml.pre (llama, qwen2, granite, phi3: required)
%define KEY_SCALE       51              ; 51, 52 (57, 71): llama / qwen2 (granite, phi3) .rope.scaling.type (refused unless none)
%define KEY_SCORES      53              ; 53..56: a SentencePiece vocabulary (gg_spm_post)
%define KEY_BOS         54
%define KEY_ADDBOS      55
%define KEY_ADDSP       56
%define KEY_GROPE       57              ; granite.rope.scaling.type (refused unless none)
%define KEY_GSCALE      58              ; 58..61: the four granite scales (granite only, required)
%define KEY_GRANITE     61              ; key 61 + i is key i (1..9) under the granite prefix
%define KEY_PHI3S       71              ; phi3.rope.scaling.type (refused unless none)
%define KEY_PHI3X       72              ; 72..74: phi3 rope.dimension_count, rope.scaling.attn_factor,
                                        ; rope.scaling.original_context_length (phi3 only, optional)
%define KEY_PHI3        74              ; key 74 + i is key i (1..9) under the phi3 prefix
%define KEY_SEEN        64              ; keys from here on have no gg_have bit (none is required)
%define GA_LLAMA        3               ; gg_arch: 1 qwen3, 2 qwen35, 3 llama, 4 qwen2, 5 granite, 6 phi3
%define GA_QWEN2        4
%define GA_GRANITE      5
%define GA_PHI3         6
%define GA_GEMMA4       7               ; gemma4 (Gemma 4 12B, 31B, E2B, E4B, 26B-A4B; text)
%define GM_MAX_E        256             ; gemma4 experts: at most, and per token (gemma.inc)
%define GM_MAX_K        16
%define GA_GPTOSS       8               ; gpt-oss (gpt-oss-20b, gpt-oss-120b)
%define GT_MXFP4        39
%define ET_MX           5               ; MXFP4 rows (matmul_mx.inc)

; header fields (the build's constants.inc defines some of them for one build only)
%define GH_MAGIC        0
%define GH_VERSION      4
%define GH_DIM          8
%define GH_HIDDEN       12
%define GH_LAYERS       16
%define GH_HEADS        20
%define GH_KV_HEADS     24
%define GH_HEAD_DIM     28
%define GH_VOCAB        32
%define GH_MAX_SEQ      36
%define GH_EPS          40
%define GH_THETA        44
%define GH_EOS_1        48
%define GH_EOS_2        52
%define GH_HT_MASK      56
%define GH_FLAGS        60
%define GH_OFF_TOK      64
%define GH_OFF_EMBED    72
%define GH_OFF_LAYERS   80
%define GH_STRIDE       88
%define GH_OFF_NORM     96
%define GH_SIZE         104
%define GH_MASK_V3      112             ; u32 projection mask of a Q4 version 3 file
%define GH_OFF_LM       112             ; u64 offset of an untied LM head (version 2 or 4)
%define GH_MASK_V4      120             ; u32 projection mask of a version 4 file
%define GH_TABLE        128             ; Qwen3.5 (version 3, layer table)
%define GH_TYPE_MASK    136
%define GH_LIN_KH       144
%define GH_LIN_VH       148
%define GH_LIN_KD       152
%define GH_LIN_VD       156
%define GH_CONV_K       160
%define GH_ROT          164
%define GH_FLAGS2       168
%define GH_TOKS         176             ; nine u32 template ids
%define GH_LIMIT        212
%define GG_DESC         136             ; layer table entry: u32 type, u32 0, 16 x u64

%define GQ_QKV          1               ; projection groups (Q4C_* of the default build)
%define GQ_O            2
%define GQ_GU           4
%define GQ_DOWN         8
%define GQ_ALL          15
%define GG_FLAGS2       3               ; output gate, norms hold 1 + w
%define LIN_DIM_V       128             ; Gated DeltaNet head dimension
%define LIN_CONV_V      4               ; and convolution taps
%macro FAIL 1
    lea     rax, [rel %1]
    jmp     gg_fail
%endmacro

section .text

; ----------------------------------------------------------------------------
; gguf_load(rdi = mapped file, rsi = its size, edx = 1: a private read-only
; Linux file mapping whose pages may be dropped (madvise) once their matrix is
; converted, 0: leave it)
;   -> rax = the .asmbin image (anonymous memory, rdx = its size), or
;      rax = 0 and rdx = an "error: ...\n" line, or rax = 0 and rdx = 0:
;      not GGUF version 3 (the caller's "bad header").
; The caller unmaps the file in every case and frees the image as it frees
; a mapped file (munmap of base, size).
; ----------------------------------------------------------------------------
gguf_load:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14d, edx
    lea     rdi, [rel gg_zero_start]
    mov     ecx, (gg_zero_end - gg_zero_start) / 8
    xor     eax, eax
    rep     stosq
%ifdef QWEN35
    mov     dword [rel q35_moe_e], 0    ; a dense FFN and Hugging Face's head order
    mov     dword [rel q35_tiled], 0    ; until the file says otherwise
    mov     qword [rel pt_nomarks], 0   ; (and Qwen3.5's pre-tokenizer)
%endif
    mov     [rel gg_base], r12
    mov     [rel gg_fsize], r13
    mov     [rel gg_drop], r14
    lea     rax, [r12 + r13]
    mov     [rel gg_end], rax
    mov     [rel gg_pos], r12
    mov     [rel gg_sp], rsp
    mov     qword [rel gg_align], 32

    call    gg_parse
    test    eax, eax
    jnz     .not_v3
    call    gg_header
    test    eax, eax
    jnz     .hdr_only
%if ARCH_GG
    call    gg_phi3
%endif
    call    gg_prescan
    call    gg_copy_layout
    call    gg_count_tok

    mov     byte [rel gg_dry], 1        ; pass 1: check every tensor, lay the image out
    call    gg_walk
    mov     rdi, [rel gg_wpos]
    add     rdi, 63                     ; --fast-native's copies after the rest
    and     rdi, -64                    ; (gg_copy_layout)
    mov     [rel gg_cbase], rdi
    mov     rax, rdi
    sub     rax, [rel gg_hdr + GH_OFF_LAYERS]
    mov     [rel g_gg_cdelta], rax
    mov     eax, [rel gg_hdr + GH_LAYERS]
    imul    rax, [rel g_gg_cstride]
    add     rdi, rax
    mov     [rel gg_imgsz], rdi
    call    gg_alloc
    mov     [rel gg_img], rax
    ; transparent huge pages for the image (madvise, the default policy of
    ; most distributions): decode reads all of it per token, and with 4 KB
    ; pages the walks of a virtual machine's two page tables cost it (m7a,
    ; one core: a read stream 24.5 GB/s with 4 KB pages, 31.6 with 2 MB).
    ; Advice only: refused or ignored, the image is the same.
    mov     rdi, rax
    mov     rsi, [rel gg_imgsz]
    mov     edx, GG_MADV_HUGEPAGE
    mov     eax, GG_SYS_MADVISE
    syscall
    mov     rdi, [rel gg_hdr + GH_VOCAB]
    mov     edi, edi
    shl     rdi, 3                      ; a pointer per token
    add     rdi, 4 << GG_HASH_BITS
    mov     [rel gg_tmpsz], rdi
    call    gg_alloc
    mov     [rel gg_tmp], rax
    mov     [rel gg_hash], rax
    add     rax, 4 << GG_HASH_BITS
    mov     [rel gg_ptrs], rax
    mov     byte [rel gg_dry], 0        ; pass 2: write it
    call    gg_walk

    mov     rdi, [rel gg_img]           ; header (128 or 256 bytes), then the Qwen3.5 layer table
    lea     rsi, [rel gg_hdr]
    mov     ecx, 128 / 8
    cmp     qword [rel gg_arch], 2
    jne     .hdr128
    mov     ecx, 256 / 8
.hdr128:
    rep     movsq
    cmp     qword [rel gg_arch], 2
    jne     .no_table
    mov     rdi, [rel gg_img]
    add     rdi, 256
    lea     rsi, [rel gg_tab]
    mov     ecx, [rel gg_hdr + GH_LAYERS]
    imul    ecx, GG_DESC / 8
    rep     movsq
.no_table:
    mov     rdi, [rel gg_tmp]
    mov     rsi, [rel gg_tmpsz]
    call    sys_munmap
%if ARCH_GG
    call    gg_publish
%endif
    mov     rax, [rel gg_img]
    mov     rdx, [rel gg_imgsz]
    jmp     .ret

.hdr_only:                              ; the header alone: model_init refuses it with its line
    mov     edi, 4096
    mov     [rel gg_imgsz], rdi
    call    gg_alloc
    mov     rdi, rax
    lea     rsi, [rel gg_hdr]
    mov     ecx, 256 / 8
    rep     movsq
    mov     edx, 4096
    jmp     .ret
.not_v3:
    xor     eax, eax
    xor     edx, edx
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_fail(rax = message): from any depth back to gguf_load's frame, memory given back
gg_fail:
    mov     rsp, [rel gg_sp]
    mov     [rel gg_err], rax
    mov     rdi, [rel gg_tmp]
    test    rdi, rdi
    jz      .no_tmp
    mov     rsi, [rel gg_tmpsz]
    call    sys_munmap
.no_tmp:
    mov     rdi, [rel gg_img]
    test    rdi, rdi
    jz      .no_img
    mov     rsi, [rel gg_imgsz]
    call    sys_munmap
.no_img:
    xor     eax, eax
    mov     rdx, [rel gg_err]
    jmp     gguf_load.ret

; gg_alloc(rdi = bytes) -> rax = zeroed memory, or fails
gg_alloc:
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .mem
    ret
.mem:
    FAIL    gg_e_mem

; ----------------------------------------------------------------------------
; The cursor (gg_pos, an address in the mapped file). All fail with gg_e_meta
; when the file ends first.
;   gg_need(rdi = n) -> rax = address of the n bytes at the cursor
;   gg_adv(rdi = n)  moves on;  gg_u32 / gg_u64 -> rax
;   gg_str -> rax = bytes, rdx = length (at most GG_MAX_STR)
; Clobber rax, rcx, rdx, rdi.
; ----------------------------------------------------------------------------
gg_need:
    mov     rax, [rel gg_pos]
    mov     rcx, [rel gg_end]
    sub     rcx, rax
    cmp     rdi, rcx
    ja      gg_fail_meta
    ret
gg_adv:
    call    gg_need
    add     [rel gg_pos], rdi
    ret
gg_u32:
    mov     edi, 4
    call    gg_adv
    mov     eax, [rax]
    ret
gg_u64:
    mov     edi, 8
    call    gg_adv
    mov     rax, [rax]
    ret
gg_str:
    call    gg_u64
    cmp     rax, GG_MAX_STR
    ja      gg_fail_meta
    mov     rdi, rax
    push    rdi
    call    gg_adv
    pop     rdx
    ret
gg_fail_meta:
    FAIL    gg_e_meta

; gg_skip_strings(rdi = count) -> rax = bytes of the strings
gg_skip_strings:
    push    rbx
    push    rbp
    push    r12
    mov     rbx, rdi
    xor     ebp, ebp
.lp:
    test    rbx, rbx
    jz      .done
    call    gg_str
    add     rbp, rdx
    dec     rbx
    jmp     .lp
.done:
    mov     rax, rbp
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_walk_tokens(rdi = count) -> rax = bytes of the strings; notes in gg_spec the
; first token with each text of gg_spec_texts (1 + its id)
gg_walk_tokens:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi                    ; count
    xor     ebp, ebp                    ; bytes
    xor     r12d, r12d                  ; id
.lp:
    cmp     r12, rbx
    jae     .done
    call    gg_str                      ; rax = text, rdx = length
    add     rbp, rdx
    lea     rcx, [rdx - 1]
    cmp     rcx, 12                     ; the texts are 1 to 13 bytes long
    ja      .next
    lea     r13, [rel gg_spec_texts]
    xor     r14d, r14d                  ; text index
.txt:
    movzx   ecx, byte [r13]
    cmp     rcx, rdx
    jne     .txt_next
    xor     ecx, ecx
.cmp:
    mov     r8b, [r13 + rcx + 1]
    cmp     r8b, [rax + rcx]
    jne     .txt_next
    inc     ecx
    cmp     rcx, rdx
    jb      .cmp
    lea     r15, [rel gg_spec]
    cmp     qword [r15 + r14*8], 0
    jne     .txt_next
    lea     rcx, [r12 + 1]
    mov     [r15 + r14*8], rcx
.txt_next:
    add     r13, 16
    inc     r14d
    cmp     r14d, 9
    jb      .txt
.next:
    inc     r12
    jmp     .lp
.done:
    mov     rax, rbp
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_skip_value(edi = type): move the cursor over a value of that type
gg_skip_value:
    push    rbx
    cmp     edi, 8
    je      .str
    cmp     edi, 9
    je      .arr
    cmp     edi, 12
    ja      gg_fail_meta
    lea     rax, [rel gg_scalar_size]
    movzx   edi, byte [rax + rdi]
    call    gg_adv
    jmp     .done
.str:
    call    gg_str
    jmp     .done
.arr:
    call    gg_u32                      ; element type
    mov     ebx, eax
    call    gg_u64                      ; count
    cmp     ebx, 8
    je      .strings
    cmp     ebx, 9                      ; an array of arrays: not in any file we read
    je      gg_fail_meta
    cmp     ebx, 12
    ja      gg_fail_meta
    lea     rcx, [rel gg_scalar_size]
    movzx   ecx, byte [rcx + rbx]
    mul     rcx
    jc      gg_fail_meta
    mov     rdi, rax
    call    gg_adv
    jmp     .done
.strings:
    mov     rdi, rax
    call    gg_skip_strings
.done:
    pop     rbx
    ret

; gg_eq(rdi = a, rsi = length of a, rdx = b, rcx = length of b) -> eax = 1 if equal. Leaf.
gg_eq:
    cmp     rsi, rcx
    jne     .no
    xor     ecx, ecx
.lp:
    cmp     rcx, rsi
    jae     .yes
    mov     al, [rdi + rcx]
    cmp     al, [rdx + rcx]
    jne     .no
    inc     rcx
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; gg_fnv(rdi = bytes, rsi = length, rdx = hash so far) -> rax = FNV-1a (64 bit). Leaf.
gg_fnv:
    mov     rax, rdx
    mov     r8, 0x100000001b3
.lp:
    test    rsi, rsi
    jz      .done
    movzx   ecx, byte [rdi]
    xor     rax, rcx
    imul    rax, r8
    inc     rdi
    dec     rsi
    jmp     .lp
.done:
    ret

; Messages: gg_mb_cstr(rsi = NUL-terminated), gg_mb_mem(rsi, rdx = length)
; append to gg_msg (cut to the buffer); gg_mb_end -> rax = gg_msg with "\n".
gg_mb_cstr:
    mov     rdi, [rel gg_mbp]
    lea     rcx, [rel gg_msg + 250]
.lp:
    mov     al, [rsi]
    test    al, al
    jz      .done
    cmp     rdi, rcx
    jae     .done
    mov     [rdi], al
    inc     rdi
    inc     rsi
    jmp     .lp
.done:
    mov     [rel gg_mbp], rdi
    ret
gg_mb_mem:
    mov     rdi, [rel gg_mbp]
    lea     rcx, [rel gg_msg + 250]
.lp:
    test    rdx, rdx
    jz      .done
    cmp     rdi, rcx
    jae     .done
    mov     al, [rsi]
    mov     [rdi], al
    inc     rdi
    inc     rsi
    dec     rdx
    jmp     .lp
.done:
    mov     [rel gg_mbp], rdi
    ret
gg_mb_end:
    mov     rdi, [rel gg_mbp]
    mov     word [rdi], 10
    lea     rax, [rel gg_msg]
    ret
gg_mb_start:
    lea     rax, [rel gg_msg]
    mov     [rel gg_mbp], rax
    ret

; ----------------------------------------------------------------------------
; gg_parse -> eax = 0, or 1: not GGUF version 3. Fails with a line otherwise.
; ----------------------------------------------------------------------------
gg_parse:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    call    gg_u32                      ; magic (checked by the caller)
    call    gg_u32
    cmp     eax, 3
    je      .v3
    mov     eax, 1
    jmp     .ret
.v3:
    call    gg_u64
    mov     [rel gg_nt], rax
    call    gg_u64
    mov     r12, rax                    ; keys left

    ; ---- key / value table ----
.kv:
    test    r12, r12
    jz      .kv_done
    dec     r12
    call    gg_str                      ; key
    mov     r13, rax
    mov     r14, rdx
%ifdef QWEN35
    cmp     qword [rel gg_next], 0      ; qwen3next: its keys are read as the qwen35moe ones
    je      .no_alias                   ; (general.architecture comes first in a file)
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_qwen3next]
    lea     rcx, [rel gg_s_qwen35moe]
    call    gg_alias9
    mov     r13, rax
.no_alias:
%endif
%if GH_ON
    cmp     qword [rel gg_nemo], 0      ; nemotron_h(_moe): its keys are read as the
    je      .no_nm_alias                ; granitehybrid ones (gg_alias_nm)
    mov     rdi, r13
    mov     rsi, r14
    call    gg_alias_nm
    mov     r13, rax
    mov     r14, rdx
.no_nm_alias:
%endif
    lea     rbx, [rel gg_keys]
    xor     ebp, ebp                    ; key index
.find:
    mov     rdx, [rbx + rbp*8]
    test    rdx, rdx
    jz      .skip
    mov     rcx, [rbx + rbp*8 + 8]      ; (gg_keys: address, length pairs)
    mov     rdi, r13
    mov     rsi, r14
    call    gg_eq
    test    eax, eax
    jnz     .found
    add     ebp, 2
    jmp     .find
.skip:
    call    gg_u32                      ; not a key the engine reads
    mov     edi, eax
    call    gg_skip_value
    jmp     .kv
.found:
    shr     ebp, 1
    mov     [rel gg_kidx], rbp
%ifndef QWEN35
    cmp     ebp, KEY_YARN
    jae     .kv_yarn
%endif
%ifdef QWEN35
    cmp     ebp, KEY_MOE                ; qwen35moe.*: keys 1..9 and 16..22 under its
    jb      .not_moe                    ; prefix (bit 6), then its four expert keys
    mov     ecx, 64
    cmp     ebp, KEY_MOE_X
    jae     .kv_moe
    sub     ebp, KEY_MOE - KEY_Q35_FIRST
    cmp     ebp, KEY_Q35_FIRST + 7
    jb      .pfx
    sub     ebp, KEY_Q35_FIRST + 7 - 1
    jmp     .pfx
.kv_moe:                                ; expert_count, expert_used_count, expert_feed_forward_length,
    or      [rel gg_pfx], rcx           ; expert_shared_feed_forward_length (UINT32)
    call    gg_u32                      ; value type
    cmp     eax, 4
    jne     .kv_type
    call    gg_u32
    sub     ebp, KEY_MOE_X
    lea     rcx, [rel gg_moev]
    mov     [rcx + rbp*8], rax
    bts     qword [rel gg_moehave], rbp
    jmp     .kv
.not_moe:
%else
    cmp     ebp, KEY_GH                 ; granitehybrid.*: .kv_gh
    jae     .kv_gh
    cmp     ebp, KEY_GO                 ; gpt-oss.*: keys 1..9 under its prefix (bit 7),
    jbe     .not_go                     ; then its own (gg_go)
    mov     ecx, 128
    cmp     ebp, KEY_GOX
    jae     .kv_go
    sub     ebp, KEY_GO
    jmp     .pfx
.kv_go:                                 ; UINT32, the rope scaling factor and betas
    or      [rel gg_pfx], rcx           ; FLOAT32, its type a string
    call    gg_u32                      ; value type
    mov     r15d, eax
    sub     ebp, KEY_GOX
    bts     qword [rel gg_gohave], rbp
    cmp     ebp, 4
    je      .go_scale
    mov     eax, 4
    mov     ecx, 6
    cmp     ebp, 5
    cmove   eax, ecx
    cmp     ebp, 7
    cmove   eax, ecx
    cmp     ebp, 8
    cmove   eax, ecx
    cmp     r15d, eax
    jne     .kv_type
    call    gg_u32
    lea     rcx, [rel gg_go]
    mov     [rcx + rbp*8], rax
    jmp     .kv
.go_scale:                              ; rope.scaling.type: yarn (1) or none (0)
    cmp     r15d, 8
    jne     .kv_type
    call    gg_str
    mov     r13, rax
    mov     r14, rdx
    mov     rdi, rax
    mov     rsi, rdx
    lea     rdx, [rel gg_s_yarn]
    mov     ecx, 4
    call    gg_eq
    test    eax, eax
    jz      .go_none
    mov     qword [rel gg_go + 4*8], 1
    jmp     .kv
.go_none:
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_none]
    mov     ecx, 4
    call    gg_eq
    test    eax, eax
    jz      .go_bad
    mov     qword [rel gg_go + 4*8], 0
    jmp     .kv
.go_bad:
    FAIL    gg_e_ropescale
.not_go:
    cmp     ebp, KEY_GEMMA              ; gemma4.*: keys 1..9 under its prefix (bit 6),
    jbe     .not_gm                     ; then its own (gg_gm)
    mov     ecx, 64
    cmp     ebp, KEY_GEMMAX
    jae     .kv_gm
    sub     ebp, KEY_GEMMA
    cmp     ebp, 4                      ; feed_forward_length: one per layer (an array:
    je      .kv_gm_ff                   ; E2B), or one number for every layer
    cmp     ebp, 6                      ; head_count_kv: KV heads per layer (an array),
    jne     .pfx                        ; or one number for every layer
    or      [rel gg_pfx], rcx
    bts     qword [rel gg_have], rbp
    call    gg_u32                      ; value type
    mov     r15d, eax
    cmp     eax, 4
    je      .kv_u32
    jmp     .kv_gm_arr
.kv_gm:
    or      [rel gg_pfx], rcx
    call    gg_u32                      ; value type
    mov     r15d, eax
    sub     ebp, KEY_GEMMAX
    bts     qword [rel gg_gmhave], rbp
    cmp     ebp, 100 - KEY_GEMMAX       ; sliding_window_pattern: a BOOL array
    je      .kv_gm_arr
    mov     eax, 4                      ; the rest UINT32; freq_base_swa and
    cmp     ebp, 96 - KEY_GEMMAX        ; final_logit_softcapping FLOAT32
    je      .gm_f32
    cmp     ebp, 101 - KEY_GEMMAX
    jne     .gm_type
.gm_f32:
    mov     eax, 6
.gm_type:
    cmp     r15d, eax
    jne     .kv_type
    call    gg_u32
    lea     rcx, [rel gg_gm]
    mov     [rcx + rbp*8], rax
    jmp     .kv
.kv_gm_arr:                             ; ebp 6: KV heads (UINT32 / INT32), 7: pattern (BOOL)
    cmp     r15d, 9
    jne     .kv_type
    call    gg_u32                      ; element type
    mov     r15d, eax
    call    gg_u64                      ; count
    cmp     rax, MODEL_MAX_LAYERS
    ja      .kv_type
    mov     r13, rax
    xor     r14d, r14d
    cmp     ebp, 6
    jne     .gm_swa
    mov     [rel gg_gm_nkvh], r13
    mov     eax, r15d                   ; UINT32 or INT32
    and     eax, ~1
    cmp     eax, 4
    jne     .kv_type
.gm_kvh:
    cmp     r14, r13
    jae     .kv
    call    gg_u32
    cmp     eax, 255                    ; (0 or too many: the header checks refuse it)
    jbe     .gm_kvh_ok
    xor     eax, eax
.gm_kvh_ok:
    lea     rcx, [rel gg_gm_kvh]
    mov     [rcx + r14], al
    test    r14, r14
    jnz     .gm_kvh_n
    mov     [rel gg_val + 6*8], rax     ; layer 0's, until gg_header_gm
.gm_kvh_n:
    inc     r14
    jmp     .gm_kvh
.kv_gm_ff:
    or      [rel gg_pfx], rcx
    bts     qword [rel gg_have], rbp
    call    gg_u32                      ; value type
    mov     r15d, eax
    cmp     eax, 4
    je      .kv_u32
    cmp     eax, 9
    jne     .kv_type
    call    gg_u32                      ; element type: UINT32 or INT32
    and     eax, ~1
    cmp     eax, 4
    jne     .kv_type
    call    gg_u64                      ; count
    cmp     rax, MODEL_MAX_LAYERS
    ja      .kv_type
    mov     [rel gg_gm_nff], rax
    mov     r13, rax
    xor     r14d, r14d
    mov     qword [rel gg_val + 4*8], 0 ; the largest (the header's hidden_dim)
.gm_ff_lp:
    cmp     r14, r13
    jae     .kv
    call    gg_u32
    lea     rcx, [rel gg_gm_ffa]
    mov     [rcx + r14*4], eax
    cmp     rax, [rel gg_val + 4*8]
    jbe     .gm_ff_n
    mov     [rel gg_val + 4*8], rax
.gm_ff_n:
    inc     r14
    jmp     .gm_ff_lp
.kv_gh:                                 ; granitehybrid.* (bit 8): keys 1..9, its scales
    mov     ecx, 256                    ; and ssm keys as those of granite / qwen35, then
    or      [rel gg_pfx], rcx           ; expert_count and rope.scaling.finetuned
    sub     ebp, KEY_GH
    cmp     ebp, 18
    jae     .gh_x
    cmp     ebp, 9
    jae     .gh_sc
    inc     ebp
    cmp     ebp, 4                      ; nemotron_h: feed_forward_length per layer
    jne     .gh_nff                     ; (0: a Mamba-2 or attention block)
    cmp     qword [rel gg_nemo], 0
    je      .gh_nff
    mov     ecx, 256
    jmp     .kv_gm_ff
.gh_nff:
    cmp     ebp, 6                      ; head_count_kv: KV heads per layer (an array),
    jne     .gh_std                     ; or one number for every layer
    bts     qword [rel gg_have], rbp
    call    gg_u32                      ; value type
    mov     r15d, eax
    cmp     eax, 4
    je      .kv_u32
    jmp     .kv_gm_arr
.gh_sc:
    cmp     ebp, 13
    jae     .gh_ssm
    add     ebp, KEY_GSCALE - 9
    jmp     .gh_std
.gh_ssm:
    add     ebp, KEY_Q35_FIRST - 13
.gh_std:
    xor     ecx, ecx
    jmp     .pfx
.gh_x:
    call    gg_u32                      ; value type
    mov     r15d, eax
    cmp     ebp, 18
    jne     .gh_rope
    cmp     r15d, 4                     ; expert_count: UINT32
    jne     .kv_type
    call    gg_u32
    mov     [rel gg_ghexp], rax
    jmp     .kv
.gh_rope:
    cmp     r15d, 7                     ; rope.scaling.finetuned: BOOL
    jne     .kv_type
    mov     edi, 1
    call    gg_adv
    movzx   eax, byte [rax]
    test    eax, eax
    setnz   al
    mov     [rel gg_ghrope], rax
    jmp     .kv
.gm_swa:
    mov     [rel gg_gm_nswa], r13
    cmp     r15d, 7                     ; BOOL
    jne     .kv_type
.gm_swa_lp:
    cmp     r14, r13
    jae     .kv
    mov     edi, 1
    call    gg_adv
    movzx   eax, byte [rax]
    test    eax, eax
    setnz   al
    lea     rcx, [rel gg_gm_swa]
    mov     [rcx + r14], al
    inc     r14
    jmp     .gm_swa_lp
.not_gm:
%endif
    xor     ecx, ecx                    ; which prefix the key has: bit 0 qwen3,
    lea     eax, [rbp - 1]              ; 1 qwen35, 2 llama, 3 qwen2, 4 granite, 5 phi3
    cmp     eax, 9
    jae     .pfx2
    mov     ecx, 1
    jmp     .pfx
.pfx2:
    cmp     ebp, KEY_Q35_FIRST
    jb      .pfx
    mov     ecx, 32                     ; phi3: its numbers and dimension keys
    cmp     ebp, KEY_PHI3
    ja      .pfx_phi3
    cmp     ebp, KEY_PHI3X
    jae     .pfx
    xor     ecx, ecx
    cmp     ebp, KEY_PHI3S
    je      .pfx
    mov     ecx, 16
    cmp     ebp, KEY_GRANITE
    ja      .pfx_granite
    cmp     ebp, KEY_GSCALE
    jae     .pfx
    xor     ecx, ecx
    cmp     ebp, KEY_PRE
    jae     .pfx
    mov     ecx, 8
    cmp     ebp, KEY_QWEN2
    ja      .pfx_qwen2
    mov     ecx, 4
    cmp     ebp, KEY_LLAMA
    ja      .pfx_llama
    mov     ecx, 2
    cmp     ebp, KEY_ALIAS
    jbe     .pfx
    sub     ebp, KEY_ALIAS
    jmp     .pfx
.pfx_qwen2:
    sub     ebp, KEY_QWEN2
    jmp     .pfx
.pfx_llama:
    sub     ebp, KEY_LLAMA
    jmp     .pfx
.pfx_granite:
    sub     ebp, KEY_GRANITE
    jmp     .pfx
.pfx_phi3:
    sub     ebp, KEY_PHI3
.pfx:
    or      [rel gg_pfx], rcx
    call    gg_u32                      ; value type
    mov     r15d, eax
    cmp     ebp, KEY_SEEN               ; (phi3's own keys: no bit; none is required)
    jae     .no_bit
    bts     qword [rel gg_have], rbp
.no_bit:
    cmp     ebp, KEY_PHI3X
    jae     .kv_phi3
    cmp     ebp, KEY_PHI3S
    je      .kv_ext
    cmp     ebp, KEY_GSCALE
    jae     .kv_gscale
    cmp     ebp, KEY_GROPE              ; (granite.rope.scaling.type)
    jae     .kv_ext
    cmp     ebp, KEY_SCORES
    jae     .kv_spm
    cmp     ebp, KEY_PRE
    jae     .kv_ext
    cmp     ebp, 15
    jae     .kv_u32
    cmp     ebp, 14
    je      .kv_template
    cmp     ebp, 11
    jae     .kv_array
    cmp     ebp, 10
    je      .kv_string
    test    ebp, ebp
    jz      .kv_string
    cmp     ebp, 8
    jae     .kv_f32
.kv_u32:
    cmp     r15d, 4                     ; UINT32
    jne     .kv_type
    call    gg_u32
    cmp     ebp, 15
    jne     .u32_store
    lea     ecx, [rax - 1]              ; general.alignment: a power of two
    test    eax, eax
    jz      .kv_type
    test    eax, ecx
    jnz     .kv_type
    mov     [rel gg_align], rax
    jmp     .kv
.u32_store:
    cmp     ebp, KEY_Q35_FIRST
    jb      .u32_low
    lea     rcx, [rel gg_q35]
    mov     [rcx + rbp*8 - 8 * KEY_Q35_FIRST], rax
    jmp     .kv
.u32_low:
    lea     rcx, [rel gg_val]
    mov     [rcx + rbp*8], rax
    jmp     .kv
%ifndef QWEN35
.kv_yarn:                               ; qwen3 rope.scaling: type (none or yarn),
    or      qword [rel gg_pfx], 1       ; factor (FLOAT32), original_context_length (UINT32)
    call    gg_u32
    mov     r15d, eax
    cmp     ebp, KEY_YARN
    jne     .yarn_num
    cmp     r15d, 8
    jne     .kv_type
    call    gg_str
    mov     r13, rax
    mov     r14, rdx
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_yarn]
    mov     ecx, 4
    call    gg_eq
    test    eax, eax
    jz      .kv_scale
    mov     qword [rel gg_yarn], 1
    jmp     .kv
.yarn_num:
    mov     eax, 4
    mov     ecx, 6
    cmp     ebp, KEY_YARN + 1
    cmove   eax, ecx
    cmp     r15d, eax
    jne     .kv_type
    call    gg_u32
    lea     rcx, [rel gg_yarn]
    mov     [rcx + rbp*8 - 8 * KEY_YARN], rax
    jmp     .kv
%endif
.kv_phi3:                               ; rope.dimension_count, original_context_length
    mov     eax, 4                      ; (UINT32); attn_factor (FLOAT32)
    mov     ecx, 6
    cmp     ebp, KEY_PHI3X + 1
    cmove   eax, ecx
    cmp     r15d, eax
    jne     .kv_type
    call    gg_u32
    lea     rcx, [rel gg_p3]
    mov     [rcx + rbp*8 - 8 * KEY_PHI3X], rax
    jmp     .kv
.kv_gscale:                             ; granite.embedding_scale ... logit_scale
    cmp     r15d, 6                     ; FLOAT32
    jne     .kv_type
    call    gg_u32
    lea     rcx, [rel gg_gscale]
    mov     [rcx + rbp*8 - 8 * KEY_GSCALE], rax
    jmp     .kv
.kv_f32:
    cmp     r15d, 6                     ; FLOAT32
    jne     .kv_type
    call    gg_u32
    lea     rcx, [rel gg_val]
    mov     [rcx + rbp*8], rax
    jmp     .kv
.kv_string:                             ; general.architecture, tokenizer.ggml.model
    cmp     r15d, 8
    jne     .kv_type
    call    gg_str
    test    ebp, ebp
    jz      .arch
    mov     r13, rax
    mov     r14, rdx
    mov     rdi, rax
    mov     rsi, rdx
    lea     rdx, [rel gg_s_gpt2]
    mov     ecx, 4
    call    gg_eq
    test    eax, eax
    jnz     .kv
    mov     rdi, r13                    ; llama: SentencePiece (llama files only)
    mov     rsi, r14
    lea     rdx, [rel gg_s_llama]
    mov     ecx, 5
    call    gg_eq
    test    eax, eax
    jz      .tokmodel_gm
    mov     qword [rel gg_spm], 1
    jmp     .kv
.tokmodel_gm:
%ifndef QWEN35
    mov     rdi, r13                    ; gemma4: BPE merges over SentencePiece-style
    mov     rsi, r14                    ; texts (gemma4 files only)
    lea     rdx, [rel gg_s_gemma4]
    mov     ecx, 6
    call    gg_eq
    test    eax, eax
    jz      .tokmodel_bad
    mov     qword [rel gg_spm], 1
    mov     qword [rel gg_gm4], 1
    jmp     .kv
%endif
.tokmodel_bad:
    FAIL    gg_e_tokmodel
.arch:
    mov     r13, rax
    mov     r14, rdx
%ifdef QWEN35
    mov     rdi, r13                    ; qwen3next: the qwen35moe layers, its keys under
    mov     rsi, r14                    ; its own prefix (gg_alias9)
    lea     rdx, [rel gg_s_qwen3next]
    mov     ecx, 9
    call    gg_eq
    test    eax, eax
    jz      .arch_nnext
    mov     qword [rel gg_next], 1
    jmp     .arch_moe
.arch_nnext:
    mov     rdi, r13                    ; qwen35moe: Qwen3.5 layers with a mixture of experts
    mov     rsi, r14
    lea     rdx, [rel gg_s_qwen35moe]
    mov     ecx, 9
    call    gg_eq
    mov     ebx, 2
    test    eax, eax
    jz      .arch_nmoe
.arch_moe:
    mov     ebx, 2
    mov     qword [rel gg_moe], 1
    jmp     .arch_ok
.arch_nmoe:
%endif
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_qwen35]      ; "qwen3": its first five characters
    mov     ecx, 5
    call    gg_eq
    mov     ebx, 1
    test    eax, eax
    jnz     .arch_ok
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_qwen35]
    mov     ecx, 6
    call    gg_eq
    mov     ebx, 2
    test    eax, eax
    jnz     .arch_ok
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_llama]
    mov     ecx, 5
    call    gg_eq
    mov     ebx, GA_LLAMA
    test    eax, eax
    jnz     .arch_ok
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_qwen2]
    mov     ecx, 5
    call    gg_eq
    mov     ebx, GA_QWEN2
    test    eax, eax
    jnz     .arch_ok
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_granite]
    mov     ecx, 7
    call    gg_eq
    mov     ebx, GA_GRANITE
    test    eax, eax
    jnz     .arch_ok
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_phi3]
    mov     ecx, 4
    call    gg_eq
    mov     ebx, GA_PHI3
    test    eax, eax
    jnz     .arch_ok
%ifndef QWEN35
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_gemma4]
    mov     ecx, 6
    call    gg_eq
    mov     ebx, GA_GEMMA4
    test    eax, eax
    jnz     .arch_ok
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_gptoss]
    mov     ecx, 7
    call    gg_eq
    mov     ebx, GA_GPTOSS
    test    eax, eax
    jnz     .arch_ok
%if GH_ON
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_graniteh]
    mov     ecx, 13
    call    gg_eq
    mov     ebx, GA_GRANITEH
    test    eax, eax
    jnz     .arch_ok
    mov     rdi, r13                    ; nemotron_h: granitehybrid's layers one block
    mov     rsi, r14                    ; each (gg_nemo 1), nemotron_h_moe: experts in
    lea     rdx, [rel gg_s_nemoh]       ; the FFN blocks (2)
    mov     ecx, 10
    call    gg_eq
    mov     r8d, 1
    test    eax, eax
    jnz     .arch_nm
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_nemoh]
    mov     ecx, 14
    call    gg_eq
    mov     r8d, 2
    test    eax, eax
    jz      .arch_bad
.arch_nm:
    mov     [rel gg_nemo], r8
    mov     ebx, GA_GRANITEH
    jmp     .arch_ok
.arch_bad:
%endif
%endif
    FAIL    gg_e_arch
.arch_ok:
    mov     [rel gg_arch], rbx
    jmp     .kv
.kv_template:
    cmp     r15d, 8
    jne     .kv_type
    call    gg_str
    mov     r13, rax
    mov     r14, rdx
    mov     rdi, rax
    mov     rsi, rdx
    call    gg_tpl_sniff                ; what the template is (llama / qwen2 files)
%if GH_ON
    cmp     qword [rel gg_nemo], 0      ; nemotron_h: ChatML with <think></think> after
    je      .tpl_nm                     ; its BOS (17)
    cmp     rax, 16
    jne     .tpl_nm
    mov     eax, 17
.tpl_nm:
%endif
    mov     [rel gg_tplk], rax
%ifdef QWEN35
    cmp     qword [rel gg_next], 0      ; qwen3next: ChatML that opens no think block
    je      .tpl_kind                   ; (Instruct, Coder); a thinking template is
    mov     rdi, r13                    ; none the engine knows
    mov     rsi, r14
    lea     rdx, [rel gg_s_think]
    call    gg_find
    test    eax, eax
    jz      .tpl_kind
    mov     qword [rel gg_tplk], 0
.tpl_kind:
%endif
    mov     rdi, r13
    mov     rsi, r14
    mov     rdx, 0xcbf29ce484222325
    call    gg_fnv
    mov     [rel gg_tplh], rax          ; (checked when the architecture is known)
    jmp     .kv
.kv_array:                              ; tokens, token types, merges
    cmp     r15d, 9
    jne     .kv_type
    call    gg_u32                      ; element type
    mov     r15d, eax
    call    gg_u64                      ; count
    mov     r13, rax
    shr     rax, 24                     ; at most 2^24 entries
    jnz     .kv_type
    mov     r14, [rel gg_pos]
    cmp     ebp, 12
    je      .kv_types
    cmp     r15d, 8                     ; strings
    jne     .kv_type
    mov     rdi, r13
    cmp     ebp, 13
    je      .kv_merges
    call    gg_walk_tokens
    mov     [rel gg_tok_txt], rax
    mov     [rel gg_tok_off], r14
    mov     [rel gg_tok_n], r13
    jmp     .kv
.kv_merges:
    call    gg_skip_strings
    mov     [rel gg_mg_off], r14
    mov     [rel gg_mg_n], r13
    jmp     .kv
.kv_types:
    cmp     r15d, 5                     ; INT32
    jne     .kv_type
    mov     [rel gg_tt_off], r14
    mov     [rel gg_tt_n], r13
    lea     rdi, [r13*4]
    call    gg_adv                      ; rax = the types
    xor     ecx, ecx                    ; id
    xor     edx, edx                    ; 1 + the last id that is not an UNUSED entry
.tt:
    cmp     rcx, r13
    jae     .tt_done
    inc     rcx
    cmp     dword [rax + rcx*4 - 4], GG_TOK_UNUSED
    cmovne  rdx, rcx
    jmp     .tt
.tt_done:
    mov     [rel gg_limit], rdx
    jmp     .kv
.kv_ext:                                ; tokenizer.ggml.pre, rope scaling types
    cmp     r15d, 8
    jne     .kv_type
    call    gg_str
    mov     r13, rax
    mov     r14, rdx
    cmp     ebp, KEY_PRE
    jne     .kv_scale
    mov     qword [rel gg_pre], 3       ; a pre-tokenizer the engine does not have
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_llamabpe]
    mov     ecx, gg_s_llamabpe_e - gg_s_llamabpe
    call    gg_eq
    mov     ebx, 1
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_qwen2]
    mov     ecx, 5
    call    gg_eq
    mov     ebx, 2
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13                    ; DeepSeek-R1-Distill-Qwen: Qwen2's expression
    mov     rsi, r14                    ; (llama.cpp: same pre type, other decoding)
    lea     rdx, [rel gg_s_r1qwen]
    mov     ecx, gg_s_r1qwen_e - gg_s_r1qwen
    call    gg_eq
    mov     ebx, 2
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13                    ; SmolLM2, Granite: digits alone, then GPT-2's
    mov     rsi, r14                    ; expression (llama.cpp's smollm and refact)
    lea     rdx, [rel gg_s_smollm]
    mov     ecx, 6
    call    gg_eq
    mov     ebx, 4
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_refact]
    mov     ecx, 6
    call    gg_eq
    mov     ebx, 4
    test    eax, eax
    jnz     .pre_ok
%ifndef QWEN35
    mov     rdi, r13                    ; dbrx (Granite 4): llama-bpe's expression
    mov     rsi, r14                    ; without its whole-token rule (llama.cpp)
    lea     rdx, [rel gg_s_dbrx]
    mov     ecx, 4
    call    gg_eq
    mov     ebx, 6
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13                    ; granite-docling (Granite 4.2): GPT-2's
    mov     rsi, r14                    ; expression
    lea     rdx, [rel gg_s_gdocl]
    mov     ecx, 15
    call    gg_eq
    mov     ebx, 7
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13                    ; tekken / pixtral (Nemotron 3): o200k's expression
    mov     rsi, r14                    ; without contractions, one digit at a time, and
    lea     rdx, [rel gg_s_tekken]      ; the whole-token rule (llama.cpp's TEKKEN)
    mov     ecx, 6
    call    gg_eq
    mov     ebx, 8
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_pixtral]
    mov     ecx, 7
    call    gg_eq
    mov     ebx, 8
    test    eax, eax
    jnz     .pre_ok
%endif
    mov     rdi, r13                    ; Phi-4-mini: o200k's expression (pretok.asm)
    mov     rsi, r14
    lea     rdx, [rel gg_s_gpt4o]
    mov     ecx, 6
    call    gg_eq
    mov     ebx, 5
    test    eax, eax
    jz      .kv
.pre_ok:
    mov     [rel gg_pre], rbx
    jmp     .kv
.kv_scale:
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_none]
    mov     ecx, 4
    call    gg_eq
    test    eax, eax
    jnz     .kv
    FAIL    gg_e_ropescale
.kv_spm:                                ; scores, bos_token_id, add_bos_token, add_space_prefix
    cmp     ebp, KEY_SCORES
    jne     .spm_bos
    cmp     r15d, 9                     ; an array of FLOAT32, at most 2^24 of them
    jne     .kv_type
    call    gg_u32
    cmp     eax, 6
    jne     .kv_type
    call    gg_u64
    mov     rcx, rax
    shr     rcx, 24
    jnz     .kv_type
    mov     rcx, [rel gg_pos]
    mov     [rel gg_sc_off], rcx
    mov     [rel gg_sc_n], rax
    lea     rdi, [rax*4]
    call    gg_adv
    jmp     .kv
.spm_bos:
    cmp     ebp, KEY_BOS
    jne     .spm_bool
    cmp     r15d, 4                     ; UINT32
    jne     .kv_type
    call    gg_u32
    mov     [rel gg_bos], rax
    jmp     .kv
.spm_bool:
    cmp     r15d, 7                     ; add_bos_token, add_space_prefix: BOOL
    jne     .kv_type
    mov     edi, 1
    call    gg_adv
    movzx   eax, byte [rax]
    test    eax, eax
    setnz   al
    lea     rcx, [rel gg_addbos]
    lea     rdx, [rel gg_addsp]
    cmp     ebp, KEY_ADDBOS
    cmovne  rcx, rdx
    mov     [rcx], rax
    jmp     .kv
.kv_type:
    mov     rax, [rel gg_kidx]
    jmp     gg_fail_key

.kv_done:
%ifdef QWEN35
    cmp     qword [rel gg_next], 0      ; qwen3next without full_attention_interval
    je      .interval_ok                ; (Unsloth's Instruct files): 4, as llama.cpp takes it
    bt      qword [rel gg_have], KEY_Q35_FIRST + 5
    jc      .interval_ok
    bts     qword [rel gg_have], KEY_Q35_FIRST + 5
    mov     qword [rel gg_q35 + 5*8], 4
.interval_ok:
%endif
%ifndef QWEN35
    cmp     qword [rel gg_yarn], 0      ; qwen3 YaRN: factor > 1 (finite) and an
    je      .no_yarn                    ; original context, or refused
    mov     eax, [rel gg_yarn + 8]
    cmp     eax, 0x3F800000
    jbe     .bad_yarn
    cmp     eax, 0x7F800000
    jae     .bad_yarn
    mov     rcx, [rel gg_yarn + 16]
    test    ecx, ecx
    jz      .bad_yarn
    mov     [rel g_arch_ys], eax
    mov     [rel g_arch_yoctx], ecx
    jmp     .no_yarn
.bad_yarn:
    FAIL    gg_e_yarn
.no_yarn:
%endif
    mov     rax, [rel gg_have]
    mov     rbx, [rel gg_arch]
    mov     ecx, KEY_REQUIRED
    cmp     ebx, 2
    jne     .req_fam
    or      ecx, 0x7F << 16             ; and keys 16..22
%ifdef QWEN35
    cmp     qword [rel gg_moe], 0       ; qwen35moe: no feed_forward_length; the four
    je      .req_fam                    ; expert keys instead
    and     ecx, ~(1 << 4)
    mov     rdx, [rel gg_moehave]
    not     rdx
    and     edx, 0xF
    jz      .req_fam
    bsf     eax, edx
    add     eax, KEY_MOE_X
    jmp     gg_fail_key
%endif
.req_fam:
    cmp     ebx, GA_LLAMA               ; llama, qwen2, granite, phi3: key_length may be
    jb      .req                        ; absent (head_dim = dim / heads); the
    and     ecx, ~(1 << 7)              ; pre-tokenizer must be named
    bts     rcx, KEY_PRE
    cmp     ebx, GA_GRANITE             ; granite: and its four scales
    jne     .req_gh
    mov     rdx, 0xF << KEY_GSCALE
    or      rcx, rdx
.req_gh:
%ifndef QWEN35
    cmp     ebx, GA_GRANITEH            ; granitehybrid: and its scales and the five
    jne     .req_spm                    ; ssm keys (16..20)
    mov     rdx, (0xF << KEY_GSCALE) | (0x1F << KEY_Q35_FIRST)
    cmp     qword [rel gg_nemo], 0      ; nemotron_h: no scales, no RoPE base (its
    je      .req_gh_or                  ; attention has no RoPE)
    mov     rdx, 0x1F << KEY_Q35_FIRST
    btr     rcx, 9
    bt      rax, 9
    jc      .req_gh_or
    mov     qword [rel gg_val + 9*8], 0x461C4000 ; (10000.0 for the tables nothing reads)
.req_gh_or:
    or      rcx, rdx
%endif
.req_spm:
    cmp     qword [rel gg_spm], 0       ; SentencePiece: scores, no merges, any
    je      .req                        ; pre-tokenizer (llama.cpp reads none)
    btr     rcx, 13
    btr     rcx, KEY_PRE
    bts     rcx, KEY_SCORES
%ifndef QWEN35
    cmp     qword [rel gg_gm4], 0       ; gemma4: its merges too
    je      .req
    bts     rcx, 13
%endif
.req:
    mov     rdx, rcx
    not     rax
    and     rdx, rax                    ; required and not seen
    jz      .req_ok
    bsf     rax, rdx                    ; the first one missing
%ifdef QWEN35
    cmp     qword [rel gg_moe], 0       ; qwen35moe: every name under its prefix
    je      .req_nmoe
    lea     ecx, [rax - KEY_Q35_FIRST]
    cmp     ecx, 7
    jae     .req_moe19
    add     eax, KEY_MOE - KEY_Q35_FIRST
    jmp     gg_fail_key
.req_moe19:
    lea     ecx, [rax - 1]
    cmp     ecx, 9
    jae     gg_fail_key
    add     eax, KEY_MOE + 7 - 1
    jmp     gg_fail_key
.req_nmoe:
%endif
    lea     ecx, [rax - 1]              ; a dimension key: its name under the file's prefix
    cmp     ecx, 9
    jae     gg_fail_key
    mov     ecx, KEY_ALIAS
    cmp     ebx, 2
    je      .req_alias
    mov     ecx, KEY_LLAMA
    cmp     ebx, GA_LLAMA
    je      .req_alias
    mov     ecx, KEY_QWEN2
    cmp     ebx, GA_QWEN2
    je      .req_alias
    mov     ecx, KEY_GRANITE
    cmp     ebx, GA_GRANITE
    je      .req_alias
    mov     ecx, KEY_PHI3
    cmp     ebx, GA_PHI3
%ifndef QWEN35
    je      .req_alias
    mov     ecx, KEY_GH - 1
    cmp     ebx, GA_GRANITEH
    je      .req_alias
    mov     ecx, KEY_GEMMA
    cmp     ebx, GA_GEMMA4
    je      .req_alias
    mov     ecx, KEY_GO
    cmp     ebx, GA_GPTOSS
%endif
    jne     gg_fail_key
.req_alias:
    add     eax, ecx
    jmp     gg_fail_key
.req_ok:
    mov     rax, [rel gg_pfx]           ; no key under another architecture's prefix
    lea     ecx, [rbx - 1]
    mov     edx, 1
    shl     edx, cl
%ifdef QWEN35
    cmp     qword [rel gg_moe], 0       ; qwen35moe: its own prefix (bit 6)
    je      .pfx_nmoe
    mov     edx, 64
.pfx_nmoe:
%endif
    not     rdx
    test    rax, rdx
    jnz     gg_fail_meta
%ifndef QWEN35
    cmp     ebx, GA_GPTOSS              ; gpt-oss: its expert keys and window; with
    jne     .go_keys                    ; YaRN its factor and original context
    mov     rax, [rel gg_gohave]
    mov     ecx, 0xF
    bt      rax, 4
    jnc     .go_need
    cmp     qword [rel gg_go + 4*8], 0
    je      .go_need
    or      ecx, 0x60
.go_need:
    not     rax
    and     rax, rcx
    jz      .go_keys
    bsf     rax, rax
    add     eax, KEY_GOX
    jmp     gg_fail_key
.go_keys:
%endif
    cmp     qword [rel gg_spm], 0       ; SentencePiece: llama files only
    je      .not_spm
%ifndef QWEN35
    xor     eax, eax                    ; (gemma4's vocabulary: gemma4 files, and they
    cmp     ebx, GA_GEMMA4              ; have no other)
    sete    al
    cmp     rax, [rel gg_gm4]
    jne     .spm_arch
    test    eax, eax
    jnz     .pre_known
%endif
    cmp     ebx, GA_LLAMA
    je      .pre_known
.spm_arch:
    FAIL    gg_e_spmarch
.not_spm:
%ifndef QWEN35
    cmp     ebx, GA_GEMMA4
    je      .spm_arch
%endif
    cmp     ebx, GA_LLAMA
    jb      .tpl_hash
    cmp     qword [rel gg_pre], 3       ; llama, qwen2, granite, phi3: a pre-tokenizer it has,
    jne     .pre_known                  ; a chat template it knows by its tokens
    FAIL    gg_e_pre
.pre_known:
    cmp     qword [rel gg_tplk], 0
    jne     .tensors
    FAIL    gg_e_template2
.tpl_hash:
%ifdef QWEN35
    cmp     qword [rel gg_next], 0      ; qwen3next: ChatML without a system message (kind 6,
    je      .tpl_builtin                ; compiled by gg_tpl_compile)
    cmp     qword [rel gg_tplk], 6
    je      .tensors
    jmp     .tpl_bad
.tpl_builtin:
%endif
    lea     rcx, [rel gg_templates]     ; the built-in template stands for the file's
    lea     rdx, [rel gg_templates35]
    cmp     ebx, 2
    cmove   rcx, rdx
    mov     rax, [rel gg_tplh]
.tpl:
    mov     rdx, [rcx]
    test    rdx, rdx
    jz      .tpl_bad
    add     rcx, 8
    cmp     rdx, rax
    jne     .tpl
    jmp     .tensors
.tpl_bad:
    FAIL    gg_e_template

    ; ---- tensor table ----
.tensors:
    mov     r12, [rel gg_nt]
.tn:
    test    r12, r12
    jz      .tn_done
    dec     r12
    call    gg_str
    mov     rdi, rax
    mov     rsi, rdx
    call    gg_classify                 ; -> rax = record, or -1: not ours
    mov     r13, rax
    call    gg_u32                      ; dimensions
    cmp     eax, 4
    ja      gg_fail_meta
    mov     r14d, eax
    xor     ebx, ebx                    ; d0
    xor     ebp, ebp                    ; d1
    xor     r15d, r15d
%if GG_D2
    mov     qword [rel gg_d2], 0        ; (the third dimension, until the record is written)
%endif
.dims:
    cmp     r15d, r14d
    jae     .dims_done
    call    gg_u64
    test    r15d, r15d
    cmovz   rbx, rax
    cmp     r15d, 1
    cmove   rbp, rax
%if GG_D2
    cmp     r15d, 2
    jne     .dims_n2
    mov     [rel gg_d2], rax
.dims_n2:
%endif
    inc     r15d
    jmp     .dims
.dims_done:
    call    gg_u32                      ; type
    mov     r15d, eax
    call    gg_u64                      ; offset in the data section
    test    r13, r13
    js      .tn
    imul    rcx, r13, TN_SIZE
    lea     rdx, [rel gg_tens]
    add     rcx, rdx
    cmp     qword [rcx + TN_SEEN], 0
    jne     gg_fail_meta                ; named twice
    mov     [rcx + TN_OFF], rax
    mov     [rcx + TN_TYPE], r15
    mov     [rcx + TN_D0], rbx
    mov     [rcx + TN_D1], rbp
    lea     eax, [r14 + 1]
    mov     [rcx + TN_SEEN], rax
%if GG_D2
    mov     rax, [rel gg_d2]
    mov     [rcx + TN_D2], rax
%endif
    jmp     .tn
.tn_done:
%if GG_D2
    mov     qword [rel gg_d2], 0
%endif
%ifndef QWEN35
    cmp     qword [rel gg_arch], GA_GPTOSS ; gpt-oss: the experts' shape (gptoss.inc
    jne     .go_moe_ok                  ; limits); hidden_dim is their width
    mov     rax, [rel gg_go]            ; experts
    mov     rcx, [rel gg_go + 8]        ; used
    mov     rdx, [rel gg_go + 16]       ; width
    lea     r8, [rax - 1]
    cmp     r8, GO_MAX_E
    jae     .go_moe_bad
    lea     r8, [rcx - 1]
    cmp     r8, GO_MAX_K
    jae     .go_moe_bad
    cmp     rcx, rax
    ja      .go_moe_bad
    test    rdx, rdx
    jz      .go_moe_bad
    test    edx, 31
    jnz     .go_moe_bad
    cmp     rdx, GO_MAX_F
    ja      .go_moe_bad
    mov     [rel gg_val + 4*8], rdx
    jmp     .go_moe_ok
.go_moe_bad:
    FAIL    gg_e_gomoe
.go_moe_ok:
%endif
%ifdef QWEN35
    cmp     qword [rel gg_moe], 0       ; qwen35moe: the experts' shape (moe.inc limits); the
    je      .moe_ok                     ; shared expert is the layer's dense FFN
    mov     rax, [rel gg_moev]          ; experts
    mov     rcx, [rel gg_moev + 8]      ; used
    mov     rdx, [rel gg_moev + 16]     ; width
    lea     r8, [rax - 1]
    cmp     r8, MOE_MAX_E
    jae     .moe_bad
    lea     r8, [rcx - 1]
    cmp     r8, MOE_MAX_K
    jae     .moe_bad
    cmp     rcx, rax
    ja      .moe_bad
    test    rdx, rdx
    jz      .moe_bad
    test    edx, 255
    jnz     .moe_bad
    cmp     rdx, MOE_MAX_F
    ja      .moe_bad
    mov     rax, [rel gg_moev + 24]     ; the shared expert's width: the header's hidden_dim
    mov     [rel gg_val + 4*8], rax
    jmp     .moe_ok
.moe_bad:
    FAIL    gg_e_moe
.moe_ok:
%else
    cmp     qword [rel gg_arch], GA_GRANITEH ; granitehybrid: KV heads per layer, 0 for a
    jne     .gh_ok                      ; Mamba-2 layer and one number for the others;
    mov     rax, [rel gg_ghexp]         ; no experts, no RoPE (Granite 4.0-H dense)
    cmp     qword [rel gg_nemo], 2      ; (nemotron_h_moe: experts, refused below)
    jne     .gh_exp
    xor     eax, eax
.gh_exp:
    or      rax, [rel gg_ghrope]
    jnz     .gh_bad
    mov     rcx, [rel gg_gm_nkvh]
    test    rcx, rcx
    jz      .gh_bad
    cmp     rcx, [rel gg_val + 1*8]
    jne     .gh_bad
    lea     r8, [rel gg_gm_kvh]
    xor     edx, edx                    ; the attention layers' KV heads
.gh_kv:
    test    rcx, rcx
    jz      .gh_kv_done
    dec     rcx
    movzx   eax, byte [r8 + rcx]
    test    eax, eax
    jz      .gh_kv
    test    edx, edx
    jz      .gh_kv_set
    cmp     eax, edx
    jne     .gh_bad
.gh_kv_set:
    mov     edx, eax
    jmp     .gh_kv
.gh_kv_done:
    test    edx, edx
    jz      .gh_bad
    mov     [rel gg_val + 6*8], rdx
    cmp     qword [rel gg_nemo], 0
    je      .gh_ok
    cmp     qword [rel gg_nemo], 2      ; nemotron_h_moe: experts not yet
    jne     .gh_nm
    FAIL    gg_e_nmmoe
.gh_nm:
    call    gg_nm_remap
    jmp     .gh_ok
.gh_bad:
    FAIL    gg_e_gh
.gh_ok:
%endif
    mov     rax, [rel gg_pos]           ; tensor data: the next multiple of the alignment
    sub     rax, [rel gg_base]
    mov     rcx, [rel gg_align]
    dec     rcx
    add     rax, rcx
    jc      gg_fail_meta
    not     rcx
    and     rax, rcx
    mov     [rel gg_data], rax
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

%ifdef QWEN35
; gg_alias9(rdi = name, rsi = length, rdx = prefix, rcx = other prefix: 9 bytes each)
; -> rax = the name, or, when it is the prefix, a dot and more, a copy in gg_name
; with the other prefix in front (names up to 63 bytes). Leaf; clobbers r8-r10.
gg_alias9:
    mov     rax, rdi
    cmp     rsi, 10
    jb      .ret
    cmp     rsi, 63
    ja      .ret
    cmp     byte [rdi + 9], '.'
    jne     .ret
    xor     r8d, r8d
.cmp:
    mov     r9b, [rdi + r8]
    cmp     r9b, [rdx + r8]
    jne     .ret
    inc     r8d
    cmp     r8d, 9
    jb      .cmp
    lea     r10, [rel gg_name]
    xor     r8d, r8d
.cp:
    mov     r9b, [rdi + r8]
    cmp     r8d, 9
    jae     .put
    mov     r9b, [rcx + r8]
.put:
    mov     [r10 + r8], r9b
    inc     r8
    cmp     r8, rsi
    jb      .cp
    mov     byte [r10 + r8], 0
    mov     rax, r10
.ret:
    ret
%endif

%if GH_ON
; gg_nm_remap: a nemotron_h file. A layer is attention (KV heads), FFN (a width)
; or Mamba-2 (neither); an FFN block joins the mixer before it as one engine
; layer (aarch64/gguf.s: gg_nm_map, mixer then FFN or 0xFF), every FFN block one
; width (gg_val + 4*8), a multiple of 32, with no gate. The tensor records and
; KV heads are rewritten in engine-layer order: the mixer's records, then the
; FFN block's attn_norm as ffn_norm, ffn_up as both gate and up (the engine
; reads one hidden-rows matrix, gg_walk writes it once) and ffn_down; a layer
; with no FFN block gets the first FFN block's records (gg_walk lays out their
; places and writes nothing there). gg_val + 1*8 becomes the engine's layers.
gg_nm_remap:
    push    rbx
    push    rbp
    push    r12
    mov     r8, [rel gg_gm_nff]
    cmp     r8, [rel gg_val + 1*8]
    jne     .bad
    mov     r9, [rel gg_val + 4*8]      ; the width
    test    r9, r9
    jz      .bad
    test    r9d, 31
    jnz     .bad
    lea     r10, [rel gg_gm_kvh]
    lea     r11, [rel gg_gm_ffa]
    lea     rbx, [rel gg_nm_map]
    xor     ecx, ecx                    ; file layer
    xor     edx, edx                    ; engine layers
    mov     rsi, -1                     ; the engine layer that may take an FFN block
    mov     rdi, -1                     ; the first FFN block's file layer
.lp:
    cmp     rcx, r8
    jae     .walked
    mov     eax, [r11 + rcx*4]
    test    eax, eax
    jz      .mixer
    cmp     byte [r10 + rcx], 0         ; attention and an FFN width: not one block
    jne     .bad
    cmp     rax, r9
    jne     .bad
    test    rsi, rsi                    ; an FFN block with no mixer before it
    js      .bad
    imul    eax, ecx, TN_PER_LAYER * TN_SIZE ; a gate: not this FFN
    lea     r12, [rel gg_tens]
    cmp     qword [r12 + rax + K_GATE * TN_SIZE + TN_SEEN], 0
    jne     .bad
    mov     [rbx + rsi*2 + 1], cl
    mov     rsi, -1
    test    rdi, rdi
    jns     .next
    mov     rdi, rcx
    jmp     .next
.mixer:
    mov     [rbx + rdx*2], cl
    mov     byte [rbx + rdx*2 + 1], 0xFF
    mov     rsi, rdx
    inc     edx
.next:
    inc     ecx
    jmp     .lp
.walked:
    test    rdi, rdi
    js      .bad
    mov     [rel gg_nmlayers], rdx
    mov     [rel gg_val + 1*8], rdx
    ; the first FFN block's records (a no-FFN layer's stand-ins), before any is moved
    imul    eax, edi, TN_PER_LAYER * TN_SIZE
    lea     rsi, [rel gg_tens]
    add     rsi, rax
    lea     rdi, [rel gg_nm_dummy]
    mov     ecx, TN_SIZE / 8
    push    rsi
    rep     movsq                       ; attn_norm (kind 0)
    mov     rsi, [rsp]
    add     rsi, K_UP * TN_SIZE
    mov     ecx, 2 * TN_SIZE / 8        ; up, down (kinds 9, 10)
    rep     movsq
    pop     rsi
    xor     ebp, ebp                    ; engine layer
.mv:
    cmp     rbp, [rel gg_nmlayers]
    jae     .done
    movzx   eax, byte [rbx + rbp*2]     ; the mixer's file layer (>= rbp: in place)
    movzx   ecx, byte [r10 + rax]
    mov     [r10 + rbp], cl
    lea     r12, [rel gg_tens]
    imul    esi, eax, TN_PER_LAYER * TN_SIZE
    add     rsi, r12
    imul    edi, ebp, TN_PER_LAYER * TN_SIZE
    add     rdi, r12
    cmp     rsi, rdi
    je      .ffn
    mov     ecx, TN_PER_LAYER * TN_SIZE / 8
    rep     movsq
.ffn:
    imul    edi, ebp, TN_PER_LAYER * TN_SIZE
    add     rdi, r12                    ; the engine layer's records
    movzx   eax, byte [rbx + rbp*2 + 1]
    lea     rsi, [rel gg_nm_dummy]
    cmp     eax, 0xFF
    je      .stand
    imul    eax, eax, TN_PER_LAYER * TN_SIZE
    lea     rsi, [r12 + rax]            ; the FFN block's (a later file layer)
    push    rdi
    lea     rdi, [rel gg_nm_dummy + 3 * TN_SIZE] ; (a copy: attn_norm, up, down)
    mov     ecx, TN_SIZE / 8
    push    rsi
    rep     movsq
    mov     rsi, [rsp]
    add     rsi, K_UP * TN_SIZE
    mov     ecx, 2 * TN_SIZE / 8
    rep     movsq
    pop     rsi
    pop     rdi
    lea     rsi, [rel gg_nm_dummy + 3 * TN_SIZE]
.stand:
    push    rdi
    push    rsi
    add     rdi, K_FFN_NORM * TN_SIZE
    mov     ecx, TN_SIZE / 8
    rep     movsq
    mov     rsi, [rsp]
    add     rsi, TN_SIZE                ; up -> gate and up
    mov     rdi, [rsp + 8]
    add     rdi, K_GATE * TN_SIZE
    mov     ecx, TN_SIZE / 8
    rep     movsq
    mov     rsi, [rsp]
    add     rsi, TN_SIZE
    mov     ecx, 2 * TN_SIZE / 8        ; up, down
    rep     movsq
    pop     rsi
    pop     rdi
    inc     ebp
    jmp     .mv
.done:
    pop     r12
    pop     rbp
    pop     rbx
    ret
.bad:
    FAIL    gg_e_nm

; gg_alias_nm(rdi = name, rsi = length) -> rax, rdx: a nemotron_h.* or nemotron_h_moe.*
; name as the same key under granitehybrid. (a copy in gg_name, names up to 63
; bytes), else the name as it is (aarch64/gguf.s gg_alias_nm). Leaf; clobbers r8-r11.
gg_alias_nm:
    mov     rax, rdi
    mov     rdx, rsi
    lea     r10, [rel gg_s_nemoh]
    mov     r11d, 15                    ; "nemotron_h_moe."
    cmp     rsi, r11
    jbe     .short
    xor     r8d, r8d
.c15:
    mov     r9b, [rdi + r8]
    cmp     r9b, [r10 + r8]
    jne     .short
    inc     r8d
    cmp     r8d, r11d
    jb      .c15
    jmp     .copy
.short:
    mov     r11d, 10                    ; "nemotron_h", then a dot
    cmp     rsi, 11
    jbe     .ret
    xor     r8d, r8d
.c10:
    mov     r9b, [rdi + r8]
    cmp     r9b, [r10 + r8]
    jne     .ret
    inc     r8d
    cmp     r8d, r11d
    jb      .c10
    cmp     byte [rdi + r11], '.'
    jne     .ret
    inc     r11d
.copy:
    mov     r9, rsi
    sub     r9, r11                     ; the rest after the prefix
    lea     r8, [r9 + 14]               ; "granitehybrid." + rest
    cmp     r8, 63
    ja      .ret
    push    rsi
    push    rdi
    push    rcx
    lea     r10, [rel gg_name]
    mov     rdx, r8
    lea     rsi, [rel gg_s_graniteh]
    mov     rdi, r10
    mov     ecx, 13
    rep     movsb
    mov     byte [rdi], '.'
    inc     rdi
    mov     rsi, [rsp + 8]
    add     rsi, r11
    mov     rcx, r9
    rep     movsb
    mov     byte [rdi], 0
    pop     rcx
    pop     rdi
    pop     rsi
    mov     rax, r10
.ret:
    ret
%endif

; gg_fail_key(rax = key index): "error: GGUF metadata key NAME is missing or has an unexpected type"
gg_fail_key:
    lea     rcx, [rel gg_keys]
    shl     rax, 4
    add     rcx, rax
    push    qword [rcx + 8]
    push    qword [rcx]
%ifdef QWEN35
    cmp     qword [rel gg_next], 0      ; qwen3next: the name under its own prefix
    je      .named
    mov     rdi, [rsp]
    mov     rsi, [rsp + 8]
    lea     rdx, [rel gg_s_qwen35moe]
    lea     rcx, [rel gg_s_qwen3next]
    call    gg_alias9
    mov     [rsp], rax
.named:
%endif
    call    gg_mb_start
    lea     rsi, [rel gg_m_key1]
    call    gg_mb_cstr
    pop     rsi
    pop     rdx
    call    gg_mb_mem
    lea     rsi, [rel gg_m_key2]
    call    gg_mb_cstr
    call    gg_mb_end
    jmp     gg_fail

; ----------------------------------------------------------------------------
; gg_classify(rdi = name, rsi = length) -> rax = index of the tensor's record,
; or -1 for a tensor the engine does not read. "output.weight" fails in a
; Qwen3.5 file.
; ----------------------------------------------------------------------------
gg_classify:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     rbp, rsi
    lea     rdx, [rel gg_n_emb]
    mov     ecx, gg_n_emb_e - gg_n_emb
    call    gg_eq
    mov     r12d, TN_EMB
    test    eax, eax
    jnz     .ret
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_onorm]
    mov     ecx, gg_n_onorm_e - gg_n_onorm
    call    gg_eq
    mov     r12d, TN_ONORM
    test    eax, eax
    jnz     .ret
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_output]
    mov     ecx, gg_n_output_e - gg_n_output
    call    gg_eq
    test    eax, eax
    jz      .ropef
    mov     r12d, TN_OUT                ; an untied LM head: not in a Qwen3.5 file
%ifdef QWEN35
    cmp     qword [rel gg_moe], 0       ; (qwen35moe files have one)
    jne     .ret
%endif
    cmp     qword [rel gg_arch], 2
    jne     .ret
    FAIL    gg_e_untied
.ropef:
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_ropef]
    mov     ecx, gg_n_ropef_e - gg_n_ropef
    call    gg_eq
    mov     r12d, TN_ROPEF
    test    eax, eax
    jnz     .ret
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_ropes]
    mov     ecx, gg_n_ropes_e - gg_n_ropes
    call    gg_eq
    mov     r12d, TN_ROPES
    test    eax, eax
    jnz     .ret
%if ARCH_GG
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_ple]
    mov     ecx, gg_n_ple_e - gg_n_ple
    call    gg_eq
    mov     r12d, TN_PLE
    test    eax, eax
    jnz     .ret
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_plep]
    mov     ecx, gg_n_plep_e - gg_n_plep
    call    gg_eq
    mov     r12d, TN_PLEP
    test    eax, eax
    jnz     .ret
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_plen]
    mov     ecx, gg_n_plen_e - gg_n_plen
    call    gg_eq
    mov     r12d, TN_PLEN
    test    eax, eax
    jnz     .ret
%endif
.blk:
    mov     r12, -1
    cmp     rbp, 6                      ; "blk.N.x"
    jb      .ret
    cmp     dword [rbx], 0x2e6b6c62     ; "blk."
    jne     .ret
    lea     rsi, [rbx + 4]              ; digits
    lea     rdi, [rbx + rbp]            ; end
    xor     r13d, r13d                  ; layer
    xor     ecx, ecx                    ; digits seen
.dig:
    cmp     rsi, rdi
    jae     .ret
    movzx   eax, byte [rsi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .dig_done
    imul    r13d, r13d, 10
    add     r13d, eax
    inc     ecx
    inc     rsi
    cmp     r13d, MODEL_MAX_LAYERS
    jae     .ret
    jmp     .dig
.dig_done:
    test    ecx, ecx
    jz      .ret
    cmp     byte [rsi], '.'
    jne     .ret
    inc     rsi                         ; suffix
    mov     rbx, rsi
    sub     rdi, rsi
    mov     rbp, rdi
    xor     r14d, r14d                  ; kind
.sfx:
    lea     rax, [rel gg_suffixes]
    mov     rdx, [rax + r14*8]
    test    rdx, rdx
    jz      .ret
    mov     rcx, [rax + r14*8 + 8]
    mov     rdi, rbx
    mov     rsi, rbp
    call    gg_eq
    test    eax, eax
    jnz     .sfx_ok
    add     r14d, 2
    jmp     .sfx
.sfx_ok:
    shr     r14d, 1
    imul    r12d, r13d, TN_PER_LAYER
    add     r12d, r14d
.ret:
    mov     rax, r12
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_tname(edi = record) -> rsi = the tensor's name, rdx = its length (gg_name)
gg_tname:
    lea     rsi, [rel gg_n_emb]
    mov     edx, gg_n_emb_e - gg_n_emb
    cmp     edi, TN_EMB
    je      .ret
    lea     rsi, [rel gg_n_onorm]
    mov     edx, gg_n_onorm_e - gg_n_onorm
    cmp     edi, TN_ONORM
    je      .ret
    lea     rsi, [rel gg_n_output]
    mov     edx, gg_n_output_e - gg_n_output
    cmp     edi, TN_OUT
    je      .ret
    lea     rsi, [rel gg_n_ropef]
    mov     edx, gg_n_ropef_e - gg_n_ropef
    cmp     edi, TN_ROPEF
    je      .ret
    lea     rsi, [rel gg_n_ropes]
    mov     edx, gg_n_ropes_e - gg_n_ropes
    cmp     edi, TN_ROPES
    je      .ret
    lea     rsi, [rel gg_n_ple]
    mov     edx, gg_n_ple_e - gg_n_ple
    cmp     edi, TN_PLE
    je      .ret
    lea     rsi, [rel gg_n_plep]
    mov     edx, gg_n_plep_e - gg_n_plep
    cmp     edi, TN_PLEP
    je      .ret
    lea     rsi, [rel gg_n_plen]
    mov     edx, gg_n_plen_e - gg_n_plen
    cmp     edi, TN_PLEN
    je      .ret
    mov     eax, edi
    xor     edx, edx
    mov     ecx, TN_PER_LAYER
    div     ecx                         ; eax = layer, edx = kind
    push    rdx
    lea     rdi, [rel gg_name]
    mov     dword [rdi], 0x2e6b6c62     ; "blk."
    add     rdi, 4
    mov     ecx, 10
    xor     edx, edx
    div     ecx                         ; eax = layer / 10, edx = last digit
    mov     r8d, edx
    xor     edx, edx
    div     ecx                         ; eax = hundreds, edx = tens
    test    eax, eax
    jz      .no100
    add     al, '0'
    mov     [rdi], al
    inc     rdi
    jmp     .tens
.no100:
    test    edx, edx
    jz      .ones
.tens:
    add     dl, '0'
    mov     [rdi], dl
    inc     rdi
.ones:
    add     r8b, '0'
    mov     [rdi], r8b
    mov     byte [rdi + 1], '.'
    add     rdi, 2
    pop     rdx
    lea     rax, [rel gg_suffixes]
    shl     edx, 4
    mov     rsi, [rax + rdx]
    mov     rcx, [rax + rdx + 8]
    rep     movsb
    lea     rsi, [rel gg_name]
    mov     rdx, rdi
    sub     rdx, rsi
.ret:
    ret

; ----------------------------------------------------------------------------
; gg_tensor(edi = record, esi = type wanted (-1: a matrix of any type the
; loader converts), rdx = first dimension (weights per row), rcx = second
; (rows; 0: a vector)) -> rax = address of the tensor's data; the record's
; TN_PTR and TN_SRS (bytes of a row in the file) are set. Fails with a line
; naming the tensor if it is missing, of another type or shape, or not inside
; the file. The order and lines of aarch64/gguf.s gg_tensor.
; ----------------------------------------------------------------------------
gg_tensor:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    imul    r12, rbx, TN_SIZE
    lea     rax, [rel gg_tens]
    add     r12, rax                    ; the record
    mov     r13, rdx                    ; K
    mov     r14, rcx                    ; M
    lea     rbp, [rel gg_m_missing]
    cmp     qword [r12 + TN_SEEN], 0
    je      .named
    mov     rax, [r12 + TN_TYPE]
    cmp     esi, -1
    je      .matrix
    cmp     rax, rsi
    jne     .type
    cmp     esi, GT_MXFP4               ; MXFP4 (gpt-oss's experts): 17 bytes per 32
    jne     .f32
    test    r13d, 31
    jnz     .type
    mov     r9, r13
    shr     r9, 5
    imul    r9, r9, 17
    mov     r8, r9
    imul    r8, r14
    jmp     .shape
.f32:
    lea     r8, [r13*4]                 ; F32 vector / matrix: 4 bytes a weight
    mov     r9, r8                      ; bytes of a row
    test    r14, r14
    jz      .shape
    imul    r8, r14
    jmp     .shape
.matrix:
    lea     rcx, [rel gg_fmt]
.fmt:
    movzx   edx, byte [rcx]
    cmp     edx, 0xFF
    je      .type
    cmp     rdx, rax
    je      .fmt_ok
    add     rcx, 4
    jmp     .fmt
.fmt_ok:
    movzx   r8d, byte [rcx + 1]         ; bytes of a block
    movzx   r9d, word [rcx + 2]         ; weights in a block
    mov     rax, r13
    xor     edx, edx
    div     r9
    test    rdx, rdx
    jnz     .type
    imul    rax, r8
    mov     r9, rax                     ; bytes of a row
    imul    rax, r14
    mov     r8, rax                     ; bytes
.shape:
    lea     rbp, [rel gg_m_shape]
    cmp     [r12 + TN_D0], r13
    jne     .named
%if GG_D2
    mov     rax, [rel gg_d2]            ; a stack of gg_d2 matrices: [K, M / gg_d2, gg_d2]
    test    rax, rax
    jz      .shape2
    cmp     qword [r12 + TN_SEEN], 4
    jne     .named
    cmp     [r12 + TN_D2], rax
    jne     .named
    mov     rax, [r12 + TN_D1]
    mul     qword [rel gg_d2]
    jc      .named
    cmp     rax, r14
    jne     .named
    jmp     .place
.shape2:
%endif
    mov     eax, 2
    test    r14, r14
    jz      .nd
    inc     eax
.nd:
    cmp     [r12 + TN_SEEN], rax
    jne     .named
    test    r14, r14
    jz      .place
    cmp     [r12 + TN_D1], r14
    jne     .named
.place:
    mov     rax, [r12 + TN_OFF]
    add     rax, [rel gg_data]
    jc      .range
    mov     rcx, [rel gg_fsize]
    cmp     rax, rcx
    ja      .range
    sub     rcx, rax
    cmp     r8, rcx
    ja      .range
    add     rax, [rel gg_base]
    mov     [r12 + TN_PTR], rax
    mov     [r12 + TN_SRS], r9
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.range:
    FAIL    gg_e_range
.type:
    ; "error: GGUF tensor NAME has type T, which is not supported"
    call    gg_mb_start
    lea     rsi, [rel gg_m_tensor]
    call    gg_mb_cstr
    mov     edi, ebx
    call    gg_tname
    call    gg_mb_mem
    lea     rsi, [rel gg_m_type]
    call    gg_mb_cstr
    mov     rax, [r12 + TN_TYPE]
    lea     rsi, [rel gg_type_names]
.tn_lp:
    movzx   ecx, byte [rsi]
    cmp     ecx, 0xFF
    je      .tn_num
    inc     rsi
    cmp     rcx, rax
    je      .tn_found
.tn_skip:
    cmp     byte [rsi], 0
    lea     rsi, [rsi + 1]
    jne     .tn_skip
    jmp     .tn_lp
.tn_found:
    call    gg_mb_cstr
    jmp     .tn_end
.tn_num:                                ; a type without a name here: its number
    lea     rsi, [rel gg_name + 63]
    mov     byte [rsi], 0
    mov     ecx, 10
.num:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .num
    call    gg_mb_cstr
.tn_end:
    lea     rsi, [rel gg_m_type2]
    call    gg_mb_cstr
    mov     rax, [rel gg_mbp]           ; (gg_m_type2 holds the newline)
    mov     byte [rax], 0
    lea     rax, [rel gg_msg]
    jmp     gg_fail
.named:
    call    gg_mb_start
    lea     rsi, [rel gg_m_tensor]
    call    gg_mb_cstr
    mov     edi, ebx
    call    gg_tname
    call    gg_mb_mem
    mov     rsi, rbp
    call    gg_mb_cstr
    call    gg_mb_end
    jmp     gg_fail

; gg_rec(edi = record) -> rax = its address. Leaf.
gg_rec:
    imul    eax, edi, TN_SIZE
    lea     rcx, [rel gg_tens]
    add     rax, rcx
    ret

; ----------------------------------------------------------------------------
; gg_header -> eax = 0, or 1: the image is the header alone (dimensions the
; engine refuses, or a file for the other build: model_init says which).
; The .asmbin header of the model in gg_hdr (offsets come with the layout).
; ----------------------------------------------------------------------------
gg_header:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel gg_hdr]
    mov     dword [rbx + GH_MAGIC], ASMBIN_MAGIC
    mov     dword [rbx + GH_VERSION], 2
    cmp     qword [rel gg_arch], GA_LLAMA ; llama, qwen2 without key_length: dim / heads
    jb      .hd_ok
    bt      qword [rel gg_have], 7
    jc      .hd_ok
    mov     rcx, [rel gg_val + 5*8]
    test    rcx, rcx
    jz      .hd_ok                      ; (the zero check below says so)
    mov     rax, [rel gg_val + 3*8]
    xor     edx, edx
    div     rcx
    mov     [rel gg_val + 7*8], rax
.hd_ok:
    lea     rsi, [rel gg_hdr_fields]    ; dim, hidden, layers, heads, kv heads, head dim
    lea     rdi, [rbx + GH_DIM]
    mov     ecx, 6
.fields:
    movzx   eax, byte [rsi]
    lea     rdx, [rel gg_val]
    mov     rax, [rdx + rax*8]
    mov     rdx, rax
    shr     rdx, 31
    jnz     gg_fail_meta
    mov     [rdi], eax
    inc     rsi
    add     rdi, 4
    dec     ecx
    jnz     .fields
    mov     rax, [rel gg_tok_n]
    mov     [rbx + GH_VOCAB], eax
    mov     rax, [rel gg_val + 2*8]     ; the file's context, at most 2^20
    mov     ecx, 1 << 20
    cmp     rax, rcx
    cmova   rax, rcx
    mov     rcx, [rel gg_p3 + 16]     ; phi3: never past the LongRoPE original context,
    test    rcx, rcx                    ; where the short factors are the ones that apply
    jz      .octx
    cmp     rax, rcx
    cmova   rax, rcx
.octx:
    mov     [rbx + GH_MAX_SEQ], eax
    mov     rax, [rel gg_val + 8*8]
%if ARCH_GG
    mov     [rel gg_gh_eps], rax        ; (the file's: a Mamba-2 layer's gated norm)
    cmp     qword [rel gg_arch], GA_GRANITE
    je      .eps_g
    cmp     qword [rel gg_arch], GA_GRANITEH
    jne     .eps_ok
    cmp     qword [rel gg_nemo], 0      ; (nemotron_h: no scales)
    jne     .eps_ok
.eps_g:
    call    gg_granite                  ; eps / residual_scale^2
.eps_ok:
%endif
    mov     [rbx + GH_EPS], eax
    mov     rax, [rel gg_val + 9*8]
    mov     [rbx + GH_THETA], eax
%ifndef QWEN35
    cmp     qword [rel gg_arch], GA_GEMMA4 ; gemma4: the sliding-window layers' shape
    jne     .not_gm                     ; in the header, the global layers' apart
    call    gg_header_gm
.not_gm:
    cmp     qword [rel gg_arch], GA_GPTOSS ; gpt-oss: the shape gptoss.inc runs
    jne     .not_go
    call    gg_header_go
.not_go:
    cmp     qword [rel gg_arch], GA_GRANITEH ; granitehybrid: the Mamba-2 shape
    jne     .not_gh
    call    gg_header_gh
.not_gh:
%endif
    mov     dword [rbx + GH_EOS_1], TOK_IM_END
    mov     dword [rbx + GH_EOS_2], TOK_ENDOFTEXT
    mov     dword [rbx + GH_HT_MASK], MODEL_HT_MASK
    mov     dword [rbx + GH_FLAGS], HDR_FLAG_TIED_EMB | HDR_FLAG_QK_NORM | HDR_FLAG_FP16_SCALES
    cmp     qword [rel gg_arch], GA_LLAMA ; llama, qwen2: the end-of-turn ids come from
    jb      .not_fam                    ; the template (gg_tpl_compile)
    mov     dword [rbx + GH_EOS_1], 0
    mov     dword [rbx + GH_EOS_2], 0
.not_fam:
    cmp     qword [rel gg_arch], 2
    jne     .sane

    ; ---- Qwen3.5: version 3 with a layer table (scripts/ASMBIN_V3.md) ----
    mov     dword [rbx + GH_VERSION], 3
    mov     qword [rbx + GH_TABLE], 256
    lea     rsi, [rel gg_spec]          ; template ids: where the file has the texts
    xor     ecx, ecx
.spec:
    mov     rax, [rsi + rcx*8]
    test    rax, rax
    jz      .spec_bad
    dec     eax
    mov     [rbx + GH_TOKS + rcx*4], eax
    inc     ecx
    cmp     ecx, 9
    jb      .spec
    mov     rax, [rel gg_limit]         ; ids from the first trailing UNUSED entry on are never picked
    mov     [rbx + GH_LIMIT], eax
    mov     eax, [rbx + GH_TOKS + 2*4]
    mov     [rbx + GH_EOS_1], eax
    mov     eax, [rbx + GH_TOKS]
    mov     [rbx + GH_EOS_2], eax
%ifdef QWEN35
    ; Gated DeltaNet: key heads (ssm.group_count), value heads (ssm.time_step_rank).
    ; With fewer key heads than value heads the file has llama.cpp's tiled value-head
    ; order (value head h reads key head h % Hk: q35_tiled, as aarch64/gguf.s sets
    ; CTX_LIN_TILED); model_check wants a whole number of value heads per key head.
    mov     rax, [rel gg_q35 + 2*8]     ; group_count: key heads
    mov     rcx, [rel gg_q35 + 3*8]     ; time_step_rank: value heads
    xor     edx, edx
    cmp     rax, rcx
    setb    dl
    cmp     qword [rel gg_next], 0      ; (qwen3next files keep the Hugging Face order,
    je      .hdr_tiled                  ; and their pre-tokenizer is Qwen3's)
    xor     edx, edx
    mov     qword [rel pt_nomarks], 1
.hdr_tiled:
    mov     [rel q35_tiled], edx
    cmp     qword [rel gg_moe], 0       ; qwen35moe: the experts' shape (gg_parse checked it)
    je      .hdr_nmoe
    mov     rdx, [rel gg_moev]
    mov     [rel q35_moe_e], edx
    mov     rdx, [rel gg_moev + 8]
    mov     [rel q35_moe_k], edx
    mov     rdx, [rel gg_moev + 16]
    mov     [rel q35_moe_f], edx
.hdr_nmoe:
%else
    mov     rax, [rel gg_q35 + 3*8]     ; time_step_rank: key heads
    mov     rcx, [rel gg_q35 + 2*8]     ; group_count: value heads
    cmp     rax, rcx                    ; grouped key heads: GGUF tensor order not verified yet
    jne     .lingroup
%endif
    mov     [rbx + GH_LIN_KH], eax
    mov     [rbx + GH_LIN_VH], ecx
    mov     rax, [rel gg_q35 + 1*8]     ; state_size
    mov     [rbx + GH_LIN_KD], eax
    test    rcx, rcx
    jz      .lin
    mov     rax, [rel gg_q35 + 4*8]     ; inner_size / value heads
    xor     edx, edx
    div     rcx
    test    rdx, rdx
    jnz     .lin
    mov     [rbx + GH_LIN_VD], eax
    mov     rax, [rel gg_q35]
    mov     [rbx + GH_CONV_K], eax
    mov     rax, [rel gg_q35 + 6*8]
    mov     [rbx + GH_ROT], eax
    mov     dword [rbx + GH_FLAGS2], GG_FLAGS2
%ifdef QWEN35
    cmp     qword [rel gg_next], 0      ; qwen3next: its template opens no think block
    je      .flags2
    or      dword [rbx + GH_FLAGS2], HDR_FLAG2_NO_THINK
.flags2:
%endif
    mov     rcx, [rel gg_q35 + 5*8]     ; full_attention_interval
    test    rcx, rcx
    jz      .lin
    ; shapes the image's sizes rest on: what model_check would refuse with this line
    mov     eax, [rbx + GH_LIN_VH]
    dec     eax
    cmp     eax, 64 - 1
    ja      .lin
    cmp     dword [rbx + GH_LIN_KD], LIN_DIM_V
    jne     .lin
    cmp     dword [rbx + GH_LIN_VD], LIN_DIM_V
    jne     .lin
    cmp     dword [rbx + GH_CONV_K], LIN_CONV_V
    jne     .lin
    mov     r8d, [rbx + GH_LAYERS]
    cmp     r8d, MODEL_MAX_LAYERS       ; (too many: model_check says so)
    ja      .sane
    xor     r9d, r9d                    ; layer
    xor     r10d, r10d                  ; layer type mask
    lea     r11, [rel gg_tab]
.ltype:
    cmp     r9d, r8d
    jae     .ltype_done
    lea     eax, [r9 + 1]               ; full attention when l + 1 is a multiple of the interval
    xor     edx, edx
    div     rcx
    xor     eax, eax
    test    rdx, rdx
    setnz   al
    mov     [r11], eax
    jz      .ltype_full
    bts     r10, r9
.ltype_full:
    add     r11, GG_DESC
    inc     r9d
    jmp     .ltype
.ltype_done:
    mov     [rbx + GH_TYPE_MASK], r10

.sane:
    ; dimensions model_check refuses before it looks at any table: the image is
    ; the header alone, and model_init prints model_check's line
    xor     ecx, ecx
.zero:
    cmp     dword [rbx + GH_DIM + rcx*4], 0
    je      .hdr_only
    inc     ecx
    cmp     ecx, 8
    jb      .zero
    cmp     dword [rbx + GH_LAYERS], MODEL_MAX_LAYERS
    ja      .hdr_only
    mov     eax, [rbx + GH_DIM]
    or      eax, [rbx + GH_HIDDEN]
    or      eax, [rbx + GH_HEAD_DIM]
    test    eax, 31
    jnz     .hdr_only
    mov     eax, [rbx + GH_HEADS]
    xor     edx, edx
    div     dword [rbx + GH_KV_HEADS]
    test    edx, edx
    jnz     .hdr_only
    cmp     dword [rbx + GH_DIM], MODEL_MAX_K
    ja      .hdr_only
    cmp     dword [rbx + GH_HIDDEN], MODEL_MAX_K
    ja      .hdr_only
    mov     ecx, [rbx + GH_HEADS]
    mov     edx, [rbx + GH_HEAD_DIM]
    imul    rcx, rdx
    cmp     rcx, MODEL_MAX_K
    ja      .hdr_only
    cmp     qword [rel gg_arch], 1      ; (the Qwen3 ids: Qwen3 files only)
    jne     .build
    cmp     dword [rbx + GH_VOCAB], TOK_THINK_END
    jbe     .hdr_only
.build:
    ; a file for the other build: model_init refuses it as it refuses the .asmbin
%ifdef QWEN35
    cmp     qword [rel gg_arch], GA_LLAMA
    jae     .fam_build
    cmp     qword [rel gg_arch], 2
    jne     .hdr_only
%else
    cmp     qword [rel gg_arch], 2      ; qwen3, llama, qwen2: the Qwen3 layout
    je      .hdr_only
%endif
    mov     eax, [rel gg_tok_n]
    cmp     eax, GG_MAX_VOCAB
    jae     .vocab
    xor     eax, eax
    jmp     .ret
.hdr_only:
    mov     eax, 1
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
%ifdef QWEN35
.fam_build:
    FAIL    gg_e_fambuild
%endif
.spec_bad:
    FAIL    gg_e_specials35
.lin:
    FAIL    gg_e_lin
.lingroup:
    FAIL    gg_e_lingroup
.vocab:
    FAIL    gg_e_vocab

%if ARCH_GG
; ----------------------------------------------------------------------------
; gg_header_gh: a granitehybrid file (Granite 4.0-H dense): the Mamba-2 shape
; of its ssm keys, checked as aarch64/gguf.s .Lgp_gh checks it (and the conv
; channels a multiple of 32), for granite.inc (g_gh_*), and the bytes of a
; Mamba-2 layer's own tensors in the image, each from a 64-byte boundary,
; ssm_in and ssm_out as Q8_0 rows (the larger type): gg_gh_ext. Leaf except
; gg_fail.
; ----------------------------------------------------------------------------
gg_header_gh:
    cmp     qword [rel gg_q35], 4       ; conv_kernel
    jne     .bad
    mov     r8, [rel gg_q35 + 3*8]      ; H: time_step_rank
    mov     r9, [rel gg_q35 + 4*8]      ; inner
    mov     r10, [rel gg_q35 + 1*8]     ; N: state_size
    mov     r11, [rel gg_q35 + 2*8]     ; G: group_count
    test    r8, r8
    jz      .bad
    test    r10, r10
    jz      .bad
    test    r11, r11
    jz      .bad
    cmp     r10, 4096                   ; (sizes the engine's buffers take)
    ja      .bad
    test    r10, 3
    jnz     .bad
    cmp     r9, MODEL_MAX_K
    ja      .bad
    mov     rax, r9
    xor     edx, edx
    div     r8                          ; P
    test    rdx, rdx
    jnz     .bad
    test    rax, rax
    jz      .bad
    test    eax, 15
    jnz     .bad
    mov     [rel g_gh_p], rax
    mov     rax, r8
    xor     edx, edx
    div     r11                         ; heads per group
    test    rdx, rdx
    jnz     .bad
    mov     rax, r9
    xor     edx, edx
    div     r11                         ; norm group: inner / G, a multiple of 32
    test    eax, 31
    jnz     .bad
    mov     [rel g_gh_gsize], rax
    mov     rax, r11
    imul    rax, r10
    lea     rax, [r9 + rax*2]           ; C = inner + 2 G N (x | B | C)
    test    eax, 31
    jnz     .bad
    cmp     rax, MODEL_MAX_K
    ja      .bad
    mov     [rel g_gh_c], rax
    mov     [rel g_gh_h], r8
    mov     [rel g_gh_inner], r9
    mov     [rel g_gh_n], r10
    mov     [rel g_gh_g], r11
    mov     ecx, [rel gg_gh_eps]
    mov     [rel g_gh_eps], ecx
    ; bytes of a Mamba-2 layer's own tensors (gg_gh_layer)
%macro GHX 1                            ; rcx += %1 bytes, up to a multiple of 64
    add     rcx, %1
    add     rcx, 63
    and     rcx, -64
%endmacro
    xor     ecx, ecx
    lea     rdx, [rax*4]
    GHX     rdx                         ; ssm_conv1d bias [C]
    shl     rdx, 2
    GHX     rdx                         ; ssm_conv1d [4][C]
    lea     rdx, [r8*4]
    GHX     rdx                         ; ssm_a
    GHX     rdx                         ; ssm_dt.bias
    GHX     rdx                         ; ssm_d
    lea     rdx, [r9*4]
    GHX     rdx                         ; ssm_norm
    add     rax, r9
    add     rax, r8                     ; ssm_in rows: inner + C + H
    mov     edx, [rbx + GH_DIM]
    mov     r10d, edx
    shr     r10d, 4
    add     edx, r10d                   ; a Q8_0 row of dim
    imul    rdx, rax
    GHX     rdx
    mov     rdx, r9
    shr     rdx, 4
    add     rdx, r9                     ; a Q8_0 row of inner
    mov     eax, [rbx + GH_DIM]
    imul    rdx, rax
    GHX     rdx                         ; ssm_out
    mov     [rel gg_gh_ext], rcx
    ret
.bad:
    FAIL    gg_e_ssm

; gg_gh_ssm(ebp = layer) -> eax = 1: a granitehybrid file's Mamba-2 layer
; (head_count_kv 0), else 0. Leaf.
gg_gh_ssm:
    xor     eax, eax
    cmp     qword [rel gg_arch], GA_GRANITEH
    jne     .ret
    lea     rcx, [rel gg_gm_kvh]
    cmp     byte [rcx + rbp], 0
    sete    al
.ret:
    ret

; gg_gh_rows(esi = rows, edx = K, ecx = GQ_* group): gg_wpos past the rows
; gg_e_lmat would lay out there, nothing written. Keeps r8. Leaf.
gg_gh_rows:
    mov     eax, edx
    test    [rel gg_q4], ecx
    jz      .q8
    shr     eax, 1
.q8:
    shr     edx, 4
    add     eax, edx
    imul    rax, rsi
    add     [rel gg_wpos], rax
    ret

; gg_gh_f32(edi = record, esi = d0, edx = d1, 0: a vector): an F32 tensor of
; that shape, its d0 * max(d1, 1) floats as they are
gg_gh_f32:
    push    rbx
    push    rbp
    push    r12
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_F32
    mov     edx, ebp
    mov     ecx, r12d
    call    gg_tensor
    jmp     .adv
.write:
    mov     edi, ebx
    call    gg_rec
    mov     rsi, [rax + TN_PTR]
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    mov     ecx, ebp
    mov     eax, r12d
    test    eax, eax
    jz      .w1
    imul    rcx, rax
.w1:
    shl     rcx, 2
    rep     movsb
.adv:
    mov     eax, ebp
    test    r12d, r12d
    jz      .a1
    imul    eax, r12d
.a1:
    shl     rax, 2
    add     [rel gg_wpos], rax
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_gh_conv(edi = record): ssm_conv1d, F32 [channel][tap] in the file
; ([4, C] in GGUF order), [tap][channel] in the image
gg_gh_conv:
    push    rbx
    push    rbp
    sub     rsp, 8
    mov     ebx, edi
    mov     rbp, [rel g_gh_c]
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_F32
    mov     edx, 4
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
    call    gg_rec
    mov     rsi, [rax + TN_PTR]
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    xor     ecx, ecx                    ; channel
.ch:
    cmp     ecx, ebp
    jae     .adv
    xor     edx, edx                    ; tap
.tap:
    mov     eax, [rsi]
    add     rsi, 4
    mov     r8d, edx
    imul    r8d, ebp
    add     r8d, ecx
    mov     [rdi + r8*4], eax
    inc     edx
    cmp     edx, 4
    jb      .tap
    inc     ecx
    jmp     .ch
.adv:
    lea     eax, [rbp*4]
    shl     rax, 2
    add     [rel gg_wpos], rax
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret

; gg_gh_wt(edi = record) -> ecx = its engine type: Q4_K stays Q4_K, every
; other type becomes Q8_0 (aarch64/gguf.s GM_QT of one tensor)
gg_gh_wt:
    call    gg_rec
    xor     ecx, ecx
    cmp     qword [rax + TN_TYPE], GT_Q4_K
    jne     .ret
    mov     ecx, ET_Q4K
.ret:
    ret

; gg_gh_layer: a granitehybrid layer's tail (gg_walk's frame: rbx = gg_hdr,
; ebp = layer, r12 = its records, r14 = dim): from a 64-byte boundary, a
; Mamba-2 layer's own tensors, their offsets in gg_gh_lt: conv weights
; (tap-major), conv bias, A, dt bias, D, norm weights, ssm_in, ssm_out; then
; gg_wpos is that boundary + gg_gh_ext in every layer (an attention layer
; has nothing there), so every layer has the same stride. Both passes.
%macro GH_AT 1                          ; gg_gh_lt field %1 = gg_wpos
    add     qword [rel gg_wpos], 63
    and     qword [rel gg_wpos], -64
    mov     rcx, [rel gg_wpos]
    mov     [r13 + %1], rcx
%endmacro
gg_gh_layer:
    push    r13
    push    r15
    sub     rsp, 8
    add     qword [rel gg_wpos], 63
    and     qword [rel gg_wpos], -64
    mov     r15, [rel gg_wpos]          ; the boundary
    call    gg_gh_ssm
    test    eax, eax
    jz      .place
    imul    r13d, ebp, GHL_SZ
    lea     rax, [rel gg_gh_lt]
    add     r13, rax                    ; the layer's entry
    lea     rcx, [rel gg_gm_kvh]        ; state index: Mamba-2 layers before this one
    xor     edx, edx
    xor     eax, eax
.ord:
    cmp     eax, ebp
    jae     .ord_done
    cmp     byte [rcx + rax], 0
    jne     .ord_n
    inc     edx
.ord_n:
    inc     eax
    jmp     .ord
.ord_done:
    mov     [r13 + GHL_ORD], edx
    mov     byte [r13 + GHL_TYPE], LAYER_TYPE_MAMBA2
    GH_AT   GHL_CONV
    lea     edi, [r12 + K_CONV]
    call    gg_gh_conv
    GH_AT   GHL_CB
    lea     edi, [r12 + K_CONV_B]
    mov     esi, [rel g_gh_c]
    xor     edx, edx
    call    gg_gh_f32
    GH_AT   GHL_A
    lea     edi, [r12 + K_SSM_A]        ; [1, H]
    mov     esi, 1
    mov     edx, [rel g_gh_h]
    call    gg_gh_f32
    GH_AT   GHL_DTB
    lea     edi, [r12 + K_DT]
    mov     esi, [rel g_gh_h]
    xor     edx, edx
    call    gg_gh_f32
    GH_AT   GHL_D
    lea     edi, [r12 + K_SSM_D]        ; [1, H]
    mov     esi, 1
    mov     edx, [rel g_gh_h]
    call    gg_gh_f32
    GH_AT   GHL_NORM
    lea     edi, [r12 + K_SSM_NORM]     ; [inner], or [inner / G, G]
    mov     esi, [rel g_gh_inner]
    xor     edx, edx
    cmp     qword [rel g_gh_g], 1
    je      .norm
    mov     esi, [rel g_gh_gsize]
    mov     edx, [rel g_gh_g]
.norm:
    call    gg_gh_f32
    GH_AT   GHL_WIN
    lea     edi, [r12 + K_SSM_IN]       ; rows z | x B C | dt
    call    gg_gh_wt
    mov     [r13 + GHL_WT], cl
    mov     esi, [rel g_gh_inner]
    add     esi, [rel g_gh_c]
    add     esi, [rel g_gh_h]
    mov     edx, r14d
    mov     r8d, 1
    lea     edi, [r12 + K_SSM_IN]
    call    gg_e_mat
    GH_AT   GHL_WOUT
    lea     edi, [r12 + K_SSM_OUT]      ; [dim, inner]
    call    gg_gh_wt
    mov     [r13 + GHL_WT + 1], cl
    mov     esi, r14d
    mov     edx, [rel g_gh_inner]
    mov     r8d, 1
    lea     edi, [r12 + K_SSM_OUT]
    call    gg_e_mat
    add     qword [rel gg_wpos], 63
    and     qword [rel gg_wpos], -64
    mov     rax, [rel gg_wpos]
    sub     rax, r15
    cmp     rax, [rel gg_gh_ext]
    ja      .over
.place:
    mov     rax, [rel gg_gh_ext]
    add     rax, r15
    mov     [rel gg_wpos], rax
    add     rsp, 8
    pop     r15
    pop     r13
    ret
.over:
    FAIL    gg_e_ssm

; ----------------------------------------------------------------------------
; gg_header_gm: a gemma4 file (Gemma 4 12B, 31B: dense text). Two kinds of
; layer (attention.sliding_window_pattern): sliding-window layers with
; key_length_swa-wide heads and RoPE base freq_base_swa over the whole head,
; global layers with key_length-wide heads, fewer KV heads, RoPE base
; freq_base over the whole head and rope_freqs.weight as frequency divisors.
; The header gets the sliding-window shape (KV heads, head_dim, RoPE base):
; the KV cache and its tables, the RoPE table and the buffers model_init
; makes are theirs, and the global layers' KV rows fit in a layer of that
; cache (gemma.inc). Refused: per-layer embeddings (E2B, E4B), shared KV
; layers, experts (26B-A4B), a partial RoPE on the sliding-window layers,
; v heads unlike k heads. rbx = gg_hdr. Leaf except gg_fail.
; ----------------------------------------------------------------------------
gg_header_gm:
    mov     rax, [rel gg_gmhave]        ; key_length_swa, freq_base_swa,
    and     eax, 0xC9                   ; sliding_window, sliding_window_pattern
    cmp     eax, 0xC9
    jne     .missing
    mov     rcx, [rel gg_gm + 9*8]      ; per-layer embeddings (E2B / E4B): a width
    test    ecx, 31                     ; of whole Q8_0 blocks
    jnz     .ple
    cmp     rcx, MODEL_MAX_K
    ja      .ple
    mov     rcx, [rel gg_gm + 11*8]     ; experts (26B-A4B): their count, how many a
    test    rcx, rcx                    ; token takes, their width
    jz      .no_moe
    mov     rax, [rel gg_gmhave]
    not     eax
    and     eax, 0x3000
    jz      .moe_keys
    bsf     eax, eax
    add     eax, KEY_GEMMAX
    jmp     gg_fail_key
.moe_keys:
    cmp     rcx, GM_MAX_E
    ja      .moe
    mov     rax, [rel gg_gm + 12*8]
    test    rax, rax
    jz      .moe
    cmp     rax, GM_MAX_K
    ja      .moe
    cmp     rax, rcx
    ja      .moe
    mov     rax, [rel gg_gm + 13*8]
    test    rax, rax
    jz      .moe
    test    eax, 31
    jnz     .moe
    cmp     rax, MODEL_MAX_K / 2
    ja      .moe
.no_moe:
    mov     r8d, [rbx + GH_LAYERS]      ; feed_forward_length per layer: one for each,
    mov     rcx, [rel gg_gm_nff]        ; whole Q8_0 blocks (the header: the largest)
    test    rcx, rcx
    jz      .ff_ok
    cmp     rcx, r8
    jne     .shape
    xor     r9d, r9d
.ff_lp:
    cmp     r9, r8
    jae     .ff_ok
    lea     rax, [rel gg_gm_ffa]
    mov     eax, [rax + r9*4]
    test    eax, eax
    jz      .shape
    test    eax, 31
    jnz     .shape
    inc     r9
    jmp     .ff_lp
.ff_ok:
    mov     rcx, [rel gg_val + 7*8]     ; key_length: the global head
    mov     rdx, [rel gg_gm]            ; key_length_swa
    bt      qword [rel gg_gmhave], 2    ; value_length = key_length
    jnc     .v2
    cmp     [rel gg_gm + 2*8], rcx
    jne     .shape
.v2:
    bt      qword [rel gg_gmhave], 1    ; value_length_swa = key_length_swa
    jnc     .v3
    cmp     [rel gg_gm + 1*8], rdx
    jne     .shape
.v3:
    bt      qword [rel gg_gmhave], 4    ; rope.dimension_count: the whole global head
    jnc     .v4
    cmp     [rel gg_gm + 4*8], rcx
    jne     .shape
.v4:
    bt      qword [rel gg_gmhave], 5    ; rope.dimension_count_swa: the whole head
    jnc     .v5
    cmp     [rel gg_gm + 5*8], rdx
    jne     .shape
.v5:
    test    ecx, 31                     ; head widths: multiples of 32, at most 512
    jnz     .shape
    test    edx, 31
    jnz     .shape
    test    rdx, rdx
    jz      .shape
    cmp     rcx, 512
    ja      .shape
    cmp     rdx, rcx
    ja      .shape
    mov     r8d, [rbx + GH_LAYERS]
    cmp     [rel gg_gm_nswa], r8
    jne     .shape
    mov     r9, [rel gg_gm_nkvh]        ; per-layer KV heads, or one count for all
    test    r9, r9
    jz      .kv_one
    cmp     r9, r8
    jne     .shape
    jmp     .kv_scan
.kv_one:
    mov     rax, [rel gg_val + 6*8]
    lea     r10, [rel gg_gm_kvh]
    xor     r9d, r9d
.kv_fill:
    cmp     r9, r8
    jae     .kv_scan
    mov     [r10 + r9], al
    inc     r9
    jmp     .kv_fill
.kv_scan:                               ; r10 = KV heads of the sliding layers, r11 of the global ones
    xor     r10d, r10d
    xor     r11d, r11d
    xor     r9d, r9d
.kv_lp:
    cmp     r9, r8
    jae     .kv_done
    lea     rax, [rel gg_gm_kvh]
    movzx   eax, byte [rax + r9]
    test    eax, eax
    jz      .shape
    lea     rsi, [rel gg_gm_swa]
    cmp     byte [rsi + r9], 0
    je      .kv_g
    test    r10, r10
    jz      .kv_s_set
    cmp     r10, rax
    jne     .shape
.kv_s_set:
    mov     r10, rax
    jmp     .kv_next
.kv_g:
    test    r11, r11
    jz      .kv_g_set
    cmp     r11, rax
    jne     .shape
.kv_g_set:
    mov     r11, rax
.kv_next:
    inc     r9
    jmp     .kv_lp
.kv_done:
    test    r10, r10                    ; both kinds of layer
    jz      .shape
    test    r11, r11
    jz      .shape
    mov     eax, [rbx + GH_HEADS]
    xor     edx, edx
    div     r11d
    test    edx, edx
    jnz     .shape
    mov     eax, [rbx + GH_HEADS]       ; the global q rows: at most MODEL_MAX_K
    imul    rax, rcx
    cmp     rax, MODEL_MAX_K
    ja      .shape
    mov     rax, r11                    ; a layer's KV place: the sliding layers' KV heads,
    imul    rax, rcx                    ; or as many of their rows as a global layer's
    xor     edx, edx                    ; KV rows take (wider: E2B, E4B)
    div     qword [rel gg_gm]
    test    rdx, rdx
    jnz     .shape
    cmp     rax, r10
    cmovb   rax, r10
    mov     [rel gg_gm_kva], rax
    mov     rax, r8                     ; layers with their own KV cache: S = layers -
    sub     rax, [rel gg_gm + 10*8]     ; shared_kv_layers, at least 2; the others read
    jb      .shape                      ; layer S - 2 (sliding) or S - 1 (global):
    cmp     rax, 2                      ; those must be of that kind
    jb      .shape
    mov     [rel gg_gm_s], rax
    cmp     rax, r8
    je      .sh_ok
    lea     rsi, [rel gg_gm_swa]
    cmp     byte [rsi + rax - 2], 0
    je      .shape
    cmp     byte [rsi + rax - 1], 0
    jne     .shape
.sh_ok:
    mov     rcx, [rel gg_val + 7*8]
    mov     [rbx + GH_KV_HEADS], r10d
    mov     rax, [rel gg_gm]
    mov     [rbx + GH_HEAD_DIM], eax
    mov     eax, [rel gg_gm + 3*8]      ; freq_base_swa
    mov     [rbx + GH_THETA], eax
    mov     [rel gg_gm_kvh + MODEL_MAX_LAYERS], r11b ; (the global KV heads, for gg_publish)
    ret
.missing:
    not     eax                         ; the first of the four missing
    and     eax, 0xC9
    bsf     eax, eax
    add     eax, KEY_GEMMAX
    jmp     gg_fail_key
.ple:
    FAIL    gg_e_gmple
.moe:
    FAIL    gg_e_gmmoe
.shape:
    FAIL    gg_e_gmshape

; ----------------------------------------------------------------------------
; gg_header_go: a gpt-oss file (gpt-oss-20b, gpt-oss-120b): the shape
; gptoss.inc runs: value_length = key_length, heads a multiple of 32 wide up
; to 256, a sliding window, YaRN with a factor of at least 1 and an original
; context (betas 32 and 1 where the file has none, as llama.cpp's defaults).
; The checks and line of aarch64/gguf.s gg_header_go. rbx = gg_hdr. Leaf
; except gg_fail.
; ----------------------------------------------------------------------------
gg_header_go:
    mov     r8, [rel gg_gohave]
    mov     rcx, [rel gg_val + 7*8]     ; key_length
    bt      r8, 9                       ; value_length = key_length
    jnc     .v
    cmp     [rel gg_go + 9*8], rcx
    jne     .shape
.v:
    test    rcx, rcx
    jz      .shape
    test    ecx, 31
    jnz     .shape
    cmp     rcx, 256
    ja      .shape
    cmp     qword [rel gg_go + 3*8], 0  ; sliding_window
    je      .shape
    bt      r8, 7                       ; yarn_beta_fast (default 32)
    jc      .bf
    mov     qword [rel gg_go + 7*8], 0x42000000
.bf:
    bt      r8, 8                       ; yarn_beta_slow (default 1)
    jc      .bs
    mov     qword [rel gg_go + 8*8], 0x3F800000
.bs:
    cmp     qword [rel gg_go + 4*8], 0  ; no scaling
    je      .ok
    mov     eax, [rel gg_go + 5*8]      ; factor: >= 1, finite
    cmp     eax, 0x3F800000
    jb      .shape
    cmp     eax, 0x7F800000
    jae     .shape
    cmp     qword [rel gg_go + 6*8], 0  ; original context
    je      .shape
    mov     eax, [rel gg_go + 7*8]      ; betas: positive, finite, fast > slow
    mov     edx, [rel gg_go + 8*8]
    test    edx, edx
    jz      .shape
    cmp     eax, 0x7F800000
    jae     .shape
    cmp     edx, eax
    jae     .shape
.ok:
    ret
.shape:
    FAIL    gg_e_goshape

; ----------------------------------------------------------------------------
; gg_phi3: a phi3 file (Phi-4-mini). attn_qkv is q | k | v and ffn_up is
; gate | up: each is checked whole, then its parts stand in the records of
; attn_q, attn_k, attn_v, ffn_gate, ffn_up as rows of the file's tensor, so
; gg_walk lays them out as a llama file's. rope.dimension_count (0: the
; whole head) at most the head and a multiple of 16 (the RoPE kernels).
; ----------------------------------------------------------------------------
gg_phi3:
    cmp     qword [rel gg_arch], GA_PHI3
    jne     .ret
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel gg_hdr]
    mov     rax, [rel gg_p3]
    test    rax, rax
    jz      .rot_ok
    mov     ecx, [rbx + GH_HEAD_DIM]
    cmp     rax, rcx
    ja      .rot_bad
    test    eax, 15
    jnz     .rot_bad
.rot_ok:
    mov     r14d, [rbx + GH_HEADS]
    imul    r14d, [rbx + GH_HEAD_DIM]   ; q_dim
    mov     r15d, [rbx + GH_KV_HEADS]
    imul    r15d, [rbx + GH_HEAD_DIM]   ; kv_dim
    xor     ebp, ebp                    ; layer
.layer:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .done
    imul    r12d, ebp, TN_PER_LAYER
    lea     edi, [r12 + K_QKV]          ; attn_qkv [dim, q_dim + 2 kv_dim]
    mov     esi, -1
    mov     edx, [rbx + GH_DIM]
    lea     ecx, [r14 + r15*2]
    call    gg_tensor
    lea     edi, [r12 + K_QKV]
    call    gg_rec
    mov     r13, rax
    lea     edi, [r12 + K_Q]
    xor     esi, esi
    mov     edx, r14d
    call    gg_part
    lea     edi, [r12 + K_K]
    mov     esi, r14d
    mov     edx, r15d
    call    gg_part
    lea     edi, [r12 + K_V]
    lea     esi, [r14 + r15]
    mov     edx, r15d
    call    gg_part
    lea     edi, [r12 + K_UP]           ; ffn_up [dim, 2 hidden]
    mov     esi, -1
    mov     edx, [rbx + GH_DIM]
    mov     ecx, [rbx + GH_HIDDEN]
    shl     ecx, 1
    call    gg_tensor
    lea     edi, [r12 + K_UP]
    call    gg_rec
    mov     r13, rax
    lea     edi, [r12 + K_GATE]
    xor     esi, esi
    mov     edx, [rbx + GH_HIDDEN]
    call    gg_part
    lea     edi, [r12 + K_UP]           ; (last: it reads its own record first)
    mov     esi, [rbx + GH_HIDDEN]
    mov     edx, esi
    call    gg_part
    inc     ebp
    jmp     .layer
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.ret:
    ret
.rot_bad:
    FAIL    gg_e_phi3rot

; gg_part(edi = record, esi = first row, edx = rows; r13 = the whole tensor's
; record, checked by gg_tensor): the record names those rows of it. A file
; that also has the part as a tensor of its own is malformed.
gg_part:
    mov     r8, [r13 + TN_SRS]
    imul    r8, rsi
    add     r8, [r13 + TN_OFF]
    mov     r9, [r13 + TN_TYPE]
    mov     r10, [r13 + TN_D0]
    call    gg_rec
    cmp     rax, r13
    je      .set
    cmp     qword [rax + TN_SEEN], 0
    jne     gg_fail_meta
.set:
    mov     [rax + TN_OFF], r8
    mov     [rax + TN_TYPE], r9
    mov     [rax + TN_D0], r10
    mov     [rax + TN_D1], rdx
    mov     qword [rax + TN_SEEN], 3
    ret
%endif

; ----------------------------------------------------------------------------
; gg_prescan: the engine's weight type of each projection group (Qwen3): Q4_K
; where every tensor of the group is Q4_K in every layer (gg_q4); a group
; that is Q4_K in some layers only (gg_q4pl, a Q4_K_M file's attn_v and
; ffn_down) keeps the Q8_0 slot in every layer and Q4_K rows in those layers
; (HDR_FLAG_Q4_PL). Types only; gg_walk checks the tensors.
; ----------------------------------------------------------------------------
gg_prescan:
    xor     eax, eax
    xor     r11d, r11d                  ; groups Q4_K in some layer
    cmp     qword [rel gg_arch], 2      ; qwen3, llama, qwen2
    je      .done
%ifndef QWEN35
    cmp     qword [rel gg_arch], GA_GPTOSS ; gpt-oss: its own weight types (gg_walk_go)
    je      .done
    cmp     qword [rel gg_arch], GA_GEMMA4 ; gemma4: its own weight types (gg_walk_gm);
    je      .gm                         ; here --fast-native's copies only
%endif
    mov     eax, GQ_ALL                 ; groups Q4_K in every layer
    mov     r8d, [rel gg_hdr + GH_LAYERS]
    xor     r9d, r9d                    ; layer
.layer:
    cmp     r9d, r8d
    jae     .done
    mov     edi, r9d
    call    gg_layer_q4
    and     eax, edx
    or      r11d, edx
    or      [rel g_gg_q4any], edx       ; (Q4_K groups in some layer: no batched decode)
    mov     edi, r9d
    call    gg_layer_q6
    or      r11d, edx                   ; Q6_K in some layer: per layer too
    or      [rel g_gg_q6grp], edx       ; ... and a Q6_K copy after the group
    mov     edi, r9d
    call    gg_layer_mix
    or      r11d, edx                   ; q|k Q4_K with v Q6_K: per layer, and
    or      [rel g_gg_q4any], edx       ; Q4_K rows for generating (no batched
    or      [rel g_gg_qkvmix], edx      ; decode), a q|k Q4_K + v Q6_K copy
    inc     r9d
    jmp     .layer
%ifndef QWEN35
    jmp     .done
.gm:
    ; gemma4, --fast-native: ffn_down Q6_K in a layer gets a Q6_K copy
    ; (gg_e_q6reg), q|k Q4_K with v Q6_K the q|k Q4_K + v Q6_K copy
    ; (gg_e_qkvmix); generating reads them (gemma.inc gm_setwt)
    mov     r8d, [rel gg_hdr + GH_LAYERS]
    xor     r9d, r9d
.gm_lp:
    cmp     r9d, r8d
    jae     .done
    mov     edi, r9d
    call    gg_layer_q6
    and     edx, GQ_DOWN
    or      [rel g_gg_q6grp], edx
    mov     edi, r9d
    call    gg_layer_mix
    or      [rel g_gg_qkvmix], edx
    inc     r9d
    jmp     .gm_lp
%endif
.done:
    mov     [rel gg_q4], eax
    not     eax
    and     r11d, eax
    mov     [rel gg_q4pl], r11d
    ret

; gg_layer_q6(edi = layer) -> edx = GQ_* groups whose tensors are all Q6_K in
; that layer, in fast mode (g_gg_q6; none in exact mode). Keeps eax, r8, r9,
; r11.
gg_layer_q6:
    xor     edx, edx
    cmp     dword [rel g_gg_q6], 0      ; exact mode: Q6_K widens to Q8_0
    je      .ret
    cmp     qword [rel gg_arch], 6      ; (GA_PHI3: its fused tensors stay as they are)
    je      .ret
    push    rax
    mov     eax, GT_Q6_K
    call    gg_layer_t
    pop     rax
.ret:
    ret

; gg_layer_mix(edi = layer) -> edx = GQ_QKV where that layer's attn_q and
; attn_k are Q4_K and attn_v is Q6_K, with g_gg_q6 (--fast-native); else 0.
; Keeps eax, edi, r8, r9, r11.
gg_layer_mix:
    xor     edx, edx
    cmp     dword [rel g_gg_q6], 0
    je      .ret
    cmp     qword [rel gg_arch], 6      ; (GA_PHI3: fused tensors)
    je      .ret
    push    rax
%if ARCH_GG
    cmp     qword [rel gg_arch], GA_GEMMA4 ; gemma4: sliding-window layers with a KV
    jne     .mix_t                      ; cache of their own only (the copy has
    cmp     rdi, [rel gg_gm_s]          ; their shape)
    jae     .no
    lea     r10, [rel gg_gm_swa]
    cmp     byte [r10 + rdi], 0
    je      .no
.mix_t:
%endif
    imul    eax, edi, TN_PER_LAYER * TN_SIZE
    lea     r10, [rel gg_tens]
    add     r10, rax
    cmp     qword [r10 + K_Q * TN_SIZE + TN_SEEN], 0
    je      .no
    cmp     qword [r10 + K_Q * TN_SIZE + TN_TYPE], GT_Q4_K
    jne     .no
    cmp     qword [r10 + K_K * TN_SIZE + TN_SEEN], 0
    je      .no
    cmp     qword [r10 + K_K * TN_SIZE + TN_TYPE], GT_Q4_K
    jne     .no
    cmp     qword [r10 + K_V * TN_SIZE + TN_SEEN], 0
    je      .no
    cmp     qword [r10 + K_V * TN_SIZE + TN_TYPE], GT_Q6_K
    jne     .no
    mov     edx, GQ_QKV
.no:
    pop     rax
.ret:
    ret

; gg_layer_q4(edi = layer) -> edx = GQ_* groups whose tensors are all Q4_K in
; that layer. Keeps eax, r8, r9, r11.
gg_layer_q4:
    push    rax
    mov     eax, GT_Q4_K
    call    gg_layer_t
    pop     rax
    ret

; gg_layer_t(edi = layer, eax = GGUF type) -> edx = GQ_* groups whose tensors
; are all of that type in that layer. Keeps r8, r9, r11.
gg_layer_t:
    mov     edx, GQ_ALL
    lea     r10, [rel gg_group_of]      ; group bit of kinds 4..10
    mov     ecx, K_Q
.kind:
    imul    esi, edi, TN_PER_LAYER
    add     esi, ecx
    imul    esi, esi, TN_SIZE
    push    rdi
    lea     rdi, [rel gg_tens]
    add     rdi, rsi
    movzx   esi, byte [r10 + rcx - K_Q]
    cmp     qword [rdi + TN_SEEN], 0
    je      .not_q4
    cmp     [rdi + TN_TYPE], rax
    je      .next
.not_q4:
    not     esi
    and     edx, esi
.next:
    pop     rdi
    inc     ecx
    cmp     ecx, K_DOWN
    jbe     .kind
    ret

; ----------------------------------------------------------------------------
; gg_count_tok: bytes of the token texts in the tokenizer section
; (gg_tokbytes): a NORMAL token's characters, a control or user-defined
; token's bytes, nothing for UNUSED entries.
; ----------------------------------------------------------------------------
gg_count_tok:
    mov     rax, [rel gg_tt_n]
    cmp     rax, [rel gg_tok_n]
    jne     .types
    mov     rsi, [rel gg_tok_off]
    mov     r8, [rel gg_tt_off]
    xor     ecx, ecx                    ; id
    xor     r9d, r9d                    ; bytes
.lp:
    cmp     rcx, [rel gg_tok_n]
    jae     .done
    mov     rdx, [rsi]                  ; length (checked when the array was walked)
    lea     rdi, [rsi + 8]
    lea     rsi, [rdi + rdx]
    mov     eax, [r8 + rcx*4]
    inc     rcx
    cmp     eax, GG_TOK_UNUSED
    je      .lp
    cmp     eax, GG_TOK_NORMAL
    jne     .text
    cmp     qword [rel gg_spm], 0       ; SentencePiece: at most the text's bytes
    je      .chars
.text:
    add     r9, rdx
    jmp     .lp
.chars:
    cmp     rdi, rsi
    jae     .lp
    mov     al, [rdi]
    inc     rdi
    and     al, 0xC0
    cmp     al, 0x80
    je      .chars
    inc     r9
    jmp     .chars
.done:
    mov     rax, r9
    shr     rax, 32
    jnz     gg_fail_meta
    mov     [rel gg_tokbytes], r9
    ret
.types:
    FAIL    gg_e_toktypes

; ----------------------------------------------------------------------------
; gg_walk: the image in the order of scripts/gguf_to_asmbin.py. gg_dry = 1:
; check each tensor and only advance gg_wpos; 0: write. Offsets go to gg_hdr
; and gg_tab in both passes.
; ----------------------------------------------------------------------------
%macro PAD64 0
    add     qword [rel gg_wpos], 63
    and     qword [rel gg_wpos], -64
%endmacro
%macro WPOS_TO 1                        ; %1 (memory, 8 bytes) = gg_wpos
    mov     rax, [rel gg_wpos]
    mov     %1, rax
%endmacro
; the rest of a gg_q4pl group's Q8_0 slots after its Q4_K rows (gg_e_lmat)
%macro PLFLUSH 0
    mov     rax, [rel gg_pldef]
    add     [rel gg_wpos], rax
    mov     qword [rel gg_pldef], 0
%endmacro
; nemotron_h: gg_dry set (the layout without the bytes) for a no-FFN layer's
; FFN places (%1 = 1) or for every nemotron_h layer (%1 = 0: the up place,
; gate's tensor again), the caller's gg_dry kept in gg_nm_dry; NM_DRY_END puts it back
%macro NM_DRY 1
%if GH_ON
    mov     al, [rel gg_dry]
    mov     [rel gg_nm_dry], al
    cmp     qword [rel gg_nemo], 0
    je      %%n
%if %1
    lea     rax, [rel gg_nm_map]
    cmp     byte [rax + rbp*2 + 1], 0xFF
    jne     %%n
%endif
    mov     byte [rel gg_dry], 1
%%n:
%endif
%endmacro
%macro NM_DRY_END 0
%if GH_ON
    mov     al, [rel gg_nm_dry]
    mov     [rel gg_dry], al
%endif
%endmacro
; layer record + kind -> edi
%macro REC 1
    lea     edi, [r12 + %1]
%endmacro

; gg_e_q6m(edi = record, esi = rows, edx = K, r8d as gg_e_mat): a Q6_K
; matrix as the file has it (fast mode), in the place of its Q8_0 rows: the
; offsets after it are those of exact mode, the rest of the place untouched.
gg_e_q6m:
    push    rsi
    push    rdx
    mov     ecx, ET_Q6K
    call    gg_e_mat
    pop     rdx
    pop     rsi
    mov     eax, edx                    ; rows * (K + K/16 - K/256 * 210)
    shr     eax, 4
    add     eax, edx
    shr     edx, 8
    imul    edx, edx, 210
    sub     eax, edx
    imul    rax, rsi
    add     [rel gg_wpos], rax
    ret

gg_walk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel gg_hdr]
    mov     r14d, [rbx + GH_DIM]
    mov     r15d, [rbx + GH_HIDDEN]
%ifdef QWEN35
    cmp     qword [rel gg_arch], 2
    je      gg_walk35
%endif
%if ARCH_GG
    cmp     qword [rel gg_arch], GA_GEMMA4
    je      gg_walk_gm
    cmp     qword [rel gg_arch], GA_GPTOSS
    je      gg_walk_go
%endif
    mov     qword [rel gg_wpos], 128
    PAD64
    WPOS_TO [rbx + GH_OFF_TOK]
    call    gg_e_tok
    PAD64
    WPOS_TO [rbx + GH_OFF_EMBED]
    mov     edi, TN_EMB                 ; (checked after the layers, as aarch64/gguf.s does)
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    mov     ecx, ET_Q8
    xor     r8d, r8d
    lea     rax, [rel gg_tens]          ; fast mode, tied Q6_K: the file's rows
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0
    jne     .emb_q8
    cmp     qword [rax + TN_EMB * TN_SIZE + TN_TYPE], GT_Q6_K
    jne     .emb_q8
    cmp     dword [rel g_gg_q6], 0
    je      .emb_q8
    mov     dword [rel g_gg_embq6], 1
    call    gg_e_q6m
    jmp     .emb_done
.emb_q8:
    call    gg_e_mat
.emb_done:
    PAD64
    WPOS_TO [rbx + GH_OFF_LAYERS]
    xor     ebp, ebp                    ; layer
.layer:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .layers_done
    imul    r12d, ebp, TN_PER_LAYER
    PAD64
    mov     r13, [rel gg_wpos]          ; layer start
    REC     K_ATTN_NORM
    mov     esi, r14d
    call    gg_e_vec
    cmp     qword [rel gg_arch], GA_LLAMA
    jae     .no_qknorm
    REC     K_Q_NORM
    mov     esi, [rbx + GH_HEAD_DIM]
    call    gg_e_vec
    REC     K_K_NORM
    mov     esi, [rbx + GH_HEAD_DIM]
    call    gg_e_vec
    jmp     .qknorm_done
.no_qknorm:                             ; llama, qwen2: no QK-norm, zeros in its place
    mov     eax, [rbx + GH_HEAD_DIM]
    shl     eax, 3
    add     [rel gg_wpos], rax
.qknorm_done:
    NM_DRY  1
    REC     K_FFN_NORM
    mov     esi, r14d
    call    gg_e_vec
    NM_DRY_END
%if ARCH_GG
    call    gg_gh_ssm                   ; a Mamba-2 layer: no attention tensors
    test    eax, eax
    jnz     .gh_skip
%endif
    ; q, k, v [rows, dim]
    mov     eax, [rbx + GH_HEADS]
    imul    eax, [rbx + GH_HEAD_DIM]
    mov     [rsp], eax                  ; q_dim
    PAD64
    REC     K_Q
    mov     esi, [rsp]
    mov     edx, r14d
    mov     ecx, GQ_QKV
    call    gg_e_lmat
    PAD64
    REC     K_K
    mov     esi, [rbx + GH_KV_HEADS]
    imul    esi, [rbx + GH_HEAD_DIM]
    mov     edx, r14d
    mov     ecx, GQ_QKV
    call    gg_e_lmat
    REC     K_Q                         ; attn_q with attn_k: one weight type in the engine
    lea     esi, [r12 + K_K]
    call    gg_same
    PAD64
    REC     K_V
    mov     esi, [rbx + GH_KV_HEADS]
    imul    esi, [rbx + GH_HEAD_DIM]
    mov     edx, r14d
    mov     ecx, GQ_QKV
    call    gg_e_lmat
    PLFLUSH
    PAD64
    mov     ecx, GQ_QKV
    call    gg_e_q6reg
    call    gg_e_qkvmix
    REC     K_O
    mov     esi, r14d
    mov     edx, [rsp]
    mov     ecx, GQ_O
    call    gg_e_lmat
    PLFLUSH
    PAD64
    mov     ecx, GQ_O
    call    gg_e_q6reg
.gh_attn_done:
    NM_DRY  1
    REC     K_GATE
    mov     esi, r15d
    mov     edx, r14d
    mov     ecx, GQ_GU
    call    gg_e_lmat
    NM_DRY_END
    PAD64
    NM_DRY  0
    REC     K_UP
    mov     esi, r15d
    mov     edx, r14d
    mov     ecx, GQ_GU
    call    gg_e_lmat
    NM_DRY_END
    REC     K_GATE
    lea     esi, [r12 + K_UP]
    call    gg_same
    PLFLUSH
    PAD64
    NM_DRY  1
    mov     ecx, GQ_GU
    call    gg_e_q6reg
    REC     K_DOWN
    mov     esi, r14d
    mov     edx, r15d
    mov     ecx, GQ_DOWN
    call    gg_e_lmat
    PLFLUSH
    PAD64
    mov     ecx, GQ_DOWN
    call    gg_e_q6reg
    NM_DRY_END
%if ARCH_GG
    cmp     qword [rel gg_arch], GA_GRANITEH ; granitehybrid: a Mamba-2 layer's own
    jne     .no_gh                      ; tensors, every layer the same place for them
    call    gg_gh_layer
.no_gh:
%endif
    cmp     dword [rel gg_q4pl], 0      ; HDR_FLAG_Q4_PL: the layer's tail word,
    je      .no_tail                    ; its groups of gg_q4pl that are Q4_K
    cmp     byte [rel gg_dry], 0
    jne     .tail_adv
    mov     edi, ebp
    call    gg_layer_mix
    shl     edx, 8
    push    rdx
    mov     edi, ebp
    call    gg_layer_q6
    and     edx, [rel gg_q4pl]
    shl     edx, 4
    or      [rsp], edx
    mov     edi, ebp
    call    gg_layer_q4
    and     edx, [rel gg_q4pl]
    pop     rax
    or      edx, eax                    ; Q4_K groups | Q6_K groups << 4 | mixed q|k|v << 8
    mov     rax, [rel gg_img]
    add     rax, [rel gg_wpos]
    mov     [rax], edx
.tail_adv:
    add     qword [rel gg_wpos], Q4_PL_TAIL
.no_tail:
    mov     rax, [rel gg_wpos]
    sub     rax, r13
    mov     [rbx + GH_STRIDE], rax
    inc     ebp
    jmp     .layer
%if ARCH_GG
.gh_skip:                               ; the attention tensors' places, as gg_e_lmat
    mov     eax, [rbx + GH_HEADS]       ; lays them out (Q4_K where the group is Q4_K
    imul    eax, [rbx + GH_HEAD_DIM]    ; in every layer, else Q8_0), left unwritten
    mov     [rsp], eax                  ; q_dim
    mov     r8d, [rbx + GH_KV_HEADS]
    imul    r8d, [rbx + GH_HEAD_DIM]    ; kv_dim
    PAD64
    mov     esi, [rsp]
    mov     edx, r14d
    mov     ecx, GQ_QKV
    call    gg_gh_rows
    PAD64
    mov     esi, r8d
    mov     edx, r14d
    mov     ecx, GQ_QKV
    call    gg_gh_rows
    PAD64
    mov     esi, r8d
    mov     edx, r14d
    mov     ecx, GQ_QKV
    call    gg_gh_rows
    PAD64
    mov     esi, r14d
    mov     edx, [rsp]
    mov     ecx, GQ_O
    call    gg_gh_rows
    PAD64
    jmp     .gh_attn_done
%endif
.layers_done:
    call    gg_check_emb
    PAD64
    WPOS_TO [rbx + GH_OFF_NORM]
    mov     edi, TN_ONORM
    mov     esi, r14d
    call    gg_e_vec
    PAD64
    WPOS_TO [rbx + GH_SIZE]
%if ARCH_GG
    cmp     qword [rel gg_arch], GA_LLAMA
    jb      .no_ext
    call    gg_walk_ext                 ; past the Qwen3 image: what it has no place for
    jmp     .ext_done
.no_ext:
    call    gg_walk_lm                  ; qwen3: an untied LM head is the .asmbin's own
    mov     rax, [rel gg_x_lm]          ; (off_lm_head, tied flag clear; the file ends
    test    rax, rax                    ; after it)
    jz      .ext_done
    mov     [rbx + GH_OFF_LM], rax
    and     dword [rbx + GH_FLAGS], ~HDR_FLAG_TIED_EMB
    PAD64
    WPOS_TO [rbx + GH_SIZE]
.ext_done:
%endif
    ; Q4_K groups: version 3 with the projection mask at 112 (the script's
    ; choice); with an untied LM head at 112, version 4 with the mask at 120
    mov     eax, [rel gg_q4]
    xor     ecx, ecx
    test    eax, GQ_QKV
    jz      .m1
    or      ecx, 0x07
.m1:
    test    eax, GQ_O
    jz      .m2
    or      ecx, 0x08
.m2:
    test    eax, GQ_GU
    jz      .m3
    or      ecx, 0x30
.m3:
    test    eax, GQ_DOWN
    jz      .m4
    or      ecx, 0x40
.m4:
    mov     edx, ecx
    or      edx, [rel gg_q4pl]
    test    dword [rbx + GH_FLAGS], HDR_FLAG_TIED_EMB
    jz      .m_v4
    mov     [rbx + GH_MASK_V3], ecx
    test    edx, edx
    jz      gg_walk_ret
    mov     dword [rbx + GH_VERSION], 3
    jmp     .m_q4
.m_v4:
    mov     [rbx + GH_MASK_V4], ecx
    test    edx, edx
    jz      gg_walk_ret
    mov     dword [rbx + GH_VERSION], 4
.m_q4:
    or      dword [rbx + GH_FLAGS], HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4K
    cmp     dword [rel gg_q4pl], 0
    je      gg_walk_ret
    or      dword [rbx + GH_FLAGS], HDR_FLAG_Q4_PL
gg_walk_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if ARCH_GG
; ----------------------------------------------------------------------------
; gg_walk_gm: a gemma4 image (gg_walk's frame: rbx = gg_hdr, r14 = dim,
; r15 = hidden_dim). The tokenizer section and the embedding as for any
; file; then every layer in a place of the largest layer's size (GH_STRIDE):
; attn_norm, attn_q_norm, attn_k_norm, ffn_norm, post_attention_norm,
; post_ffw_norm, layer_output_scale, then the q | k | v rows (v only where
; the file has attn_v), attn_output, ffn_gate | ffn_up, ffn_down, all Q8_0
; rows, each layer with its own head width and KV heads; gg_gm_lt keeps
; where each tensor is. After the final norm: rope_freqs.weight (the global
; layers' frequency divisors) and the SentencePiece-style tables with the
; merges by pair (gg_spm_post). Both passes.
; ----------------------------------------------------------------------------
gg_walk_gm:
    mov     qword [rel gg_wpos], 128
    PAD64
    WPOS_TO [rbx + GH_OFF_TOK]
    call    gg_e_tok
    PAD64
    WPOS_TO [rbx + GH_OFF_EMBED]
    mov     edi, TN_EMB                 ; the embedding / LM head: Q4_K stays Q4_K
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    xor     ecx, ecx                    ; (ET_Q8)
    lea     rax, [rel gg_tens]
    cmp     qword [rax + TN_EMB * TN_SIZE + TN_TYPE], GT_Q4_K
    jne     .emb_t
    mov     ecx, ET_Q4K
.emb_t:
    mov     [rel g_gm_embq4], ecx
    xor     r8d, r8d
    test    ecx, ecx                    ; fast mode, tied, Q6_K: the file's rows
    jnz     .emb_m                      ; (aarch64/gguf.s, as gg_walk)
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0
    jne     .emb_m
    cmp     qword [rax + TN_EMB * TN_SIZE + TN_TYPE], GT_Q6_K
    jne     .emb_m
    cmp     dword [rel g_gg_q6], 0
    je      .emb_m
    mov     dword [rel g_gg_embq6], 1
    call    gg_e_q6m
    jmp     .emb_d
.emb_m:
    call    gg_e_mat
.emb_d:
    PAD64
    WPOS_TO [rbx + GH_OFF_LAYERS]
    ; the largest layer: each laid out once with the pass's checks, the
    ; position put back
    mov     qword [rel gg_gm_stride], 0
    xor     ebp, ebp
.size:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .sized
    mov     r13, [rel gg_wpos]
    mov     al, [rel gg_dry]
    push    rax
    sub     rsp, 8
    mov     byte [rel gg_dry], 1        ; (lays out, writes nothing)
    call    gg_gm_layer
    add     rsp, 8
    pop     rax
    mov     [rel gg_dry], al
    mov     rax, [rel gg_wpos]
    sub     rax, r13
    cmp     rax, [rel gg_gm_stride]
    jbe     .size_next
    mov     [rel gg_gm_stride], rax
.size_next:
    mov     [rel gg_wpos], r13
    inc     ebp
    jmp     .size
.sized:
    mov     rax, [rel gg_gm_stride]
    mov     [rbx + GH_STRIDE], rax
    xor     ebp, ebp
.layer:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .layers_done
    mov     r13, [rel gg_wpos]
    call    gg_gm_layer
    mov     rax, [rel gg_gm_stride]
    add     rax, r13
    mov     [rel gg_wpos], rax
    inc     ebp
    jmp     .layer
.layers_done:
    call    gg_check_emb
    PAD64
    WPOS_TO [rbx + GH_OFF_NORM]
    mov     edi, TN_ONORM
    mov     esi, r14d
    call    gg_e_vec
    PAD64
    WPOS_TO [rbx + GH_SIZE]
    PAD64                               ; past the image: the global layers' divisors
    WPOS_TO [rel gg_x_gmff]
    mov     edi, TN_ROPEF
    mov     esi, [rel gg_val + 7*8]
    shr     esi, 1
    call    gg_e_vec
    PAD64
    cmp     qword [rel gg_gm + 9*8], 0  ; E2B / E4B: the per-layer embeddings (Q8_0
    je      .no_ple                     ; rows of layers * ple), their projection
    WPOS_TO [rel gg_x_ple]              ; (layers * ple rows of dim), its norm
    mov     edi, TN_PLE
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, [rel gg_gm + 9*8]
    imul    edx, [rbx + GH_LAYERS]
    xor     ecx, ecx
    mov     r8d, 1
    call    gg_e_mat
    PAD64
    WPOS_TO [rel gg_x_plep]
    mov     edi, TN_PLEP
    mov     esi, [rel gg_gm + 9*8]
    imul    esi, [rbx + GH_LAYERS]
    mov     edx, r14d
    xor     ecx, ecx
    mov     r8d, 1
    call    gg_e_mat
    PAD64
    WPOS_TO [rel gg_x_plen]
    mov     edi, TN_PLEN
    mov     esi, [rel gg_gm + 9*8]
    call    gg_e_vec
    PAD64
.no_ple:
    WPOS_TO [rel gg_x_spm]
    xor     eax, eax
    call    gg_spm_addrs                ; -> rax = their size
    add     [rel gg_wpos], rax
    cmp     byte [rel gg_dry], 0
    jne     gg_walk_ret
    call    gg_spm_post
    call    gg_tpl_compile
    jmp     gg_walk_ret

; gg_gm_layer(ebp = layer, r13 = its place = gg_wpos): one gemma4 layer
; (gg_walk_gm), gg_gm_lt filled; rbx = gg_hdr, r14 = dim, r15 = hidden_dim.
; Keeps rbx, rbp, r13, r14, r15.
%macro GM_AT 1                          ; gg_gm_lt field %1 = gg_wpos
    mov     rax, [rel gg_gm_cur]
    mov     rcx, [rel gg_wpos]
    mov     [rax + %1], rcx
%endmacro
%macro GM_MAT 4                         ; tensor kind %1: %2 rows of %3 weights, engine
    REC     %1                          ; type: byte %4 of the layer's GM_WT
    mov     esi, %2
    mov     edx, %3
    mov     rax, [rel gg_gm_cur]
    movzx   ecx, byte [rax + GM_WT + %4]
    mov     r8d, 1
    call    gg_e_mat
%endmacro
; GM_ET byte, kind...: byte of the layer's GM_WT = Q4_K (ET_Q4K) when every
; tensor kind given is Q4_K in the file, else Q8_0 rows (the others converted)
%macro GM_ET 2-4
    mov     r8d, ET_Q4K
%rep %0 - 1
%rotate 1
    REC     %1
    call    gg_rec
    cmp     qword [rax + TN_TYPE], GT_Q4_K
    je      %%q4%1
    xor     r8d, r8d
%%q4%1:
%endrep
%rotate 1
    mov     rax, [rel gg_gm_cur]
    mov     [rax + GM_WT + %1], r8b
%endmacro
gg_gm_layer:
    push    r12
    push    r15
    imul    r12d, ebp, TN_PER_LAYER
    mov     eax, ebp
    imul    eax, eax, GM_LT_SZ
    lea     rcx, [rel gg_gm_lt]
    add     rax, rcx
    mov     [rel gg_gm_cur], rax        ; the layer's entry
    cmp     qword [rel gg_gm_nff], 0    ; its feed-forward width
    je      .hid
    lea     rcx, [rel gg_gm_ffa]
    mov     r15d, [rcx + rbp*4]
.hid:
    mov     [rax + GM_HID], r15
    mov     [rax + GM_KVL], rbp         ; the KV cache it reads: its own, or layer
    lea     rcx, [rel gg_gm_swa]        ; S - 2 (sliding) / S - 1 (global)
    movzx   edx, byte [rcx + rbp]       ; GMF_SWA
    cmp     rbp, [rel gg_gm_s]
    jb      .own
    mov     rcx, [rel gg_gm_s]
    dec     rcx
    sub     rcx, rdx
    mov     [rax + GM_KVL], rcx
    or      edx, GMF_SH
.own:
    cmp     qword [rel gg_gm + 11*8], 0
    je      .dense
    or      edx, GMF_MOE
.dense:
    mov     rcx, [rel gg_val + 7*8]     ; head width: key_length, or key_length_swa
    test    edx, GMF_SWA
    jz      .hd
    mov     rcx, [rel gg_gm]
.hd:
    mov     [rel gg_gm_hd], rcx
    lea     rsi, [rel gg_gm_kvh]
    movzx   esi, byte [rsi + rbp]
    imul    rsi, rcx
    mov     [rel gg_gm_kvd], rsi        ; KV rows
    lea     rsi, [rel gg_tens]
    imul    edi, r12d, TN_SIZE
    test    edx, GMF_SH
    jnz     .flags
    cmp     qword [rsi + rdi + K_V * TN_SIZE + TN_SEEN], 0
    je      .flags
    or      edx, GMF_V
.flags:
    mov     [rax + GM_FL], rdx
    GM_AT   GM_AN
    REC     K_ATTN_NORM
    mov     esi, r14d
    call    gg_e_vec
    GM_AT   GM_QN
    REC     K_Q_NORM
    mov     esi, [rel gg_gm_hd]
    call    gg_e_vec
    GM_AT   GM_KN
    mov     rax, [rel gg_gm_cur]
    test    qword [rax + GM_FL], GMF_SH
    jnz     .no_kn
    REC     K_K_NORM
    mov     esi, [rel gg_gm_hd]
    call    gg_e_vec
.no_kn:
    GM_AT   GM_FN
    REC     K_FFN_NORM
    mov     esi, r14d
    call    gg_e_vec
    GM_AT   GM_PA
    REC     K_POST_NORM
    mov     esi, r14d
    call    gg_e_vec
    GM_AT   GM_PF
    REC     K_POST_FFW
    mov     esi, r14d
    call    gg_e_vec
    GM_AT   GM_OS
    REC     K_OSCALE
    mov     esi, 1
    call    gg_e_vec
    mov     rax, [rel gg_gm_cur]
    test    qword [rax + GM_FL], GMF_MOE
    jz      .v_moe
    GM_AT   GM_P2                       ; 26B-A4B: the experts' norms and scales
    REC     K_PRE2
    mov     esi, r14d
    call    gg_e_vec
    GM_AT   GM_P1
    REC     K_POST1
    mov     esi, r14d
    call    gg_e_vec
    GM_AT   GM_PO2
    REC     K_POST2
    mov     esi, r14d
    call    gg_e_vec
    GM_AT   GM_RS
    REC     K_GRSCALE
    mov     esi, r14d
    call    gg_e_vec
    GM_AT   GM_DS
    REC     K_DSCALE
    mov     esi, [rel gg_gm + 11*8]
    call    gg_e_vec
.v_moe:
    cmp     qword [rel gg_gm + 9*8], 0
    je      .v_ple
    GM_AT   GM_PN                       ; E2B / E4B: post_norm
    REC     K_PNORM
    mov     esi, r14d
    call    gg_e_vec
.v_ple:
    PAD64
    ; weight types: a matrix stays Q4_K where all its tensors are Q4_K
    mov     rax, [rel gg_gm_cur]
    test    qword [rax + GM_FL], GMF_V
    jz      .et_qk
    GM_ET   0, K_Q, K_K, K_V
    jmp     .et_o
.et_qk:
    test    qword [rax + GM_FL], GMF_SH
    jnz     .et_q
    GM_ET   0, K_Q, K_K
    jmp     .et_o
.et_q:
    GM_ET   0, K_Q
.et_o:
    GM_ET   1, K_O
    GM_ET   2, K_GATE, K_UP
    GM_ET   3, K_DOWN
    GM_AT   GM_WQ                       ; q | k | v: one matmul, no gap between them
    mov     eax, [rbx + GH_HEADS]
    imul    eax, [rel gg_gm_hd]
    GM_MAT  K_Q, eax, r14d, 0
    mov     rax, [rel gg_gm_cur]
    test    qword [rax + GM_FL], GMF_SH
    jnz     .no_v
    GM_MAT  K_K, [rel gg_gm_kvd], r14d, 0
    mov     rax, [rel gg_gm_cur]
    test    qword [rax + GM_FL], GMF_V
    jz      .no_v
    GM_MAT  K_V, [rel gg_gm_kvd], r14d, 0
.no_v:
    PAD64
    GM_AT   GM_WO
    mov     eax, [rbx + GH_HEADS]
    imul    eax, [rel gg_gm_hd]
    GM_MAT  K_O, r14d, eax, 1
    PAD64
    GM_AT   GM_WG                       ; gate | up: one matmul
    GM_MAT  K_GATE, r15d, r14d, 2
    GM_MAT  K_UP, r15d, r14d, 2
    PAD64
    GM_AT   GM_WD
    GM_MAT  K_DOWN, r14d, r15d, 3
    PAD64
    mov     rax, [rel gg_gm_cur]
    test    qword [rax + GM_FL], GMF_MOE
    jz      .m_moe
    GM_AT   GM_RT                       ; the router: f32 [E][dim]
    REC     K_GROUTER
    mov     esi, r14d
    mov     edx, [rel gg_gm + 11*8]
    call    gg_e_f32m
    PAD64
    mov     rax, [rel gg_gm + 11*8]     ; the experts: [dim, 2F, E] and [F, dim, E],
    mov     [rel gg_d2], rax            ; Q4_K kept where the file has it, else Q8_0 rows
    GM_ET   6, K_GU_EXPS
    GM_ET   7, K_DN_EXPS
    GM_AT   GM_EGU
    mov     esi, [rel gg_gm + 13*8]
    add     esi, esi
    imul    esi, [rel gg_gm + 11*8]
    GM_MAT  K_GU_EXPS, esi, r14d, 6
    PAD64
    GM_AT   GM_EDN
    mov     esi, r14d
    imul    esi, [rel gg_gm + 11*8]
    GM_MAT  K_DN_EXPS, esi, [rel gg_gm + 13*8], 7
    mov     qword [rel gg_d2], 0
    PAD64
.m_moe:
    cmp     qword [rel gg_gm + 9*8], 0
    je      .m_ple
    mov     rax, [rel gg_gm_cur]        ; E2B / E4B: inp_gate, proj (Q8_0 rows)
    mov     byte [rax + GM_WT + 6], 0
    GM_AT   GM_PG
    GM_MAT  K_PGATE, [rel gg_gm + 9*8], r14d, 6
    PAD64
    GM_AT   GM_PP
    GM_MAT  K_PPROJ, r14d, [rel gg_gm + 9*8], 6
    PAD64
.m_ple:
    ; --fast-native's copies (gg_prescan): GM_WT bytes 4 (q|k Q4_K + v Q6_K)
    ; and 5 (ffn_down Q6_K) say where the layer has them
    mov     edi, ebp
    call    gg_layer_mix
    mov     rax, [rel gg_gm_cur]
    test    edx, edx
    setnz   byte [rax + GM_WT + 4]
    mov     edi, ebp
    call    gg_layer_q6
    and     edx, GQ_DOWN
    mov     rax, [rel gg_gm_cur]
    setnz   byte [rax + GM_WT + 5]
    call    gg_e_qkvmix
    mov     ecx, GQ_DOWN
    call    gg_e_q6reg
    pop     r15
    pop     r12
    ret

; ----------------------------------------------------------------------------
; gg_walk_go: a gpt-oss image (gg_walk's frame: rbx = gg_hdr, r14 = dim, r15
; = the experts' width F). The tokenizer section and the embedding (Q8_0
; rows) as for any file; then every layer (all one size: GH_STRIDE):
; attn_norm, post_attention_norm, the q / k / v and attn_output biases, the
; sinks, the router's bias, the experts' gate / up biases [E][F] and down
; biases [E][dim], the router F32 [E][dim]; q | k | v rows and attn_output
; rows (Q8_0); the experts' gate rows (E x F) with their up rows after them,
; then their down rows (E x dim, F wide): MXFP4 rows as the file has them
; when ffn_gate_exps is MXFP4 (aarch64/gguf.s .Lgp_go: then ffn_up_exps and
; ffn_down_exps must be MXFP4 too), else Q8_0 rows. gg_go_lt keeps where
; each tensor is. After the final norm: output.weight as Q8_0 rows (an
; untied LM head; gg_x_golm). Both passes.
; ----------------------------------------------------------------------------
gg_walk_go:
    mov     qword [rel gg_wpos], 128
    PAD64
    WPOS_TO [rbx + GH_OFF_TOK]
    call    gg_e_tok
    PAD64
    WPOS_TO [rbx + GH_OFF_EMBED]
    mov     edi, TN_EMB                 ; (checked after the layers: gg_check_emb)
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    xor     ecx, ecx                    ; ET_Q8
    xor     r8d, r8d
    call    gg_e_mat
    PAD64
    WPOS_TO [rbx + GH_OFF_LAYERS]
    xor     ebp, ebp
.layer:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .layers_done
    mov     r13, [rel gg_wpos]
    call    gg_go_layer
    PAD64
    mov     rax, [rel gg_wpos]
    sub     rax, r13
    mov     [rbx + GH_STRIDE], rax
    inc     ebp
    jmp     .layer
.layers_done:
    call    gg_check_emb
    PAD64
    WPOS_TO [rbx + GH_OFF_NORM]
    mov     edi, TN_ONORM
    mov     esi, r14d
    call    gg_e_vec
    PAD64
    WPOS_TO [rbx + GH_SIZE]
    lea     rax, [rel gg_tens]          ; past the image: the untied LM head
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0
    je      .no_lm
    PAD64
    WPOS_TO [rel gg_x_golm]
    mov     edi, TN_OUT
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    xor     ecx, ecx                    ; ET_Q8
    mov     r8d, 1
    call    gg_e_mat
.no_lm:
    cmp     byte [rel gg_dry], 0
    jne     gg_walk_ret
    call    gg_tpl_compile
    jmp     gg_walk_ret

; gg_go_layer(ebp = layer): one gpt-oss layer (gg_walk_go), gg_go_lt filled;
; rbx = gg_hdr, r14 = dim, r15 = F. Keeps rbx, rbp, r13, r14, r15.
%macro GO_AT 1                          ; gg_go_lt field %1 = gg_wpos
    mov     rax, [rel gg_go_cur]
    mov     rcx, [rel gg_wpos]
    mov     [rax + %1], rcx
%endmacro
gg_go_layer:
    push    r12
    imul    r12d, ebp, TN_PER_LAYER
    mov     eax, ebp
    imul    eax, eax, GO_LT_SZ
    lea     rcx, [rel gg_go_lt]
    add     rax, rcx
    mov     [rel gg_go_cur], rax
    mov     edx, ebp                    ; even layers: a sliding window (llama.cpp's pattern 2)
    not     edx
    and     edx, GOF_SWA
    mov     [rax + GO_FL], rdx
    GO_AT   GO_AN
    REC     K_ATTN_NORM
    mov     esi, r14d
    call    gg_e_vec
    GO_AT   GO_PN
    REC     K_POST_NORM
    mov     esi, r14d
    call    gg_e_vec
    GO_AT   GO_BQ
    REC     K_BQ
    mov     esi, [rbx + GH_HEADS]
    imul    esi, [rbx + GH_HEAD_DIM]
    call    gg_e_vec
    GO_AT   GO_BK
    REC     K_BK
    mov     esi, [rbx + GH_KV_HEADS]
    imul    esi, [rbx + GH_HEAD_DIM]
    call    gg_e_vec
    GO_AT   GO_BV
    REC     K_BV
    mov     esi, [rbx + GH_KV_HEADS]
    imul    esi, [rbx + GH_HEAD_DIM]
    call    gg_e_vec
    GO_AT   GO_BO
    REC     K_OBIAS
    mov     esi, r14d
    call    gg_e_vec
    GO_AT   GO_SK
    REC     K_SINKS
    mov     esi, [rbx + GH_HEADS]
    call    gg_e_vec
    GO_AT   GO_RB
    REC     K_RBIAS
    mov     esi, [rel gg_go]
    call    gg_e_vec
    GO_AT   GO_BG
    REC     K_GBIAS
    mov     esi, r15d
    mov     edx, [rel gg_go]
    call    gg_e_f32m
    GO_AT   GO_BU
    REC     K_UBIAS
    mov     esi, r15d
    mov     edx, [rel gg_go]
    call    gg_e_f32m
    GO_AT   GO_BD
    REC     K_DBIAS
    mov     esi, r14d
    mov     edx, [rel gg_go]
    call    gg_e_f32m
    PAD64
    GO_AT   GO_RT
    REC     K_GROUTER
    mov     esi, r14d
    mov     edx, [rel gg_go]
    call    gg_e_f32m
    PAD64
    GO_AT   GO_WQ                       ; q | k | v: one matmul, no gap between them
    REC     K_Q
    mov     esi, [rbx + GH_HEADS]
    imul    esi, [rbx + GH_HEAD_DIM]
    mov     edx, r14d
    xor     ecx, ecx
    mov     r8d, 1
    call    gg_e_mat
    REC     K_K
    mov     esi, [rbx + GH_KV_HEADS]
    imul    esi, [rbx + GH_HEAD_DIM]
    mov     edx, r14d
    xor     ecx, ecx
    mov     r8d, 1
    call    gg_e_mat
    REC     K_V
    mov     esi, [rbx + GH_KV_HEADS]
    imul    esi, [rbx + GH_HEAD_DIM]
    mov     edx, r14d
    xor     ecx, ecx
    mov     r8d, 1
    call    gg_e_mat
    PAD64
    GO_AT   GO_WO
    REC     K_O
    mov     esi, r14d
    mov     edx, [rbx + GH_HEADS]
    imul    edx, [rbx + GH_HEAD_DIM]
    xor     ecx, ecx
    mov     r8d, 1
    call    gg_e_mat
    PAD64
    ; the experts: stacks of E matrices
    mov     rax, [rel gg_go]
    mov     [rel gg_d2], rax
    GO_AT   GO_WGU
    REC     K_GEXPS
    call    gg_rec
    cmp     qword [rax + TN_TYPE], GT_MXFP4
    jne     .q8
    mov     rax, [rel gg_go_cur]
    mov     word [rax + GO_WT], ET_MX | (ET_MX << 8)
    REC     K_GEXPS
    mov     esi, r15d
    imul    esi, [rel gg_go]
    mov     edx, r14d
    call    gg_e_mx
    REC     K_UEXPS
    mov     esi, r15d
    imul    esi, [rel gg_go]
    mov     edx, r14d
    call    gg_e_mx
    PAD64
    GO_AT   GO_WD
    REC     K_DEXPS
    mov     esi, r14d
    imul    esi, [rel gg_go]
    mov     edx, r15d
    call    gg_e_mx
    jmp     .exps_done
.q8:
    mov     rax, [rel gg_go_cur]
    mov     word [rax + GO_WT], 0
    REC     K_GEXPS
    mov     esi, r15d
    imul    esi, [rel gg_go]
    mov     edx, r14d
    xor     ecx, ecx
    mov     r8d, 1
    call    gg_e_mat
    REC     K_UEXPS
    mov     esi, r15d
    imul    esi, [rel gg_go]
    mov     edx, r14d
    xor     ecx, ecx
    mov     r8d, 1
    call    gg_e_mat
    PAD64
    GO_AT   GO_WD
    REC     K_DEXPS
    mov     esi, r14d
    imul    esi, [rel gg_go]
    mov     edx, r15d
    xor     ecx, ecx
    mov     r8d, 1
    call    gg_e_mat
.exps_done:
    mov     qword [rel gg_d2], 0
    pop     r12
    ret

; gg_e_mx(edi = record, esi = rows, edx = K): MXFP4 rows (a stack of gg_d2
; matrices) as the engine reads them (matmul_mx.inc): each row's code bytes,
; then its K/32 scale bytes; no arithmetic. Pass 1 checks the tensor.
gg_e_mx:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_MXFP4
    mov     edx, r12d
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
    mov     edi, ebx
    call    gg_rec
    mov     rsi, [rax + TN_PTR]
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    mov     r13d, ebp                   ; rows
    mov     r14d, r12d
    shr     r14d, 5                     ; blocks per row
.row:
    test    r13d, r13d
    jz      .rows_done
    mov     r8, r12
    shr     r8, 1
    add     r8, rdi                     ; the row's scale bytes
    mov     ecx, r14d
.blk:
    movzx   eax, byte [rsi]
    mov     [r8], al
    inc     r8
    movdqu  xmm0, [rsi + 1]
    movdqu  [rdi], xmm0
    add     rsi, 17
    add     rdi, 16
    dec     ecx
    jnz     .blk
    mov     rdi, r8
    dec     r13d
    jmp     .row
.rows_done:
    mov     edi, ebx
    call    gg_unmap
.adv:
    mov     eax, r12d
    shr     eax, 1
    mov     ecx, r12d
    shr     ecx, 5
    add     eax, ecx                    ; K / 2 + K / 32
    imul    rax, rbp
    add     [rel gg_wpos], rax
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

%ifdef QWEN35
; slot 4 gate | up (Q4_K when both are), slot 5 down of tensor kinds %1, %2, %3
; (the dense FFN, or a qwen35moe layer's shared expert)
%macro FFN35 3
    PAD64
    WPOS_TO [r13 + 8 + 4*8]
    REC     %1
    call    gg_et35
    push    rcx
    REC     %2
    call    gg_et35
    pop     rax
    and     ecx, eax
    mov     rax, [rel gg_lt_cur]
    mov     [rax + LT_WT + 2], cl
    REC     %1
    mov     esi, r15d
    mov     edx, r14d
    mov     r8d, 1
    call    gg_e_mat
    mov     rax, [rel gg_lt_cur]
    movzx   ecx, byte [rax + LT_WT + 2]
    REC     %2
    mov     esi, r15d
    mov     edx, r14d
    mov     r8d, 1
    call    gg_e_mat
    PAD64
    WPOS_TO [r13 + 8 + 5*8]
    REC     %3
    mov     esi, r14d
    mov     edx, r15d
    mov     ecx, 5
    call    gg_e_slot
%endmacro

; Qwen3.5 layers (convert_q35). [rsp] = q_dim, r13 = layer table entry.
gg_walk35:
    mov     eax, [rbx + GH_LAYERS]
    imul    eax, GG_DESC
    add     eax, 256
    mov     [rel gg_wpos], rax
    PAD64
    WPOS_TO [rbx + GH_OFF_TOK]
    call    gg_e_tok
    PAD64
    WPOS_TO [rbx + GH_OFF_EMBED]
    mov     edi, TN_EMB
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    mov     ecx, ET_Q8
    xor     r8d, r8d
    call    gg_e_mat
    PAD64
    WPOS_TO [rbx + GH_OFF_LAYERS]
    mov     eax, [rbx + GH_HEADS]
    imul    eax, [rbx + GH_HEAD_DIM]
    mov     [rsp], eax
    lea     r13, [rel gg_tab]
    xor     ebp, ebp
.layer:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .layers_done
    imul    r12d, ebp, TN_PER_LAYER
    imul    eax, ebp, LT_SZ             ; this layer's weight types, from zero
    lea     rdi, [rel q35_lt]
    add     rdi, rax
    mov     [rel gg_lt_cur], rdi
    xor     eax, eax
    mov     ecx, LT_SZ / 8
    rep     stosq
    mov     dword [rel gg_run_t], -1
    mov     dword [rel gg_run_rows], 0
    PAD64
    WPOS_TO [r13 + 8 + 0*8]             ; slot 0 in_norm
    REC     K_ATTN_NORM
    mov     esi, r14d
    call    gg_e_vec
    cmp     dword [r13], 0
    jne     .lin_small
    PAD64
    WPOS_TO [r13 + 8 + 6*8]             ; 6 q_norm, 7 k_norm
    REC     K_Q_NORM
    mov     esi, [rbx + GH_HEAD_DIM]
    call    gg_e_vec
    PAD64
    WPOS_TO [r13 + 8 + 7*8]
    REC     K_K_NORM
    mov     esi, [rbx + GH_HEAD_DIM]
    call    gg_e_vec
    jmp     .post
.lin_small:
    PAD64
    WPOS_TO [r13 + 8 + 6*8]             ; 6 conv_w, tap-major
    REC     K_CONV
    call    gg_e_conv
    PAD64
    WPOS_TO [r13 + 8 + 7*8]             ; 7 ssm_a
    REC     K_SSM_A
    mov     esi, [rbx + GH_LIN_VH]
    call    gg_e_vec
    PAD64
    WPOS_TO [r13 + 8 + 8*8]             ; 8 dt_bias
    REC     K_DT
    mov     esi, [rbx + GH_LIN_VH]
    call    gg_e_vec
    PAD64
    WPOS_TO [r13 + 8 + 9*8]             ; 9 ssm_norm
    REC     K_SSM_NORM
    mov     esi, [rbx + GH_LIN_VD]
    call    gg_e_vec
    cmp     qword [rel gg_next], 0
    jne     .lin_ba
    PAD64
    WPOS_TO [r13 + 8 + 10*8]            ; 10 ssm_beta, 11 ssm_alpha: float32 rows
    REC     K_BETA
    call    gg_e_fmat
    PAD64
    WPOS_TO [r13 + 8 + 11*8]
    REC     K_ALPHA
    call    gg_e_fmat
    jmp     .post
.lin_ba:                                ; qwen3next: both from ssm_ba
    PAD64
    WPOS_TO [r13 + 8 + 10*8]
    xor     esi, esi
    call    gg_e_baf
    PAD64
    WPOS_TO [r13 + 8 + 11*8]
    mov     esi, 1
    call    gg_e_baf
.post:
    PAD64
    WPOS_TO [r13 + 8 + 1*8]             ; slot 1 post_norm
    REC     K_POST_NORM
    mov     esi, r14d
    call    gg_e_vec
    PAD64
    WPOS_TO [r13 + 8 + 2*8]             ; slot 2 W_proj
    cmp     dword [r13], 0
    jne     .lin_proj
    ; q | k | v | gate: attn_q has, per head, head_dim rows of q, then head_dim of the gate
    cmp     byte [rel gg_dry], 0
    je      .q_write
    REC     K_Q
    mov     esi, -1
    mov     edx, r14d
    mov     ecx, [rsp]
    add     ecx, ecx
    call    gg_tensor
.q_write:                               ; (each run in attn_q's, attn_k's, attn_v's weight type)
    REC     K_Q
    call    gg_et35
    mov     [rel gg_qh_t], ecx
    mov     edi, ecx
    mov     esi, [rsp]
    call    gg_run
    xor     esi, esi                    ; q rows: blocks 0, 2, 4, ...
    call    gg_e_qhalf
    REC     K_K
    mov     esi, [rbx + GH_KV_HEADS]
    imul    esi, [rbx + GH_HEAD_DIM]
    mov     edx, r14d
    call    gg_e_run
    REC     K_V
    mov     esi, [rbx + GH_KV_HEADS]
    imul    esi, [rbx + GH_HEAD_DIM]
    mov     edx, r14d
    call    gg_e_run
    mov     edi, [rel gg_qh_t]
    mov     esi, [rsp]
    call    gg_run
    mov     esi, [rbx + GH_HEAD_DIM]    ; gate rows: blocks 1, 3, 5, ...
    call    gg_e_qhalf
    cmp     byte [rel gg_dry], 0
    jne     .q_done
    REC     K_Q
    call    gg_unmap
.q_done:
    PAD64
    WPOS_TO [r13 + 8 + 3*8]             ; slot 3 o_proj
    REC     K_O
    mov     esi, r14d
    mov     edx, [rsp]
    mov     ecx, 3
    call    gg_e_slot
    jmp     .ffn
.lin_proj:                              ; qkv | z, then out_proj
    cmp     qword [rel gg_next], 0      ; qwen3next without attn_qkv: ssm_in
    je      .lin_qkv
    lea     eax, [r12 + K_QKV]
    imul    eax, eax, TN_SIZE
    lea     rcx, [rel gg_tens]
    cmp     qword [rcx + rax + TN_SEEN], 0
    jne     .lin_qkv
    call    gg_e_ssmin
    jmp     .lin_out
.lin_qkv:
    REC     K_QKV
    mov     esi, [rbx + GH_LIN_KH]
    imul    esi, [rbx + GH_LIN_KD]
    add     esi, esi
    mov     eax, [rbx + GH_LIN_VH]
    imul    eax, [rbx + GH_LIN_VD]
    add     esi, eax                    ; conv channels
    mov     edx, r14d
    call    gg_e_run
    REC     K_AGATE
    mov     esi, [rbx + GH_LIN_VH]
    imul    esi, [rbx + GH_LIN_VD]
    mov     edx, r14d
    call    gg_e_run
.lin_out:
    PAD64
    WPOS_TO [r13 + 8 + 3*8]
    REC     K_SSM_OUT
    mov     esi, r14d
    mov     edx, [rbx + GH_LIN_VH]
    imul    edx, [rbx + GH_LIN_VD]
    mov     ecx, 3
    call    gg_e_slot
.ffn:
    cmp     qword [rel gg_moe], 0
    jne     .ffn_moe
    FFN35   K_GATE, K_UP, K_DOWN
.next:
    PAD64
    add     r13, GG_DESC
    inc     ebp
    jmp     .layer
.layers_done:
    call    gg_check_emb
    PAD64
    WPOS_TO [rbx + GH_OFF_NORM]
    mov     edi, TN_ONORM
    mov     esi, r14d
    call    gg_e_vec
    lea     rax, [rel gg_tens]          ; qwen35moe: its untied output.weight as Q8_0 rows
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0 ; after the final norm, at off_lm_head
    je      .no_lm                      ; with the tied flag clear (the v3 untied head)
    PAD64
    WPOS_TO [rbx + GH_OFF_LM]
    and     dword [rbx + GH_FLAGS], ~HDR_FLAG_TIED_EMB
    mov     edi, TN_OUT
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    mov     ecx, ET_Q8
    mov     r8d, 1
    call    gg_e_mat
.no_lm:
    PAD64
    WPOS_TO [rbx + GH_SIZE]
    jmp     gg_walk_ret

    ; ---- qwen35moe: the FFN is a mixture of experts. The shared expert is the
    ; layer's dense FFN (slots 4, 5; hidden_dim = its width); the router (slot 12)
    ; and the shared expert's gate (slot 13) stay F32; the experts are two
    ; matrices of rows moe.inc addresses by expert: slot 14 the gate rows of all
    ; experts, then their up rows; slot 15 their down rows. Q4_K stays Q4_K
    ; where both gate and up are (down: where it is), every other type becomes
    ; Q8_0 rows, as aarch64/gguf.s lays them out (q35_moe_wt: the two types) ----
.ffn_moe:
    FFN35   K_GATE_SH, K_UP_SH, K_DOWN_SH
    PAD64
    WPOS_TO [r13 + 8 + 12*8]
    REC     K_ROUTER                    ; F32 [dim, E]
    mov     esi, r14d
    mov     edx, [rel q35_moe_e]
    call    gg_e_f32m
    PAD64
    WPOS_TO [r13 + 8 + 13*8]
    REC     K_SHG                       ; F32 [dim] (qwen3next: any type, as float32)
    mov     esi, r14d
    cmp     qword [rel gg_next], 0
    jne     .shg_any
    call    gg_e_vec
    jmp     .shg_done
.shg_any:
    call    gg_e_fvec
.shg_done:
    PAD64
    WPOS_TO [r13 + 8 + 14*8]
    mov     eax, [rel q35_moe_e]
    mov     [rel gg_d2], rax            ; [dim, F, E] / [F, dim, E]
    REC     K_GATE_EXPS
    call    gg_et35
    push    rcx
    REC     K_UP_EXPS
    call    gg_et35
    pop     rax
    and     ecx, eax
    lea     rdx, [rel q35_moe_wt]
    mov     [rdx + rbp*2], cl
    REC     K_GATE_EXPS
    mov     esi, [rel q35_moe_f]
    imul    esi, [rel q35_moe_e]
    mov     edx, r14d
    mov     r8d, 1
    call    gg_e_mat
    lea     rdx, [rel q35_moe_wt]       ; the up rows right after the gate rows
    movzx   ecx, byte [rdx + rbp*2]
    REC     K_UP_EXPS
    mov     esi, [rel q35_moe_f]
    imul    esi, [rel q35_moe_e]
    mov     edx, r14d
    mov     r8d, 1
    call    gg_e_mat
    PAD64
    WPOS_TO [r13 + 8 + 15*8]
    REC     K_DOWN_EXPS
    call    gg_et35
    lea     rdx, [rel q35_moe_wt]
    mov     [rdx + rbp*2 + 1], cl
    REC     K_DOWN_EXPS
    mov     esi, r14d
    imul    esi, [rel q35_moe_e]
    mov     edx, [rel q35_moe_f]
    mov     r8d, 1
    call    gg_e_mat
    mov     qword [rel gg_d2], 0
    jmp     .next
%endif

; gg_check_emb: the embedding, checked once the layers are (pass 1); a Q4_K
; one becomes Q8_0 rows in a file whose untied output.weight is the LM head
; (the embedding is then a lookup only: Qwen3 8B and up, llama, qwen2,
; granite, phi3), as on ARM64, and is refused otherwise (no Q4_K kernel for
; the LM head)
gg_check_emb:
    cmp     byte [rel gg_dry], 0
    je      .ret
    sub     rsp, 8
    mov     edi, TN_EMB
    mov     esi, -1
    mov     edx, [rel gg_hdr + GH_DIM]
    mov     ecx, [rel gg_hdr + GH_VOCAB]
    call    gg_tensor
    add     rsp, 8
    cmp     qword [rel gg_arch], 2      ; (Qwen3.5: converted, as every matrix)
    je      .ret
    cmp     qword [rel gg_arch], GA_GEMMA4 ; (gemma4: converted, as every matrix)
    je      .ret
    cmp     qword [rel gg_arch], GA_GPTOSS ; (gpt-oss too)
    je      .ret
    mov     edi, TN_EMB
    call    gg_rec
    cmp     qword [rax + TN_TYPE], GT_Q4_K
    je      .q4
.ret:
    ret
.q4:
    lea     rax, [rel gg_tens]
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0
    jne     .ret
    FAIL    gg_e_embq4

; gg_same(edi, esi = records): pass 1, both Q4_K or neither (aarch64/gguf.s: one matrix, one type)
gg_same:
    cmp     byte [rel gg_dry], 0
    je      .ret
    call    gg_rec
    mov     r8, [rax + TN_TYPE]
    mov     edi, esi
    call    gg_rec
    mov     r9, [rax + TN_TYPE]
    cmp     r8, GT_Q4_K
    sete    r8b
    cmp     r9, GT_Q4_K
    sete    r9b
    cmp     r8b, r9b
    jne     .mixed
.ret:
    ret
.mixed:
    FAIL    gg_e_mixed

; gg_e_lmat(edi = record, esi = rows, edx = K, ecx = GQ_* group; ebp = layer):
; a Qwen3 layer matrix in its group's engine type, checked in pass 1. A
; group of gg_q4pl: where it is Q4_K in this layer, its matrices' Q4_K rows
; one after another from the start of the group's Q8_0 slots (q|k|v and
; gate|up are one matmul), the rest of the slots after them (gg_pldef, added
; by PLFLUSH after the group's last matrix); else Q8_0.
gg_e_lmat:
    xor     eax, eax
    test    [rel gg_q4], ecx
    setnz   al
    jnz     .q4
    test    [rel gg_q4pl], ecx
    jnz     .pl
.q4:
    lea     ecx, [rax + rax]            ; ET_Q4K = 2
    mov     r8d, 1
    jmp     gg_e_mat
.pl:
    push    rsi
    push    rdx
    push    rcx
    push    rdi
    mov     edi, ebp
    call    gg_layer_q4
    pop     rdi
    pop     rcx
    test    ecx, edx                    ; Q4_K in this layer?
    pop     rdx
    pop     rsi
    jnz     .pl4
    jmp     .q4                         ; (eax = 0: Q8_0; a Q6_K group's copy: gg_e_q6reg)
.pl4:
    push    rsi
    push    rdx
    mov     ecx, 2
    mov     r8d, 1
    call    gg_e_mat
    pop     rdx
    pop     rsi
    shr     edx, 1                      ; the rest of the Q8_0 slot: rows * K / 2
    imul    rdx, rsi
    add     [rel gg_pldef], rdx
    ret

; gg_q6r(ecx = GQ_* group) -> rax = bytes of the group's Q6_K copy (rows *
; K / 256 * 210 over its tensors, up to a multiple of 64); also kept in
; g_gg_q6r (QKV, O, GU, DOWN). Clobbers rdx, r8-r10.
gg_q6r:
    lea     r10, [rel gg_hdr]
    mov     eax, [r10 + GH_HEADS]
    imul    eax, [r10 + GH_HEAD_DIM]    ; q_dim
    mov     r8d, [r10 + GH_KV_HEADS]
    imul    r8d, [r10 + GH_HEAD_DIM]    ; kv_dim
    mov     r9d, [r10 + GH_DIM]
    mov     edx, [r10 + GH_HIDDEN]
    cmp     ecx, GQ_QKV
    jne     .o
    lea     eax, [rax + r8*2]           ; rows q | k | v, K = dim
    imul    rax, r9
    xor     r9d, r9d
    jmp     .bytes
.o:
    cmp     ecx, GQ_O
    jne     .gu
    imul    rax, r9                     ; dim rows, K = q_dim
    mov     r9d, 1
    jmp     .bytes
.gu:
    cmp     ecx, GQ_GU
    jne     .down
    lea     rax, [rdx + rdx]
    imul    rax, r9                     ; 2 hidden rows, K = dim
    mov     r9d, 2
    jmp     .bytes
.down:
    mov     rax, rdx
    imul    rax, r9                     ; dim rows, K = hidden
    mov     r9d, 3
.bytes:
    shr     rax, 8
    imul    rax, rax, 210
    add     rax, 63
    and     rax, -64
    lea     r10, [rel g_gg_q6r]
    mov     [r10 + r9*8], rax
    ret

; gg_e_q6reg(ecx = GQ_* group), in gg_walk (ebp = layer, r12d = its first
; record, rbx = gg_hdr, r14d = dim, r15d = hidden): a group of g_gg_q6grp
; (fast mode, Q6_K in some layer) is followed by its Q6_K copy, gg_q6r bytes
; in every layer: in a layer where the group is Q6_K its tensors' rows as the
; file has them, one after the other (the rows of its matmul in order), the
; place untouched elsewhere. Generating reads the copy, prompt chunks the
; Q8_0 rows before it.
gg_e_q6reg:
    test    [rel g_gg_q6grp], ecx
    jz      .ret
    push    r13
    push    rcx
    sub     rsp, 8
    mov     r13, [rel gg_wpos]          ; the layer's place, kept
    xor     eax, eax                    ; the copy: gg_copy_layout's region
    cmp     ecx, GQ_O
    jne     .c1
    mov     eax, 2
.c1:
    cmp     ecx, GQ_GU
    jne     .c2
    mov     eax, 3
.c2:
    cmp     ecx, GQ_DOWN
    jne     .c3
    mov     eax, 4
.c3:
    lea     rdx, [rel g_gg_coff]
    mov     rax, [rdx + rax*8]
    mov     rdx, rbp
    imul    rdx, [rel g_gg_cstride]
    add     rax, rdx
    add     rax, [rel gg_cbase]
    mov     [rel gg_wpos], rax
    mov     edi, ebp
    call    gg_layer_q6
    mov     ecx, [rsp + 8]
    test    edx, ecx
    jz      .skip
    cmp     ecx, GQ_QKV
    jne     .o
    mov     eax, [rbx + GH_HEADS]
    imul    eax, [rbx + GH_HEAD_DIM]
    lea     edi, [r12 + K_Q]
    mov     esi, eax
    mov     edx, r14d
    call    .one
    lea     edi, [r12 + K_K]
    mov     esi, [rbx + GH_KV_HEADS]
    imul    esi, [rbx + GH_HEAD_DIM]
    mov     edx, r14d
    call    .one
    lea     edi, [r12 + K_V]
    mov     esi, [rbx + GH_KV_HEADS]
    imul    esi, [rbx + GH_HEAD_DIM]
    mov     edx, r14d
    call    .one
    jmp     .skip
.o:
    cmp     ecx, GQ_O
    jne     .gu
    lea     edi, [r12 + K_O]
    mov     esi, r14d
    mov     edx, [rbx + GH_HEADS]
    imul    edx, [rbx + GH_HEAD_DIM]
    call    .one
    jmp     .skip
.gu:
    cmp     ecx, GQ_GU
    jne     .down
    lea     edi, [r12 + K_GATE]
    mov     esi, r15d
    mov     edx, r14d
    call    .one
    lea     edi, [r12 + K_UP]
    mov     esi, r15d
    mov     edx, r14d
    call    .one
    jmp     .skip
.down:
    lea     edi, [r12 + K_DOWN]
    mov     esi, r14d
    mov     edx, r15d
    call    .one
.skip:
    mov     [rel gg_wpos], r13
    add     rsp, 8
    pop     rcx
    pop     r13
.ret:
    ret
.one:
    mov     ecx, ET_Q6K
    mov     r8d, 1
    jmp     gg_e_mat

; gg_e_qkvmix, in gg_walk after the q|k|v group (ebp = layer, r12d = its
; first record, rbx = gg_hdr, r14d = dim): with g_gg_qkvmix (--fast-native,
; some layer whose attn_q and attn_k are Q4_K and attn_v Q6_K) every layer
; has g_gg_mixr bytes in the copy region (gg_copy_layout): in such a layer
; attn_q's then attn_k's rows as Q4_K (the engine's layout), and from
; g_gg_mixa attn_v's rows as the file has them (Q6_K); untouched elsewhere.
; Generating reads them (matmul_q6k.inc q6m_range), prompts the group's
; Q8_0 rows.
gg_e_qkvmix:
    cmp     dword [rel g_gg_qkvmix], 0
    je      .ret
    push    r13
    sub     rsp, 16
    mov     eax, [rbx + GH_HEADS]
    imul    eax, [rbx + GH_HEAD_DIM]    ; q_dim
    mov     ecx, [rbx + GH_KV_HEADS]
    imul    ecx, [rbx + GH_HEAD_DIM]    ; kv_dim
    mov     [rsp], eax
    mov     [rsp + 4], ecx
    mov     r13, [rel gg_wpos]          ; the layer's place, kept
    mov     rax, rbp                    ; the copy: gg_copy_layout's region
    imul    rax, [rel g_gg_cstride]
    add     rax, [rel g_gg_coff + 8]
    add     rax, [rel gg_cbase]
    mov     [rel gg_wpos], rax
    push    rax
    sub     rsp, 8
    mov     edi, ebp
    call    gg_layer_mix
    test    edx, edx
    jz      .skip
    lea     edi, [r12 + K_Q]
    mov     esi, [rsp + 16]
    mov     edx, r14d
    mov     ecx, ET_Q4K
    mov     r8d, 1
    call    gg_e_mat
    lea     edi, [r12 + K_K]
    mov     esi, [rsp + 20]
    mov     edx, r14d
    mov     ecx, ET_Q4K
    mov     r8d, 1
    call    gg_e_mat
    mov     rax, [rsp + 8]
    add     rax, [rel g_gg_mixa]
    mov     [rel gg_wpos], rax
    lea     edi, [r12 + K_V]
    mov     esi, [rsp + 20]
    mov     edx, r14d
    mov     ecx, ET_Q6K
    mov     r8d, 1
    call    gg_e_mat
.skip:
    add     rsp, 16
    mov     [rel gg_wpos], r13
    add     rsp, 16
    pop     r13
.ret:
    ret

; gg_copy_layout (after gg_prescan): --fast-native's copies of a layer
; (gg_e_q6reg, gg_e_qkvmix) go to a region after the image's other bytes,
; g_gg_cstride bytes per layer, so the layers keep exact mode's layout (the
; bytes a prompt reads at the same places). Offsets in a layer's part
; (g_gg_coff): the q|k|v Q6_K copy, the q|k + v copy, o, gate|up, down.
gg_copy_layout:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel gg_hdr]
    xor     r12d, r12d                  ; offset
%macro CL_GRP 2                         ; group, g_gg_coff slot
    test    dword [rel g_gg_q6grp], %1
    jz      %%no
    mov     [rel g_gg_coff + 8*%2], r12
    mov     ecx, %1
    call    gg_q6r
    add     r12, rax
%%no:
%endmacro
    CL_GRP  GQ_QKV, 0
    cmp     dword [rel g_gg_qkvmix], 0
    je      .nomix
    mov     [rel g_gg_coff + 8], r12
    mov     eax, [rbx + GH_HEADS]
    imul    eax, [rbx + GH_HEAD_DIM]    ; q_dim
    mov     ecx, [rbx + GH_KV_HEADS]
    imul    ecx, [rbx + GH_HEAD_DIM]    ; kv_dim
    add     eax, ecx
    mov     edx, [rbx + GH_DIM]
    shr     edx, 8
    imul    edx, edx, 144               ; a Q4_K row: K / 256 * 144 bytes
    imul    rax, rdx
    add     rax, 63
    and     rax, -64
    mov     [rel g_gg_mixa], rax
    mov     edx, [rbx + GH_DIM]
    shr     edx, 8
    imul    edx, edx, 210               ; a Q6_K row: K / 256 * 210 bytes
    imul    rdx, rcx
    add     rdx, 63
    and     rdx, -64
    add     rax, rdx
    mov     [rel g_gg_mixr], rax
    add     r12, rax
.nomix:
    CL_GRP  GQ_O, 2
    CL_GRP  GQ_GU, 3
    CL_GRP  GQ_DOWN, 4
    mov     [rel g_gg_cstride], r12
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; gg_e_vec(edi = record, esi = floats): an F32 vector, as it is
gg_e_vec:
    push    rbx
    push    rbp
    sub     rsp, 8
    mov     ebx, edi
    mov     ebp, esi
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_F32
    mov     edx, ebp
    xor     ecx, ecx
    call    gg_tensor
    jmp     .adv
.write:
    call    gg_rec
    mov     rsi, [rax + TN_PTR]
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    lea     rcx, [rbp*4]
    rep     movsb
.adv:
    lea     rax, [rbp*4]
    add     [rel gg_wpos], rax
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret

%if GG_D2
; gg_e_f32m(edi = record, esi = K, edx = rows): an F32 matrix [rows][K], as it is
gg_e_f32m:
    push    rbx
    push    rbp
    push    r12
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_F32
    mov     edx, ebp
    mov     ecx, r12d
    call    gg_tensor
    jmp     .adv
.write:
    mov     edi, ebx
    call    gg_rec
    mov     rsi, [rax + TN_PTR]
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    mov     ecx, ebp
    imul    rcx, r12
    shl     rcx, 2
    rep     movsb
.adv:
    mov     eax, ebp
    imul    rax, r12
    shl     rax, 2
    add     [rel gg_wpos], rax
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif
%ifdef QWEN35

; gg_et35(edi = record) -> ecx = its weight type in the engine (Qwen3.5): Q4_K
; rows stay Q4_K, every other type becomes Q8_0, as on aarch64
gg_et35:
    call    gg_rec
    xor     ecx, ecx
    cmp     qword [rax + TN_TYPE], GT_Q4_K
    jne     .ret
    mov     ecx, ET_Q4K
.ret:
    ret

; gg_run(edi = weight type, esi = rows): the next rows of W_proj (gg_lt_cur).
; Rows of the last run's type extend it; another type starts a piece, a
; matrix of its own from a 64-byte boundary.
gg_run:
    mov     rdx, [rel gg_lt_cur]
    mov     eax, [rel gg_run_t]
    cmp     eax, -1
    jne     .more
    mov     [rdx + LT_WT], dil          ; the first run: slot 2's type
    jmp     .set
.more:
    cmp     eax, edi
    je      .add
    PAD64
    mov     eax, [rdx + LT_NPC]
    test    eax, eax
    jnz     .pc
    mov     ecx, [rel gg_run_rows]
    mov     [rdx + LT_PROJM], ecx       ; slot 2's rows: those so far
.pc:
    mov     [rdx + LT_PCWT + rax], dil
    inc     dword [rdx + LT_NPC]
    shl     eax, 4
    lea     rax, [rdx + rax + LT_PC]
    mov     rcx, [rel gg_wpos]
    mov     [rax + PC_OFF], rcx
    mov     ecx, [rel gg_run_rows]
    mov     [rax + PC_ROW], ecx
.set:
    mov     [rel gg_run_t], edi
.add:
    add     [rel gg_run_rows], esi
    mov     eax, [rdx + LT_NPC]
    test    eax, eax
    jz      .ret
    dec     eax
    shl     eax, 4
    add     [rdx + rax + LT_PC + PC_M], esi
.ret:
    ret

; gg_e_run(edi = record, esi = rows, edx = K): a W_proj run in its weight type
gg_e_run:
    push    rbx
    push    rbp
    push    r12
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    call    gg_et35
    push    rcx
    mov     edi, ecx
    mov     esi, ebp
    call    gg_run
    pop     rcx
    mov     edi, ebx
    mov     esi, ebp
    mov     edx, r12d
    mov     r8d, 1
    call    gg_e_mat
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_e_slot(edi = record, esi = rows, edx = K, ecx = layer slot 3 or 5): a
; matrix in its weight type, noted for the slot
gg_e_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    mov     r13d, ecx
    call    gg_et35
    mov     rax, [rel gg_lt_cur]
    mov     [rax + r13 + LT_WT - 2], cl
    mov     edi, ebx
    mov     esi, ebp
    mov     edx, r12d
    mov     r8d, 1
    call    gg_e_mat
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif

; gg_e_mat(edi = record, esi = rows, edx = K, ecx = engine type, r8d = 1: check in pass 1)
gg_e_mat:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    mov     r13d, ecx
    cmp     byte [rel gg_dry], 0
    je      .write
    test    r8d, r8d
    jz      .adv
    mov     esi, -1
    mov     edx, r12d
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
    mov     edi, ebx
    xor     esi, esi
    mov     edx, ebp
    mov     ecx, r12d
    mov     r8d, r13d
    call    gg_rows
    mov     edi, ebx
    call    gg_unmap
.adv:
    mov     eax, r12d                   ; bytes of an engine row: K or K / 2, then K / 16
    cmp     r13d, ET_Q6K
    je      .q6
    test    r13d, r13d
    jz      .q8
    shr     eax, 1
.q8:
    mov     ecx, r12d
    shr     ecx, 4
    add     eax, ecx
    jmp     .rows
.q6:
    shr     eax, 8                      ; Q6_K: K / 256 blocks of 210 bytes
    imul    eax, eax, 210
.rows:
    imul    rax, rbp
    add     [rel gg_wpos], rax
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_unmap(edi = record): with gg_drop, the whole pages of a converted matrix's
; data are dropped from the process (madvise MADV_DONTNEED on a private
; read-only file mapping: a page read again comes back from the file, so
; tensors that share pages, in a file made so, still read right). The peak
; resident size of a load is then about the image's, not the image's and the
; file's. The one system call of this file, made only when the caller asks.
gg_unmap:
    cmp     byte [rel gg_drop], 0
    je      .ret
    call    gg_rec
    mov     rdi, [rax + TN_PTR]
    mov     rsi, [rax + TN_SRS]
    imul    rsi, [rax + TN_D1]
%if GG_D2
    cmp     qword [rax + TN_SEEN], 4    ; a stack of matrices: all of them
    jne     .nd2
    imul    rsi, [rax + TN_D2]
.nd2:
%endif
    add     rsi, rdi                    ; end
    add     rdi, 4095
    and     rdi, -4096
    and     rsi, -4096
    sub     rsi, rdi
    jbe     .ret
    mov     edx, GG_MADV_DONTNEED
    mov     eax, GG_SYS_MADVISE
    syscall
.ret:
    ret

; gg_e_qhalf(esi = 0 for the q rows, head_dim for the gate rows) of attn_q (Qwen3.5,
; record r12 + K_Q): per head, head_dim rows from row 2 * head_dim * h + esi, in
; weight type gg_qh_t
gg_e_qhalf:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r13d, esi
    lea     r14d, [r12 + K_Q]
    mov     ebx, [rel gg_hdr + GH_HEADS]
    mov     ebp, [rel gg_hdr + GH_HEAD_DIM]
    xor     r12d, r12d                  ; head
.lp:
    cmp     r12d, ebx
    jae     .done
    cmp     byte [rel gg_dry], 0
    jne     .adv
    mov     edi, r14d
    lea     esi, [r12 + r12]
    imul    esi, ebp
    add     esi, r13d
    mov     edx, ebp
    mov     ecx, [rel gg_hdr + GH_DIM]
    mov     r8d, [rel gg_qh_t]
    call    gg_rows
.adv:
    mov     eax, [rel gg_hdr + GH_DIM]
    mov     ecx, eax
    shr     ecx, 4
    cmp     dword [rel gg_qh_t], 0
    je      .q8
    shr     eax, 1
.q8:
    add     eax, ecx
    imul    eax, ebp
    add     [rel gg_wpos], rax
    inc     r12d
    jmp     .lp
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_e_conv(edi = record): ssm_conv1d, F32 [channel][tap] in the file, [tap][channel] in the image
gg_e_conv:
    push    rbx
    push    rbp
    sub     rsp, 8
    mov     ebx, edi
    mov     ebp, [rel gg_hdr + GH_LIN_KH]
    imul    ebp, [rel gg_hdr + GH_LIN_KD]
    add     ebp, ebp
    mov     eax, [rel gg_hdr + GH_LIN_VH]
    imul    eax, [rel gg_hdr + GH_LIN_VD]
    add     ebp, eax                    ; channels
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_F32
    mov     edx, LIN_CONV_V
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
    call    gg_rec
    mov     rsi, [rax + TN_PTR]
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    xor     ecx, ecx                    ; channel
.ch:
    cmp     ecx, ebp
    jae     .adv
    xor     edx, edx                    ; tap
.tap:
    mov     eax, [rsi]
    add     rsi, 4
    mov     r8d, edx
    imul    r8d, ebp
    add     r8d, ecx
    mov     [rdi + r8*4], eax
    inc     edx
    cmp     edx, LIN_CONV_V
    jb      .tap
    inc     ecx
    jmp     .ch
.adv:
    imul    eax, ebp, LIN_CONV_V * 4
    add     [rel gg_wpos], rax
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret

; gg_e_fmat(edi = record): ssm_beta / ssm_alpha [value heads][dim] as float32,
; the file's values (not requantized)
gg_e_fmat:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     ebp, [rel gg_hdr + GH_LIN_VH]    ; rows
    mov     r12d, [rel gg_hdr + GH_DIM]      ; K
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, -1
    mov     edx, r12d
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
    call    gg_rec
    mov     r13, [rax + TN_PTR]
    mov     r14, [rel gg_img]
    add     r14, [rel gg_wpos]
.row:
    test    ebp, ebp
    jz      .done
    mov     edi, ebx
    call    gg_rec
    mov     rsi, r13
    mov     rdi, r14
    mov     edx, r12d
    mov     ecx, [rax + TN_TYPE]
    add     r13, [rax + TN_SRS]
    call    gg_frow
    lea     r14, [r14 + r12*4]
    dec     ebp
    jmp     .row
.done:
    mov     ebp, [rel gg_hdr + GH_LIN_VH]
.adv:
    mov     eax, ebp
    imul    eax, r12d
    shl     rax, 2
    add     [rel gg_wpos], rax
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifdef QWEN35
; gg_e_baf(esi = 0 beta, 1 alpha): qwen3next ssm_ba [dim, 2 Hv] (record r12 + K_BA),
; per key head the beta rows of its r value heads, then their alpha rows: the Hv rows
; of one part as float32, the file's values (aarch64/gguf.s gg_item_ba): value head i
; is file row (i / r) * 2r + part * r + i % r
gg_e_baf:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    lea     ebx, [r12 + K_BA]
    mov     r15d, esi                   ; part
    mov     ebp, [rel gg_hdr + GH_LIN_VH]    ; Hv
    mov     r13d, [rel gg_hdr + GH_DIM]      ; K
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     edi, ebx
    mov     esi, -1
    mov     edx, r13d
    lea     ecx, [rbp + rbp]
    call    gg_tensor
    jmp     .adv
.write:
    mov     eax, ebp
    xor     edx, edx
    div     dword [rel gg_hdr + GH_LIN_KH]
    mov     r14d, eax                   ; r
    mov     edi, ebx
    call    gg_rec
    mov     [rsp + 8], rax
    mov     r12, [rel gg_img]
    add     r12, [rel gg_wpos]
    mov     dword [rsp], 0
.row:
    mov     eax, [rsp]
    cmp     eax, ebp
    jae     .adv
    xor     edx, edx
    div     r14d
    imul    eax, r14d
    add     eax, eax
    add     eax, edx
    mov     ecx, r15d
    imul    ecx, r14d
    add     eax, ecx                    ; its row in the file
    mov     r8, [rsp + 8]
    imul    rax, [r8 + TN_SRS]
    mov     rsi, [r8 + TN_PTR]
    add     rsi, rax
    mov     rdi, r12
    mov     edx, r13d
    mov     ecx, [r8 + TN_TYPE]
    call    gg_frow
    lea     r12, [r12 + r13*4]
    inc     dword [rsp]
    jmp     .row
.adv:
    mov     eax, ebp
    imul    eax, r13d
    shl     rax, 2
    add     [rel gg_wpos], rax
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_e_fvec(edi = record, esi = floats): a vector of any type as float32, the file's
; values (qwen3next's ffn_gate_inp_shexp: F16 or BF16)
gg_e_fvec:
    push    rbx
    push    rbp
    sub     rsp, 8
    mov     ebx, edi
    mov     ebp, esi
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, -1
    mov     edx, ebp
    xor     ecx, ecx
    call    gg_tensor
    mov     edi, ebx                    ; (gg_tensor checked no bytes for a vector)
    call    gg_rec
    mov     rcx, [rax + TN_PTR]
    sub     rcx, [rel gg_base]
    add     rcx, [rax + TN_SRS]
    cmp     rcx, [rel gg_fsize]
    ja      .range
    jmp     .adv
.write:
    mov     edi, ebx
    call    gg_rec
    mov     rsi, [rax + TN_PTR]
    mov     ecx, [rax + TN_TYPE]
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    mov     edx, ebp
    call    gg_frow
.adv:
    lea     rax, [rbp*4]
    add     [rel gg_wpos], rax
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret
.range:
    FAIL    gg_e_range

; gg_e_ssmin (qwen3next files from before llama.cpp split it; record r12 + K_SSMIN):
; W_proj from ssm_in, whose rows are per key head q (D), k (D), v (r D), z (r D):
; every key head's q rows, then their k rows, v rows, z rows (aarch64/gguf.s: four
; runs of blocks), in the tensor's weight type
gg_e_ssmin:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    lea     ebx, [r12 + K_SSMIN]
    mov     r13d, [rel gg_hdr + GH_LIN_KD]  ; D
    mov     eax, [rel gg_hdr + GH_LIN_VH]
    xor     edx, edx
    div     dword [rel gg_hdr + GH_LIN_KH]
    imul    eax, r13d
    mov     r14d, eax                   ; r D
    lea     ebp, [r13 + r14]
    add     ebp, ebp                    ; a key head's rows: 2D + 2 r D
    cmp     byte [rel gg_dry], 0
    je      .typed
    mov     edi, ebx
    mov     esi, -1
    mov     edx, [rel gg_hdr + GH_DIM]
    mov     ecx, ebp
    imul    ecx, [rel gg_hdr + GH_LIN_KH]
    call    gg_tensor
.typed:
    mov     edi, ebx
    call    gg_et35
    mov     r15d, ecx
    mov     edi, ecx
    mov     esi, ebp
    imul    esi, [rel gg_hdr + GH_LIN_KH]
    call    gg_run
    xor     r12d, r12d                  ; part: q, k, v, z
.part:
    cmp     r12d, 4
    jae     .done
    xor     eax, eax                    ; its first row in a key head's, its rows
    mov     ecx, r13d
    cmp     r12d, 1
    jne     .p2
    mov     eax, r13d
.p2:
    cmp     r12d, 2
    jne     .p3
    lea     eax, [r13 + r13]
    mov     ecx, r14d
.p3:
    cmp     r12d, 3
    jne     .set
    lea     eax, [r13*2 + r14]
    mov     ecx, r14d
.set:
    mov     [rsp + 16], rax
    mov     [rsp + 24], rcx
    mov     dword [rsp + 8], 0
.grp:
    mov     eax, [rsp + 8]
    cmp     eax, [rel gg_hdr + GH_LIN_KH]
    jae     .next_part
    cmp     byte [rel gg_dry], 0
    jne     .adv
    mov     edi, ebx
    mov     esi, eax
    imul    esi, ebp
    add     esi, [rsp + 16]
    mov     edx, [rsp + 24]
    mov     ecx, [rel gg_hdr + GH_DIM]
    mov     r8d, r15d
    call    gg_rows
.adv:
    mov     eax, [rel gg_hdr + GH_DIM]  ; bytes of an engine row: K or K / 2, then K / 16
    mov     ecx, eax
    shr     ecx, 4
    test    r15d, r15d
    jz      .q8
    shr     eax, 1
.q8:
    add     eax, ecx
    imul    eax, [rsp + 24]
    add     [rel gg_wpos], rax
    inc     dword [rsp + 8]
    jmp     .grp
.next_part:
    inc     r12d
    jmp     .part
.done:
    cmp     byte [rel gg_dry], 0
    jne     .ret
    mov     edi, ebx
    call    gg_unmap
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; gg_rows(edi = record, esi = first row, edx = rows, ecx = K, r8d = engine
; type): engine rows of a checked tensor at the image's gg_wpos
; ----------------------------------------------------------------------------
gg_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     ebp, edx                    ; rows
    mov     r12d, ecx                   ; K
    mov     r13d, r8d                   ; engine type
    call    gg_rec
    mov     r15, [rax + TN_TYPE]
    mov     rbx, [rax + TN_SRS]
    mov     r14, [rax + TN_PTR]
    mov     eax, esi
    imul    rax, rbx
    add     r14, rax                    ; first row in the file
    mov     rax, [rel gg_img]
    add     rax, [rel gg_wpos]
    mov     [rsp], rax                  ; destination
.lp:
    test    ebp, ebp
    jz      .done
    mov     rsi, r14
    mov     rdi, [rsp]
    mov     edx, r12d
    mov     ecx, r15d
    mov     r8d, r13d
    call    gg_row
    add     r14, rbx
    mov     eax, r12d
    cmp     r13d, ET_Q6K
    je      .q6
    test    r13d, r13d
    jz      .q8
    shr     eax, 1
.q8:
    mov     ecx, r12d
    shr     ecx, 4
    add     eax, ecx
    jmp     .adv
.q6:
    shr     eax, 8
    imul    eax, eax, 210
.adv:
    add     [rsp], rax
    dec     ebp
    jmp     .lp
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_row(rsi = file row, rdi = engine row, edx = K, ecx = GGUF type, r8d = engine type)
gg_row:
    cmp     r8d, ET_Q6K
    je      .q6
    test    r8d, r8d
    jnz     gg_q4k_row                  ; Q4_K kept (the group is Q4_K)
    cmp     ecx, GT_Q8_0
    je      gg_q8_row
    cmp     ecx, GT_Q5_0
    je      gg_q5_row
    cmp     ecx, GT_Q6_K
    je      .ints
    cmp     ecx, GT_Q3_K
    je      .ints
    push    rdi                         ; every other type through float32
    push    rdx
    lea     rdi, [rel gg_fbuf]
    call    gg_fdec
    pop     rdx
    pop     rdi
    lea     rsi, [rel gg_fbuf]
    jmp     gg_f32_q8
.ints:                                  ; w = d * v, v an integer
    push    rdi
    push    rdx
    call    gg_vdec
    pop     rdx
    pop     rdi
    jmp     gg_int_q8
.q6:                                    ; Q6_K kept: the file's row
    mov     ecx, edx
    shr     ecx, 8
    imul    ecx, ecx, 210
    rep     movsb
    ret

; gg_frow(rsi = file row, rdi = float32 out, edx = K, ecx = GGUF type): the file's values
gg_frow:
    cmp     ecx, GT_Q5_0                ; Q5_0: its Q8_0 row (no arithmetic), then as Q8_0
    jne     .nq5
    push    rdi
    push    rdx
    push    rsi
    lea     rdi, [rel gg_fbuf]          ; (K int8 codes then K / 16 bytes of scales)
    call    gg_q5_row
    pop     rsi
    pop     rdx
    pop     rdi
    lea     rsi, [rel gg_fbuf]
    jmp     gg_q8e_frow
.nq5:
    cmp     ecx, GT_Q8_0
    je      .q8
    cmp     ecx, GT_Q6_K
    je      .ints
    cmp     ecx, GT_Q3_K
    je      .ints
    jmp     gg_fdec
.q8:                                    ; q * scale
    mov     r10d, edx
    xor     r9d, r9d
.q8_blk:
    cmp     r9d, r10d
    jae     .ret
    push    rdi
    movzx   edi, word [rsi]
    call    gg_h2f
    pop     rdi
    xor     r8d, r8d
.q8_w:
    movsx   eax, byte [rsi + 2 + r8]
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm0
    movss   [rdi + r9*4], xmm1
    inc     r9d
    inc     r8d
    cmp     r8d, 32
    jb      .q8_w
    add     rsi, 34
    jmp     .q8_blk
.ints:                                  ; float32(d) * v
    push    rdi
    push    rdx
    call    gg_vdec
    pop     rdx
    pop     rdi
    mov     r10d, edx
    xor     r9d, r9d
.i_lp:
    cmp     r9d, r10d
    jae     .ret
    mov     eax, r9d
    shr     eax, 8
    lea     r8, [rel gg_dbuf]
    push    rdi
    movzx   edi, word [r8 + rax*2]
    call    gg_h2f
    pop     rdi
    lea     r8, [rel gg_ibuf]
    cvtsi2ss xmm1, dword [r8 + r9*4]
    mulss   xmm0, xmm1
    movss   [rdi + r9*4], xmm0
    inc     r9d
    jmp     .i_lp
.ret:
    ret

; gg_q8_row: Q8_0 blocks (fp16 scale, 32 int8) -> K int8, then K / 32 scales. Leaf.
gg_q8_row:
    mov     ecx, edx
    shr     ecx, 5
    lea     r8, [rdi + rdx]             ; scales
.lp:
    movdqu  xmm0, [rsi + 2]
    movdqu  xmm1, [rsi + 18]
    movdqu  [rdi], xmm0
    movdqu  [rdi + 16], xmm1
    mov     ax, [rsi]
    mov     [r8], ax
    add     rsi, 34
    add     rdi, 32
    add     r8, 2
    dec     ecx
    jnz     .lp
    ret

; gg_q5_row(rsi = file row, rdi = engine row, edx = K): Q5_0 blocks (fp16 d, 32
; high bits, 16 bytes of low nibbles; weight j = d * (q_j - 16)) -> the engine's
; Q8_0 row with no arithmetic but the integers: q8 = q - 16 (it fits), the
; block's own d (aarch64/gguf.s gg_q5_rows). Leaf; clobbers rax, rcx, rdx, rsi,
; rdi, r8-r11.
gg_q5_row:
    mov     ecx, edx
    shr     ecx, 5
    lea     r8, [rdi + rdx]             ; scales
.lp:
    mov     ax, [rsi]
    mov     [r8], ax
    mov     r9d, [rsi + 2]              ; qh
    xor     r10d, r10d
.j:
    movzx   eax, byte [rsi + 6 + r10]
    mov     r11d, eax
    and     eax, 15
    shr     r11d, 4
    bt      r9d, r10d
    jnc     .lo
    or      eax, 16
.lo:
    sub     eax, 16
    mov     [rdi + r10], al
    lea     edx, [r10 + 16]
    bt      r9d, edx
    jnc     .hi
    or      r11d, 16
.hi:
    sub     r11d, 16
    mov     [rdi + r10 + 16], r11b
    inc     r10d
    cmp     r10d, 16
    jb      .j
    add     rsi, 22
    add     rdi, 32
    add     r8, 2
    dec     ecx
    jnz     .lp
    ret

; gg_q8e_frow(rsi = engine Q8_0 row, rdi = float32 out, edx = K): q * fp16 scale,
; one product each (as gg_frow's Q8_0)
gg_q8e_frow:
    push    rbx
    lea     rbx, [rsi + rdx]            ; scales
    mov     r10d, edx
    xor     r9d, r9d
.blk:
    cmp     r9d, r10d
    jae     .ret
    push    rdi
    movzx   edi, word [rbx]
    call    gg_h2f
    pop     rdi
    add     rbx, 2
    xor     r8d, r8d
.w:
    movsx   eax, byte [rsi + r9]
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm0
    movss   [rdi + r9*4], xmm1
    inc     r9d
    inc     r8d
    cmp     r8d, 32
    jb      .w
    jmp     .blk
.ret:
    pop     rbx
    ret

; gg_q4k_row: Q4_K super-blocks -> the engine's row: every code byte, then per
; super-block d, dmin, eight bytes sc | m << 4 (low four bits) and a u32 of the
; high two bits (sc at 2j, m at 2j + 16). No arithmetic on the values. Leaf.
gg_q4k_row:
    push    rbx
    push    r12
    mov     r11d, edx
    shr     r11d, 8                     ; super-blocks
    mov     r9, rdi
    mov     r10d, edx
    shr     r10d, 1
    add     r10, rdi                    ; headers
.sb:
    mov     ecx, 128 / 16
    lea     rax, [rsi + 16]
.codes:
    movdqu  xmm0, [rax]
    movdqu  [r9], xmm0
    add     rax, 16
    add     r9, 16
    dec     ecx
    jnz     .codes
    mov     eax, [rsi]                  ; d, dmin
    mov     [r10], eax
    xor     ebx, ebx                    ; high bits
    xor     ecx, ecx                    ; j
.j:
    call    gg_k4_scale                 ; -> eax = sc, edx = m (6 bits), from rsi + 4
    mov     r12d, eax
    and     r12d, 15
    mov     r8d, edx
    and     r8d, 15
    shl     r8d, 4
    or      r12d, r8d
    mov     [r10 + 4 + rcx], r12b
    shr     eax, 4
    shr     edx, 4
    shl     edx, 16
    or      eax, edx
    lea     r8d, [rcx + rcx]
    xchg    ecx, r8d
    shl     eax, cl
    xchg    ecx, r8d
    or      ebx, eax
    inc     ecx
    cmp     ecx, 8
    jb      .j
    mov     [r10 + 12], ebx
    add     r10, 16
    add     rsi, 144
    dec     r11d
    jnz     .sb
    pop     r12
    pop     rbx
    ret

; gg_k4_scale(rsi = super-block, ecx = j) -> eax = scale, edx = min (6 bits) of
; sub-block j of a Q4_K / Q5_K super-block (12 bytes at rsi + 4). Clobbers r8d.
gg_k4_scale:
    cmp     ecx, 4
    jae     .high
    movzx   eax, byte [rsi + 4 + rcx]
    and     eax, 63
    movzx   edx, byte [rsi + 8 + rcx]
    and     edx, 63
    ret
.high:
    movzx   eax, byte [rsi + 8 + rcx]   ; byte 8 + (j - 4) of the 12
    mov     edx, eax
    and     eax, 15
    shr     edx, 4
    movzx   r8d, byte [rsi + 4 + rcx - 4]
    shr     r8d, 6
    shl     r8d, 4
    or      eax, r8d
    movzx   r8d, byte [rsi + 8 + rcx - 4]
    shr     r8d, 6
    shl     r8d, 4
    or      edx, r8d
    ret

; gg_fdec(rsi = file row, rdi = float32 out, edx = K, ecx = type): F32, F16,
; BF16, Q4_K, Q5_K, Q2_K -> weights, by the operations of gguf_to_asmbin.py
; float_rows in their order: (d * sc) * q - (dmin * m), no FMA.
gg_fdec:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     ebx, edx                    ; K
    cmp     ecx, GT_F32
    je      .f32
    cmp     ecx, GT_F16
    je      .f16
    cmp     ecx, GT_BF16
    je      .bf16
    cmp     ecx, GT_Q2_K
    je      .q2k
    mov     r12, rsi
    mov     r13, rdi
    shr     ebx, 8                      ; super-blocks
    cmp     ecx, GT_Q4_K
    je      .k4_sb
.k5_sb:                                 ; Q5_K: high bits at 16, codes at 48
    call    .dmin
%assign sb 0
%rep 8
    mov     ecx, sb
    call    .scales
    xor     r9d, r9d
.k5_w %+ sb:
    movzx   eax, byte [r12 + 48 + 32 * (sb / 2) + r9]
%if sb & 1
    shr     eax, 4
%else
    and     eax, 15
%endif
    movzx   edx, byte [r12 + 16 + r9]   ; bit sb of qh[i] is bit 4
%if sb > 0
    shr     edx, sb
%endif
    and     edx, 1
    shl     edx, 4
    or      eax, edx
    cvtsi2ss xmm0, eax
    mulss   xmm0, xmm2
    subss   xmm0, xmm3
    movss   [r13 + 128 * sb + r9*4], xmm0
    inc     r9d
    cmp     r9d, 32
    jb      .k5_w %+ sb
%assign sb sb+1
%endrep
    add     r13, 1024
    add     r12, 176
    dec     ebx
    jnz     .k5_sb
    jmp     .ret
.k4_sb:                                 ; Q4_K: codes at 16
    call    .dmin
%assign sb 0
%rep 8
    mov     ecx, sb
    call    .scales
    xor     r9d, r9d
.k4_w %+ sb:
    movzx   eax, byte [r12 + 16 + 32 * (sb / 2) + r9]
%if sb & 1
    shr     eax, 4
%else
    and     eax, 15
%endif
    cvtsi2ss xmm0, eax
    mulss   xmm0, xmm2
    subss   xmm0, xmm3
    movss   [r13 + 128 * sb + r9*4], xmm0
    inc     r9d
    cmp     r9d, 32
    jb      .k4_w %+ sb
%assign sb sb+1
%endrep
    add     r13, 1024
    add     r12, 144
    dec     ebx
    jnz     .k4_sb
    jmp     .ret
.dmin:                                  ; d, dmin of the super-block at r12 -> [rsp + 8], [rsp + 12]
    movzx   edi, word [r12]
    call    gg_h2f
    movss   [rsp + 8], xmm0
    movzx   edi, word [r12 + 2]
    call    gg_h2f
    movss   [rsp + 12], xmm0
    ret
.scales:                                ; sub-block ecx: xmm2 = d * sc, xmm3 = dmin * m
    mov     rsi, r12
    call    gg_k4_scale
    cvtsi2ss xmm2, eax
    mulss   xmm2, [rsp + 8]
    cvtsi2ss xmm3, edx
    mulss   xmm3, [rsp + 12]
    ret
.q2k:                                   ; scales 0..15, codes 16..79, d 80, dmin 82
    mov     r12, rsi
    mov     r13, rdi
    shr     ebx, 8
.q2_sb:
    movzx   edi, word [r12 + 80]
    call    gg_h2f
    movss   [rsp], xmm0
    movzx   edi, word [r12 + 82]
    call    gg_h2f
    movss   [rsp + 4], xmm0
    xor     ebp, ebp                    ; weight k of 256
.q2_w:
    mov     eax, ebp
    shr     eax, 4
    movzx   eax, byte [r12 + rax]       ; scale byte of sub-block k / 16
    mov     edx, eax
    and     eax, 15
    shr     edx, 4
    cvtsi2ss xmm2, eax
    mulss   xmm2, [rsp]                 ; dl
    cvtsi2ss xmm3, edx
    mulss   xmm3, [rsp + 4]             ; ml
    mov     eax, ebp
    shr     eax, 7
    shl     eax, 5                      ; 32 * (k / 128)
    mov     edx, ebp
    and     edx, 31
    add     eax, edx
    movzx   eax, byte [r12 + 16 + rax]
    mov     ecx, ebp
    shr     ecx, 5
    and     ecx, 3
    add     ecx, ecx                    ; 2 * ((k % 128) / 32)
    shr     eax, cl
    and     eax, 3
    cvtsi2ss xmm0, eax
    mulss   xmm0, xmm2
    subss   xmm0, xmm3
    movss   [r13 + rbp*4], xmm0
    inc     ebp
    cmp     ebp, 256
    jb      .q2_w
    add     r13, 1024
    add     r12, 84
    dec     ebx
    jnz     .q2_sb
    jmp     .ret
.f32:
    mov     ecx, ebx
    rep     movsd
    jmp     .ret
.f16:
    mov     r12, rsi
    mov     r13, rdi
    xor     ebp, ebp
.f16_lp:
    movzx   edi, word [r12 + rbp*2]
    call    gg_h2f
    movss   [r13 + rbp*4], xmm0
    inc     ebp
    cmp     ebp, ebx
    jb      .f16_lp
    jmp     .ret
.bf16:
    xor     ecx, ecx
.bf_lp:
    movzx   eax, word [rsi + rcx*2]
    shl     eax, 16
    mov     [rdi + rcx*4], eax
    inc     ecx
    cmp     ecx, ebx
    jb      .bf_lp
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_vdec(rsi = file row, edx = K, ecx = type Q6_K / Q3_K): the integers v of
; the row into gg_ibuf and each super-block's d (fp16 bits) into gg_dbuf;
; weight = d * v (gguf_to_asmbin.py q6k_ints / q3k_ints)
gg_vdec:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r14d, edx
    shr     r14d, 8                     ; super-blocks
    lea     r12, [rel gg_ibuf]
    lea     r13, [rel gg_dbuf]
    cmp     ecx, GT_Q3_K
    je      .q3
.q6_sb:                                 ; ql 0..127, qh 128..191, scales 192..207, d 208
    mov     ax, [rsi + 208]
    mov     [r13], ax
    add     r13, 2
    mov     r8, rsi                     ; half h: ql + 64 h, qh + 32 h, scales + 8 h, v + 128 h
    lea     r9, [rsi + 128]
    lea     r10, [rsi + 192]
    mov     r11, r12
    mov     ebx, 2
.q6_h:
%assign st 0
%rep 4                                  ; strand st: weights 32 st .. 32 st + 31 of the half
    xor     ecx, ecx
.q6_i %+ st:
    movzx   eax, byte [r8 + 32 * (st & 1) + rcx]
%if st >= 2
    shr     eax, 4
%else
    and     eax, 15
%endif
    movzx   edx, byte [r9 + rcx]
%if st > 0
    shr     edx, 2 * st
%endif
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    mov     edx, ecx
    shr     edx, 4
    movsx   edx, byte [r10 + 2 * st + rdx]
    imul    eax, edx
    mov     [r11 + 128 * st + rcx*4], eax
    inc     ecx
    cmp     ecx, 32
    jb      .q6_i %+ st
%assign st st+1
%endrep
    add     r8, 64
    add     r9, 32
    add     r10, 8
    add     r11, 512
    dec     ebx
    jnz     .q6_h
    add     r12, 1024
    add     rsi, 210
    dec     r14d
    jnz     .q6_sb
    jmp     .ret
.q3:                                    ; hmask 0..31, qs 32..95, scales 96..107, d 108
    mov     ax, [rsi + 108]
    mov     [r13], ax
    add     r13, 2
    xor     ebx, ebx                    ; sub-block s of 16 weights
.q3_s:
    mov     ecx, ebx
    shr     ecx, 3
    shl     ecx, 2                      ; 4 (s / 8)
    mov     eax, ebx
    and     eax, 7
    movzx   eax, byte [rsi + 96 + rax]
    shr     eax, cl
    and     eax, 15
    mov     ecx, ebx
    shr     ecx, 2
    add     ecx, ecx                    ; 2 (s / 4)
    mov     edx, ebx
    and     edx, 3
    movzx   edx, byte [rsi + 104 + rdx]
    shr     edx, cl
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    mov     r15d, eax                   ; scale
    mov     r8d, ebx
    shr     r8d, 3
    shl     r8d, 5                      ; 32 (s / 8)
    mov     eax, ebx
    and     eax, 1
    shl     eax, 4                      ; 16 (s % 2)
    add     r8d, eax                    ; at
    mov     r9d, eax                    ; hmask base 16 (s % 2)
    mov     ecx, ebx
    shr     ecx, 1
    and     ecx, 3
    add     ecx, ecx                    ; code shift 2 ((s / 2) % 4)
    mov     r10d, ebx
    shr     r10d, 1                     ; hmask bit s / 2
    xor     ebp, ebp
.q3_w:
    lea     eax, [r8 + rbp]
    movzx   eax, byte [rsi + 32 + rax]
    shr     eax, cl
    and     eax, 3
    lea     edx, [r9 + rbp]
    movzx   edx, byte [rsi + rdx]
    xchg    ecx, r10d
    shr     edx, cl
    xchg    ecx, r10d
    and     edx, 1
    shl     edx, 2
    add     eax, edx
    sub     eax, 4                      ; code - 4 (1 - high)
    imul    eax, r15d
    mov     edx, ebx
    shl     edx, 4
    add     edx, ebp
    mov     [r12 + rdx*4], eax
    inc     ebp
    cmp     ebp, 16
    jb      .q3_w
    inc     ebx
    cmp     ebx, 16
    jb      .q3_s
    add     r12, 1024
    add     rsi, 110
    dec     r14d
    jnz     .q3
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_f32_q8(rsi = float32 weights, rdi = engine row, edx = K): export_weights.py's
; Q8_0 rule: per 32 weights scale = fp16(max |w| / 127), q = rint(w * (1 / scale))
; kept in -127..127 with the rounded scale; scale 0: zeros. Four weights at a
; time with SSE2: the same single float operations per weight, and cvtps2dq
; rounds to nearest even as cvtss2si does (MXCSR default).
gg_f32_q8:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    mov     r12, rsi
    mov     r13, rdi
    mov     ebp, edx
    lea     rbx, [rdi + rdx]            ; scales
    shr     ebp, 5
.blk:
    movaps  xmm7, [rel gg_absmask]
    movups  xmm0, [r12]
    andps   xmm0, xmm7
%assign o 16
%rep 7
    movups  xmm1, [r12 + o]
    andps   xmm1, xmm7
    maxps   xmm0, xmm1
%assign o o+16
%endrep
    movaps  xmm1, xmm0                  ; max |w| of the 32
    shufps  xmm1, xmm1, 0x4E
    maxps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 0xB1
    maxps   xmm0, xmm1
    divss   xmm0, [rel gg_f127]
    call    gg_f2h
    mov     [rbx], ax
    movzx   edi, ax
    call    gg_h2f
    xorps   xmm2, xmm2                  ; 1 / scale, or 0
    xorps   xmm1, xmm1
    comiss  xmm0, xmm1
    jbe     .inv
    movss   xmm2, [rel gg_f1]
    divss   xmm2, xmm0
.inv:
    shufps  xmm2, xmm2, 0
    movdqa  xmm6, [rel gg_w127]
    movdqa  xmm5, [rel gg_wm127]
%assign g 0
%rep 2
    movups  xmm0, [r12 + g*64]
    mulps   xmm0, xmm2
    cvtps2dq xmm0, xmm0
    movups  xmm1, [r12 + g*64 + 16]
    mulps   xmm1, xmm2
    cvtps2dq xmm1, xmm1
    packssdw xmm0, xmm1
    movups  xmm3, [r12 + g*64 + 32]
    mulps   xmm3, xmm2
    cvtps2dq xmm3, xmm3
    movups  xmm4, [r12 + g*64 + 48]
    mulps   xmm4, xmm2
    cvtps2dq xmm4, xmm4
    packssdw xmm3, xmm4
    pminsw  xmm0, xmm6                  ; kept in -127..127
    pmaxsw  xmm0, xmm5
    pminsw  xmm3, xmm6
    pmaxsw  xmm3, xmm5
    packsswb xmm0, xmm3
    movdqu  [r13 + g*16], xmm0
%assign g g+1
%endrep
    add     r12, 128
    add     r13, 32
    add     rbx, 2
    dec     ebp
    jnz     .blk
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_int_q8(rdi = engine row, edx = K; gg_ibuf, gg_dbuf): w = d * v -> Q8_0. Per
; 32: m = max |v|, q8 = sign(v) * ((2 |v| 127 + m) / (2 m)) in integers,
; scale = fp16(float32(d) * float32(m) / 127); m = 0: zeros.
gg_int_q8:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r13, rdi
    lea     rbx, [rdi + rdx]            ; scales
    mov     ebp, edx
    shr     ebp, 5
    lea     r12, [rel gg_ibuf]
    xor     r14d, r14d                  ; block
.blk:
    xor     r8d, r8d                    ; m
    xor     ecx, ecx
.m:
    mov     eax, [r12 + rcx*4]
    mov     edx, eax
    neg     edx
    cmovl   edx, eax                    ; |v|
    cmp     edx, r8d
    cmova   r8d, edx
    inc     ecx
    cmp     ecx, 32
    jb      .m
    test    r8d, r8d
    jnz     .nz
    mov     word [rbx], 0               ; (the row is zeroed memory: q8 stays 0)
    xor     ecx, ecx
.z:
    mov     byte [r13 + rcx], 0
    inc     ecx
    cmp     ecx, 32
    jb      .z
    jmp     .next
.nz:
    lea     r9d, [r8 + r8]              ; 2 m <= 2^14
    mov     rax, (1 << 35) - 1          ; r11 = ceil(2^35 / 2 m): then for every
    add     rax, r9                     ; numerator below 2^21, (n r11) >> 35 is
    xor     edx, edx                    ; n / (2 m) rounded down
    div     r9
    mov     r11, rax
    xor     ecx, ecx
.q:
    mov     eax, [r12 + rcx*4]
    mov     r10d, eax
    mov     edx, eax
    neg     edx
    cmovl   edx, eax
    imul    eax, edx, 254
    add     eax, r8d                    ; 254 |v| + m < 2^21 (|v| <= m <= 4096)
    imul    rax, r11
    shr     rax, 35
    test    r10d, r10d
    jns     .pos
    neg     eax
.pos:
    mov     [r13 + rcx], al
    inc     ecx
    cmp     ecx, 32
    jb      .q
    mov     eax, r14d
    shr     eax, 3
    lea     rcx, [rel gg_dbuf]
    movzx   edi, word [rcx + rax*2]
    call    gg_h2f                      ; d
    cvtsi2ss xmm1, r8d
    mulss   xmm0, xmm1
    divss   xmm0, [rel gg_f127]
    call    gg_f2h
    mov     [rbx], ax
.next:
    add     r12, 128
    add     r13, 32
    add     rbx, 2
    inc     r14d
    cmp     r14d, ebp
    jb      .blk
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_h2f(edi = fp16 bits) -> xmm0. Clobbers eax, ecx, edx.
gg_h2f:
    mov     eax, edi
    and     eax, 0x7FFF
    mov     edx, edi
    and     edx, 0x8000
    shl     edx, 16                     ; sign
    cmp     eax, 0x7C00
    jae     .infnan
    cmp     eax, 0x0400
    jb      .sub
    shl     eax, 13
    add     eax, (127 - 15) << 23
    or      eax, edx
    movd    xmm0, eax
    ret
.infnan:
    shl     eax, 13
    or      eax, 0x7F800000
    or      eax, edx
    movd    xmm0, eax
    ret
.sub:                                   ; m * 2^-24, exact
    cvtsi2ss xmm0, eax
    mulss   xmm0, [rel gg_f2m24]
    movd    eax, xmm0
    or      eax, edx
    movd    xmm0, eax
    ret

; gg_f2h(xmm0) -> eax = fp16 bits, rounded to nearest even (overflow: inf).
; Clobbers ecx, edx, r8d-r10d.
gg_f2h:
    movd    eax, xmm0
    mov     edx, eax
    shr     edx, 16
    and     edx, 0x8000                 ; sign
    mov     ecx, eax
    shr     ecx, 23
    and     ecx, 0xFF                   ; exponent
    and     eax, 0x7FFFFF               ; mantissa
    cmp     ecx, 0xFF
    je      .infnan
    sub     ecx, 127 - 15
    jle     .sub
    cmp     ecx, 31
    jge     .inf
    mov     r8d, eax
    and     r8d, 0x1FFF
    shr     eax, 13
    shl     ecx, 10
    or      eax, ecx
    cmp     r8d, 0x1000
    jb      .done
    ja      .up
    test    eax, 1
    jz      .done
.up:
    inc     eax                         ; a carry into the exponent is right (up to inf)
.done:
    or      eax, edx
    ret
.inf:
    mov     eax, 0x7C00
    or      eax, edx
    ret
.infnan:
    test    eax, eax
    jz      .inf
    mov     eax, 0x7E00
    or      eax, edx
    ret
.sub:
    cmp     ecx, -10
    jl      .zero
    or      eax, 0x800000
    mov     r9d, 14
    sub     r9d, ecx                    ; 14 - e: 14 .. 24
    mov     ecx, r9d
    mov     r8d, eax
    shr     eax, cl
    mov     r10d, 1
    shl     r10d, cl
    dec     r10d
    and     r8d, r10d                   ; the bits shifted out
    dec     ecx
    mov     r10d, 1
    shl     r10d, cl                    ; half of the last place
    cmp     r8d, r10d
    jb      .done
    ja      .up
    test    eax, 1
    jz      .done
    jmp     .up
.zero:
    mov     eax, edx
    ret

; gg_hexd(eax = a hex digit's character) -> eax = its value; anything else
; fails. Leaf; clobbers edx.
gg_hexd:
    lea     edx, [rax - '0']
    cmp     edx, 9
    jbe     .ok
    or      eax, 0x20                   ; a-f, A-F
    lea     edx, [rax - 'a']
    cmp     edx, 5
    ja      .bad
    add     edx, 10
.ok:
    mov     eax, edx
    ret
.bad:
    FAIL    gg_e_bytetok

; ----------------------------------------------------------------------------
; gg_e_tok: the tokenizer section of an .asmbin (export_weights.py's layout):
; 64-byte header {off byte table, off token offsets, off token bytes, off
; merge table}, u32 byte table[256], u32 token offsets[vocab + 1], token
; bytes, merge table 2^19 x {u64 left << 32 | right, u32 merged, u32 rank}
; (Fibonacci hash, linear probing, in merge order). A NORMAL token's
; characters are the GPT-2 byte alphabet, one byte each; control and
; user-defined tokens are their text; UNUSED entries are empty.
; ----------------------------------------------------------------------------
gg_e_tok:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     ebp, [rel gg_hdr + GH_VOCAB]
    lea     rax, [rbp*4 + 4 + 1088 + 63]
    and     rax, -64
    mov     [rsp], rax                  ; token bytes at
    add     rax, [rel gg_tokbytes]
    add     rax, 63
    and     rax, -64
    mov     [rsp + 8], rax              ; merge table at
    add     rax, TOK_HT_BYTES           ; (a multiple of 64)
    cmp     byte [rel gg_dry], 0
    jne     .adv

    mov     rbx, [rel gg_img]
    add     rbx, [rel gg_wpos]          ; the section
    mov     qword [rbx], 64
    mov     qword [rbx + 8], 1088
    mov     rax, [rsp]
    mov     [rbx + 16], rax
    mov     rax, [rsp + 8]
    mov     [rbx + 24], rax
    ; ---- every token: its text into the token bytes, its string into the hash ----
    mov     r12, [rel gg_tok_off]       ; cursor in the tokens array
    mov     r13, rbx
    add     r13, [rsp]                  ; token bytes cursor
    xor     r14d, r14d                  ; id
.tk:
    cmp     r14d, ebp
    jae     .tk_done
    mov     rax, [rel gg_ptrs]
    mov     [rax + r14*8], r12
    mov     rax, r13
    sub     rax, rbx
    sub     rax, [rsp]
    mov     [rbx + 1088 + r14*4], eax
    mov     r15, [r12]                  ; length
    lea     rsi, [r12 + 8]
    mov     rax, [rel gg_tt_off]
    mov     eax, [rax + r14*4]
    cmp     eax, GG_TOK_UNUSED
    je      .tk_hash
    cmp     qword [rel gg_spm], 0
    jne     .tk_spm
    cmp     eax, GG_TOK_NORMAL
    je      .tk_bpe
.tk_text:
    mov     rdi, r13                    ; control, user-defined: the text as it is
    mov     rcx, r15
    rep     movsb
    mov     r13, rdi
    jmp     .tk_hash
.tk_bpe:
    lea     rdi, [rsi + r15]            ; end
.bpe:
    cmp     rsi, rdi
    jae     .tk_hash
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     eax, 0x80
    jb      .bpe_byte
    mov     edx, eax
    and     edx, 0xE0
    cmp     edx, 0xC0
    jne     .notbpe                     ; the alphabet ends at U+0143: two bytes at most
    cmp     rsi, rdi
    jae     .notbpe
    movzx   edx, byte [rsi]
    inc     rsi
    mov     ecx, edx
    and     ecx, 0xC0
    cmp     ecx, 0x80
    jne     .notbpe
    and     eax, 0x1F
    shl     eax, 6
    and     edx, 0x3F
    or      eax, edx
    cmp     eax, 0x100
    jb      .bpe_byte
    lea     edx, [rax - 0x100]          ; 0x100 .. 0x120: bytes 0 .. 0x20
    cmp     eax, 0x120
    jbe     .bpe_put
    lea     edx, [rax - (0x121 - 0x7F)] ; 0x121 .. 0x142: bytes 0x7F .. 0xA0
    cmp     eax, 0x142
    jbe     .bpe_put
    mov     edx, 0xAD                   ; 0x143: byte 0xAD
    cmp     eax, 0x143
    je      .bpe_put
.notbpe:
    FAIL    gg_e_notbpe
.bpe_byte:
    mov     edx, eax
.bpe_put:
    mov     [r13], dl
    inc     r13
    jmp     .bpe
.tk_spm:                                ; SentencePiece: a NORMAL token's U+2581 is a
    cmp     eax, GG_TOK_BYTE            ; space, a BYTE token <0xNN> is that byte, any
    je      .tk_byte                    ; other its text
    cmp     eax, GG_TOK_NORMAL
    jne     .tk_text
    lea     rdi, [rsi + r15]            ; end
.spm_c:
    cmp     rsi, rdi
    jae     .tk_hash
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     eax, 0xE2
    jne     .spm_put
    mov     rcx, rdi
    sub     rcx, rsi
    cmp     rcx, 2
    jb      .spm_put
    cmp     word [rsi], 0x8196          ; E2 96 81: U+2581
    jne     .spm_put
    add     rsi, 2
    mov     eax, ' '
.spm_put:
    mov     [r13], al
    inc     r13
    jmp     .spm_c
.tk_byte:
    cmp     r15, 6
    jne     .badbyte
    cmp     word [rsi], '<0'
    jne     .badbyte
    cmp     byte [rsi + 2], 'x'
    jne     .badbyte
    cmp     byte [rsi + 5], '>'
    jne     .badbyte
    movzx   eax, byte [rsi + 3]
    call    gg_hexd
    shl     eax, 4
    mov     ecx, eax
    movzx   eax, byte [rsi + 4]
    call    gg_hexd
    or      eax, ecx
    mov     [r13], al
    inc     r13
.tk_hash:
    lea     rdi, [r12 + 8]
    mov     rsi, r15
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup                   ; -> rax = id or -1, r8 = the free slot
    test    rax, rax
    jns     .tk_next                    ; a text seen before keeps its first id
    lea     eax, [r14 + 1]
    mov     [r8], eax
.tk_next:
    lea     r12, [r12 + 8 + r15]
    inc     r14d
    jmp     .tk
.tk_done:
    mov     rax, r13
    sub     rax, rbx
    sub     rax, [rsp]
    mov     [rbx + 1088 + rbp*4], eax
    cmp     qword [rel gg_spm], 0       ; SentencePiece: its byte table (gg_spm_post)
    jne     .b2t_done

    ; ---- byte table: the token whose text is the character of byte b ----
    xor     r14d, r14d
.b2t:
    mov     eax, r14d                   ; itself if printable, else 0x100 + its rank among the others
    lea     ecx, [r14 - 0x21]
    cmp     ecx, 0x7E - 0x21
    jbe     .b2t_c
    lea     ecx, [r14 - 0xA1]
    cmp     ecx, 0xAC - 0xA1
    jbe     .b2t_c
    cmp     r14d, 0xAE
    jae     .b2t_c
    lea     eax, [r14 + 0x100]          ; 0 .. 0x20
    cmp     r14d, 0x20
    jbe     .b2t_c
    lea     eax, [r14 + 0x121 - 0x7F]   ; 0x7F .. 0xA0
    cmp     r14d, 0xA0
    jbe     .b2t_c
    mov     eax, 0x143                  ; 0xAD
.b2t_c:
    lea     rdi, [rsp + 16]
    cmp     eax, 0x80
    jae     .b2t_2
    mov     [rdi], al
    mov     esi, 1
    jmp     .b2t_look
.b2t_2:
    mov     ecx, eax
    shr     ecx, 6
    or      ecx, 0xC0
    mov     [rdi], cl
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi + 1], al
    mov     esi, 2
.b2t_look:
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    jns     .b2t_ok
    cmp     qword [rel gg_arch], GA_LLAMA ; llama, qwen2, granite: a byte without a token
    jb      .nobyte                     ; (SmolLM2 and Granite have none for 0xC0, 0xF5..,
.b2t_ok:                                ; which UTF-8 never has) is dropped: -1 (tok_bpe_piece)
    mov     [rbx + 64 + r14*4], eax
    inc     r14d
    cmp     r14d, 256
    jb      .b2t
.b2t_done:

    ; ---- merge table ----
    mov     rdi, rbx
    add     rdi, [rsp + 8]
    mov     [rsp + 8], rdi              ; (now its address)
    mov     ecx, MODEL_HT_MASK + 1
    mov     rax, 0xFFFFFFFF00000000     ; merged 0, rank empty
.ht0:
    mov     qword [rdi], 0
    mov     [rdi + 8], rax
    add     rdi, 16
    dec     ecx
    jnz     .ht0
    mov     rax, [rel gg_mg_off]
    mov     [rel gg_pos], rax
    mov     r15, [rel gg_mg_n]
%if ARCH_GG
    cmp     qword [rel gg_gm4], 0       ; gemma4: its merges go by pair into SPM_RANK
    je      .mg_bpe                     ; (gg_gm_ranks), none into this table
    xor     r15d, r15d
.mg_bpe:
%endif
    cmp     r15, GG_MAX_MERGES          ; three quarters full at most: probing stays short
    ja      .merges
    xor     r14d, r14d                  ; rank
.mg:
    cmp     r14, r15
    jae     .mg_done
    call    gg_str                      ; "left right"
    xor     ecx, ecx
.sp:
    cmp     rcx, rdx
    jae     .mg_bad
    cmp     byte [rax + rcx], ' '
    je      .sp_ok
    inc     rcx
    jmp     .sp
.sp_ok:
    mov     [rsp + 16], rax             ; left, its length
    mov     [rsp + 24], rcx
    lea     rsi, [rax + rcx + 1]
    mov     [rsp + 32], rsi             ; right, its length
    sub     rdx, rcx
    dec     rdx
    mov     [rsp + 40], rdx
    mov     rdi, rax
    mov     rsi, rcx
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    js      .mg_bad
    mov     r12, rax                    ; left id
    mov     rdi, [rsp + 32]
    mov     rsi, [rsp + 40]
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    js      .mg_bad
    mov     r13, rax                    ; right id
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 24]
    mov     rdx, [rsp + 32]
    mov     rcx, [rsp + 40]
    call    gg_lookup                   ; the two joined
    test    rax, rax
    js      .mg_bad
    shl     r12, 32
    or      r12, r13                    ; key
    mov     rcx, FIB_MULT_64
    mov     rdx, r12
    imul    rdx, rcx
    shr     rdx, HT_SHIFT
    mov     rdi, [rsp + 8]
.probe:
    mov     rcx, rdx
    shl     rcx, 4
    cmp     dword [rdi + rcx + HT_RANK], HT_EMPTY_RANK
    je      .slot
    inc     edx
    and     edx, MODEL_HT_MASK
    jmp     .probe
.slot:
    mov     [rdi + rcx + HT_KEY], r12
    mov     [rdi + rcx + HT_MERGED], eax
    mov     [rdi + rcx + HT_RANK], r14d
    inc     r14
    jmp     .mg
.mg_done:
    ; ---- the ids the engine has built in must be these tokens (Qwen3; the ids
    ; of a Qwen3.5 file are where gg_parse found the texts) ----
    cmp     qword [rel gg_arch], 1      ; (llama, qwen2: gg_tpl_compile)
    jne     .write_done
    lea     r12, [rel gg_specials]
.spc:
    mov     eax, [r12]
    test    eax, eax
    jz      .write_done
    cmp     eax, ebp
    jae     .specials
    mov     ecx, [rbx + 1088 + rax*4]
    mov     edx, [rbx + 1088 + rax*4 + 4]
    sub     edx, ecx                    ; length
    mov     rdi, rbx
    add     rdi, [rsp]
    add     rdi, rcx
    movzx   ecx, byte [r12 + 4]         ; {u32 id, u8 length, text}
    lea     r8, [r12 + 5]
    mov     rsi, rdx
    mov     rdx, r8
    call    gg_eq
    test    eax, eax
    jz      .specials
    movzx   ecx, byte [r12 + 4]
    lea     r12, [r12 + 5 + rcx]
    jmp     .spc
.write_done:
    mov     rax, [rsp + 8]
    sub     rax, rbx
    add     rax, TOK_HT_BYTES
.adv:
    add     [rel gg_wpos], rax
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.nobyte:
    FAIL    gg_e_nobyte
.badbyte:
    FAIL    gg_e_bytetok
.merges:
    FAIL    gg_e_merges
.mg_bad:
    FAIL    gg_e_merge
.specials:
    FAIL    gg_e_specials

; ----------------------------------------------------------------------------
; gg_tpl_sniff(rdi template text, rsi length) -> rax = which built-in
; template stands for it (index + 1 into arch.asm arch_tpls), or 0. A llama
; or qwen2 file's template is told by the tokens it writes (gg_tpl_rules,
; first match), not by its hash: the many fine-tunes on these two bases
; reword their templates. Both builds (the Qwen3.5 build refuses such a
; file later, with its line).
; gg_find(rdi text, rsi length, rdx needle: length byte, bytes) -> eax = 1
; if the needle is in the text (a needle of length 0 always is). Leaf.
; ----------------------------------------------------------------------------
gg_tpl_sniff:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    lea     rbx, [rel gg_tpl_rules]
.rule:
    movzx   r14d, byte [rbx]            ; rule: kind, needle, needle; kind 0 ends
    test    r14d, r14d
    jz      .none
    lea     rbp, [rbx + 1]              ; the first needle
    movzx   eax, byte [rbp]
    lea     rbx, [rbp + rax + 1]        ; the second
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, rbp
    call    gg_find
    mov     rbp, rbx
    movzx   ecx, byte [rbx]
    lea     rbx, [rbx + rcx + 1]        ; the next rule
    test    eax, eax
    jz      .rule
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, rbp
    call    gg_find
    test    eax, eax
    jz      .rule
    mov     rax, r14
    jmp     .ret
.none:
    xor     eax, eax
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

gg_find:
    movzx   r8d, byte [rdx]
    inc     rdx
    test    r8d, r8d
    jz      .yes
    cmp     rsi, r8
    jb      .no
    mov     r9, rsi
    sub     r9, r8                      ; last start
    xor     r10d, r10d
.start:
    cmp     r10, r9
    ja      .no
    xor     ecx, ecx
.cmp:
    lea     r11, [r10 + rcx]
    mov     al, [rdi + r11]
    cmp     al, [rdx + rcx]
    jne     .adv
    inc     rcx
    cmp     rcx, r8
    jb      .cmp
.yes:
    mov     eax, 1
    ret
.adv:
    inc     r10
    jmp     .start
.no:
    xor     eax, eax
    ret

%if ARCH_GG
; ----------------------------------------------------------------------------
; gg_walk_ext: a llama / qwen2 file's tensors the .asmbin layout has no place
; for, past its end (gg_walk, both passes; offsets in gg_x_*): q | k | v
; biases per layer where layer 0 has them (qwen2), F32 as they are;
; rope_freqs.weight (Llama 3.1+), or a phi3 file's rope_factors_short.weight;
; output.weight as Q8_0 rows (Q4_K refused,
; as the ARM64 engine does); the whole-token hash (llama-bpe, built in pass
; 2 by gg_whole). Pass 2 then compiles the chat template (gg_tpl_compile).
; ----------------------------------------------------------------------------
gg_walk_ext:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    lea     rbx, [rel gg_hdr]
    mov     r13d, [rbx + GH_HEADS]
    imul    r13d, [rbx + GH_HEAD_DIM]   ; q_dim
    mov     r14d, [rbx + GH_KV_HEADS]
    imul    r14d, [rbx + GH_HEAD_DIM]   ; kv_dim
    lea     rax, [rel gg_tens]
    cmp     qword [rax + K_BQ * TN_SIZE + TN_SEEN], 0
    je      .rope
    PAD64
    WPOS_TO [rel gg_x_bias]
    xor     ebp, ebp                    ; layer
.bias:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .rope
    imul    r12d, ebp, TN_PER_LAYER
    REC     K_BQ
    mov     esi, r13d
    call    gg_e_vec
    REC     K_BK
    mov     esi, r14d
    call    gg_e_vec
    REC     K_BV
    mov     esi, r14d
    call    gg_e_vec
    inc     ebp
    jmp     .bias
.rope:
    lea     rax, [rel gg_tens]
    cmp     qword [rel gg_arch], GA_PHI3
    jne     .ropef
    cmp     qword [rax + TN_ROPEF * TN_SIZE + TN_SEEN], 0
    jne     .phi3freqs                  ; (llama.cpp's phi3 reads no rope_freqs.weight)
    cmp     qword [rax + TN_ROPES * TN_SIZE + TN_SEEN], 0
    je      .out
    PAD64
    WPOS_TO [rel gg_x_ropeff]           ; the LongRoPE short factors: rot / 2 divisors
    mov     edi, TN_ROPES
    mov     esi, [rel gg_p3]          ; rope.dimension_count (0: the whole head)
    test    esi, esi
    cmovz   esi, [rbx + GH_HEAD_DIM]
    shr     esi, 1
    call    gg_e_vec
    jmp     .out
.ropef:
    cmp     qword [rax + TN_ROPEF * TN_SIZE + TN_SEEN], 0
    je      .out
    PAD64
    WPOS_TO [rel gg_x_ropeff]
    mov     edi, TN_ROPEF
    mov     esi, [rbx + GH_HEAD_DIM]
    shr     esi, 1
    call    gg_e_vec
.out:
    call    gg_walk_lm
.whole:
    cmp     qword [rel gg_pre], 1       ; llama-bpe, tekken: ignore_merges
    je      .whole_on
    cmp     qword [rel gg_pre], 8
    jne     .spm
.whole_on:
    cmp     dword [rbx + GH_VOCAB], 1 << (TOK_WHOLE_BITS - 1) ; the hash at most half full
    jae     .spm                        ; (a vocabulary this large: merges only)
    PAD64
    WPOS_TO [rel gg_x_whole]
    cmp     byte [rel gg_dry], 0
    jne     .whole_adv
    call    gg_whole
.whole_adv:
    add     qword [rel gg_wpos], 4 << TOK_WHOLE_BITS
.spm:
    cmp     qword [rel gg_spm], 0       ; SentencePiece: its tables (gg_spm_post)
    je      .tpl
    PAD64
    WPOS_TO [rel gg_x_spm]
    xor     eax, eax
    call    gg_spm_addrs                ; -> rax = their size
    add     [rel gg_wpos], rax
.tpl:
    cmp     byte [rel gg_dry], 0
    jne     .ret
    cmp     qword [rel gg_spm], 0
    je      .tpl_c
    call    gg_spm_post
.tpl_c:
    call    gg_tpl_compile
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.phi3freqs:
    FAIL    gg_e_phi3freqs

; ----------------------------------------------------------------------------
; gg_walk_lm: output.weight, when the file has one (an untied LM head: llama,
; qwen2, qwen3), as Q8_0 rows at gg_wpos (gg_x_lm); Q4_K is refused, as the
; ARM64 engine refuses it. Both passes of gg_walk.
; ----------------------------------------------------------------------------
gg_walk_lm:
    push    rbx
    lea     rbx, [rel gg_hdr]
    lea     rax, [rel gg_tens]
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0
    je      .ret
    cmp     byte [rel gg_dry], 0
    je      .mat
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_TYPE], GT_Q4_K
    jne     .mat
    FAIL    gg_e_outq4
.mat:
    PAD64
    WPOS_TO [rel gg_x_lm]
    mov     edi, TN_OUT
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, [rbx + GH_DIM]
    mov     ecx, ET_Q8
    mov     r8d, 1
    lea     rax, [rel gg_tens]          ; fast mode, Q6_K: the file's rows
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_TYPE], GT_Q6_K
    jne     .q8
    cmp     dword [rel g_gg_q6], 0
    je      .q8
    mov     dword [rel g_gg_lmq6], 1
    call    gg_e_q6m
    jmp     .ret
.q8:
    call    gg_e_mat
.ret:
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; gg_whole: llama-bpe's ignore_merges. The whole-token hash at gg_x_whole
; (2^TOK_WHOLE_BITS u32 slots of 1 + id, 0 free, zeros in a new image): every
; NORMAL token by its bytes in the image's tokenizer section, FNV-1a, linear
; probing, the first id of a text wins. tok_encode_bpe emits a
; pre-tokenizer piece that is a token as that token, as the reference
; tokenizer does (588 of Llama 3's tokens are not reachable by its merges).
; The hash of aarch64/gguf.s gg_whole.
; ----------------------------------------------------------------------------
gg_whole:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, [rel gg_img]
    mov     r12, rax
    add     r12, [rel gg_x_whole]       ; the hash
    add     rax, [rel gg_hdr + GH_OFF_TOK]
    mov     r13, rax
    add     r13, [rax + 8]              ; token offsets
    mov     r14, rax
    add     r14, [rax + 16]             ; token bytes
    mov     r15, [rel gg_tt_off]        ; token types (in the file)
    mov     ebp, [rel gg_hdr + GH_VOCAB]
    xor     ebx, ebx                    ; id
.tok:
    cmp     ebx, ebp
    jae     .done
    cmp     dword [r15 + rbx*4], GG_TOK_NORMAL
    jne     .next
    mov     ecx, [r13 + rbx*4]
    mov     esi, [r13 + rbx*4 + 4]
    sub     esi, ecx                    ; length
    jz      .next
    lea     rdi, [r14 + rcx]            ; bytes
    mov     rax, 0xcbf29ce484222325
    mov     r8, 0x100000001b3
    xor     ecx, ecx
.h:
    movzx   edx, byte [rdi + rcx]
    xor     rax, rdx
    imul    rax, r8
    inc     rcx
    cmp     rcx, rsi
    jb      .h
    mov     rdx, rax
    shr     rdx, 32
    xor     rax, rdx
    and     eax, (1 << TOK_WHOLE_BITS) - 1
.probe:
    mov     ecx, [r12 + rax*4]
    test    ecx, ecx
    jz      .put
    dec     ecx                         ; a token with these bytes already?
    mov     edx, [r13 + rcx*4]
    mov     r8d, [r13 + rcx*4 + 4]
    sub     r8d, edx
    cmp     r8, rsi
    jne     .step
    add     rdx, r14
    xor     r9d, r9d
.cmp:
    movzx   r10d, byte [rdx + r9]
    cmp     r10b, [rdi + r9]
    jne     .step
    inc     r9
    cmp     r9, rsi
    jb      .cmp
    jmp     .next                       ; yes: the first one keeps the slot
.step:
    inc     eax
    and     eax, (1 << TOK_WHOLE_BITS) - 1
    jmp     .probe
.put:
    lea     ecx, [rbx + 1]
    mov     [r12 + rax*4], ecx
.next:
    inc     ebx
    jmp     .tok
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; SentencePiece (tokenizer.ggml.model llama), as aarch64/gguf.s. Its tables
; sit past the image's other gg_walk_ext items (gg_x_spm):
;   text offsets  u32[vocab + 1]   the token texts as the file has them
;   texts                          (U+2581 for a space; every token type)
;   score keys    u32[vocab]       tokenizer.ggml.scores as unsigned keys
;   text hash     u32[2^TOK_WHOLE_BITS]  text -> 1 + id, the later id wins
;   tok_spm's scratch: symbols, candidate pairs, the escaped text
; The token bytes of the tokenizer section are what the engine writes for a
; token: a NORMAL token's text with U+2581 as a space, a BYTE token's byte,
; any other token its text (gg_e_tok .tk_spm). The merge table stays empty.
;
; gg_spm_addrs(rax = address of the tables, or 0) -> rax = past their end;
; their addresses go to g_spm (SPM_TOFF .. SPM_BUF). Clobbers rcx, rdx.
; ----------------------------------------------------------------------------
gg_spm_addrs:
    mov     edx, [rel gg_hdr + GH_VOCAB]
    mov     [rel g_spm + SPM_TOFF], rax
    lea     rcx, [rdx*4 + 4 + 63]
    and     rcx, -64
    add     rax, rcx
    mov     [rel g_spm + SPM_TXT], rax
    mov     rcx, [rel gg_tok_txt]
    add     rcx, 63
    and     rcx, -64
    add     rax, rcx
    mov     [rel g_spm + SPM_KEY], rax
    lea     rcx, [rdx*4 + 63]
    and     rcx, -64
    add     rax, rcx
    mov     [rel g_spm + SPM_HASH], rax
    mov     ecx, (1 << TOK_WHOLE_BITS) - 1  ; a large vocabulary (gemma4): 2^SPM_HBITS_BIG slots
    cmp     edx, 1 << (TOK_WHOLE_BITS - 1)
    jb      .hsz
    mov     ecx, (1 << SPM_HBITS_BIG) - 1
.hsz:
    mov     [rel g_spm + SPM_HMASK], rcx
    lea     rax, [rax + rcx*4 + 4]
    mov     qword [rel g_spm + SPM_RANK], 0
%ifndef QWEN35
    cmp     qword [rel gg_gm4], 0       ; gemma4: the merges by pair
    je      .norank
    mov     [rel g_spm + SPM_RANK], rax
    add     rax, SPM_RSLOTS * 16
.norank:
%endif
    mov     [rel g_spm + SPM_SYM], rax
    add     rax, SPM_MAX_SYM * 16
    mov     [rel g_spm + SPM_HEAP], rax
    add     rax, SPM_MAX_SYM * 48
    mov     [rel g_spm + SPM_BUF], rax
    add     rax, SPM_MAX_SYM * 3 + 64
    ret

; ----------------------------------------------------------------------------
; gg_spm_post (pass 2, after gg_e_tok): the SentencePiece tables from the
; file's tokens (gg_ptrs) and scores; the byte table (the token <0xNN> of
; each byte, or the token whose text is the byte, as llama.cpp's
; byte_to_token); BOS and the space prefix from tokenizer.ggml.bos_token_id
; / add_bos_token / add_space_prefix, with llama.cpp's defaults (1, yes,
; yes) where the file has none. g_spm then says SentencePiece.
; ----------------------------------------------------------------------------
gg_spm_post:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     ebp, [rel gg_hdr + GH_VOCAB]
    cmp     rbp, [rel gg_sc_n]
    jne     .scores
    mov     rax, [rel gg_img]
    add     rax, [rel gg_x_spm]
    call    gg_spm_addrs
    lea     r12, [rel g_spm]
    ; ---- texts ----
    mov     r13, [r12 + SPM_TOFF]
    mov     r14, [r12 + SPM_TXT]
    mov     r15, [rel gg_ptrs]
    xor     r8d, r8d                    ; bytes so far
    xor     ebx, ebx                    ; id
.t:
    cmp     ebx, ebp
    jae     .t_done
    mov     [r13 + rbx*4], r8d
    mov     rsi, [r15 + rbx*8]          ; {u64 length, bytes} in the file
    mov     rcx, [rsi]
    add     rsi, 8
    lea     rdi, [r14 + r8]
    add     r8, rcx
    rep     movsb
    inc     ebx
    jmp     .t
.t_done:
    mov     [r13 + rbp*4], r8d
    ; ---- scores -> keys: x ^ 0x80000000 if x >= 0, else ~x (-0 is 0) ----
    mov     rsi, [rel gg_sc_off]
    mov     rdi, [r12 + SPM_KEY]
    xor     ecx, ecx
.k:
    cmp     ecx, ebp
    jae     .k_done
    mov     eax, [rsi + rcx*4]
    cmp     eax, 0x80000000
    jne     .k_sign
    xor     eax, eax
.k_sign:
    test    eax, eax
    js      .k_neg
    xor     eax, 0x80000000
    jmp     .k_put
.k_neg:
    not     eax
.k_put:
    mov     [rdi + rcx*4], eax
    inc     ecx
    jmp     .k
.k_done:
    ; ---- the text hash ----
    mov     rcx, [r12 + SPM_HMASK]
    shr     rcx, 1
    cmp     rbp, rcx                    ; at most half full
    jae     .big
    mov     rdi, [r12 + SPM_HASH]
    mov     rcx, [r12 + SPM_HMASK]
    inc     rcx
    xor     eax, eax
    rep     stosd
    mov     r15, [r12 + SPM_HASH]
    xor     ebx, ebx                    ; id
.h:
    cmp     ebx, ebp
    jae     .h_done
    mov     ecx, [r13 + rbx*4]
    mov     esi, [r13 + rbx*4 + 4]
    sub     esi, ecx                    ; length
    jz      .h_next
    lea     rdi, [r14 + rcx]            ; bytes
    mov     rax, 0xcbf29ce484222325
    mov     r8, 0x100000001b3
    xor     ecx, ecx
.hc:
    movzx   edx, byte [rdi + rcx]
    xor     rax, rdx
    imul    rax, r8
    inc     rcx
    cmp     rcx, rsi
    jb      .hc
    mov     rdx, rax
    shr     rdx, 32
    xor     rax, rdx
    and     rax, [r12 + SPM_HMASK]
.hp:
    mov     ecx, [r15 + rax*4]
    test    ecx, ecx
    jz      .h_put
    dec     ecx                         ; a token with this text already?
    mov     edx, [r13 + rcx*4]
    mov     r8d, [r13 + rcx*4 + 4]
    sub     r8d, edx
    cmp     r8, rsi
    jne     .h_step
    add     rdx, r14
    xor     r9d, r9d
.hcmp:
    movzx   r10d, byte [rdx + r9]
    cmp     r10b, [rdi + r9]
    jne     .h_step
    inc     r9
    cmp     r9, rsi
    jb      .hcmp
    jmp     .h_put                      ; yes: the later id takes the slot
.h_step:
    inc     eax
    and     rax, [r12 + SPM_HMASK]
    jmp     .hp
.h_put:
    lea     ecx, [rbx + 1]
    mov     [r15 + rax*4], ecx
.h_next:
    inc     ebx
    jmp     .h
.h_done:
    ; ---- byte table: "<0xNN>", else the byte itself ----
    mov     r15, [rel gg_img]
    add     r15, [rel gg_hdr + GH_OFF_TOK]
    add     r15, 64                     ; u32 byte_to_tok[256]
    xor     ebx, ebx
.b:
    mov     dword [rsp], '<0x'
    mov     eax, ebx
    shr     eax, 4
    lea     rcx, [rel gg_hexdig]
    movzx   eax, byte [rcx + rax]
    mov     [rsp + 3], al
    mov     eax, ebx
    and     eax, 15
    movzx   eax, byte [rcx + rax]
    mov     [rsp + 4], al
    mov     byte [rsp + 5], '>'
    mov     rdi, rsp
    mov     esi, 6
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    jns     .b_put
    mov     [rsp], bl
    mov     rdi, rsp
    mov     esi, 1
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    js      .nobyte
.b_put:
    mov     [r15 + rbx*4], eax
    inc     ebx
    cmp     ebx, 256
    jb      .b
    ; ---- BOS, space prefix ----
    mov     rdx, [rel gg_have]
    mov     eax, 1                      ; add_bos_token: yes unless the file says no
    bt      rdx, KEY_ADDBOS
    jnc     .bos_id
    mov     rax, [rel gg_addbos]
.bos_id:
    mov     ecx, 1                      ; bos_token_id: 1 unless the file names another
    bt      rdx, KEY_BOS
    jnc     .bos_set
    mov     rcx, [rel gg_bos]
.bos_set:
    test    rax, rax
    jz      .bos_store
    cmp     rcx, rbp
    jae     .badbos
    lea     rax, [rcx + 1]
.bos_store:
    mov     [r12 + SPM_BOS], rax
    mov     eax, 1                      ; add_space_prefix: yes unless the file says no
    bt      rdx, KEY_ADDSP
    jnc     .pfx_set
    mov     rax, [rel gg_addsp]
.pfx_set:
    mov     [r12 + SPM_PFX], rax
%ifndef QWEN35
    cmp     qword [r12 + SPM_RANK], 0   ; gemma4: its merges by pair
    je      .no_rank
    call    gg_gm_ranks
.no_rank:
%endif
    mov     qword [r12 + SPM_STRIP], 0
    mov     qword [r12 + SPM_ON], 1
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.scores:
    FAIL    gg_e_scores
.big:
    FAIL    gg_e_spmbig
.nobyte:
    FAIL    gg_e_nobyte
.badbos:
    FAIL    gg_e_spmbos

%ifndef QWEN35
; ----------------------------------------------------------------------------
; gg_gm_ranks (gg_spm_post, gemma4): the merges ("left right", rank = their
; index) into SPM_RANK by token pair: slot = the pair's Fibonacci hash
; (left << 32 | right), linear probing, {left, right, 1 + rank}; the first
; merge of a pair keeps it, as llama.cpp's bpe_ranks. Ids by text through
; the SentencePiece hash just built (the later id of a text, as tok_spm
; finds it). A merge without a space after its first byte, or naming a text
; that is no token, fails; so do more merges than 3/4 of the slots.
; r12 = g_spm. Keeps r12.
; ----------------------------------------------------------------------------
gg_gm_ranks:
    push    rbx
    push    rbp
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     rdi, [r12 + SPM_RANK]
    mov     ecx, SPM_RSLOTS * 2
    xor     eax, eax
    rep     stosq
    mov     r13, [rel gg_mg_n]
    cmp     r13, SPM_RSLOTS / 4 * 3
    ja      .bad
    mov     r14, [rel gg_mg_off]        ; {u64 length, bytes} per merge (gg_parse walked them)
    xor     ebx, ebx                    ; rank
.m:
    cmp     rbx, r13
    jae     .done
    mov     rcx, [r14]
    lea     rsi, [r14 + 8]
    lea     rax, [rsi + rcx]
    mov     [rsp], rax                  ; the next merge
    mov     edx, 1                      ; the first space after the first byte
.sp:
    cmp     rdx, rcx
    jae     .bad
    cmp     byte [rsi + rdx], ' '
    je      .split
    inc     rdx
    jmp     .sp
.split:
    lea     r15, [rsi + rdx + 1]        ; right
    sub     rcx, rdx
    dec     rcx
    mov     [rsp + 8], rcx
    mov     rdi, rsi
    mov     rsi, rdx
    call    gg_spm_find
    test    rax, rax
    js      .bad
    mov     ebp, eax                    ; left id
    mov     rdi, r15
    mov     rsi, [rsp + 8]
    call    gg_spm_find
    test    rax, rax
    js      .bad
    mov     rdx, rbp                    ; key = left << 32 | right
    shl     rdx, 32
    or      rdx, rax
    mov     rcx, FIB_MULT_64
    imul    rcx, rdx
    shr     rcx, 64 - SPM_RBITS
    mov     r8, rdx
    rol     r8, 32                      ; as stored: {u32 left, u32 right}
    mov     r9, [r12 + SPM_RANK]
.probe:
    mov     r10, rcx
    shl     r10, 4
    add     r10, r9
    cmp     dword [r10 + 8], 0
    je      .put
    cmp     [r10], r8
    je      .next                       ; the pair is there: the first merge keeps it
    inc     ecx
    and     ecx, SPM_RSLOTS - 1
    jmp     .probe
.put:
    mov     [r10], r8
    lea     eax, [rbx + 1]
    mov     [r10 + 8], eax
.next:
    mov     r14, [rsp]
    inc     rbx
    jmp     .m
.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     rbp
    pop     rbx
    ret
.bad:
    FAIL    gg_e_gmrank

; gg_spm_find(rdi bytes, rsi length) -> rax = the token with this text in
; the SentencePiece tables (r12 = g_spm), or -1: tok_spm_find's lookup.
; Clobbers rcx, rdx, r8-r11.
gg_spm_find:
    test    rsi, rsi
    jz      .none
    mov     r9, [r12 + SPM_HASH]
    mov     r10, [r12 + SPM_TOFF]
    mov     r11, [r12 + SPM_TXT]
    mov     rax, 0xcbf29ce484222325
    mov     r8, 0x100000001b3
    xor     ecx, ecx
.h:
    movzx   edx, byte [rdi + rcx]
    xor     rax, rdx
    imul    rax, r8
    inc     rcx
    cmp     rcx, rsi
    jb      .h
    mov     rdx, rax
    shr     rdx, 32
    xor     rax, rdx
    and     rax, [r12 + SPM_HMASK]
.probe:
    mov     ecx, [r9 + rax*4]
    test    ecx, ecx
    jz      .none
    dec     ecx
    mov     edx, [r10 + rcx*4]
    mov     r8d, [r10 + rcx*4 + 4]
    sub     r8d, edx
    cmp     r8, rsi
    jne     .next
    add     rdx, r11
    push    rbx
    xor     r8d, r8d
.cmp:
    movzx   ebx, byte [rdx + r8]
    cmp     bl, [rdi + r8]
    jne     .ne
    inc     r8
    cmp     r8, rsi
    jb      .cmp
    pop     rbx
    mov     eax, ecx
    ret
.ne:
    pop     rbx
.next:
    inc     eax
    and     rax, [r12 + SPM_HMASK]
    jmp     .probe
.none:
    mov     rax, -1
    ret
%endif

; ----------------------------------------------------------------------------
; gg_tpl_compile (pass 2, after gg_e_tok): the template of gg_tplk
; (arch.asm arch_tpls) with its special tokens found by text in the
; vocabulary (gg_lookup): g_tpl_seq, and the end-of-turn ids in the header
; (GH_EOS_1 / GH_EOS_2). A text that is no token fails.
; ----------------------------------------------------------------------------
gg_tpl_compile:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, [rel gg_tplk]
    dec     rax
    imul    rax, rax, (TPL_SEQS + 2) * 8
    lea     rbx, [rel arch_tpls]
    add     rbx, rax                    ; the template
    lea     r12, [rel g_tpl_seq]
    xor     r13d, r13d                  ; sequence
.seq:
    mov     rbp, [rbx + r13*8]          ; source
    imul    r14, r13, TPL_ITEMS * 16
    add     r14, r12                    ; out
    mov     r15d, TPL_ITEMS - 1         ; items left (the last one stays the end)
.item:
    movzx   eax, byte [rbp]
    test    eax, eax
    jz      .seq_end
    test    r15d, r15d
    jz      .meta
    cmp     eax, 'D'                    ; today's date (tok_tpl_items)
    jne     .not_d
    mov     qword [r14], 3
    mov     qword [r14 + 8], 0
    jmp     .item_next
.not_d:
    cmp     eax, 'S'
    jne     .text
    movzx   esi, byte [rbp + 1]
    lea     rdi, [rbp + 2]
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    js      .special
    mov     qword [r14], 1
    mov     [r14 + 8], rax
    jmp     .item_next
.text:
    mov     qword [r14], 2
    lea     rax, [rbp + 1]
    mov     [r14 + 8], rax
.item_next:
    add     r14, 16
    movzx   eax, byte [rbp + 1]
    lea     rbp, [rbp + rax + 2]
    dec     r15d
    jmp     .item
.seq_end:
    mov     qword [r14], 0
    mov     qword [r14 + 8], 0
    inc     r13d
    cmp     r13d, TPL_SEQS
    jb      .seq
    mov     rbp, [rbx + TPL_SEQS * 8]   ; the end-of-turn tokens
    movzx   esi, byte [rbp]
    lea     rdi, [rbp + 1]
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    js      .special
    mov     [rel gg_hdr + GH_EOS_1], eax
    mov     rbp, [rbx + TPL_SEQS * 8 + 8]
    movzx   esi, byte [rbp]
    lea     rdi, [rbp + 1]
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    js      .special
    mov     [rel gg_hdr + GH_EOS_2], eax
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.special:
    FAIL    gg_e_tplspecial
.meta:
    FAIL    gg_e_meta

; gg_publish: a llama / qwen2 image is built; its flags and the addresses
; of the gg_walk_ext items go to arch.asm (model_init cleared them before)
gg_publish:
    cmp     qword [rel gg_arch], GA_LLAMA
    jb      .done
    mov     rcx, [rel gg_img]
    mov     eax, AF_NO_QKNORM           ; qwen2: NeoX RoPE as Qwen3
    cmp     qword [rel gg_arch], GA_QWEN2
    je      .bias
    cmp     qword [rel gg_arch], GA_PHI3 ; phi3: NeoX RoPE on the first rot dims
    je      .bias
    or      eax, AF_NO_ROPE             ; granitehybrid: no position encoding
    cmp     qword [rel gg_arch], GA_GRANITEH
    jne     .not_gh
    cmp     qword [rel gg_nemo], 0      ; nemotron_h: FFN up, ReLU^2, down
    je      .bias
    or      eax, AF_RELU2
    jmp     .bias
.not_gh:
    xor     eax, AF_NO_ROPE | AF_ROPE_PAIRS ; llama.cpp's llama (and granite) q / k rows: RoPE on pairs
.bias:
    mov     rdx, [rel gg_x_bias]
    test    rdx, rdx
    jz      .nobias
    or      eax, AF_QKV_BIAS
    add     rdx, rcx
.nobias:
    mov     [rel g_arch_bias], rdx
    mov     [rel g_arch_flags], rax
%macro PUB 2
    mov     rdx, [rel %1]
    test    rdx, rdx
    jz      %%z
    add     rdx, rcx
%%z:
    mov     [rel %2], rdx
%endmacro
    PUB     gg_x_ropeff, g_arch_ropeff
    PUB     gg_x_lm, g_arch_lm
    PUB     gg_x_whole, g_tok_whole
    mov     rdx, [rel gg_pre]
    xor     eax, eax                    ; llama-bpe, gpt-4o, dbrx: \p{N}{1,3}
    cmp     rdx, 1
    sete    al
    cmp     rdx, 5
    sete    cl
    or      al, cl
    cmp     rdx, 6
    sete    cl
    or      al, cl
    mov     [rel g_tok_num3], rax
    xor     eax, eax                    ; gpt-4o: its own expression (pretok.asm); tekken:
    cmp     rdx, 5                      ; without contractions, single digits (2)
    sete    al
    mov     ecx, 2
    cmp     rdx, 8
    cmove   eax, ecx
    mov     [rel g_tok_gpt4o], rax
    xor     eax, eax                    ; tekken: a BOS before --raw text too (llama.cpp's
    cmp     rdx, 8                      ; add_bos for tekken, unless the file says no)
    jne     .bos_set
    mov     rdx, [rel gg_have]
    bt      rdx, KEY_ADDBOS
    jnc     .bos_on
    cmp     qword [rel gg_addbos], 0
    je      .bos_set
.bos_on:
    mov     ecx, 1                      ; bos_token_id (1 unless the file names another)
    bt      rdx, KEY_BOS
    jnc     .bos_id
    mov     rcx, [rel gg_bos]
.bos_id:
    cmp     ecx, [rel gg_hdr + GH_VOCAB]
    jae     .bos_set
    lea     eax, [rcx + 1]
.bos_set:
    mov     [rel g_bpe_bos], rax
    mov     rax, [rel gg_p3]          ; phi3: RoPE on the first rot dims (0: the
    cmp     eax, [rel gg_hdr + GH_HEAD_DIM] ; whole head), cos / sin times attn_factor
    jne     .rot
    xor     eax, eax
.rot:
    mov     [rel g_arch_rot], rax
    mov     eax, [rel gg_p3 + 8]
    xor     ecx, ecx
    cmp     eax, 0x3F800000             ; 1.0: nothing to scale
    cmove   eax, ecx
    mov     [rel g_arch_af], eax
    xor     eax, eax                    ; smollm, refact: digits alone, GPT-2's expression
    cmp     qword [rel gg_pre], 4
    sete    al
    mov     ecx, 2                      ; granite-docling: GPT-2's expression (2)
    cmp     qword [rel gg_pre], 7
    cmove   eax, ecx
    mov     [rel g_tok_gpt2], rax
    mov     eax, [rel gg_g_emb]         ; granite: its scales (gg_granite), else 0
    mov     [rel g_arch_emb], eax
    mov     eax, [rel gg_g_att]
    mov     [rel g_arch_attsc], eax
    mov     eax, [rel gg_g_logit]
    mov     [rel g_arch_logit], eax
    mov     rax, [rel gg_tplk]          ; the template's kind (READY names it)
    mov     [rel g_tok_tpl], rax
    cmp     qword [rel gg_arch], GA_GPTOSS
    je      .go
    cmp     qword [rel gg_arch], GA_GRANITEH
    je      .gh
    cmp     qword [rel gg_arch], GA_GEMMA4
    jne     .done
    ; gemma4 (gemma.inc): no arch_qk; the layers' tensors at their addresses,
    ; the global layers' shape and RoPE, the window, the scales
    xor     eax, eax
    mov     [rel g_arch_flags], rax
    mov     [rel g_tok_num3], rax
    mov     [rel g_tok_gpt2], rax
    mov     [rel g_tok_gpt4o], rax
    mov     [rel g_arch_rot], rax
    mov     [rel g_arch_af], eax
    mov     rcx, [rel gg_img]
    lea     rsi, [rel gg_gm_lt]
    mov     edx, [rel gg_hdr + GH_LAYERS]
    imul    edx, edx, GM_LT_SZ / 8
    xor     r8d, r8d                    ; layer
.gm_l:
    cmp     r8d, [rel gg_hdr + GH_LAYERS]
    jae     .gm_l_done
    imul    r9, r8, GM_LT_SZ
    add     r9, rsi
    xor     r10d, r10d
.gm_f:
    add     [r9 + r10*8], rcx           ; GM_AN .. GM_WD
    inc     r10d
    cmp     r10d, GM_FL / 8
    jb      .gm_f
    inc     r8d
    jmp     .gm_l
.gm_l_done:
    mov     [rel g_gm_lt], rsi
    mov     rax, [rel gg_val + 7*8]
    mov     [rel g_gm_hdg], rax
    movzx   eax, byte [rel gg_gm_kvh + MODEL_MAX_LAYERS]
    mov     [rel g_gm_kvg], rax
    mov     rax, [rel gg_gm + 6*8]
    mov     [rel g_gm_win], rax
    xor     eax, eax
    bt      qword [rel gg_gmhave], 8    ; final_logit_softcapping (0: none)
    jnc     .gm_cap
    mov     eax, [rel gg_gm + 8*8]
.gm_cap:
    mov     [rel g_gm_softcap], eax
    mov     eax, [rel gg_val + 9*8]
    mov     [rel g_gm_thetag], eax
    mov     rax, [rel gg_x_gmff]
    add     rax, rcx
    mov     [rel g_gm_ropeff], rax
    cvtsi2ss xmm0, dword [rel gg_hdr + GH_DIM] ; sqrtf(dim), as llama.cpp scales
    sqrtss  xmm0, xmm0                  ; the embedding
    movd    [rel g_gm_emb], xmm0
    mov     rax, [rel gg_gm_s]          ; shared KV layers, the KV place
    mov     [rel g_gm_s], rax
    mov     rax, [rel gg_gm_kva]
    mov     [rel g_gm_kva], rax
    mov     rax, [rel gg_gm + 11*8]     ; experts: count, per token, width
    mov     [rel g_gm_ne], rax
    mov     rax, [rel gg_gm + 12*8]
    mov     [rel g_gm_nk], rax
    mov     rax, [rel gg_gm + 13*8]
    mov     [rel g_gm_nf], rax
    mov     rax, [rel gg_gm + 9*8]      ; per-layer embeddings: width, tables
    mov     [rel g_gm_ple], rax
    test    rax, rax
    jz      .gm_np
    mov     rax, [rel gg_x_ple]
    add     rax, rcx
    mov     [rel g_gm_plemb], rax
    mov     rax, [rel gg_x_plep]
    add     rax, rcx
    mov     [rel g_gm_plprj], rax
    mov     rax, [rel gg_x_plen]
    add     rax, rcx
    mov     [rel g_gm_plnrm], rax
.gm_np:
    mov     dword [rel g_gm_ready], 0
    mov     qword [rel g_gm_on], 1
.done:
    ret
.go:
    ; gpt-oss (gptoss.inc): its own forward pass; the layers' tensors at their
    ; addresses, the window, the RoPE scaling, the untied LM head
    xor     eax, eax
    mov     [rel g_arch_flags], rax
    mov     [rel g_tok_gpt2], rax
    mov     [rel g_arch_rot], rax
    mov     [rel g_arch_af], eax
    mov     rcx, [rel gg_img]
    lea     rsi, [rel gg_go_lt]
    xor     r8d, r8d                    ; layer
.go_l:
    cmp     r8d, [rel gg_hdr + GH_LAYERS]
    jae     .go_l_done
    imul    r9, r8, GO_LT_SZ
    add     r9, rsi
    xor     r10d, r10d
.go_f:
    add     [r9 + r10*8], rcx           ; GO_AN .. GO_WD
    inc     r10d
    cmp     r10d, GO_FL / 8
    jb      .go_f
    inc     r8d
    jmp     .go_l
.go_l_done:
    mov     [rel g_go_lt], rsi
    mov     rax, [rel gg_go + 3*8]
    mov     [rel g_go_win], rax
    lea     rdx, [rel g_go_yarn]        ; scaling type, factor, original context,
    lea     r9, [rel gg_go + 4*8]       ; beta fast, beta slow
    xor     r8d, r8d
.go_y:
    mov     rax, [r9 + r8*8]
    mov     [rdx + r8*8], rax
    inc     r8d
    cmp     r8d, 5
    jb      .go_y
    mov     rax, [rel gg_x_golm]
    test    rax, rax
    jz      .go_lm
    add     rax, rcx
.go_lm:
    mov     [rel g_go_lm], rax
    mov     rax, [rel gg_go]
    mov     [rel g_go_e], rax
    mov     rax, [rel gg_go + 8]
    mov     [rel g_go_k], rax
    mov     dword [rel g_go_ready], 0
    mov     qword [rel g_gm_on], 2
    ret
.gh:
    ; granitehybrid (granite.inc): its Mamba-2 layers' tensors at their addresses
    mov     rcx, [rel gg_img]
    lea     rsi, [rel gg_gh_lt]
    xor     r8d, r8d                    ; layer
    xor     r11d, r11d                  ; Mamba-2 layers
.gh_l:
    cmp     r8d, [rel gg_hdr + GH_LAYERS]
    jae     .gh_l_done
    imul    r9, r8, GHL_SZ
    add     r9, rsi
    inc     r8d
    cmp     byte [r9 + GHL_TYPE], LAYER_TYPE_MAMBA2
    jne     .gh_l
    inc     r11d
    xor     r10d, r10d
.gh_f:
    add     [r9 + r10*8], rcx           ; GHL_CONV .. GHL_WOUT
    inc     r10d
    cmp     r10d, GHL_NPTR
    jb      .gh_f
    jmp     .gh_l
.gh_l_done:
    cmp     qword [rel gg_nemo], 0      ; nemotron_h: which layers have no FFN block
    je      .gh_nf_done
    xor     r8d, r8d
    lea     r10, [rel gg_nm_map]
.gh_nf:
    cmp     r8d, [rel gg_hdr + GH_LAYERS]
    jae     .gh_nf_done
    imul    r9, r8, GHL_SZ
    add     r9, rsi
    cmp     byte [r10 + r8*2 + 1], 0xFF
    sete    byte [r9 + GHL_NOFFN]
    inc     r8d
    jmp     .gh_nf
.gh_nf_done:
    mov     [rel g_gh_lt], rsi
    mov     [rel g_gh_nssm], r11
    mov     dword [rel g_gh_ready], 0
    mov     qword [rel g_gh_on], 1
    ret
%endif

; gg_granite(eax = the file's RMSNorm epsilon, f32 bits) -> eax = epsilon /
; residual_scale^2. A granite file: x = e * es, then x += rs * f(x) per
; attention and FFN block, run as y = x / rs: y = e * (es / rs), y += f(y),
; with eps / rs^2 in every RMSNorm (each reads the residual stream, so each
; gives the vector it gives on x); scores times as; logits times 1 / ls.
; Each scale a positive normal float; the products in double, rounded once,
; as aarch64/gguf.s. Keeps es / rs, as, 1 / ls for gg_publish.
gg_granite:
    lea     rcx, [rel gg_gscale]
    mov     r8d, 4
.chk:
    mov     rdx, [rcx]
    add     rcx, 8
    cmp     rdx, 0x00800000
    jb      .bad
    cmp     rdx, 0x7F800000
    jae     .bad
    dec     r8d
    jnz     .chk
    movd    xmm5, eax
    cvtss2sd xmm5, xmm5
    movss   xmm0, [rel gg_gscale]       ; embedding_scale
    movss   xmm1, [rel gg_gscale + 8]   ; residual_scale
    cvtss2sd xmm0, xmm0
    cvtss2sd xmm1, xmm1
    divsd   xmm0, xmm1
    cvtsd2ss xmm0, xmm0
    movss   [rel gg_g_emb], xmm0
    mov     eax, [rel gg_gscale + 16]   ; attention.scale
    mov     [rel gg_g_att], eax
    movss   xmm3, [rel gg_gscale + 24]  ; logit_scale
    cvtss2sd xmm3, xmm3
    mov     rax, 0x3FF0000000000000     ; 1.0
    movq    xmm4, rax
    divsd   xmm4, xmm3
    cvtsd2ss xmm4, xmm4
    movss   [rel gg_g_logit], xmm4
    mulsd   xmm1, xmm1
    divsd   xmm5, xmm1
    cvtsd2ss xmm5, xmm5
    movd    eax, xmm5
    ret
.bad:
    FAIL    gg_e_gscale

; gg_lookup(rdi = a, rsi = its length, rdx = b, rcx = its length) -> rax = id
; of the token whose string in the file is a followed by b, or -1; r8 = the
; hash slot where the search ended (free when the result is -1).
; Clobbers r9-r11.
gg_lookup:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     rdx, 0xcbf29ce484222325
    call    gg_fnv
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, rax
    call    gg_fnv
    mov     rbx, rax
    shr     rbx, 32
    xor     rbx, rax
    and     ebx, (1 << GG_HASH_BITS) - 1
    lea     rbp, [r13 + r15]            ; length of the whole
.probe:
    mov     r8, [rel gg_hash]
    lea     r8, [r8 + rbx*4]
    mov     eax, [r8]
    test    eax, eax
    jz      .none
    dec     eax
    mov     r9, [rel gg_ptrs]
    mov     r9, [r9 + rax*8]            ; candidate: length, then bytes
    cmp     [r9], rbp
    jne     .next
    add     r9, 8
    xor     ecx, ecx
.ca:
    cmp     rcx, r13
    jae     .cb0
    mov     r10b, [r12 + rcx]
    cmp     r10b, [r9 + rcx]
    jne     .next
    inc     rcx
    jmp     .ca
.cb0:
    add     r9, r13
    xor     ecx, ecx
.cb:
    cmp     rcx, r15
    jae     .found
    mov     r10b, [r14 + rcx]
    cmp     r10b, [r9 + rcx]
    jne     .next
    inc     rcx
    jmp     .cb
.found:
    jmp     .ret
.next:
    inc     ebx
    and     ebx, (1 << GG_HASH_BITS) - 1
    jmp     .probe
.none:
    mov     rax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
section .rodata
align 16
gg_absmask:     dd 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF
gg_w127:        times 8 dw 127
gg_wm127:       times 8 dw -127
gg_f127:        dd 127.0
gg_f1:          dd 1.0
gg_f2m24:       dd 0x33800000           ; 2^-24
gg_scalar_size: db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
; key index (in gg_val) of the header's dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim
gg_hdr_fields:  db 3, 4, 1, 5, 6, 7
; group bit (GQ_*) of kinds K_Q .. K_DOWN
gg_group_of:    db GQ_QKV, GQ_QKV, GQ_QKV, GQ_O, GQ_GU, GQ_GU, GQ_DOWN
; GGUF matrix types the loader turns into engine rows: {type, bytes of a block, u16 weights in it}
gg_fmt:
    db GT_F32, 128
    dw 32
    db GT_F16, 64
    dw 32
    db GT_BF16, 64
    dw 32
    db GT_Q8_0, 34
    dw 32
    db GT_Q5_0, 22
    dw 32
    db GT_Q2_K, 84
    dw 256
    db GT_Q3_K, 110
    dw 256
    db GT_Q4_K, 144
    dw 256
    db GT_Q5_K, 176
    dw 256
    db GT_Q6_K, 210
    dw 256
    db 0xFF, 0, 0, 0
gg_s_qwen35:    db "qwen35"
gg_s_gpt2:      db "gpt2"
gg_hexdig:      db "0123456789ABCDEF"
gg_n_emb:       db "token_embd.weight"
gg_n_emb_e:
gg_n_onorm:     db "output_norm.weight"
gg_n_onorm_e:
gg_n_output:    db "output.weight"
gg_n_output_e:
gg_n_ropef:     db "rope_freqs.weight"
gg_n_ropef_e:
gg_s_llama:     db "llama"
gg_s_qwen2:     db "qwen2"
gg_s_llamabpe:  db "llama-bpe"
gg_s_llamabpe_e:
gg_s_r1qwen:    db "deepseek-r1-qwen"
gg_s_r1qwen_e:
gg_s_none:      db "none"
gg_s_granite:   db "granite"
gg_s_smollm:    db "smollm"
gg_s_refact:    db "refact"
gg_s_phi3:      db "phi3"
gg_s_gpt4o:     db "gpt-4o"
gg_n_ropes:     db "rope_factors_short.weight"
gg_n_ropes_e:
gg_n_ple:       db "per_layer_token_embd.weight"
gg_n_ple_e:
gg_n_plep:      db "per_layer_model_proj.weight"
gg_n_plep_e:
gg_n_plen:      db "per_layer_proj_norm.weight"
gg_n_plen_e:

%macro KS 2
%1: db %2
%1_e:
%endmacro
KS gk0,  "general.architecture"
KS gk1,  "qwen3.block_count"
KS gk2,  "qwen3.context_length"
KS gk3,  "qwen3.embedding_length"
KS gk4,  "qwen3.feed_forward_length"
KS gk5,  "qwen3.attention.head_count"
KS gk6,  "qwen3.attention.head_count_kv"
KS gk7,  "qwen3.attention.key_length"
KS gk8,  "qwen3.attention.layer_norm_rms_epsilon"
KS gk9,  "qwen3.rope.freq_base"
KS gk10, "tokenizer.ggml.model"
KS gk11, "tokenizer.ggml.tokens"
KS gk12, "tokenizer.ggml.token_type"
KS gk13, "tokenizer.ggml.merges"
KS gk14, "tokenizer.chat_template"
KS gk15, "general.alignment"
KS gk16, "qwen35.ssm.conv_kernel"
KS gk17, "qwen35.ssm.state_size"
KS gk18, "qwen35.ssm.group_count"
KS gk19, "qwen35.ssm.time_step_rank"
KS gk20, "qwen35.ssm.inner_size"
KS gk21, "qwen35.full_attention_interval"
KS gk22, "qwen35.rope.dimension_count"
KS gk23, "qwen35.block_count"           ; keys 1..9 of a Qwen3.5 file
KS gk24, "qwen35.context_length"
KS gk25, "qwen35.embedding_length"
KS gk26, "qwen35.feed_forward_length"
KS gk27, "qwen35.attention.head_count"
KS gk28, "qwen35.attention.head_count_kv"
KS gk29, "qwen35.attention.key_length"
KS gk30, "qwen35.attention.layer_norm_rms_epsilon"
KS gk31, "qwen35.rope.freq_base"
KS gk32, "llama.block_count"            ; keys 1..9 of a llama file
KS gk33, "llama.context_length"
KS gk34, "llama.embedding_length"
KS gk35, "llama.feed_forward_length"
KS gk36, "llama.attention.head_count"
KS gk37, "llama.attention.head_count_kv"
KS gk38, "llama.attention.key_length"
KS gk39, "llama.attention.layer_norm_rms_epsilon"
KS gk40, "llama.rope.freq_base"
KS gk41, "qwen2.block_count"            ; keys 1..9 of a qwen2 file
KS gk42, "qwen2.context_length"
KS gk43, "qwen2.embedding_length"
KS gk44, "qwen2.feed_forward_length"
KS gk45, "qwen2.attention.head_count"
KS gk46, "qwen2.attention.head_count_kv"
KS gk47, "qwen2.attention.key_length"
KS gk48, "qwen2.attention.layer_norm_rms_epsilon"
KS gk49, "qwen2.rope.freq_base"
KS gk50, "tokenizer.ggml.pre"
KS gk51, "llama.rope.scaling.type"
KS gk52, "qwen2.rope.scaling.type"
KS gk53, "tokenizer.ggml.scores"
KS gk54, "tokenizer.ggml.bos_token_id"
KS gk55, "tokenizer.ggml.add_bos_token"
KS gk56, "tokenizer.ggml.add_space_prefix"
KS gk57, "granite.rope.scaling.type"
KS gk58, "granite.embedding_scale"      ; keys 58..61: granite only
KS gk59, "granite.residual_scale"
KS gk60, "granite.attention.scale"
KS gk61, "granite.logit_scale"
KS gk62, "granite.block_count"          ; keys 1..9 of a granite file
KS gk63, "granite.context_length"
KS gk64, "granite.embedding_length"
KS gk65, "granite.feed_forward_length"
KS gk66, "granite.attention.head_count"
KS gk67, "granite.attention.head_count_kv"
KS gk68, "granite.attention.key_length"
KS gk69, "granite.attention.layer_norm_rms_epsilon"
KS gk70, "granite.rope.freq_base"
KS gk71, "phi3.rope.scaling.type"
KS gk72, "phi3.rope.dimension_count"    ; keys 72..74: phi3 only
KS gk73, "phi3.rope.scaling.attn_factor"
KS gk74, "phi3.rope.scaling.original_context_length"
KS gk75, "phi3.block_count"             ; keys 1..9 of a phi3 file
KS gk76, "phi3.context_length"
KS gk77, "phi3.embedding_length"
KS gk78, "phi3.feed_forward_length"
KS gk79, "phi3.attention.head_count"
KS gk80, "phi3.attention.head_count_kv"
KS gk81, "phi3.attention.key_length"
KS gk82, "phi3.attention.layer_norm_rms_epsilon"
KS gk83, "phi3.rope.freq_base"
KS gx0,  "attn_norm.weight"
KS gx1,  "attn_q_norm.weight"
KS gx2,  "attn_k_norm.weight"
KS gx3,  "ffn_norm.weight"
KS gx4,  "attn_q.weight"
KS gx5,  "attn_k.weight"
KS gx6,  "attn_v.weight"
KS gx7,  "attn_output.weight"
KS gx8,  "ffn_gate.weight"
KS gx9,  "ffn_up.weight"
KS gx10, "ffn_down.weight"
KS gx11, "post_attention_norm.weight"   ; from here on: Qwen3.5
KS gx12, "attn_qkv.weight"
KS gx13, "attn_gate.weight"
KS gx14, "ssm_out.weight"
KS gx15, "ssm_conv1d.weight"
KS gx16, "ssm_a"
KS gx17, "ssm_dt.bias"
KS gx18, "ssm_norm.weight"
KS gx19, "ssm_beta.weight"
KS gx20, "ssm_alpha.weight"
KS gx21, "attn_q.bias"                  ; qwen2 (and llama files with biases)
KS gx22, "attn_k.bias"
KS gx23, "attn_v.bias"
%ifdef QWEN35
KS gk84, "qwen35moe.ssm.conv_kernel"    ; keys 16..22 of a qwen35moe file
KS gk85, "qwen35moe.ssm.state_size"
KS gk86, "qwen35moe.ssm.group_count"
KS gk87, "qwen35moe.ssm.time_step_rank"
KS gk88, "qwen35moe.ssm.inner_size"
KS gk89, "qwen35moe.full_attention_interval"
KS gk90, "qwen35moe.rope.dimension_count"
KS gk91, "qwen35moe.block_count"        ; keys 1..9
KS gk92, "qwen35moe.context_length"
KS gk93, "qwen35moe.embedding_length"
KS gk94, "qwen35moe.feed_forward_length"
KS gk95, "qwen35moe.attention.head_count"
KS gk96, "qwen35moe.attention.head_count_kv"
KS gk97, "qwen35moe.attention.key_length"
KS gk98, "qwen35moe.attention.layer_norm_rms_epsilon"
KS gk99, "qwen35moe.rope.freq_base"
KS gk100, "qwen35moe.expert_count"      ; gg_moev
KS gk101, "qwen35moe.expert_used_count"
KS gk102, "qwen35moe.expert_feed_forward_length"
KS gk103, "qwen35moe.expert_shared_feed_forward_length"
KS gx24, "ffn_gate_inp.weight"          ; qwen35moe: the router
KS gx25, "ffn_gate_exps.weight"         ; the experts, stacked [K, F, E]
KS gx26, "ffn_up_exps.weight"
KS gx27, "ffn_down_exps.weight"
KS gx28, "ffn_gate_shexp.weight"        ; the shared expert
KS gx29, "ffn_up_shexp.weight"
KS gx30, "ffn_down_shexp.weight"
KS gx31, "ffn_gate_inp_shexp.weight"    ; its output gate
KS gx32, "ssm_ba.weight"                ; qwen3next: beta and alpha rows per key head
KS gx33, "ssm_in.weight"                ; qwen3next (older files): q, k, v, z per key head
gg_s_qwen35moe: db "qwen35moe"
gg_s_qwen3next: db "qwen3next"
gg_s_think:     db 7, "<think>"
%define GG_NKEYS 104
%define GG_NSFX  34
%else
KS gk84, "gemma4.block_count"           ; keys 1..9 of a gemma4 file
KS gk85, "gemma4.context_length"
KS gk86, "gemma4.embedding_length"
KS gk87, "gemma4.feed_forward_length"
KS gk88, "gemma4.attention.head_count"
KS gk89, "gemma4.attention.head_count_kv" ; (an array: KV heads per layer)
KS gk90, "gemma4.attention.key_length"
KS gk91, "gemma4.attention.layer_norm_rms_epsilon"
KS gk92, "gemma4.rope.freq_base"
KS gk93, "gemma4.attention.key_length_swa" ; keys 93..104: gemma4 only (gg_gm)
KS gk94, "gemma4.attention.value_length_swa"
KS gk95, "gemma4.attention.value_length"
KS gk96, "gemma4.rope.freq_base_swa"
KS gk97, "gemma4.rope.dimension_count"
KS gk98, "gemma4.rope.dimension_count_swa"
KS gk99, "gemma4.attention.sliding_window"
KS gk100, "gemma4.attention.sliding_window_pattern" ; (BOOL array)
KS gk101, "gemma4.final_logit_softcapping"
KS gk102, "gemma4.embedding_length_per_layer_input"
KS gk103, "gemma4.attention.shared_kv_layers"
KS gk104, "gemma4.expert_count"
KS gk105, "gemma4.expert_used_count"
KS gk106, "gemma4.expert_feed_forward_length"
KS gk107, "gpt-oss.block_count"         ; keys 1..9 of a gpt-oss file
KS gk108, "gpt-oss.context_length"
KS gk109, "gpt-oss.embedding_length"
KS gk110, "gpt-oss.feed_forward_length"
KS gk111, "gpt-oss.attention.head_count"
KS gk112, "gpt-oss.attention.head_count_kv"
KS gk113, "gpt-oss.attention.key_length"
KS gk114, "gpt-oss.attention.layer_norm_rms_epsilon"
KS gk115, "gpt-oss.rope.freq_base"
KS gk116, "gpt-oss.expert_count"        ; keys 116..125: gpt-oss only (gg_go)
KS gk117, "gpt-oss.expert_used_count"
KS gk118, "gpt-oss.expert_feed_forward_length"
KS gk119, "gpt-oss.attention.sliding_window"
KS gk120, "gpt-oss.rope.scaling.type"
KS gk121, "gpt-oss.rope.scaling.factor"
KS gk122, "gpt-oss.rope.scaling.original_context_length"
KS gk123, "gpt-oss.rope.scaling.yarn_beta_fast"
KS gk124, "gpt-oss.rope.scaling.yarn_beta_slow"
KS gk125, "gpt-oss.attention.value_length"
KS gx24, "post_ffw_norm.weight"         ; gemma4
KS gx25, "layer_output_scale.weight"
KS gx26, "ffn_gate_inp.weight"          ; 26B-A4B
KS gx27, "ffn_gate_inp.scale"
KS gx28, "ffn_gate_up_exps.weight"
KS gx29, "ffn_down_exps.weight"
KS gx30, "ffn_down_exps.scale"
KS gx31, "pre_ffw_norm_2.weight"
KS gx32, "post_ffw_norm_1.weight"
KS gx33, "post_ffw_norm_2.weight"
KS gx34, "inp_gate.weight"              ; E2B / E4B
KS gx35, "proj.weight"
KS gx36, "post_norm.weight"
KS gx37, "attn_output.bias"             ; gpt-oss (ffn_gate_inp.weight, ffn_down_exps.weight: above)
KS gx38, "attn_sinks.weight"
KS gx39, "ffn_gate_inp.bias"
KS gx40, "ffn_gate_exps.weight"
KS gx41, "ffn_up_exps.weight"
KS gx42, "ffn_gate_exps.bias"
KS gx43, "ffn_up_exps.bias"
KS gx44, "ffn_down_exps.bias"
gg_s_gemma4:    db "gemma4"
gg_s_gptoss:    db "gpt-oss"
gg_s_yarn:      db "yarn"
KS gk126, "granitehybrid.block_count"   ; keys 1..9 of a granitehybrid file
KS gk127, "granitehybrid.context_length"
KS gk128, "granitehybrid.embedding_length"
KS gk129, "granitehybrid.feed_forward_length"
KS gk130, "granitehybrid.attention.head_count"
KS gk131, "granitehybrid.attention.head_count_kv" ; (an array: 0 for a Mamba-2 layer)
KS gk132, "granitehybrid.attention.key_length"
KS gk133, "granitehybrid.attention.layer_norm_rms_epsilon"
KS gk134, "granitehybrid.rope.freq_base"
KS gk135, "granitehybrid.embedding_scale" ; its four scales (keys 58..61)
KS gk136, "granitehybrid.residual_scale"
KS gk137, "granitehybrid.attention.scale"
KS gk138, "granitehybrid.logit_scale"
KS gk139, "granitehybrid.ssm.conv_kernel" ; its ssm keys (16..20)
KS gk140, "granitehybrid.ssm.state_size"
KS gk141, "granitehybrid.ssm.group_count"
KS gk142, "granitehybrid.ssm.time_step_rank"
KS gk143, "granitehybrid.ssm.inner_size"
KS gk144, "granitehybrid.expert_count"
KS gk145, "granitehybrid.rope.scaling.finetuned"
KS gx45, "ssm_in.weight"                ; granitehybrid: Mamba-2
KS gx46, "ssm_conv1d.bias"
KS gx47, "ssm_d"
gg_s_graniteh:  db "granitehybrid"
gg_s_nemoh:     db "nemotron_h_moe."
gg_s_tekken:    db "tekken"
gg_s_pixtral:   db "pixtral"
gg_s_dbrx:      db "dbrx"
gg_s_gdocl:     db "granite-docling"
KS gk146, "qwen3.rope.scaling.type"     ; gg_yarn
KS gk147, "qwen3.rope.scaling.factor"
KS gk148, "qwen3.rope.scaling.original_context_length"
%define GG_NKEYS 149
%define GG_NSFX  48
%endif

align 8
%macro KP 1
    dq %1, %1_e - %1
%endmacro
gg_keys:
%assign i 0
%rep GG_NKEYS
    KP gk %+ i
%assign i i+1
%endrep
    dq 0, 0
gg_suffixes:
%assign i 0
%rep GG_NSFX
    KP gx %+ i
%assign i i+1
%endrep
    dq 0, 0
; FNV-1a (64 bit) of the chat templates the built-in template stands for (aarch64/gguf.s)
gg_templates:
    dq 0x25c53352722a3ce6               ; Qwen3 (Qwen/Qwen3-0.6B-GGUF, 4100 bytes)
    dq 0x16df8fc8bc7d0164               ; as Unsloth's Qwen3 files carry it (4761 bytes)
    dq 0xb54ff7c6019392bd               ; as Unsloth's Qwen3-0.6B files carry it (4905 bytes)
    dq 0x959a4551391a6549               ; as ggml-org's Qwen3-0.6B-GGUF files carry it (4168 bytes)
    dq 0x2bfdb7aa9754484e               ; as Qwen/Qwen3-Embedding-0.6B-GGUF carries it (4116 bytes)
    dq 0
gg_templates35:
    dq 0xec78de75eacfb478               ; Qwen3.5 as Unsloth's GGUF files carry it (7816 bytes)
%ifdef QWEN35
    dq 0x77679534b83745d6               ; Qwen3.6 (Unsloth's Qwen3.6-35B-A3B files, 8057 bytes):
                                        ; thinking on unless enable_thinking is false, a developer
                                        ; role, two leading system messages merged
%endif
    dq 0
; texts of the template tokens of a Qwen3.5 file, in the order of the v3 header
; fields: 16 bytes each, the length first
align 16
gg_spec_texts:
    db 13, "<|endoftext|>"
    align 16, db 0
    db 12, "<|im_start|>"
    align 16, db 0
    db 10, "<|im_end|>"
    align 16, db 0
    db 7, "<think>"
    align 16, db 0
    db 8, "</think>"
    align 16, db 0
    db 4, "user"
    align 16, db 0
    db 9, "assistant"
    align 16, db 0
    db 2, 0xC4, 0x8A                    ; "\n" in the byte-level BPE alphabet (U+010A)
    align 16, db 0
    db 4, 0xC4, 0x8A, 0xC4, 0x8A        ; "\n\n"
    align 16, db 0
; token ids the engine has built in, and the text each must have: {u32 id, u8 length, text}
gg_specials:
    dd TOK_ENDOFTEXT
    db 13, "<|endoftext|>"
    dd TOK_IM_START
    db 12, "<|im_start|>"
    dd TOK_IM_END
    db 10, "<|im_end|>"
    dd TOK_THINK_START
    db 7, "<think>"
    dd TOK_THINK_END
    db 8, "</think>"
    dd TOK_USER
    db 4, "user"
    dd TOK_ASSISTANT
    db 9, "assistant"
    dd TOK_NL
    db 1, 10
    dd TOK_NL2
    db 2, 10, 10
    dd 0
; {kind, needle, needle} in the order gg_tpl_sniff tries them (kinds: arch.asm arch_tpls)
%macro NEEDLE 1
    db      %%e - %%s
%%s: db     %1
%%e:
%endmacro
gg_tpl_rules:
    db      1
    NEEDLE  "<|start_header_id|>"
    NEEDLE  "Cutting Knowledge Date"
    db      2
    NEEDLE  "<|start_header_id|>"
    db      0
    db      4
    NEEDLE  "<｜Assistant｜><think>"
    db      0
    db      3
    NEEDLE  "<｜Assistant｜>"
    db      0
    db      16                          ; ChatML, empty system turn, <think></think> when
    NEEDLE  "<|im_start|>"              ; thinking is off (Granite 4.2, Nemotron 3)
    NEEDLE  "<|im_start|>assistant\n<think></think>"
    db      5
    NEEDLE  "<|im_start|>"
    NEEDLE  "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    db      8
    NEEDLE  "<|im_start|>"
    NEEDLE  "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
    db      6
    NEEDLE  "<|im_start|>"
    db      0
    db      9                           ; Granite 3.0 / 3.1: the default system message
    NEEDLE  "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM."
    NEEDLE  "<|end_of_text|> '"         ; and a space after <|end_of_text|>
    db      14                          ; Granite 4.0: its default system message
    NEEDLE  "<|start_of_role|>"
    NEEDLE  "Please ensure responses are professional, accurate, and safe."
    db      15                          ; Granite 4.1: the 4.0 template's tool text, no
    NEEDLE  "<|start_of_role|>"         ; default system message
    NEEDLE  "tools_system_message_prefix"
    db      10                          ; Phi-4-mini
    NEEDLE  "<|assistant|>"
    NEEDLE  "|>' + message['content'] + '<|end|>'"
    db      11                          ; Gemma 4: an empty thought channel opens
    NEEDLE  "<|turn>"                   ; the reply when thinking is off
    NEEDLE  "<|channel>thought\n<channel|>"
    db      12                          ; Gemma 4 without it (earlier templates)
    NEEDLE  "<|turn>"
    NEEDLE  "<turn|>"
    db      13                          ; gpt-oss: the harmony format
    NEEDLE  "<|start|>"
    NEEDLE  "<|channel|>"
    db      7
    NEEDLE  "[INST]"
    NEEDLE  "[/INST]"
    db      0
; GGUF tensor type numbers and names (for the refusal line); 0xFF ends the list
gg_type_names:
    db 0, "F32", 0
    db 1, "F16", 0
    db 2, "Q4_0", 0
    db 3, "Q4_1", 0
    db 6, "Q5_0", 0
    db 7, "Q5_1", 0
    db 8, "Q8_0", 0
    db 10, "Q2_K", 0
    db 11, "Q3_K", 0
    db 12, "Q4_K", 0
    db 13, "Q5_K", 0
    db 14, "Q6_K", 0
    db 30, "BF16", 0
    db 39, "MXFP4", 0
    db 0xFF
gg_m_key1:      db "error: GGUF metadata key ", 0
gg_m_key2:      db " is missing or has an unexpected type", 0
gg_m_tensor:    db "error: GGUF tensor ", 0
gg_m_missing:   db " is missing", 0
gg_m_shape:     db " does not have the shape the model's dimensions give", 0
gg_m_type:      db " has type ", 0
gg_m_type2:     db ", which is not supported", 10, 0
gg_e_meta:      db "error: GGUF metadata is malformed, or the file ends inside it", 10, 0
gg_e_mem:       db "error: not enough memory for the model", 10, 0
gg_e_range:     db "error: a tensor in the model header lies outside the file", 10, 0
gg_e_untied:    db "error: model stores an untied lm_head (output.weight), which is not supported", 10, 0
gg_e_arch:      db "error: not a Qwen3 or Qwen3.5 GGUF file (general.architecture is not qwen3 or qwen35)", 10, 0
gg_e_tokmodel:  db "error: GGUF tokenizer is neither byte-level BPE nor SentencePiece (tokenizer.ggml.model is not gpt2 or llama)", 10, 0
gg_e_gmple:     db "error: Gemma 4 per-layer embeddings of a width the engine does not run (whole blocks of 32)", 10, 0
gg_e_gmmoe:     db "error: Gemma 4 experts the engine does not run (at most 256, 16 per token, width in blocks of 32)", 10, 0
gg_e_gmshape:   db "error: Gemma 4 layer shapes the engine does not run (head widths, KV heads per layer, sliding-window pattern)", 10, 0
gg_e_gmrank:    db "error: Gemma 4 merges: a merge names a text that is no token, or too many merges", 10, 0
gg_e_spmarch:   db "error: GGUF file with a SentencePiece tokenizer (tokenizer.ggml.model llama) that is not a llama file", 10, 0
gg_e_scores:    db "error: GGUF tokenizer: scores and tokens differ in number", 10, 0
gg_e_bytetok:   db "error: GGUF tokenizer: a byte token is not <0xNN>", 10, 0
gg_e_spmbig:    db "error: GGUF tokenizer: more tokens than the SentencePiece tables hold", 10, 0
gg_e_spmbos:    db "error: GGUF tokenizer: tokenizer.ggml.bos_token_id is not a token", 10, 0
gg_e_template:  db "error: the chat template in the GGUF file is not a known Qwen template", 10, 0
gg_e_toktypes:  db "error: GGUF tokenizer: token types and tokens differ in number", 10, 0
gg_e_mixed:     db "error: GGUF tensors that the engine runs as one matrix (attn_q with attn_k, ffn_gate with ffn_up) have different types", 10, 0
gg_e_embq4:     db "error: GGUF tensor token_embd.weight has type Q4_K, which is not supported for the embedding", 10, 0
gg_e_notbpe:    db "error: GGUF tokenizer: a token is not text of the byte-level BPE alphabet", 10, 0
gg_e_nobyte:    db "error: GGUF tokenizer: a byte value has no token", 10, 0
gg_e_merges:    db "error: GGUF tokenizer: more merges than the merge table holds", 10, 0
gg_e_merge:     db "error: GGUF tokenizer: a merge names a token that is not in the vocabulary", 10, 0
gg_e_specials35: db "error: GGUF tokenizer: a token the Qwen chat template needs is not in the vocabulary", 10, 0
gg_e_lingroup:  db "error: GGUF file with fewer Gated DeltaNet key heads than value heads (export it from the Hugging Face files with scripts/export_weights.py)", 10, 0
gg_e_specials:  db "error: GGUF tokenizer: the Qwen special tokens are not at the ids the engine uses", 10, 0
gg_e_lin:       db "error: unsupported Gated DeltaNet shape (needs 1 to 64 value heads, a whole number of them per key head, head dim 128, conv kernel 4)", 10, 0
gg_e_vocab:     db "error: GGUF tokenizer: more tokens than the tokenizer tables hold", 10, 0
gg_e_pre:       db "error: GGUF tokenizer.ggml.pre names a pre-tokenizer the engine does not have (it has llama-bpe, qwen2, deepseek-r1-qwen, smollm, refact, gpt-4o)", 10, 0
gg_e_template2: db "error: the chat template in the GGUF file is none the engine knows (Llama 3, ChatML, DeepSeek-R1, Mistral, Granite, Phi-4-mini, gpt-oss)", 10, 0
gg_e_gomoe:     db "error: unsupported mixture of experts (needs 1 to 256 experts, 1 to 16 of them per token, expert widths a multiple of 32 up to 4096)", 10, 0
gg_e_goshape:   db "error: gpt-oss shapes the engine does not run (head width, sliding window, RoPE scaling)", 10, 0
gg_e_gscale:    db "error: GGUF granite scales must be positive numbers", 10, 0
gg_e_ropescale: db "error: GGUF file asks for RoPE scaling (rope.scaling.type), which is not supported", 10, 0
gg_e_yarn:      db "error: GGUF rope.scaling.type yarn needs a rope.scaling.factor above 1 and a rope.scaling.original_context_length", 10, 0
gg_e_tplspecial: db "error: GGUF tokenizer: a token the chat template needs is not in the vocabulary", 10, 0
gg_e_phi3rot:   db "error: GGUF phi3.rope.dimension_count is larger than the head or not a multiple of 16, which is not supported", 10, 0
gg_e_phi3freqs: db "error: GGUF phi3 file with rope_freqs.weight, which llama.cpp's phi3 does not read", 10, 0
gg_e_outq4:     db "error: GGUF tensor output.weight has type Q4_K, which is not supported for the LM head", 10, 0
gg_e_gh:        db "error: unsupported granitehybrid file (needs head_count_kv per layer, no experts, no RoPE)", 10, 0
gg_e_nmmoe:     db "error: unsupported nemotron_h_moe file (Nemotron-H with experts: not yet)", 10, 0
gg_e_nm:        db "error: unsupported nemotron_h file (needs feed_forward_length per layer, one FFN width, each FFN block after a Mamba-2 or attention block, no gate)", 10, 0
gg_e_ssm:       db "error: unsupported Mamba-2 shape (needs conv kernel 4, head width a multiple of 16, state size a multiple of 4, groups dividing the heads, 32-channel multiples)", 10, 0
%ifdef QWEN35
gg_e_moe:       db "error: unsupported mixture of experts (needs 1 to 512 experts, 1 to 16 of them per token, expert widths a multiple of 256 up to 2048)", 10, 0
gg_e_fambuild:  db "error: this is a Llama 3 or Qwen2 GGUF file; use the default build (make inference)", 10, 0
%endif

; ============================================================================
section .bss
alignb 16
gg_fbuf:        resd MODEL_MAX_K        ; one row as float32
gg_ibuf:        resd MODEL_MAX_K        ; one row as integers (Q6_K, Q3_K)
gg_dbuf:        resw MODEL_MAX_K / 256  ; their super-blocks' d
gg_msg:         resb 256
gg_name:        resb 64
alignb 8
gg_zero_start:                          ; zeroed by gguf_load
gg_hdr:         resb 256                ; the .asmbin header being built
gg_tab:         resb MODEL_MAX_LAYERS * GG_DESC ; Qwen3.5 layer table
gg_base:        resq 1                  ; the mapped file
gg_end:         resq 1
gg_fsize:       resq 1
gg_pos:         resq 1                  ; cursor
gg_data:        resq 1                  ; file offset of the tensor data
gg_align:       resq 1
gg_sp:          resq 1                  ; stack pointer gg_fail unwinds to
gg_err:         resq 1
gg_have:        resq 1                  ; bit i: key i of gg_keys was seen
gg_kidx:        resq 1
gg_pfx:         resq 1                  ; bit 0: a qwen3.* key was read, 1 qwen35.*, 2 llama.*, 3 qwen2.*, 4 granite.*, 5 phi3.*
gg_arch:        resq 1                  ; 1 qwen3, 2 qwen35, 3 llama, 4 qwen2, 5 granite, 6 phi3
gg_pre:         resq 1                  ; tokenizer.ggml.pre: 1 llama-bpe, 2 qwen2 / deepseek-r1-qwen, 3 other,
                                        ; 4 smollm / refact, 5 gpt-4o
gg_gscale:      resq 4                  ; granite: embedding, residual, attention, logit scale (f32 bits)
gg_g_emb:       resd 1                  ; gg_granite: es / rs, as, 1 / ls (f32 bits), else 0
gg_g_att:       resd 1
gg_g_logit:     resd 1
                resd 1
gg_p3:          resq 3                  ; phi3: rope.dimension_count, attn_factor (f32 bits), original_context_length; 0: absent
gg_yarn:        resq 3                  ; qwen3: 1 rope.scaling.type yarn, factor (f32 bits), original_context_length
gg_tplk:        resq 1                  ; the chat template's kind (gg_tpl_sniff), 0: none known
gg_x_bias:      resq 1                  ; image offsets of the gg_walk_ext items, 0: none
gg_x_ropeff:    resq 1
gg_x_lm:        resq 1
gg_x_whole:     resq 1
gg_x_spm:       resq 1                  ; the SentencePiece tables (gg_spm_post)
gg_spm:         resq 1                  ; 1: tokenizer.ggml.model llama (SentencePiece), 0: gpt2
gg_sc_off:      resq 1                  ; SentencePiece scores: address of the first, count
gg_sc_n:        resq 1
gg_bos:         resq 1                  ; tokenizer.ggml.bos_token_id, add_bos_token,
gg_addbos:      resq 1                  ; add_space_prefix (as read; gg_have says which were)
gg_addsp:       resq 1
gg_tok_txt:     resq 1                  ; bytes of the token texts in the file
gg_tplh:        resq 1                  ; FNV-1a of the chat template
gg_val:         resq 10                 ; values of keys 1..9 (u32, or float bits)
gg_q35:         resq 7                  ; values of keys 16..22
gg_tok_off:     resq 1                  ; tokens: address of the first string's length
gg_tok_n:       resq 1
gg_tt_off:      resq 1                  ; token types
gg_tt_n:        resq 1
gg_mg_off:      resq 1                  ; merges
gg_mg_n:        resq 1
gg_nt:          resq 1                  ; tensors
gg_spec:        resq 9                  ; 1 + id of the first token with each text of gg_spec_texts
gg_limit:       resq 1                  ; 1 + id of the last token that is not an UNUSED entry
gg_tokbytes:    resq 1                  ; bytes of the token texts in the image
gg_q4:          resq 1                  ; GQ_* groups kept as Q4_K
gg_q4pl:        resq 1                  ; GQ_* groups Q4_K in some layers only (HDR_FLAG_Q4_PL)
gg_pldef:       resq 1                  ; bytes of a gg_q4pl group's slots still to skip (PLFLUSH)
gg_wpos:        resq 1                  ; layout position
%ifdef QWEN35
gg_lt_cur:      resq 1                  ; the layer's q35_lt entry (gg_walk35)
gg_run_t:       resd 1                  ; W_proj: weight type of the last run, -1 none
gg_run_rows:    resd 1                  ; W_proj: rows so far
alignb 8
gg_moe:         resq 1                  ; 1: general.architecture qwen35moe (gg_arch 2)
gg_next:        resq 1                  ; 1: general.architecture qwen3next (gg_moe 1, gg_arch 2)
gg_moev:        resq 4                  ; its expert_count, expert_used_count,
                                        ; expert_feed_forward_length, expert_shared_feed_forward_length
gg_moehave:     resq 1                  ; bit i: value i of gg_moev was read
gg_d2:          resq 1                  ; gg_tensor: the third dimension wanted (0: none)
%else
gg_d2:          resq 1
gg_gm_nff:      resq 1                  ; gemma4: entries of gg_gm_ffa (0: feed_forward_length was one number)
gg_gm_ffa:      resd MODEL_MAX_LAYERS   ; feed_forward_length per layer
gg_gm_s:        resq 1                  ; layers with a KV cache of their own (the rest read layer S - 2 / S - 1)
gg_gm_kva:      resq 1                  ; a layer's KV place: sliding layers' KV heads (rows of their width)
gg_x_ple:       resq 1                  ; image offsets of per_layer_token_embd, per_layer_model_proj,
gg_x_plep:      resq 1                  ; per_layer_proj_norm (E2B / E4B)
gg_x_plen:      resq 1
gg_gm:          resq GG_NGM             ; gemma4: values of keys 93..106 (u32, or float bits)
gg_gmhave:      resq 1                  ; bit i: value i of gg_gm was read
gg_gm4:         resq 1                  ; 1: tokenizer.ggml.model gemma4 (merges over SentencePiece texts)
gg_gm_nkvh:     resq 1                  ; entries of gg_gm_kvh (0: head_count_kv was one number)
gg_gm_nswa:     resq 1                  ; entries of gg_gm_swa
gg_gm_stride:   resq 1                  ; gg_walk_gm: bytes of the largest layer
gg_x_gmff:      resq 1                  ; image offset of rope_freqs.weight (the global layers' divisors)
gg_gm_cur:      resq 1                  ; gg_gm_layer: the layer's gg_gm_lt entry, head width, KV rows
gg_gm_hd:       resq 1
gg_gm_kvd:      resq 1
gg_nm_dry:      resq 1                  ; NM_DRY: the caller's gg_dry
gg_nemo:        resq 1                  ; 1: nemotron_h, 2: nemotron_h_moe (gg_arch GA_GRANITEH)
gg_nmlayers:    resq 1                  ; nemotron: the engine's layers (a mixer, its FFN block)
gg_nm_dummy:    resb 6 * TN_SIZE        ; gg_nm_remap: the first FFN block's attn_norm, up, down; a copy
gg_nm_map:      resb 2 * MODEL_MAX_LAYERS + 2 ; per engine layer the file layers of its mixer and FFN (0xFF: none)
gg_ghexp:       resq 1                  ; granitehybrid: expert_count (0: a dense FFN)
gg_ghrope:      resq 1                  ; granitehybrid: rope.scaling.finetuned (1: RoPE)
gg_gh_eps:      resq 1                  ; granitehybrid: the file's RMSNorm epsilon (f32 bits)
gg_gh_ext:      resq 1                  ; granitehybrid: bytes of a Mamba-2 layer's own tensors
gg_gh_lt:       resb MODEL_MAX_LAYERS * GHL_SZ ; its Mamba-2 layers (image offsets until gg_publish)
gg_gm_kvh:      resb MODEL_MAX_LAYERS + 1 ; KV heads per layer
gg_gm_swa:      resb MODEL_MAX_LAYERS + 1 ; 1: a sliding-window layer
alignb 8
gg_gm_lt:       resb MODEL_MAX_LAYERS * GM_LT_SZ ; the layers' tensors (image offsets until gg_publish)
gg_go:          resq GG_NGO             ; gpt-oss: values of keys 116..125 (u32, or float bits)
gg_gohave:      resq 1                  ; bit i: value i of gg_go was read
gg_x_golm:      resq 1                  ; image offset of output.weight (0: none)
gg_go_cur:      resq 1                  ; gg_go_layer: the layer's gg_go_lt entry
alignb 8
gg_go_lt:       resb MODEL_MAX_LAYERS * GO_LT_SZ ; the layers' tensors (image offsets until gg_publish)
%endif
gg_qh_t:        resd 1                  ; gg_e_qhalf: weight type
gg_img:         resq 1
gg_imgsz:       resq 1
gg_tmp:         resq 1                  ; working memory: hash, pointer per token
gg_tmpsz:       resq 1
gg_hash:        resq 1
gg_ptrs:        resq 1
gg_mbp:         resq 1
gg_dry:         resq 1
gg_drop:        resq 1                  ; the file's pages may be dropped (gguf_load)
gg_tens:        resb TN_COUNT * TN_SIZE
gg_zero_end:

section .bss
alignb 8
g_gg_q6:        resd 1                  ; 1: --fast-native, Q6_K matrices keep their rows
g_gg_embq6:     resd 1                  ; ... the tied embedding / LM head is Q6_K rows
g_gg_lmq6:      resd 1                  ; ... the untied LM head is Q6_K rows
g_gg_q4any:     resd 1                  ; GQ_* groups Q4_K in some layer (gg_prescan)
g_gg_q6grp:     resd 1                  ; ... GQ_* groups with a Q6_K copy (gg_e_q6reg)
g_gg_qkvmix:    resd 1                  ; GQ_QKV: some layer's q|k|v is Q4_K, Q4_K, Q6_K (gg_e_qkvmix)
alignb 8
g_gg_q6r:       resq 4                  ; ... its bytes by group (gg_q6r)
g_gg_mixa:      resq 1                  ; gg_e_qkvmix: offset of its Q6_K rows
g_gg_mixr:      resq 1                  ; ... and its bytes
g_gg_cstride:   resq 1                  ; gg_copy_layout: copy bytes per layer
g_gg_cdelta:    resq 1                  ; ... the region's offset from the first layer
g_gg_coff:      resq 5                  ; ... offsets in a layer's part (QKV, mix, O, GU, DOWN)
gg_cbase:       resq 1                  ; ... the region's offset in the image
%if ARCH_GG
g_gh_on:        resq 1                  ; 1: a granitehybrid model (gg_publish; arch_reset clears it)
g_gh_lt:        resq 1                  ; its layers: GHL_SZ bytes each (constants.inc GHL_*)
g_gh_nssm:      resq 1                  ; Mamba-2 layers
g_gh_h:         resq 1                  ; H heads of P channels, state size N, G groups of B / C
g_gh_p:         resq 1
g_gh_n:         resq 1
g_gh_g:         resq 1
g_gh_inner:     resq 1                  ; H * P
g_gh_c:         resq 1                  ; conv channels: inner + 2 G N
g_gh_gsize:     resq 1                  ; inner / G: channels of a norm group
g_gh_eps:       resd 1                  ; f32 bits: the file's RMSNorm epsilon
g_gh_ready:     resd 1                  ; granite.inc gh_setup done for this model
%endif
