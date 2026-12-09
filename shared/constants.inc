; ============================================================================
; constants.inc — Linux x86-64 syscalls, .asmbin header layout, Runtime struct
; Pure x86-64 NASM assembly (zero libc, zero external dependencies)
; ============================================================================

; --- Linux x86-64 syscall numbers ---
%define SYS_read            0
%define SYS_write           1
%define SYS_close           3
%define SYS_fstat           5
%define SYS_mmap            9
%define SYS_munmap          11
%define SYS_madvise         28
%define SYS_sched_yield     24
%define SYS_clone           56
%define SYS_exit            60
%define SYS_futex           202
%define SYS_sched_setaffinity 203
%define SYS_sched_getaffinity 204
%define SYS_clock_gettime   228
%define SYS_exit_group      231
%define SYS_openat          257

; --- Linux file / mmap / clone / futex constants ---
%define AT_FDCWD            -100
%define O_RDONLY            0
%define O_WRONLY_CREAT_TR   0x241       ; O_WRONLY | O_CREAT | O_TRUNC
%define MODE_0644           0o644
%define PROT_READ           1
%define PROT_RW             3           ; PROT_READ | PROT_WRITE
%define MAP_PRIVATE         2
%define MAP_PRIV_ANON       0x22        ; MAP_PRIVATE | MAP_ANONYMOUS
%define MADV_DONTNEED       4
%define CLOCK_MONOTONIC     1

; CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD | CLONE_SYSVSEM.
; CLONE_SYSVSEM changes nothing for this engine (it uses no System V
; semaphores); qemu-user refuses a CLONE_VM clone without it (EINVAL), which
; left every run under qemu-x86_64 on one thread whatever -t said. The ARM64
; engine (aarch64/threads.s) passes it for the same reason.
%define CLONE_THREAD_FLAGS  0x00050F00
%define FUTEX_WAIT_PRIVATE  128
%define FUTEX_WAKE_PRIVATE  129
%define FUTEX_WAKE_ALL      0x7FFFFFFF

; struct stat (x86-64 Linux): st_size at offset 48, total size 144
%define STAT_SIZE           144
%define STAT_ST_SIZE        48

%ifdef QWEN35
; --- .asmbin v3 Header Offsets (256 bytes; v1/v2 are no longer loadable) ---
%else
; --- .asmbin Header Offsets (128 bytes) ---
%endif
%define ASMBIN_MAGIC        0x4C4D5341  ; "ASML"
%define GGUF_MAGIC          0x46554747  ; "GGUF" (gguf.asm)
%ifdef QWEN35
%define ASMBIN_VERSION_V3   3
%else
%define ASMBIN_VERSION      1
%define ASMBIN_VERSION_V2   2
%define ASMBIN_VERSION_V3   3           ; the earlier Q4 files (as v4, mask at 112); layer_stride != 0
%endif
%define ASMBIN_VERSION_V4   4           ; v2 + Q4_0 / Q4_K tensors (see HDR_FLAG_Q4_*)
; Two layouts carry version 3. Qwen3.5 (the QWEN35 build): 256-byte header,
; layer table, HDR_LAYER_STRIDE == 0. Q4 (the default build): the 128-byte v2
; header with Q4 flags, HDR_LAYER_STRIDE != 0. Each build rejects the other.
%ifdef QWEN35
%define Q4_ON               0
%elifdef FAST_Q8
%define Q4_ON               FAST_Q8
%else
%define Q4_ON               0
%endif
; The Q4 kernels are AVX2 + FMA + F16C code: none in an AVX1=1 or SSE2=1 build
%ifdef AVX1
%if AVX1
%undef Q4_ON
%define Q4_ON               0
%endif
%endif
%ifdef SSE2
%if SSE2
%undef Q4_ON
%define Q4_ON               0
%endif
%endif
%define HDR_FLAG_TIED_EMB   1
%define HDR_FLAG_QK_NORM    2
%define HDR_FLAG_FP16_SCALES 4
%define HDR_FLAG_Q4_LAYERS  8           ; v3/v4: the 7 per-layer projections are Q4_0 / Q4_K
%define HDR_FLAG_Q4_EMBED   16          ; v3/v4: tied embedding / LM head is Q4_0
%define HDR_FLAG_Q4K        32          ; v3/v4: the Q4 layer projections use the Q4_K layout
%define HDR_FLAG_Q4_PL      128         ; v3/v4: a group may be Q4_K in some layers only: it has the
                                        ; Q8_0 slot in every layer, Q4_K rows from the slot's start
                                        ; (or Q6_K rows, as in the file) where the layer's u32 says so
                                        ; (Q4C_* of its Q4_K groups | Q4C_* of its Q6_K groups << 4);
                                        ; that u32 starts the last Q4_PL_TAIL bytes of the layer
%define Q4_PL_TAIL          64

%define HDR_MAGIC           0
%define HDR_VERSION         4
%define HDR_DIM             8
%define HDR_HIDDEN_DIM      12
%define HDR_N_LAYERS        16
%define HDR_N_HEADS         20
%define HDR_N_KV_HEADS      24
%define HDR_HEAD_DIM        28
%define HDR_VOCAB_SIZE      32
%define HDR_MAX_SEQ_LEN     36
%define HDR_RMS_EPS         40
%define HDR_ROPE_THETA      44
%define HDR_EOS_1           48
%define HDR_EOS_2           52
%define HDR_HT_MASK         56
%define HDR_FLAGS           60
%define HDR_OFF_TOKENIZER   64
%define HDR_OFF_EMBED       72
%define HDR_OFF_LAYERS      80
%define HDR_LAYER_STRIDE    88
%define HDR_OFF_FINAL_NORM  96
%define HDR_FILE_SIZE       104
%ifdef QWEN35
; 112..127 reserved. v3 extension:
%define HDR_OFF_LAYER_TABLE 128         ; u64 file offset of the per-layer descriptor table
%define HDR_LAYER_TYPE_MASK 136         ; u64 bit l = 1 -> layer l is not type 0 (info only)
%define HDR_N_LIN_K_HEADS   144         ; u32 linear-attention dims (0 for pure full-attn models)
%define HDR_N_LIN_V_HEADS   148
%define HDR_LIN_K_DIM       152
%define HDR_LIN_V_DIM       156
%define HDR_CONV_K          160         ; u32 linear-attn conv kernel size
%define HDR_ROT_DIM         164         ; u32 rotary dims per head (== head_dim for Qwen3)
%define HDR_FLAGS2          168         ; u32, see HDR_FLAG2_*
%define HDR_FLAG2_ATTN_OUT_GATE 1       ; full-attn q_proj also carries a sigmoid output gate
%define HDR_FLAG2_NORMS_1PW_BAKED 2     ; exporter already stored (1+w) for zero-centered norms
%define HDR_FLAG2_EXT_QUANT 4           ; DESC_QTYPES gives the weight type of slots 2..5 (else it is 0)
%define HDR_FLAG2_NO_THINK 8            ; the chat template opens no think block (GGUF qwen3next)
; 172 reserved. Chat-template token ids / sampling limit (all 0 for Qwen3 files -> asm falls back to TOK_* below):
%define HDR_TOK_ENDOFTEXT   176
%define HDR_TOK_IM_START    180
%define HDR_TOK_IM_END      184
%define HDR_TOK_THINK_START 188
%define HDR_TOK_THINK_END   192
%define HDR_TOK_USER        196
%define HDR_TOK_ASSISTANT   200
%define HDR_TOK_NL          204
%define HDR_TOK_NL2         208
%define HDR_ARGMAX_LIMIT    212         ; valid token ids are < this (0 -> vocab_size)
; 216..255 reserved (zero)
%endif
; Offset 112 (v1/v2/v4): u64 offset of an untied Q8_0 lm_head [vocab, dim], same
; row layout as the embedding; 0 when the LM head is tied to embed_tokens
; (HDR_FLAG_TIED_EMB). Offset 120 is HDR_Q4_MASK (.asmbin v4).
%define HDR_OFF_LM_HEAD     112
%ifndef QWEN35
%define HDR_Q4_MASK         120         ; v4 u32: bit i = projection i (q,k,v,o,gate,up,down)
                                        ; is Q4; 0 = all seven (if HDR_FLAG_Q4_LAYERS)
                                        ; bytes 124..127 reserved
%define HDR_Q4_MASK_V3      112         ; the same in a version 3 file with Q4 tensors
%endif
%define ASMBIN_HEADER_BYTES 128
%ifdef QWEN35
%define ASMBIN_V3_HEADER_BYTES 256
%endif

%ifdef QWEN35
; --- Per-layer descriptor table (HDR_OFF_LAYER_TABLE, n_layers entries) ---
%define DESC_STRIDE         136         ; u32 type, u32 qtypes, 16 x u64 absolute file offsets
%define DESC_TYPE           0
%define DESC_QTYPES         4           ; 2 bits per slot i at bit 2i (slots 2..5): 0 Q8_0, 1 Q4_0
                                        ; (the matmul_set_wq4 type); 0 unless HDR_FLAG2_EXT_QUANT
%define DESC_OFFS           8
%define LAYER_TYPE_FULL_ATTN 0          ; Qwen3 full attention (only type the kernel runs)
%define LAYER_TYPE_LINEAR_ATTN 1        ; Qwen3.5 gated DeltaNet
; Slot i lives at DESC_OFFS + 8*i. Common: 0 in_norm, 1 post_norm, 2 W_proj (full: q|k|v rows),
; 3 W_out, 4 W_gateup (gate rows then up rows), 5 W_down. Full-attn only: 6 q_norm, 7 k_norm.
%define DSLOT_IN_NORM       (DESC_OFFS + 0*8)
%define DSLOT_POST_NORM     (DESC_OFFS + 1*8)
%define DSLOT_W_PROJ        (DESC_OFFS + 2*8)
%define DSLOT_W_OUT         (DESC_OFFS + 3*8)
%define DSLOT_W_GATEUP      (DESC_OFFS + 4*8)
%define DSLOT_W_DOWN        (DESC_OFFS + 5*8)
%define DSLOT_Q_NORM        (DESC_OFFS + 6*8)
%define DSLOT_K_NORM        (DESC_OFFS + 7*8)
; type 1 (DeltaNet) slots: 2 W_proj = [qkv|z] rows, 6 conv_w f32[4][C], 7 negExpA f32[H], 8 dt_bias f32[H],
; 9 gnorm_w f32[Dv], 10 W_b f32[H][dim], 11 W_a f32[H][dim]   (see scripts/ASMBIN_V3.md)
%define N_DESC_SLOTS        12
; Weight types of a layer's matrices (q35_lt, one entry per layer, filled by
; gguf.asm for a GGUF file, by model_check from DESC_QTYPES for an .asmbin):
; Q4_K matrices of the file stay Q4_K rows (K / 2 codes, K / 16 header
; bytes), as on aarch64; Q4_0 slots of an .asmbin are Q4_0 rows (K / 2 codes,
; K / 32 fp16 scales).
; W_proj runs of one type that follow each other are one matrix: the first is
; slot 2 (LT_PROJM rows, 0: all), each further one a piece for its rows of the
; projection buffer.
%define LT_SZ               64
%define LT_PROJM            0           ; u32
%define LT_WT               4           ; u8 per slot 2..5: 0 Q8_0, 1 Q4_0, 2 Q4_K
%define LT_NPC              8           ; u32 pieces
%define LT_PCWT             12          ; u8 per piece
%define LT_PC               16          ; pieces of 16 bytes:
%define PC_OFF              0           ;   u64 image offset
%define PC_ROW              8           ;   u32 first row in the projection buffer
%define PC_M                12          ;   u32 rows
%define LT_PC_MAX           3

%endif
; --- Tokenizer Section Header Offsets (relative to base + off_tokenizer) ---
%define TOKH_OFF_B2T        0
%define TOKH_OFF_OFFSETS    8
%define TOKH_OFF_BYTES      16
%define TOKH_OFF_HT         24

; Merge hash table entry (16 bytes): { uint64 key, uint32 merged_id, uint32 rank }
%define HT_KEY              0
%define HT_MERGED           8
%define HT_RANK             12
%define HT_EMPTY_RANK       0xFFFFFFFF
%define HT_SHIFT            45          ; 64 - 19 (524,288 slots)
%define FIB_MULT_64         0x9E3779B97F4A7C15

; --- Qwen3 Chat Template Special Token IDs ---
%define TOK_ENDOFTEXT       151643
%define TOK_IM_START        151644
%define TOK_IM_END          151645
%define TOK_THINK_START     151667
%define TOK_THINK_END       151668
%define TOK_USER            872
%define TOK_ASSISTANT       77091
%define TOK_NL              198
%define TOK_NL2             271

; --- Model shape limits (model_check in transformer.asm) ---
%define MODEL_MAX_K         32768       ; = Q8_MAX_K in matmul.asm (q8_xq size)
%define MODEL_MAX_LAYERS    255         ; sanity bound; Qwen3-32B has 64 (aarch64 copy table: 4 matrices per layer + LM head <= 1024)
%define MODEL_HT_MASK       0x7FFFF     ; 2^19 - 1 (HT_SHIFT)
; --- Llama 3.x and Qwen2 GGUF files (arch.asm; the default Linux build only) ---
%ifndef BARE_METAL
%ifndef QWEN35
%define ARCH_GG             1
%endif
%endif
%ifndef ARCH_GG
%define ARCH_GG             0
%endif
; Granite 4.0-H Mamba-2 layers (granite.inc): the default Linux build, AVX2 + FMA
%if ARCH_GG
%ifdef AVX1
%if AVX1 == 0
%define GH_ON               1
%endif
%endif
%endif
%ifndef GH_ON
%define GH_ON               0
%endif
%define AF_NO_QKNORM        1           ; g_arch_flags: no per-head QK RMSNorm
%define AF_QKV_BIAS         2           ; q, k, v biases (g_arch_bias)
%define AF_ROPE_PAIRS       4           ; RoPE on adjacent pairs (llama.cpp's q / k row order)
%define AF_NO_ROPE          8           ; no position encoding in attention (Granite 4.0-H)
%define AF_RELU2            16          ; FFN: up, relu(x)^2, down, no gate (Nemotron-H: up in gate's place)
%define TOK_WHOLE_BITS      19          ; slots of the whole-token hash (g_tok_whole)
; Gemma 4 layers (gemma.inc g_gm_lt, filled by gguf.asm gg_walk_gm / gg_publish):
; addresses of the layer's tensors, then flags
%define GM_AN               0           ; attn_norm [dim]
%define GM_QN               8           ; attn_q_norm [head_dim]
%define GM_KN               16          ; attn_k_norm [head_dim]
%define GM_FN               24          ; ffn_norm [dim]
%define GM_PA               32          ; post_attention_norm [dim]
%define GM_PF               40          ; post_ffw_norm [dim]
%define GM_OS               48          ; layer_output_scale (one float)
%define GM_WQ               56          ; q | k | v rows (Q8_0), v absent where k is v
%define GM_WO               64          ; attn_output
%define GM_WG               72          ; ffn_gate | ffn_up rows
%define GM_WD               80          ; ffn_down
%define GM_P2               88          ; 26B-A4B: pre_ffw_norm_2 [dim] (the experts' input norm)
%define GM_P1               96          ;   post_ffw_norm_1 [dim] (the shared expert's output norm)
%define GM_PO2              104         ;   post_ffw_norm_2 [dim] (the experts' output norm)
%define GM_RS               112         ;   ffn_gate_inp.scale [dim] (the router's input scale)
%define GM_DS               120         ;   ffn_down_exps.scale [E] (an expert's output scale)
%define GM_RT               128         ;   the router: f32 [E][dim]
%define GM_EGU              136         ;   the experts' gate | up rows (E x 2F, expert-major: F gate rows, F up rows)
%define GM_EDN              144         ;   the experts' down rows (E x dim, K = F)
%define GM_PG               152         ; E2B / E4B: inp_gate rows (ple x dim)
%define GM_PP               160         ;   proj rows (dim x ple)
%define GM_PN               168         ;   post_norm [dim]
%define GM_FL               176         ; GMF_* (the fields before it are addresses)
%define GM_WT               184         ; engine weight types (0 Q8_0, 2 Q4_K): bytes q|k|v, o, gate|up, down,
                                        ; 4, 5 --fast-native's copies, 6 the experts' gate | up, 7 their down
%define GM_HID              192         ; the layer's feed-forward width
%define GM_KVL              200         ; the layer whose KV cache it reads (itself, or S - 2 / S - 1)
%define GM_LT_SZ            208
%define GMF_SWA             1           ; sliding-window layer (its head_dim, KV heads, RoPE)
%define GMF_SH              4           ; reads another layer's KV (no k, v of its own)
%define GMF_MOE             8           ; experts beside the dense feed-forward
%define GMF_V               2           ; attn_v present (else v is the raw k projection)
; gpt-oss layers (gptoss.inc g_go_lt, filled by gguf.asm gg_walk_go / gg_publish):
; addresses of the layer's tensors, then flags and weight types
%define GO_AN               0           ; attn_norm [dim]
%define GO_PN               8           ; post_attention_norm [dim] (the FFN's norm)
%define GO_BQ               16          ; attn_q.bias [q rows], attn_k.bias, attn_v.bias [KV rows]
%define GO_BK               24
%define GO_BV               32
%define GO_BO               40          ; attn_output.bias [dim]
%define GO_SK               48          ; attn_sinks.weight [heads]
%define GO_RB               56          ; ffn_gate_inp.bias [E]
%define GO_BG               64          ; ffn_gate_exps.bias, ffn_up_exps.bias [E][F]
%define GO_BU               72
%define GO_BD               80          ; ffn_down_exps.bias [E][dim]
%define GO_RT               88          ; ffn_gate_inp.weight, F32 [E][dim]
%define GO_WQ               96          ; q | k | v rows (Q8_0)
%define GO_WO               104         ; attn_output rows (Q8_0)
%define GO_WGU              112         ; the experts' gate rows (E x F), then their up rows
%define GO_WD               120         ; their down rows (E x dim, F wide)
%define GO_FL               128         ; GOF_*
%define GO_WT               136         ; engine weight types: bytes gate | up, down (0 Q8_0, 5 MXFP4)
%define GO_LT_SZ            144
%define GOF_SWA             1           ; a sliding-window layer
%ifdef BARE_METAL
%define GM_CB_SHIFT 5                   ; gemma_chunk (gemma.inc): up to GM_CB prompt tokens
%else
%define GM_CB_SHIFT 7                   ; (= PREFILL_BATCH_MAX: one weight pass per 128 tokens)
%endif
%define GM_CB (1 << GM_CB_SHIFT)
; Granite 4.0-H Mamba-2 layers (granite.inc g_gh_lt, filled by gguf.asm gg_walk /
; gg_publish): addresses of a Mamba-2 layer's own tensors (the norms and the FFN
; are in the layer's .asmbin place, transformer.asm LAYER_PTRS), then its kind
%define GHL_CONV            0           ; ssm_conv1d [4][C] f32, tap-major
%define GHL_CB              8           ; ssm_conv1d.bias [C]
%define GHL_A               16          ; ssm_a [H] (-exp(A_log))
%define GHL_DTB             24          ; ssm_dt.bias [H]
%define GHL_D               32          ; ssm_d [H]
%define GHL_NORM            40          ; ssm_norm [inner]
%define GHL_WIN             48          ; ssm_in rows [z | x B C | dt]
%define GHL_WOUT            56          ; ssm_out [dim, inner]
%define GHL_NPTR            8           ; (pointer fields above)
%define GHL_ORD             64          ; u32 state index (Mamba-2 layers counted)
%define GHL_TYPE            68          ; u8 LAYER_TYPE_MAMBA2, or 0: attention
%define GHL_WT              69          ; u8 engine types (0 Q8_0, 2 Q4_K) of W_in, W_out
%define GHL_NOFFN           71          ; u8 1: no FFN block after the mixer (Nemotron-H; every layer)
%define GHL_SZ              72
%define LAYER_TYPE_MAMBA2   2           ; GHL_TYPE of a Mamba-2 layer (aarch64/constants.inc's number)

%define GMP_NQ 1                        ; gm_phase steps (gemma.inc)
%define GMP_AO 2
%define GMP_PN 3
%define GMP_GE 4
%define GMP_PS 5
%define GMP_RP 6
%define GMP_XQ 7                        ; (E2B / E4B: x quantized; gelu(gate) * input quantized;
%define GMP_PG 8                        ; the layer's last step with its per-layer embedding;
%define GMP_PL 9                        ; a row's per-layer inputs; post_ffw_norm and the
%define GMP_PF 10                       ; residual without layer_output_scale)
%define GMP_PA 11
%define GMP_MR 12                       ; (26B-A4B: a row's route; its experts' sum)
%define GMP_MC 13
%define TPL_ITEMS           12          ; items per chat template sequence (g_tpl_seq)
%define TPL_SEQS            5           ; sequences per template: start, user prefix, generation
                                        ; prompt, end of an assistant turn, more tokens (READY)
; SentencePiece vocabulary (GGUF tokenizer.ggml.model llama): arch.asm g_spm,
; filled by gguf.asm gg_spm_post (the layout of aarch64/constants.inc SPM_*)
%define SPM_ON              0           ; 1: the loaded file's vocabulary is SentencePiece
%define SPM_TOFF            8           ; u32[vocab + 1] offsets of the token texts as the file has them
%define SPM_TXT             16          ;   and the texts
%define SPM_KEY             24          ; u32[vocab] scores as unsigned keys: a higher score, a larger key
%define SPM_HASH            32          ; u32[2^TOK_WHOLE_BITS] token text -> 1 + id (FNV-1a, the later id wins)
%define SPM_SYM             40          ; scratch (tok_spm): SPM_MAX_SYM symbols {u32 off, n; i32 prev, next}
%define SPM_HEAP            48          ;   3 * SPM_MAX_SYM pairs {u64 key, u32 right, u32 size}
%define SPM_BUF             56          ;   the text, U+2581 for each space: 3 * SPM_MAX_SYM bytes
%define SPM_BOS             64          ; 1 + BOS id when add_bos_token (default yes), 0: none
%define SPM_PFX             72          ; add_space_prefix (default yes)
%define SPM_STRIP           80          ; tok_write_stdout drops a leading space of the next piece
%define SPM_HMASK           88          ; slots of SPM_HASH - 1 (2^TOK_WHOLE_BITS, 2^SPM_HBITS_BIG for a large vocabulary)
%define SPM_RANK            96          ; Gemma 4 (tokenizer.ggml.model gemma4): merges by token pair,
                                        ;   {u32 left, u32 right, u32 1 + rank, u32 0} [SPM_RSLOTS]; 0: none
%define SPM_SIZE            104
%define SPM_HBITS_BIG       21          ; a vocabulary of 2^(TOK_WHOLE_BITS - 1) tokens or more
%define SPM_RBITS           20          ; slots of SPM_RANK: 2^20 (at most 3/4 of them in use)
%define SPM_RSLOTS          (1 << SPM_RBITS)
%define SPM_MAX_IN          32768       ; bytes of text tok_spm reads in one call (the rest is refused)
%define SPM_MAX_SYM         (SPM_MAX_IN + 8)

%define TOK_HEADER_BYTES    64          ; tokenizer section header
%define TOK_B2T_BYTES       1024        ; uint32 byte_to_tok[256]
%define TOK_HT_BYTES        (MODEL_HT_MASK + 1) * 16

; --- Limits ---
%define MAX_THREADS         64
%define WORKER_STACK_SIZE   262144      ; q4ke_batch_range: 22 KB frame + 64 KB header table
%define MAX_PROMPT_TOKENS   8192
%define MAX_GEN_TOKENS      8192
; BPE starts with one token per byte: a piece of text longer than the room for
; its tokens is merged in a buffer of this many slots (tokenizer.asm), as many
; as the longest argument Linux passes (MAX_ARG_STRLEN, 128 KiB with its NUL)
%define TOK_WORK_SLOTS      131072
%define TOK_TOO_LONG        -1          ; tok_encode_bpe: the tokens do not fit

; --- Runtime Context Struct (g_ctx, CTX_SIZE bytes in .bss) ---
%define CTX_MMAP_BASE       0
%define CTX_MMAP_SIZE       8
%define CTX_ARENA_BASE      16
%define CTX_ARENA_SIZE      24

%define CTX_B2T_PTR         32
%define CTX_TOK_OFFS_PTR    40
%define CTX_TOK_BYTES_PTR   48
%define CTX_HT_PTR          56
%define CTX_EMB_PTR         64
%ifndef QWEN35
%define CTX_LAYERS_PTR      72
%endif
%define CTX_FINAL_NORM_PTR  80

%define CTX_DIM             88
%define CTX_HIDDEN_DIM      96
%define CTX_N_LAYERS        104
%define CTX_N_HEADS         112
%define CTX_N_KV_HEADS      120
%define CTX_HEAD_DIM        128
%define CTX_Q_DIM           136
%define CTX_KV_DIM          144
%define CTX_VOCAB_SIZE      152
%define CTX_MAX_SEQ         160
%ifdef QWEN35
%define CTX_LAYER_TABLE     168         ; absolute ptr to the layer descriptor table
%else
%define CTX_LAYER_STRIDE    168
%endif
%define CTX_HT_MASK         176
%define CTX_EOS_1           184
%define CTX_EOS_2           192
%define CTX_RMS_EPS         200         ; float32 (4B)
%define CTX_ROPE_THETA      204         ; float32 (4B)

; Scratch & KV-cache pointers (inside mmap arena)
%define CTX_BUF_X           208
%define CTX_BUF_XB          216
%define CTX_BUF_Q           224
%define CTX_BUF_K           232
%define CTX_BUF_V           240
%define CTX_BUF_ATT_OUT     248
%define CTX_BUF_ATT_SCR     256
%define CTX_BUF_GATE        264
%define CTX_BUF_UP          272
%define CTX_BUF_LOGITS      280
%define CTX_BUF_XQ          288
%define CTX_BUF_XS          296
%define CTX_BUF_INV_FREQ    304
%define CTX_BUF_COS         312
%define CTX_BUF_SIN         320
%define CTX_KV_TABLE        328         ; ptr: uint64[max_blocks] block table (logical -> physical)
%define CTX_KV_NBLK         336         ; uint64: blocks currently mapped in the table (NOT relocated)
%define CTX_BUF_PROMPT      344
%define CTX_BUF_GEN         352
%define CTX_BUF_PROBS       360
%define CTX_FP16_SCALES     368         ; uint32: 0 = v1 fp32 scales, 1 = v2 fp16 scales
%define CTX_SCALE_SHIFT     372         ; uint32: 3 = fp32 (K>>3), 4 = fp16 (K>>4)
%define CTX_LMHEAD_PTR      376         ; Q8_0 [vocab, dim] logits weights (embed if tied)
%ifdef QWEN35
; --- Qwen3.5 additions (relocated arena pointers first, 4 entries) ---
%define CTX_BUF_DN_STATE    384         ; DeltaNet S [n_lin][H][128][128] f32 (zeroed at pos 0)
%define CTX_BUF_DN_CONV     392         ; conv state [n_lin][3][conv_dim] f32 (adjacent to DN_STATE, zeroed with it)
%define CTX_BUF_MISC        400         ; 1 KiB scratch: +0 a[H], +256 b[H] (H <= 64)
%define CTX_BUF_ONES        408         ; conv_dim x 1.0f (silu(x) = silu_mul(x, ones))
%define CTX_N_RELOC2        4
%define CTX_N_FULL          416         ; number of full-attention layers (KV cache layers)
%define CTX_N_LIN           424         ; number of DeltaNet layers
%define CTX_ROT_DIM         432
%define CTX_FLAGS2          440
%define CTX_LIN_HEADS       448         ; Hv (value heads; Hk divides it)
%define CTX_LIN_DIM         456         ; Dk == Dv == 128 (asserted)
%define CTX_CONV_DIM        464         ; 2*Hk*Dk + Hv*Dv
%define CTX_VAL_DIM         472         ; Hv*Dv
%define CTX_GATE_DIM        480         ; q_dim when ATTN_OUT_GATE else 0
%define CTX_SAMPLE_N        488         ; argmax/sampling limit
%define CTX_DN_ZERO_BYTES   496         ; DN_STATE + DN_CONV bytes
%define CTX_TAP_FN          504         ; 0 or tap_emit(layer=rdi, pos=rsi, vec=rdx, n=rcx, token=r8)
%define CTX_TOK_IM_START    512
%define CTX_TOK_IM_END      520
%define CTX_TOK_THINK_START 528
%define CTX_TOK_THINK_END   536
%define CTX_TOK_USER        544
%define CTX_TOK_ASSISTANT   552
%define CTX_TOK_NL          560
%define CTX_TOK_NL2         568
%define CTX_TPL_THINK_NL    576         ; 1: think=1 appends "<think>\n" (Qwen3.5 template); 0: nothing (Qwen3)
%define CTX_KEY_DIM         584         ; Hk*Dk: the q and k widths of a DeltaNet layer
%define CTX_LIN_GROUP       592         ; Hv / Hk: value heads per key head (value head h reads key head h / group)
; Paged KV-cache geometry (see KV_BLOCK_* below)
%define CTX_KV_MAX_BLOCKS   600         ; uint64: ceil(max_seq / KV_BLOCK_TOKENS)
%define CTX_KV_LAYER_BYTES  608         ; uint64: stride between layers inside one K (or V) half
%define CTX_KV_HEAD_BYTES   616         ; uint64: stride between kv heads (Linux: a whole context of positions)
%define CTX_KV_V_OFF        624         ; uint64: offset of the V half from a block's K
%define CTX_KV_BLOCK_BYTES  632         ; uint64: total bytes per block (K half + V half)
%define CTX_SIZE            640
%else
; Q4_0 / Q4_K (v3 and v4): row_stride(K) = (K >> q4) + (K >> scale_shift), q4 = 1 for Q4, 0 for Q8_0
%define CTX_Q4_LAYERS       384         ; uint32: Q4C_* mask of the Q4 projection groups
%define Q4C_QKV             1           ;   fused q|k|v
%define Q4C_O               2           ;   o_proj
%define Q4C_GU              4           ;   fused gate|up
%define Q4C_DOWN            8           ;   down_proj
%define Q4C_ALL             15
%define Q4C_PL              32          ;   HDR_FLAG_Q4_PL: per-layer Q4_K groups (layer tail word)
%define CTX_Q4_EMBED        388         ; uint32: 1 = tied embedding / LM head is Q4_0
%define CTX_Q4_TYPE         392         ; uint32: weight type of the Q4 projections (1 Q4_0, 2 Q4_K)
%define CTX_Q4_CUR          396         ; uint32: Q4C_* of the layer LAYER_PTRS computed last (Q6_K groups << 8)
; Batched-prefill activation buffers (PREFILL_BATCH_MAX tokens each)
%define CTX_BB_X            400         ; [B][dim]           residual stream
%define CTX_BB_XB           408         ; [B][dim]           normed input / matmul out
%define CTX_BB_QKV          416         ; [B][q+2kv]         fused Q|K|V
%define CTX_BB_ATT          424         ; [B][q_dim]         attention output
%define CTX_BB_GU           432         ; [B][2*hidden]      fused gate|up
%define CTX_BB_COS          440         ; [B][head_dim/2]    RoPE cos per position
%define CTX_BB_SIN          448         ; [B][head_dim/2]    RoPE sin per position
; Paged KV-cache geometry (see KV_BLOCK_* below)
%define CTX_KV_MAX_BLOCKS   456         ; uint64: ceil(max_seq / KV_BLOCK_TOKENS)
%define CTX_KV_LAYER_BYTES  464         ; uint64: stride between layers inside one K (or V) half
%define CTX_KV_HEAD_BYTES   472         ; uint64: stride between kv heads (Linux: a whole context of positions)
%define CTX_KV_V_OFF        480         ; uint64: offset of the V half from a block's K
%define CTX_KV_BLOCK_BYTES  488         ; uint64: total bytes per block (K half + V half)
%define CTX_SIZE            496
%endif

; --- Attention over long contexts ---
; Positions are split into chunks of 2^ATT_CHUNK_SHIFT; with more than one
; chunk each (head, chunk) is its own work item and the per-chunk results are
; merged in a fixed order (ga_combine), so the bits do not depend on threads.
%define ATT_CHUNK_SHIFT     9
%define ATT_CHUNK           (1 << ATT_CHUNK_SHIFT)
; Attention state past the end of a context struct (g_ctx, or a row context
; of transformer_decode_batch): what gqa_attn_range needs besides the struct
%define CTX_GA_NCHUNK       CTX_SIZE        ; uint64: chunks of the current attention
%define CTX_GA_LEFT         (CTX_SIZE + 8)  ; ptr: chunks left per head, one 64-byte line each
%define CTX_GA_SIZE         (CTX_SIZE + 64)

; --- Batched prefill ---
%define TP_CHUNK_BYTES      262144      ; 02-baremetal-os smp.asm: max weight bytes of one pool chunk (L2-resident)
; Max tokens per transformer_forward_batch: on Linux 128, so a weight matrix
; is streamed from memory once per 128 prompt tokens; the bare-metal kernel
; keeps 32 (its memory map)
%ifdef BARE_METAL
%define PREFILL_BATCH_MAX   32
%else
%define PREFILL_BATCH_MAX   128
%endif
%define GB_ROWS_SHIFT       3           ; prompt-chunk attention: tokens per item (ga_block)
%define GB_ROWS             (1 << GB_ROWS_SHIFT)
%define PREFILL_MAX_K       MODEL_MAX_K ; max matmul K of the batched path: any model that loads
; Quantized activation slots; strides padded off 4 KiB multiples (L1D sets)
; The batched Q8_0 and Q4_K kernels take AMX (where the CPU has AMX-INT8) for
; K above this (q8v_quant then fills the AMX tables).
%ifndef Q8F_AMX_MIN_K
%define Q8F_AMX_MIN_K       0
%endif
%define Q8B_XQ_STRIDE       (PREFILL_MAX_K + 64)
%define Q8B_XS_STRIDE       ((PREFILL_MAX_K / 32) * 4 + 64)
; A mixture of experts' prompt chunk (moe.inc, the Qwen3.5 build on AVX-512
; VNNI): up to MOE_PMAX (token, expert) pairs; each pair's x in batch slot
; MOE_SX + pair, its h in MOE_SH + pair (matmul.asm holds Q8B_SLOTS slots;
; a pass may read 16 slots past the last)
%define MOE_PMAX            2048            ; a whole chunk at 16 experts a token (Qwen3-Next: 10)
%define MOE_SX              PREFILL_BATCH_MAX
%define MOE_SH              (PREFILL_BATCH_MAX + MOE_PMAX + 16)

; --- Paged KV-cache ---
; The KV-cache is split into fixed-size blocks of KV_BLOCK_TOKENS positions.
; Each context owns a block table (CTX_KV_TABLE) mapping logical block
; (pos >> KV_BLOCK_SHIFT) to a physical block taken from one global pool, so
; memory grows with the conversation instead of being reserved for max_seq.
; Block layout (head-major inside the block, so a head's tokens stay contiguous):
;   (Qwen3.5: only the full-attention layers have a KV-cache, so 'layer' is
;   the full-attention ordinal and a block holds CTX_N_FULL layers.)
;   K half: [layer][kv_head][pos & KV_BLOCK_MASK][head_dim] f32
;   V half: same, starting at CTX_KV_V_OFF
; That is the bare-metal pool, where sessions share physical memory. Linux
; has one context and virtual memory: there the whole context is one mapping,
; [K|V][layer][kv_head][pos][head_dim], and block i points at position
; i * KV_BLOCK_TOKENS of the first strip, so the same offsets (CTX_KV_LAYER_BYTES,
; CTX_KV_HEAD_BYTES, CTX_KV_V_OFF) reach every strip and a head's positions are
; contiguous over the whole context. Pages are backed on first write, so
; memory still grows with the conversation (see kv_reserve).
%define KV_BLOCK_SHIFT      5
%define KV_BLOCK_TOKENS     (1 << KV_BLOCK_SHIFT)
%define KV_BLOCK_MASK       (KV_BLOCK_TOKENS - 1)
; Attention walks one head's rows block by block; in the pool the hardware
; prefetchers lose the stream at every block boundary, so it prefetches the
; row KV_PF_ROWS positions ahead itself, through the block table.
%define KV_PF_ROWS          16

; --- Context shift (shared/ctxshift.asm) ---
%define CS_KEEP             4           ; leading tokens that always stay (attention sink)
%define CS_TURN_CAP         2048        ; turns remembered
%define CS_STATE_SIZE       (8 + CS_TURN_CAP * 8) ; g_cs_n + g_cs_starts (per-session copy)
