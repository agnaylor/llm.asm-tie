; ============================================================================
; bm.inc -- shared definitions of the x86-64 bare-metal platform
; (x86/baremetal/, docs/BAREMETAL-X86.md). Structure offsets of the engine
; interface are those of aarch64/baremetal/platform/bm.inc.
;
; Calling convention: System V AMD64 (rdi, rsi, rdx, rcx, r8, r9; rax back;
; rbx, rbp, r12-r15 preserved; rsp 16-byte aligned at every call). Firmware
; calls (efi.asm) use the UEFI (Microsoft) convention.
; ============================================================================

bits 64
default rel

; KPUTS "text": print a literal on the console (after ExitBootServices).
; Clobbers what kputs clobbers (caller-saved registers).
%macro  KPUTS 1+
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    lea     rdi, [rel %%s]
    call    kputs
%endmacro

; --- exception frame (kernel.asm): pushed by the stubs and the CPU ---
%define FR_RAX          0
%define FR_RBX          8
%define FR_RCX          16
%define FR_RDX          24
%define FR_RSI          32
%define FR_RDI          40
%define FR_RBP          48
%define FR_R8           56
%define FR_R9           64
%define FR_R10          72
%define FR_R11          80
%define FR_R12          88
%define FR_R13          96
%define FR_R14          104
%define FR_R15          112
%define FR_VEC          120
%define FR_ERR          128
%define FR_RIP          136
%define FR_CS           144
%define FR_RFLAGS       152
%define FR_RSP          160
%define FR_SS           168
%define FR_SIZE         176

; --- per-CPU record (g_cpus, CPU_SIZE bytes each); GS base points at it ---
%define CPU_APIC_ID     0               ; local APIC id (x2APIC id: 32 bits)
%define CPU_STATE       8               ; CPU_OFF / CPU_RUN / CPU_PARKED / CPU_DEAD
%define CPU_KSTACK      16              ; top of the kernel stack
%define CPU_SEQ         24              ; bumped when a new function is placed in CPU_FN
%define CPU_INDEX       32
%define CPU_FN          40              ; function to run, and its argument
%define CPU_ARG         48
%define CPU_SELF        56              ; the record's own address ([gs:CPU_SELF])
%define CPU_ESTACK      64              ; top of the stack exceptions switch to (TSS IST1)
%define CPU_SIZE        128
%define CPU_OFF         0
%define CPU_RUN         1
%define CPU_PARKED      2
%define CPU_DEAD        3
%define MAX_CPUS        64
%define KSTACK_SIZE     65536
%define MAIN_STACK_SIZE 262144
%define ESTACK_SIZE     8192
; stack arena (mmu.asm): room per core for its kernel stack, its exception
; stack and one engine thread stack, each with a guard page; plus the main
; stack and the engine's own stack
%define STACK_ARENA_PER_CPU 0x60000
%define STACK_ARENA_FIXED 0x200000
%define TSS_SEL         0x28            ; GDT selector of core 0's TSS; core n: + 16 n

; --- configuration (LLM.CFG), g_cfg: pointers to NUL-terminated values or 0;
; the same keys and order as aarch64/baremetal/platform/cfg.s ---
%define CFG_MODE        0
%define CFG_MODEL       8
%define CFG_THREADS     16
%define CFG_CTX         24
%define CFG_PORT        32
%define CFG_TOKEN       40
%define CFG_NAME        48
%define CFG_PROMPT      56
%define CFG_ENGINE      64
%define CFG_ONEXIT      72
%define CFG_IP          80
%define CFG_GW          88
%define CFG_MAXTOK      96
%define CFG_TRACE       104
%define CFG_UART        112
%define CFG_POWER       120
%define CFG_STOP_MS     128
%define CFG_SLEEP       136
%define CFG_GVNIC       144
%define CFG_METADATA    152
%define CFG_MD_ADDR     160
%define CFG_CLOCK       168             ; x86: tsc clock source override (clock.asm)
%define CFG_X2APIC      176             ; x86: 1 = switch the local APIC to x2APIC mode
%define CFG_SLOTS       184             ; requests the engine runs at once (api.asm)
%define CFG_QUEUE       192             ; requests that may wait for a slot (api.asm)
%define CFG_UNPROT      200             ; allow_unprotected_memory=1: serve without memory protection
%define CFG_PEERS       208             ; tcp_peer_conns=N: the TCP per-peer cap (tcp.asm)
%define CFG_TCP_OFF     216             ; allow_unprotected_tcp=1: no TCP per-peer cap
%ifdef BM_SELFTEST
%define CFG_SELFTEST    224             ; test image only: selftest.asm
%define CFG_COUNT       29
%else
%define CFG_COUNT       28
%endif
%define CFG_BUF_SIZE    4096

; --- boot milestones (boot.asm): milliseconds since entry ---
%define BOOT_MODEL      0
%define BOOT_EBS        1
%define BOOT_PLATFORM   2
%define BOOT_ENGINE     3
%define BOOT_NIC        4
%define BOOT_DHCP       5
%define BOOT_LISTEN     6
%define BOOT_FIRST_REQ  7
%define BOOT_FIRST_TOKEN 8
%define BOOT_FIRST_DONE 9
%define BOOT_COUNT      10
%define MEM_PT          0
%define MEM_ENGINE0     1
%define MEM_ENGINE1     2
%define MEM_COUNT       3
; the load step (efi.asm), g_load
%define LOAD_FILE       0
%define LOAD_READ       8
%define LOAD_TICKS      16              ; TSC ticks inside the firmware's read calls
%define LOAD_MEM        24
%define LOAD_FAILED     32
%define LOAD_SIZE       40

; --- engine interface (docs/BAREMETAL.md, "Engine interface") ---
%define ENV_PAYLOAD     0
%define ENV_PAYLOAD_LEN 8
%define ENV_NAME        16
%define ENV_THREADS     24
%define ENV_CTX         32
%define ENV_OPTIONS     40
%define ENV_FILE_SIZE   48
%define ENV_READ        56
%define ENV_ALLOC       64
%define ENV_FREE        72
%define ENV_ERRMSG      80
%define ENV_SLOTS       88              ; slots= (requests at once), 0 = engine default
%define ENV_SIZE        96
%define LOAD_DONE       0
%define LOAD_WHOLE      1
%define EI_NAME         0
%define EI_CTX          8
%define EI_MAX_TOKENS   16
%define EI_THREADS      24
%define EI_SLOTS        32              ; requests engine_start can run at once (1..16)
%define EI_SIZE         40
%define GR_NMSG         0
%define GR_MSGS         8
%define GR_MAX_TOKENS   16
%define GR_TEMP         24
%define GR_TOP_P        28
%define GR_SEED         32
%define GR_FLAGS        40
%define GR_EMIT         48
%define GR_POLL         56
%define GR_CTX          64
%define GR_STOP         72
%define GR_NPROMPT      80
%define GR_NGEN         88
%define GR_PREFILL_NS   96
%define GR_DECODE_NS    104
%define GR_ERRMSG       112
%define GR_DONE         120             ; out, engine_start: u32 1 once the request has ended
%define GR_STATUS       124             ; out, engine_start: u32 GEN_* (or -1: the engine is gone)
%define GR_GKIND        128             ; u32 structured output: 0 none, 1 any JSON object, 2 a JSON Schema
%define GR_SCHEMA_LEN   132             ; u32 its length
%define GR_SCHEMA       136             ; the schema text (kind 2)
%define GR_SIZE         144
%define GRF_THINK       1
%define MSG_ROLE        0
%define MSG_TEXT        8
%define MSG_LEN         16
%define MSG_SIZE        24
%define ROLE_SYSTEM     0
%define ROLE_USER       1
%define ROLE_ASSISTANT  2
%define GS_STOP         1
%define GS_LENGTH       2
%define GS_CANCELLED    3
%define GEN_OK          0
%define GEN_BAD_REQUEST 1
%define GEN_TOO_LONG    2
%define GEN_BAD_SCHEMA  4               ; the schema of GR_GKIND 2 is refused (GR_ERRMSG says why)
%define START_AGAIN     3               ; engine_start: not now, call again after engine_step
%define MAX_SLOTS       16

; --- local APIC (smp.asm) ---
%define LAPIC_ID        0x20
%define LAPIC_SVR       0xF0
%define LAPIC_ESR       0x280
%define LAPIC_ICR_LO    0x300
%define LAPIC_ICR_HI    0x310
%define MSR_APIC_BASE   0x1B
%define MSR_X2APIC_ID   0x802
%define MSR_X2APIC_SVR  0x80F
%define MSR_X2APIC_ESR  0x828
%define MSR_X2APIC_ICR  0x830
%define MSR_GS_BASE     0xC0000101
%define MSR_EFER        0xC0000080

; --- network card driver record (nic.asm), as aarch64/.../bm.inc ---
%define NICD_PROBE      0
%define NICD_TX         8
%define NICD_RX         16
%define NICD_MAC        24
%define NICD_NAME       32
%define NICD_RETRY      40              ; or 0
%define NICD_JSON       48              ; or 0
%define NICD_SIZE       56
; counters of the network stack (g_net_stat, nic.asm), 8 bytes each; the
; ARM numbering and meaning
%define NS_SEND_REFUSED 0
%define NS_IP_SUM       1
%define NS_TCP_SUM      2
%define NS_TCP_ACCEPT   3
%define NS_TCP_FULL     4
%define NS_TCP_NOCONN   5
%define NS_TCP_SYN      6
%define NS_TCP_SYN_AGAIN 7
%define NS_TCP_SYNACK_AGAIN 8
%define NS_TCP_RESENT   9
%define NS_TCP_GIVEN_UP 10
%define NS_TCP_RST_IN   11
%define NS_TCP_RST_STRAY 12
%define NS_TCP_REUSED   13
%define NS_TCP_SYN_OPEN 14
%define NS_TCP_EVICTED  15
%define NS_POLL_GAP_MS  16
%define NS_POLL_GAPS    17
%define NS_RX_BURST     18
%define NS_TCP_COOKIE_SENT 19
%define NS_TCP_COOKIE_OK 20
%define NS_TCP_COOKIE_WAIT 21
%define NS_TCP_PEER_FULL 22             ; SYNs (and cookie ACKs) dropped: the peer holds its share (the TCP per-peer cap)
%define NS_COUNT        23
; NSTAT n: count one
%macro  NSTAT 1
    inc     qword [rel g_net_stat + 8 * %1]
%endmacro
%define NIC_MTU_BUF     2048            ; buffer size for one frame

; --- TCP connection record (tcp.asm); T_APP.. belongs to the application ---
%define T_STATE         0               ; TS_* (32 bits)
%define T_FLAGS         4               ; TF_* (32 bits)
%define T_PEER_IP       8
%define T_PEER_PORT     12              ; network byte order
%define T_LOCAL_PORT    14
%define T_MAC           16              ; peer's (or the router's) Ethernet address
%define T_SND_UNA       24              ; oldest unacknowledged sequence number
%define T_SENT          28              ; bytes of T_TX already sent
%define T_RCV_NXT       32
%define T_SND_WND       36
%define T_MSS           40
%define T_BACKOFF       44
%define T_RTO_AT        48              ; retransmission deadline (ns), 0 = none
%define T_SEEN_AT       56              ; last segment from the peer (ns)
%define T_RX            64              ; received bytes, T_RX_LEN of them
%define T_RX_LEN        72
%define T_TX            80              ; bytes from T_SND_UNA on, T_TX_LEN of them
%define T_TX_LEN        88
%define T_APP           96              ; 16 bytes for the application
%define T_STALL_NS      112             ; time tcp_send_all has waited for this peer's window
%define T_CLOSED_AT     120             ; when the application closed it (ns), 0 = not yet
%define T_SIZE          128
%define TS_FREE         0
%define TS_SYN_RCVD     1
%define TS_OPEN         2
%define TF_FIN_RCVD     1               ; peer closed its side
%define TF_FIN_QUEUED   2               ; close after the queued data
%define TF_FIN_SENT     4
%define TF_ACK_NOW      8
%define TF_DEAD         16              ; reset or timed out
%define TF_APP_DONE     32              ; application let go of it
%define TF_FIN_ACKED    64
%define TCP_MAX_CONN    32              ; as on ARM: 36 MiB of buffers
%ifndef TCP_PEER_MAX                    ; the TCP per-peer cap's default size, as on
%define TCP_PEER_MAX    16              ; ARM (nasm -DTCP_PEER_MAX=N)
%endif
%define TCP_RX_SIZE     1114112         ; one request: a 1 MiB GENERATE frame's text and the JSON around it
%define TCP_TX_SIZE     65536
