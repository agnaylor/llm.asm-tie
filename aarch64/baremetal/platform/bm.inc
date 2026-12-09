// ============================================================================
// bm.inc -- shared definitions of the bare-metal platform (aarch64/baremetal/)
// ============================================================================

.macro  ADRL reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// load / store a 64-bit (x) or 32-bit (w) global; \tmp is a scratch x register
.macro  LDG reg, sym, tmp=x16
        adrp    \tmp, \sym
        ldr     \reg, [\tmp, :lo12:\sym]
.endm
.macro  STG reg, sym, tmp=x16
        adrp    \tmp, \sym
        str     \reg, [\tmp, :lo12:\sym]
.endm

// function prologue / epilogue saving x19..x28 (96 bytes) plus \extra locals
.macro  ENTER extra=0
        stp     x29, x30, [sp, #-(96 + \extra)]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
.endm
.macro  LEAVE extra=0
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #(96 + \extra)
        ret
.endm

// print a literal on the console (after ExitBootServices)
.macro  KPUTS text
        .pushsection .rodata
.Lkputs\@:
        .asciz  "\text"
        .popsection
        adrp    x0, .Lkputs\@
        add     x0, x0, :lo12:.Lkputs\@
        bl      kputs
.endm

// --- Linux errno values returned by the syscall layer ---
.equ    ENOENT,         2
.equ    EBADF,          9
.equ    EAGAIN,         11
.equ    ENOMEM,         12
.equ    EINVAL,         22
.equ    EROFS,          30
.equ    ENOSYS,         38

// --- exception frame on the per-CPU kernel stack ---
.equ    FR_X0,          0               // x0..x30 at 8 * n
.equ    FR_ELR,         248
.equ    FR_SPSR,        256
.equ    FR_SP,          264             // thread stack pointer (SP_EL0)
.equ    FR_SIZE,        272

// --- per-CPU record (g_cpus, CPU_SIZE bytes each) ---
.equ    CPU_MPIDR,      0
.equ    CPU_STATE,      8               // CPU_OFF / CPU_RUN / CPU_PARKED / CPU_DEAD
.equ    CPU_KSTACK,     16              // top of the kernel stack
.equ    CPU_SEQ,        24              // bumped when a new function is placed in CPU_FN
.equ    CPU_INDEX,      32
.equ    CPU_FN,         40              // function to run, and its argument
.equ    CPU_ARG,        48
.equ    CPU_ESTACK,     56              // top of the stack a fatal exception moves to, or 0
.equ    CPU_SIZE,       128
.equ    CPU_OFF,        0
.equ    CPU_RUN,        1
.equ    CPU_PARKED,     2
.equ    CPU_DEAD,       3
.equ    MAX_CPUS,       64
.equ    KSTACK_SIZE,    16384
.equ    MAIN_STACK_SIZE, 0x80000
.equ    ESTACK_SIZE,    8192
// stack arena (mmu.s): room per core for its kernel stack, its exception
// stack and one engine thread stack, each with a guard page; plus the main
// stack and the engine's own stacks
.equ    STACK_ARENA_PER_CPU, 0x60000
.equ    STACK_ARENA_FIXED, 0x200000

// --- configuration (LLM.CFG), g_cfg: pointers to NUL-terminated values or 0 ---
.equ    CFG_MODE,       0
.equ    CFG_MODEL,      8
.equ    CFG_THREADS,    16
.equ    CFG_CTX,        24
.equ    CFG_PORT,       32
.equ    CFG_TOKEN,      40
.equ    CFG_NAME,       48
.equ    CFG_PROMPT,     56              // console mode: run this prompt once, then exit
.equ    CFG_ENGINE,     64              // free-form option string handed to engine_init
.equ    CFG_ONEXIT,     72
.equ    CFG_IP,         80
.equ    CFG_GW,         88
.equ    CFG_MAXTOK,     96
.equ    CFG_TRACE,      104             // 1: print every step of device bring-up
.equ    CFG_UART,       112             // console override, see console.s
.equ    CFG_POWER,      120             // stop signal source, see power.s
.equ    CFG_STOP_MS,    128             // grace for a request in flight at a stop
.equ    CFG_SLEEP,      136             // sleep_button=off|reboot|ignore
.equ    CFG_GVNIC,      144             // gVNIC queue format, see gvnic.s
.equ    CFG_METADATA,   152             // auto|off|aws|azure|gcp, see metadata.s
.equ    CFG_MD_ADDR,    160             // metadata service address (tests)
.equ    CFG_SLOTS,      168             // requests the engine runs at once (api.s)
.equ    CFG_QUEUE,      176             // requests that may wait for a slot (api.s)
.equ    CFG_UNPROT,     184             // allow_unprotected_memory=1: serve without memory protection
.equ    CFG_PEERS,      192             // tcp_peer_conns=N: the TCP per-peer cap (tcp.s)
.equ    CFG_TCP_OFF,    200             // allow_unprotected_tcp=1: no TCP per-peer cap
.ifdef BM_SELFTEST
.equ    CFG_SELFTEST,   208             // test image only: selftest.s
.equ    CFG_COUNT,      27
.else
.equ    CFG_COUNT,      26
.endif
.equ    CFG_BUF_SIZE,   4096

// --- boot milestones (boot.s): milliseconds since entry ---
.equ    BOOT_MODEL,     0               // payload file read
.equ    BOOT_EBS,       1               // ExitBootServices returned
.equ    BOOT_PLATFORM,  2               // console, page tables, cores found
.equ    BOOT_ENGINE,    3               // engine_init returned (model prepared, threads started)
.equ    BOOT_NIC,       4               // network card started
.equ    BOOT_DHCP,      5               // address configured
.equ    BOOT_LISTEN,    6               // HTTP server listening
.equ    BOOT_FIRST_REQ, 7               // first chat request read
.equ    BOOT_FIRST_TOKEN, 8             // its first output
.equ    BOOT_FIRST_DONE, 9              // its answer sent
.equ    BOOT_COUNT,     10
.equ    MEM_PT,         0               // allocated after the page tables were built
.equ    MEM_ENGINE0,    1               // before / after engine_init
.equ    MEM_ENGINE1,    2
.equ    MEM_COUNT,      3
// the load step (efi.s), g_load: 8 bytes each
.equ    LOAD_FILE,      0               // bytes of the payload file
.equ    LOAD_READ,      8               // bytes read from it
.equ    LOAD_TICKS,     16              // timer ticks inside the firmware's read calls
.equ    LOAD_MEM,       24              // bytes the engine's load step allocated and kept
.equ    LOAD_FAILED,    32              // engine_load returned an error
.equ    LOAD_SIZE,      40

// --- UART kinds (g_uart_type) ---
.equ    UART_NONE,      0
.equ    UART_PL011,     1
.equ    UART_8250_8,    2               // 16550, byte registers
.equ    UART_8250_32,   3               // 16550, 32-bit registers (stride 4)

// --- engine interface (docs/BAREMETAL.md) ---
// struct plat_env, argument of engine_load and engine_init
.equ    ENV_PAYLOAD,    0               // payload file in memory (0, 0 after engine_load took the file)
.equ    ENV_PAYLOAD_LEN, 8
.equ    ENV_NAME,       16              // its file name
.equ    ENV_THREADS,    24              // 0 = engine default
.equ    ENV_CTX,        32              // 0 = engine default
.equ    ENV_OPTIONS,    40              // LLM.CFG engine= string, or 0
.equ    ENV_FILE_SIZE,  48              // bytes of the payload file (0: absent)
// the next three may be called during engine_load only
.equ    ENV_READ,       56              // read(offset, length, dst) -> 0, or nonzero
.equ    ENV_ALLOC,      64              // alloc(bytes, flags) -> memory kept for good (contents undefined), or 0
.equ    ENV_FREE,       72              // free(block, bytes): give an alloc back
.equ    ENV_ERRMSG,     80              // out, engine_load: one line of text for a negative result, or 0
.equ    ENV_SLOTS,      88              // slots= (requests at once), 0 = engine default
.equ    ENV_SIZE,       96
// engine_load results
.equ    LOAD_DONE,      0               // the engine has what it needs of the file
.equ    LOAD_WHOLE,     1               // the engine wants the whole file in memory (ENV_PAYLOAD)
// struct engine_info, filled by engine_info
.equ    EI_NAME,        0               // model id, NUL-terminated
.equ    EI_CTX,         8
.equ    EI_MAX_TOKENS,  16              // largest completion
.equ    EI_THREADS,     24
.equ    EI_SLOTS,       32              // requests engine_start can run at once (1..16)
.equ    EI_SIZE,        40
// struct gen_req, argument of engine_generate and engine_start
.equ    GR_NMSG,        0
.equ    GR_MSGS,        8               // -> MSG_SIZE bytes each
.equ    GR_MAX_TOKENS,  16
.equ    GR_TEMP,        24              // float32
.equ    GR_TOP_P,       28              // float32
.equ    GR_SEED,        32
.equ    GR_FLAGS,       40              // GRF_*
.equ    GR_EMIT,        48              // emit(ctx, bytes, n) -> nonzero: stop
.equ    GR_POLL,        56              // poll(ctx) -> nonzero: cancel; may be 0
.equ    GR_CTX,         64
.equ    GR_STOP,        72              // out: GS_*
.equ    GR_NPROMPT,     80              // out: prompt tokens
.equ    GR_NGEN,        88              // out: completion tokens
.equ    GR_PREFILL_NS,  96
.equ    GR_DECODE_NS,   104
.equ    GR_ERRMSG,      112             // out: text for status 1, or 0
.equ    GR_DONE,        120             // out, engine_start: u32 1 once the request has ended
.equ    GR_STATUS,      124             // out, engine_start: u32 GEN_* (or -1: the engine is gone)
.equ    GR_GKIND,       128             // u32 structured output: 0 none, 1 any JSON object, 2 a JSON Schema
.equ    GR_SCHEMA_LEN,  132             // u32 its length
.equ    GR_SCHEMA,      136             // the schema text (kind 2)
.equ    GR_SIZE,        144
.equ    GRF_THINK,      1
.equ    MSG_ROLE,       0               // ROLE_*
.equ    MSG_TEXT,       8
.equ    MSG_LEN,        16
.equ    MSG_SIZE,       24
.equ    ROLE_SYSTEM,    0
.equ    ROLE_USER,      1
.equ    ROLE_ASSISTANT, 2
.equ    GS_STOP,        1               // natural end
.equ    GS_LENGTH,      2               // max_tokens or context full
.equ    GS_CANCELLED,   3
// engine_generate status
.equ    GEN_OK,         0
.equ    GEN_BAD_REQUEST, 1
.equ    GEN_TOO_LONG,   2
.equ    START_AGAIN,    3               // engine_start: not now, call again after engine_step
.equ    GEN_BAD_SCHEMA, 4               // the schema of GR_GKIND 2 is refused (GR_ERRMSG says why)
.equ    MAX_SLOTS,      16
.equ    BM_DEF_SLOTS,   4               // slots= absent (DEF_SLOTS of the engines)
.equ    MEM_PER_SLOT,   0x900000        // 2 answer buffers of api.s (OUT_SIZE + CONTENT_SIZE)
.equ    MEM_SPARE,      0x4000000       // kept from the engine besides: rings, a margin

// --- NIC driver record (nic.s) ---
.equ    NICD_PROBE,     0
.equ    NICD_TX,        8
.equ    NICD_RX,        16
.equ    NICD_MAC,       24
.equ    NICD_NAME,      32
.equ    NICD_RETRY,     40              // or 0
.equ    NICD_JSON,      48              // or 0: appends the driver's own counters
.equ    NICD_SIZE,      56
// counters of the network stack (g_net_stat, nic.s), 8 bytes each
.equ    NS_SEND_REFUSED, 0              // the card took no frame
.equ    NS_IP_SUM,      1               // IPv4 header checksum wrong
.equ    NS_TCP_SUM,     2               // TCP checksum wrong
.equ    NS_TCP_ACCEPT,  3               // connections accepted
.equ    NS_TCP_FULL,    4               // SYN with every connection record in use
.equ    NS_TCP_NOCONN,  5               // segments for no connection (answered with RST)
.equ    NS_TCP_SYN,     6               // SYNs for the listening port, repeats included
.equ    NS_TCP_SYN_AGAIN, 7             // the SYN of a connection still in its handshake, again
.equ    NS_TCP_SYNACK_AGAIN, 8          // SYN-ACKs sent again by the timer
.equ    NS_TCP_RESENT,  9               // retransmission timeouts on open connections
.equ    NS_TCP_GIVEN_UP, 10             // connections ended by a timer (handshake, close, retries)
.equ    NS_TCP_RST_IN,  11              // resets from peers, in sequence
.equ    NS_TCP_RST_STRAY, 12            // resets out of sequence (ignored)
.equ    NS_TCP_REUSED,  13              // SYN took over the record of the same peer's old connection
.equ    NS_TCP_SYN_OPEN, 14             // SYN on a connection in use (answered with its ACK)
.equ    NS_TCP_EVICTED, 15              // records taken from a handshake or a lingering close for a new SYN
.equ    NS_POLL_GAP_MS, 16              // longest time between two looks at the card (ms)
.equ    NS_POLL_GAPS,   17              // times that was a second or more
.equ    NS_RX_BURST,    18              // most frames found waiting at one look (32 = the limit)
.equ    NS_TCP_COOKIE_SENT, 19          // SYNs answered with a SYN cookie (every record in use)
.equ    NS_TCP_COOKIE_OK, 20            // connections opened by a cookie coming back
.equ    NS_TCP_COOKIE_WAIT, 21          // cookie peers' segments dropped without RST (no record free,
                                        // or not the first one); the client sends them again
.equ    NS_TCP_PEER_FULL, 22            // SYNs (and cookie ACKs) dropped: the peer holds its share (the TCP per-peer cap)
.equ    NS_COUNT,       23
// NSTAT n: count one. Clobbers x16, x17.
.macro  NSTAT n
        adrp    x16, g_net_stat + 8 * \n
        ldr     x17, [x16, :lo12:g_net_stat + 8 * \n]
        add     x17, x17, #1
        str     x17, [x16, :lo12:g_net_stat + 8 * \n]
.endm
.equ    NIC_MTU_BUF,    2048            // buffer size for one frame

// --- TCP connection record (tcp.s); T_APP.. belongs to the application ---
.equ    T_STATE,        0               // TS_*
.equ    T_FLAGS,        4               // TF_*
.equ    T_PEER_IP,      8
.equ    T_PEER_PORT,    12              // network byte order
.equ    T_LOCAL_PORT,   14
.equ    T_MAC,          16              // peer's (or the router's) Ethernet address
.equ    T_SND_UNA,      24              // oldest unacknowledged sequence number
.equ    T_SENT,         28              // bytes of T_TX already sent
.equ    T_RCV_NXT,      32
.equ    T_SND_WND,      36
.equ    T_MSS,          40
.equ    T_BACKOFF,      44
.equ    T_RTO_AT,       48              // retransmission deadline (ns), 0 = none
.equ    T_SEEN_AT,      56              // last segment from the peer (ns)
.equ    T_RX,           64              // received bytes, T_RX_LEN of them
.equ    T_RX_LEN,       72
.equ    T_TX,           80              // bytes from T_SND_UNA on, T_TX_LEN of them
.equ    T_TX_LEN,       88
.equ    T_APP,          96              // 16 bytes for the application
.equ    T_STALL_NS,     112             // time tcp_send_all has waited for this peer's window
.equ    T_CLOSED_AT,    120             // when the application closed it (ns), 0 = not yet
.equ    T_SIZE,         128
.equ    TS_FREE,        0
.equ    TS_SYN_RCVD,    1
.equ    TS_OPEN,        2
.equ    TF_FIN_RCVD,    1               // peer closed its side
.equ    TF_FIN_QUEUED,  2               // close after the queued data
.equ    TF_FIN_SENT,    4
.equ    TF_ACK_NOW,     8
.equ    TF_DEAD,        16              // reset or timed out
.equ    TF_APP_DONE,    32              // application let go of it
.equ    TF_FIN_ACKED,   64
// 32 records of 1.1 MiB (TCP_RX_SIZE + TCP_TX_SIZE): 36 MiB. Requests are
// answered one at a time; the rest wait in their records, so this is how many
// clients may be connected and waiting (a load balancer's connections, the
// power event's waiters) before a SYN is answered with a cookie instead
.equ    TCP_MAX_CONN,   32
// the TCP per-peer cap: at most this many records per peer address
// (handshakes and connections the application holds), so one host cannot
// take them all. The default of TIE_TCP_PEER_CONNS / tcp_peer_conns= (1 to
// TCP_MAX_CONN); a build may set it (--defsym TCP_PEER_MAX=N)
.ifndef TCP_PEER_MAX
.equ    TCP_PEER_MAX,   16
.endif
.equ    TCP_RX_SIZE,    1114112         // one request: a 1 MiB GENERATE frame's text and the JSON around it
.equ    TCP_TX_SIZE,    65536
