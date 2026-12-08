# Bare-metal UEFI image (x86-64)

`x86/baremetal/` builds `BOOTX64.EFI`: the x86-64 counterpart of the ARM64
image of [BAREMETAL.md](BAREMETAL.md), a UEFI application that is to boot an
x86 VM on AWS, Azure and Google Cloud straight into the inference server,
with no operating system under it. nasm only, the style of `shared/`.

Where it stands: **phases 1 to 6 and 8 of the plan below are built, and
the virtio-net half of 7**; 1 to 5 run under QEMU (q35, OVMF, TCG), 6 on
AWS and 8 on Azure: UEFI entry and exit, its own page tables, the
serial console, ACPI, every core started into a parallel-for pool, a
calibrated clock, the model-free `echo` engine answering on the serial
console (phase 1); PCI, a virtio-net card, and ARP, IPv4, ICMP echo, UDP and
DHCP, so the image takes an address and answers pings (phase 2); TCP, the
HTTP server and the chat completions API, so the image answers
`/v1/chat/completions` with the echo engine and passes the ARM image's
HTTP, TCP and hostile-peer test rigs (phase 3); the inference engine of
`01-qwen3-inference/` and `shared/`, its Linux objects unchanged, run as a
guest through a system call layer, with the same output as the Linux binary
on the console and over HTTP (phase 4); the ACPI fixed power button as the
stop signal and the bearer token from the AWS, Azure and Google metadata
services (phase 5); the ENA card of AWS Nitro x86 instances, so the image
boots a c7i or c7a instance into the inference server with a real model
(phase 6); VMBus, the synthetic network card and the shutdown channel of
Hyper-V, so the image boots an Azure generation 2 x86 VM into the inference
server (phase 8); virtio-net's legacy transport and PCI configuration
through ports 0xCF8 / 0xCFC, for Google Cloud's x86 machine types that
predate gVNIC, so the image boots an N2 instance into the inference server
(the first half of phase 7; no gVNIC driver yet). What was checked:
[Verified under QEMU](#verified-under-qemu),
[Phase 6](#phase-6-ena-on-aws-nitro-x86), [Phase 8](#phase-8-hyper-v-azure)
and [Phase 7](#phase-7-first-half-virtio-net-on-google-clouds-older-x86-machine-types).

    platform/   model-agnostic: UEFI entry and file reading, page tables,
                memory, serial console, ACPI, cores (INIT-SIPI) and a
                parallel-for pool, clock, power-off, console prompt loop,
                PCI (ECAM, or ports 0xCF8 / 0xCFC), network card
                interface, ENA, virtio-net (modern and legacy) and netvsc
                drivers, VMBus and Hyper-V's shutdown channel,
                ARP / IPv4 / ICMP / UDP / DHCP, TCP, HTTP server,
                chat completions API, the stop signal (ACPI fixed power
                button), the metadata token client
    engine/     what answers a request; one engine is linked in
                  echo.asm       no model; platform test
                  asmllm.asm     the asm-llm engine in worker mode, run
                  linux_abi.asm  as a Linux guest (system call layer)
    tests/      boot_test.py: QEMU boots checked on the serial console
                (the HTTP, TCP and hostile-peer rigs are the ARM ones in
                aarch64/baremetal/tests, run with --arch x86)

The split, the engine interface (`engine_load` / `engine_init` /
`engine_info` / `engine_generate`, the `ENV_*`, `EI_*`, `GR_*`, `MSG_*`
offsets) and the platform services (`plat_alloc`, `plat_clock_ns`,
`plat_parallel_for`, `plat_cpu_start`, `kputs`, ...) are those of the ARM
image, in the System V calling convention, so an engine written for one
platform is the same program on the other.

## Build and boot under QEMU

Needs `nasm`, x86-64 binutils (`ld`, `objcopy`; on an aarch64 host
`X86_LD=x86_64-linux-gnu-ld X86_OBJCOPY=x86_64-linux-gnu-objcopy`),
`qemu-system-x86`, `ovmf`, `mtools`, `dosfstools`, `gdisk`.

    make baremetal-x86                       # build/x86/bm/echo/BOOTX64.EFI (about 48 KB)
    make baremetal-x86 BMX_ENGINE=asmllm     # build/x86/bm/asmllm/BOOTX64.EFI (about 140 KB)
    make baremetal-image-x86 [BMX_CFG=file]  # .../disk.img: GPT, one FAT32 ESP
    make baremetal-run-x86 [BM_SMP=4 BM_RAM=2G]   # q35 + OVMF, serial on stdio
    make test-baremetal-boot-x86             # x86/baremetal/tests/boot_test.py
    make test-baremetal-echo-x86             # bm_test.py echo --arch x86
    make test-baremetal-tcp-x86              # tcp_test.py --arch x86
    make test-baremetal-sec-x86              # sec_test.py --arch x86
    make test-baremetal-console-x86          # bm_test.py console --arch x86, against build/asm-llm
    make test-baremetal-server-x86           # bm_test.py server --arch x86, against server/ + build/asm-llm
    make test-baremetal-models-x86           # Q4_K and Q4_0 models, console
    make test-ena-x86                        # ENA driver against a device model (no QEMU)

The disk image is the ARM one (`aarch64/baremetal/mkimage.sh`, with
`BOOT_NAME=BOOTX64.EFI`): `\EFI\BOOT\BOOTX64.EFI`, `\LLM.CFG`, the model file.
`LLM.CFG` is read by the same parser with the same keys
([BAREMETAL.md](BAREMETAL.md#llmcfg)); the ones that act so far are
`mode`, `model`, `threads`, `ctx`, `name`, `prompt`, `max_tokens`, `engine`,
`onexit`, `trace`, `uart`, `ip`, `gw`, `port`, `token`, `stop_ms`,
`sleep_button`, `metadata`, `metadata_addr`, `power` (here `off` or
`pm1:HEXPORT` instead of ARM's GED / PL061 addresses), plus two
of this platform:

| key | default | |
|---|---|---|
| `clock` | `auto` | where the TSC frequency comes from: `cpuid`, `hv`, `hpet`, `pmtimer`, `pit` or `stall` ([Clock](#clock-clockasm)) |
| `x2apic` | | `1`: switch the local APIC to x2APIC mode before the other cores start (to test that path on a machine whose firmware leaves xAPIC on) |
| `uart` | SPCR, else COM1 | `io:HEX` (I/O port), `8250:HEX` (MMIO byte registers), `8250w:HEX` (MMIO 32-bit registers) |

`mode=server` (the default) brings the network card up (DHCP, or `ip=` /
`gw=`), settles the bearer token (the cloud's metadata service, then
`token=`), then serves HTTP on `port=` (8080). A stop comes from the power
button, `POST /v1/internal/poweroff` or `/reboot` (with a token), or Ctrl-D
on the serial console; the server finishes what is in flight and powers off
or resets. Without a card it prints the boot summary and falls
back to the console prompt, as the ARM image does.

What a boot prints (QEMU 8.2 TCG, OVMF 2024.02, `-smp 4 -m 2G`, `trace=1`,
one line typed at the prompt, then Ctrl-D; emulated time means nothing):

    llm.asm bare metal (UEFI, x86-64)
    loading MODEL.BIN: not found
    firmware network protocols present: SNP no, TCP4 no
    acpi: RSDP 0x7fb7e014, MADT cpus 4, HPET 0xfed00000, PM timer port 0x608, MCFG ecam 0xe0000000
    leaving boot services
    mmu: identity map of 4096 MiB in 2 MiB pages, 24576 bytes of page tables
    clock: TSC 2101046 kHz from hpet (CPUID does not say invariant); sources kHz: hpet 2101046 pmtimer 4382906 pit 2100076 stall 3050470
    cpu: local APIC xAPIC at 00000000fee00000, boot core id 0
    cpu: 4 of 4 cores started in 108082 us
    platform: x86-64, 4 cpus, 2004 MiB free, payload 0 bytes, loaded 0 bytes
    echo: pool check passed, 4 of 4 cores took part
    engine: echo, context 262144, threads 4
    no network: serial console (no network card driver in this image yet)
    boot ms since entry: exit_boot_services 84 platform_up 1375 engine_ready 1691
    model read: 0 of 0 bytes in 0 ms
    memory bytes: payload 0, loaded 0, page tables 24576, engine 262144, in use besides payload and loaded 745472, free 2100764672
    one prompt per line, Ctrl-D to stop
    > hello, bare metal x86
    HELLO, BARE METAL X86
    [done status=0 stop=1 prompt=21 completion=2]
    >
    [exit 0]

The first five lines go through the firmware's console (OVMF copies it to
the serial port), the rest through the image's own UART driver. The
`pmtimer` figure of this run is the emulator, not the image: see
[Clock](#clock-clockasm).

## Phase 1: what is built

### UEFI entry and exit (`efi.asm`)

The sequence of the ARM `efi.s`, in the UEFI (Microsoft) calling convention:

1. Apply the image's own `R_X86_64_RELATIVE` relocations. The image is
   linked as a PIE at address 0 and flattened with `objcopy -O binary`, so
   file offsets are RVAs; the code is RIP-relative, and the relocations are
   the pointer tables in data.
2. Open the boot volume (Loaded Image, Simple File System), read `\LLM.CFG`.
3. The ACPI RSDP from the configuration tables (ACPI 2.0 GUID, else 1.0);
   the cores counted from the MADT (for `plat_ncpus` in the load step).
4. The payload file: `engine_load` with `ENV_READ` / `ENV_ALLOC` /
   `ENV_FREE` as on ARM; `LOAD_WHOLE` reads the file into one allocation.
5. One page below 1 MiB from the firmware (`AllocatePages`, max address
   0x9F000) for the other cores' start sequence; the TSC counted over the
   firmware's `Stall(20 ms)`; the wall clock from `GetTime`; a line of what
   the ACPI tables hold (MADT, HPET, PM timer, SPCR, MCFG).
6. `GetMemoryMap` and `ExitBootServices` (once more on a stale key), then
   `kernel_main`.

The PE32+ header is written in the linker script (`platform/link.ld`), not
in an assembly file as on ARM: x86-64 `ld` refuses, in a PIE, the 32-bit
absolute relocations the header's fields would need, while the script's
data statements take the layout's values directly. The header carries one
empty base relocation block, as upstream's `uefi_loader.asm` does, so the
firmware treats the image as relocatable.

### Descriptor tables, register state, power (`kernel.asm`)

- A GDT of its own (0x08 64-bit code, 0x10 data, the same selectors as the
  start sequence) and an IDT whose 32 exception vectors print the vector,
  error code, CR2, RIP (and RIP as an image offset), RSP, RFLAGS and the core,
  then stop the machine (`[exit 70]`). Interrupts stay off for good (IF = 0);
  everything is polled, as on ARM. No TSS: a double fault on a blown stack
  is a reset, not a message.
- Per core (`cpu_regs_init`): CR0.EM off, MP and NE on; CR4 OSFXSR,
  OSXMMEXCPT, OSXSAVE; XCR0 = x87 | SSE | AVX, plus the three AVX-512 state
  components when CPUID has AVX-512F, masked by what CPUID leaf 0xD
  supports; MXCSR 0x1F80; the PAT at its power-on value (WB, WT, UC-, UC).
- Power-off: the firmware's `ResetSystem(EfiResetShutdown)` (runtime
  services stay reachable through the identity map), then ACPI S5 (the
  FADT's PM1a control port and `SLP_TYPa` from the DSDT's `\_S5` package,
  found by a byte scan like `power.s`'s). Reboot: `ResetSystem(EfiResetCold)`,
  port 0xCF9, then a triple fault. `onexit=` as on ARM.

### Memory and page tables (`kernel.asm`, `mmu.asm`)

- The allocator is the ARM one: bump allocation from
  `EfiConventionalMemory` regions of at least 1 MiB, zeroed, 4 KiB aligned
  (2 MiB from 2 MiB up), address 0 never handed out; `plat_free` gives back
  only the latest block. `plat_alloc_low` takes from below 4 GiB.
- The identity map: 4-level paging, 2 MiB pages, from 0 to the end of the
  highest RAM or MMIO range in the memory map (at least 4 GiB, rounded up to
  1 GiB). Reserved ranges do not count: under QEMU q35 the map has a
  reserved range that ends at 1 TiB, which cost 4 MiB of tables for nothing
  before that rule. A 2 MiB page that
  overlaps RAM in the map is write-back, every other one uncacheable (PCD,
  PWT); the firmware's MTRRs are left alone, so their UC ranges hold as well.
  The tables come from below 4 GiB because the start sequence loads CR3 in
  32-bit mode; without memory for them the firmware's tables would stay,
  and the image refuses to serve unless allowed
  ([BAREMETAL.md](BAREMETAL.md#memory-protection)).
- Device memory above that end (64-bit PCI BARs the map does not list) is
  mapped on request: `plat_map_mmio(address, bytes)` gives every 1 GiB slot
  the range touches that the map lacks a page directory of uncacheable
  2 MiB pages (and a PDPT past 512 GiB), then reloads CR3. OVMF places
  virtio-net's 64-bit BAR at 0xC0_0000_0000 (768 GiB) under q35, so the
  phase 2 boots go through it. Not done: a write-combining kind for ENA's
  LLQ (phase 6).
- Memory protection, as on ARM ([BAREMETAL.md](BAREMETAL.md#memory-protection)):
  with `EFER.NXE` every 2 MiB page is no-execute, and the image is mapped in
  4 KiB pages by its parts (code read/execute, constants read-only, data
  read/write); `CR0.WP` makes read-only pages hold for ring 0. Stacks come
  from the same kind of arena, with a page below each that is not present.
  Every exception vector switches to the core's exception stack (IST 1 of
  a TSS per core, `tables_init`), so a stack overflow is reported. Two
  places are executable outside the code, briefly: the other cores' start
  page while they start (read/execute; its GDT's accessed bits are set in
  advance so the CPU need not write them), and the firmware's runtime code,
  made executable by `plat_exit` just before it calls `ResetSystem`.
  Another core's TLB is not shot down (no interrupts); a core drops stale
  entries when it starts its next job. A CPU without NX (CPUID
  0x80000001 EDX bit 20) leaves data executable: the image then refuses to
  serve, as without page tables, unless `TIE_ALLOW_UNPROTECTED_MEMORY=1` or
  `allow_unprotected_memory=1` allows it (`/readyz`: `ready; no memory protection: no NX`).
  `make test-baremetal-wx-x86` runs the ARM cases: page faults with the
  expected error codes, and the refusal cases, plus `selftest=no_nx` and
  `-cpu max,-nx`.
- The network stack's secret (`siphash.asm`, as `siphash.s` on ARM) comes
  from `RDSEED`, else `RDRAND`, else from TSC jitter and boot data; `make
  test-baremetal-net-x86` checks SipHash and the ISNs as on ARM, the
  fallback on QEMU's SandyBridge model (neither instruction).

### Serial console (`console.asm`)

A 16550: `uart=` if given, else the ACPI SPCR (interface types 0 and 1, in
I/O or memory space), else COM1 at I/O port 0x3F8: what QEMU gives a guest,
and, from memory (not run here), what EC2 x86, Azure and Google Cloud give
as ttyS0. Set to 115200 8N1, FIFOs
on, no interrupts. A port that never drains is given up after a bounded
wait. Same `kputs` / `kwrite` / `kputu` / `kputx` / `con_readline` as ARM.

### ACPI, MADT and the other cores (`smp.asm`)

- Cores: MADT local APIC (type 0) and local x2APIC (type 9) entries with
  the enabled flag, de-duplicated, at most 64 (`MAX_CPUS`). The boot core's
  id comes from CPUID (leaf 0xB, else leaf 1), so the count is known before
  `ExitBootServices`.
- The local APIC in whichever mode the firmware left it: xAPIC through MMIO
  (base from `IA32_APIC_BASE`) or x2APIC through MSRs (ICR 0x830, 32-bit
  destination). `x2apic=1` switches to x2APIC if CPUID has it.
- Start: all cores at once, at boot. The start sequence is copied to the
  page the firmware gave; INIT to every core, 10 ms, a start-up IPI with
  that page's vector, 200 us, a second start-up IPI to the cores not yet
  seen, then up to 200 ms for every core to check in. A core that never
  does is marked dead (compare-and-swap on its state, so a late core and the
  boot core cannot both have it) and the rest run without it.
- The start sequence (16 -> 32 -> 64-bit) has the shape of upstream's
  `02-baremetal-os/smp.asm` trampoline with three changes: it runs from any
  page below 1 MiB (linear addresses computed from CS; upstream used a fixed
  0x8000, which UEFI may own), it clears CR0.CD / NW (INIT leaves caches
  off; upstream's sequence kept them), and the 64-bit entry finds the core's
  record by its APIC id with no stack, then takes the kernel stack and GS
  base of that record.
- A started core parks spinning on its sequence word with PAUSE, the
  counterpart of WFE on ARM (no MONITOR / MWAIT: hypervisors seldom offer
  it). `plat_cpu_start`, `plat_cpu_park`, the events and
  `plat_parallel_for` (generation-tagged job word, claims by
  compare-and-swap) are the ARM logic instruction for instruction.

What upstream's x86 OS gives, and what was taken: the INIT-SIPI-SIPI order
and delays, the trampoline's shape and GDT, the AVX enable sequence, COM1
at 0x3F8 and PIT channel 2 as a timer. Not taken: its Multiboot 1 entry and
fixed 16 GiB map (UEFI gives a memory map and its own long mode), its
matmul-specific spin barrier (this pool is generic), its 8-bit APIC ids and
xAPIC-only IPIs, its VGA / PS/2 / framebuffer console.

### Clock (`clock.asm`)

The TSC, taken to be invariant and the same on every core (what the clouds'
hypervisors give; the boot line says when CPUID does not promise
invariance). Its frequency, first source that answers (`clock=` picks one):

| source | how |
|---|---|
| `cpuid` | CPUID leaf 0x15: crystal Hz times the TSC / crystal ratio, when the crystal frequency is filled in (Intel since Skylake, bare metal; VMs mostly leave it 0) |
| `hv` | CPUID leaf 0x40000010 (TSC kHz; VMware's interface, which KVM and QEMU can offer), or the Hyper-V TSC frequency MSR 0x40000022 when Hyper-V's leaf 0x40000003 allows it |
| `hpet` | measured against the HPET main counter (ACPI HPET table) |
| `pmtimer` | measured against the ACPI PM timer (FADT; 3.579545 MHz, 24 or 32 bits; skipped on hardware-reduced ACPI) |
| `pit` | measured against PIT channel 2 (1.193182 MHz, 16 bits) |
| `stall` | measured by `efi.asm` against the firmware's `Stall(20 ms)` |

A measurement counts the TSC from an edge of the reference over 10 ms of
it, three times, and keeps the median. A run in which two reads of the
reference were more than a quarter of the run apart is not counted and
taken again (up to eight tries): under QEMU TCG on this two-core host the
emulator's core thread is sometimes not scheduled for over 50 ms, longer
than the PIT's 55 ms wrap, which gave PIT figures of 2.5 to 4.3 times the
true one before that rule. One reference is measured even when `cpuid` or `hv`
answers, as a cross-check (the first of HPET, PM timer, PIT); `trace=1`
measures all three. `plat_clock_ns` is `(TSC - TSC at entry) * mult >> 32`
with a 128-bit product.

Under TCG the guest's TSC is the host's counter while the HPET and PM timer
follow the host's clock, and in this sandbox (itself a VM) the two
sometimes disagree for a whole 10 ms window: in two of the five boots with
`trace=1` after that rule, one of the three references read 2.1 and 2.4
times too high (the log above is one of them). On real hardware and under KVM that does not happen to
the same degree; it has not been checked there. Which source the clouds
give is not known yet: [What needs real hardware](#what-needs-real-hardware).

### The echo engine (`engine/echo.asm`)

`aarch64/baremetal/engine/echo.s` in nasm: the last message in upper case,
16 bytes per "token", the conversion through `plat_parallel_for`.
`engine_init` checks the pool (1000 indices summed) and prints how many
cores took part.

## Phase 2: PCI, virtio-net, ARP / IPv4 / ICMP / UDP / DHCP

About 1,500 lines (`pci.asm` 210, `nic.asm` 103, `virtio_net.asm` 417,
`net.asm` 759), ports of the ARM files of the same names with their
structure and messages; the differences are listed here.

- **PCI** (`pci.asm`): configuration space through ECAM, segment 0 of the
  MCFG table, mapped with `plat_map_mmio`; `pci_find`, `pci_bar` (64-bit
  BARs read whole), `pci_enable`, `pci_bdf`, and `pci_dump` (every function,
  with `trace=1`). No BAR placement (`pci_bar_fix` of ARM, for an ENA BAR
  the firmware left unassigned) and no bridge walk: OVMF assigns every BAR.
  Not done: ports 0xCF8 / 0xCFC for a machine without an MCFG table.
- **Network card interface** (`nic.asm`): the ARM driver record
  (`NICD_*`), `nic_init` / `nic_tx` / `nic_rx`, the frame counters and
  `g_net_stat`; one driver in the table so far. (`nic_json`, the
  counters for `/v1/internal/boot`, came with phase 3.)
- **virtio-net** (`virtio_net.asm`): modern PCI transport, the transitional
  (1af4:1000) and the modern-only (1af4:1041) device; VERSION_1 and MAC
  negotiated; two split queues of 128 descriptors, 2 KiB buffers, polled.
  x86 DMA is cache-coherent and its stores are ordered, so the only fence
  (MFENCE) is between publishing an available index and reading the
  device's "no notification" flag. With `trace=1` it prints the device id
  and where its common configuration is.
- **The stack** (`net.asm`): Ethernet; ARP answered for our address; IPv4
  with the header checksum checked, fragments dropped; ICMP echo answered
  (up to 1400 bytes of payload); UDP to port 68 for the DHCP client;
  DISCOVER / OFFER / REQUEST / ACK with DISCOVER repeated after 0.25, 0.5,
  1, then every 2 s, 20 s in all, renewal at half the lease; or `ip=` /
  `gw=`. As on ARM, replies go to the Ethernet address the request came
  from, so there is no ARP cache. Left out until their phases: the TCP and
  metadata-client hooks, the poll-gap counters (TCP and the counters came
  with phase 3).

A boot under QEMU's user network (2 cores, `trace=1`; the PCI lines cut):

    pci: ecam 00000000e0000000 buses 0-255
    pci: 24 id 0000000010001af4 class 0000000002000000
    net: virtio-net, mac 52:54:00:12:34:56
    dhcp: sending message type 1
    dhcp: message type 2 for 10.0.2.15 from server 10.0.2.2
    dhcp: sending message type 3
    dhcp: message type 5 for 10.0.2.15 from server 10.0.2.2
    net: address 10.0.2.15 mask 255.255.255.0 gateway 10.0.2.2
    net: up; no HTTP server in this image yet: ARP and ping answered, Ctrl-D powers off
    boot ms since entry: exit_boot_services 79 platform_up 660 engine_ready 902 nic_up 949 address_bound 1066

## Phase 3: TCP, HTTP, the chat API, `/v1/internal/boot`

About 4,300 lines (`tcp.asm` 994, `http.asm` 1227, `api.asm` 1602,
`power.asm` 215, `boot_json` and `nic_json` 230), ports of the ARM files of the
same names, rule for rule, with their messages and JSON; the differences
are listed here. The ARM image's test rigs run against it unchanged but for
the QEMU command line ([Verified under QEMU](#verified-under-qemu)).

- **TCP** (`tcp.asm`): passive open, 32 connection records (SYN cookies
  when none is free, the TCP per-peer cap of 16 per client address, as on
  ARM) with a
  256 KB receive and a 64 KB send buffer each, retransmission with backoff,
  the peer's window and a zero-window probe, FIN both ways, RST in and out,
  SYN-ACK repeated, abandoned handshakes and lingering closes given up, a
  port reused while its old record lingers, the `NS_TCP_*` counters. The
  initial sequence numbers come from the TSC instead of the ARM counter.
  `net.asm` hands it the segments for our address (never broadcasts), runs
  its timers from `net_poll`, and now keeps the poll-gap and receive-burst
  counters too.
- **HTTP** (`http.asm`): the ARM routes, limits and answers (requests at
  once in the engine's slots, `slots=` and `queue=`, answers buffered per
  request: [BAREMETAL.md](BAREMETAL.md#requests-at-once); one request
  per connection, Content-Length bodies up to the receive buffer, 16 KB of
  headers, `Expect: 100-continue`, the 30 s read deadline, the bearer token
  compared without an early exit, two waiters on the power event at most).
  `http_reply` and `http_error` take the connection in `rbx`, as the ARM
  ones take it in `x19`; the `ob_*` output buffer functions clobber only
  `rax`, `rcx`, `rdx`, `rsi`, `rdi`.
- **The chat API** (`api.asm`): the JSON reader (strings unescaped in
  place, surrogate pairs joined, numbers as an 18-digit mantissa scaled by
  powers of ten in SSE2 doubles, unknown values bracket-matched), the
  checks and errors of the Go front end, the answer object and the
  server-sent events, the UTF-8 holdback between events. 55 requests
  (the 37 of `bm_test.py`'s list and 18 more: number edge cases,
  surrogates, bad escapes, text parts, a stream with usage cut by
  `max_tokens`) got the same status, error code and parameter, text,
  finish reason and usage from the x86 and the ARM echo images.
- **`/v1/internal/boot`** (`boot.asm` `boot_json`, `nic.asm` `nic_json`):
  the ARM JSON, with the milliseconds worked out from TSC ticks; the
  virtio-net driver has no counters of its own, as on ARM.
- **The stop request** (`power.asm`): a stand-in with the ARM interface
  (`power_poll`, `power_request`, `power_expired`, `power_late`,
  `power_off`, `power_json`, `g_power_at`, `g_power_cut`) and no power
  button behind it: `"source":"none"`. A stop comes from the power routes
  (only with a token, as on ARM) or from Ctrl-D on the serial console,
  looked at every 5 ms; then new connections are refused, the request in
  flight is cut at `stop_ms`, the power-event waiters are answered, and
  `power_off` goes through `plat_exit` with `onexit` set to power off or,
  for `/v1/internal/reboot`, to reset. The ACPI fixed power button and
  `system_powerdown` are phase 5.
- **Not ported yet:** `md_token` (phase 5): the token comes from `token=`
  alone.

A boot under QEMU's user network (2 cores; the firmware lines cut):

    engine: echo, context 262144, threads 2
    net: virtio-net, mac 52:54:00:12:34:56
    net: address 10.0.2.15 mask 255.255.255.0 gateway 10.0.2.2
    http: listening on 10.0.2.15:8080
    boot ms since entry: model_loaded 7 exit_boot_services 72 platform_up 180 engine_ready 347 nic_up 420 address_bound 574 listening 717
    model read: 36 of 36 bytes in 0 ms
    memory bytes: payload 36, loaded 0, page tables 24576, engine 262144, in use besides payload and loaded 10096640, free 1016754176
    http: 200 GET /healthz

## Phase 5: the stop signal and the metadata token

About 1,800 lines (`power.asm` 425, replacing phase 3's stand-in;
`metadata.asm` 1349, a port of `metadata.s` rule for rule; the hooks in
`net.asm`, `main.asm`, `kernel.asm` and `console.asm`).

- **The power button** (`power.asm`): q35, and the x86 machines of the
  clouds as far as their tables go, report the stop as the ACPI
  fixed-hardware power button: `PWRBTN_STS` (bit 8) of the PM1 status
  register in the FADT's PM1a event block (`X_PM1a_EVT_BLK` when the 32-bit
  field is 0), set only while `PWRBTN_EN` is on (QEMU's
  `acpi_pm1_evt_power_down` checks it). `power_init` clears what is pending
  and sets the enable bits; `power_poll` reads the status every 5 ms from
  the loops that already poll, and writes the bit back to clear it. The
  sleep button is the same pair at bit 9 (`sleep_button=off|reboot|ignore`
  as on ARM). A button the FADT flags as a control-method device
  (`PWR_BUTTON` / `SLP_BUTTON`) is not watched: its event is an AML
  `Notify` this image cannot see. `power=off` stops watching;
  `power=pm1:HEXPORT` names the block instead of the FADT; a port where
  nothing answers (all ones, or the enable bits do not stick) is said on
  the console and not watched. No scan of the DSDT as on ARM: x86 has the
  fixed event. The rest is ARM's: no new connections after a request, the
  answer in flight cut at `stop_ms`, the power-event waiters answered,
  then power off, or reset for `/v1/internal/reboot` and a sleep button
  set to `reboot`. The console prompt and its answers see the button too
  (`console_poll`, as on ARM). Ctrl-D on the console stays a stop request
  in server mode (an x86 addition). `/v1/internal/power` reports
  `{"source":"pm1","address":1536,"power_button":true,"sleep_button":false,..}`
  (QEMU's FADT marks its sleep button a control-method device).
- **The metadata token** (`metadata.asm`): the ARM client, unchanged in
  behaviour: the cloud from the card (`ena` AWS, `netvsc` Azure, `gvnic`
  Google Cloud; virtio-net names none, so on Google Cloud's virtio-net
  machine types `metadata=gcp` names it), ARP for
  the next hop, its own one-connection TCP client (SYN with MSS, the request
  in one segment, in-order receive, FIN or Content-Length, chunked bodies
  joined, base64 for Azure), IMDSv2 with the IMDSv1 fall-back, three
  attempts, the `TIE_TOKEN=` line of the user data, the same console lines,
  nothing of the answer kept in memory. `net.asm` hands it ARP replies and
  the segments of its connection.
- Hyper-V's shutdown channel came with phase 8 (VMBus).

## Phase 6: ENA on AWS Nitro x86

About 1,600 lines: `ena.asm` 1239 and `ena_mmio.asm` 47, a port of
`ena.s` / `ena_mmio.s` with the same bring-up, the same TX queue ladder
(LLQ 32, LLQ 256, host memory 32, host memory 256) and the same messages;
`pci.asm` gains BAR sizing and placement and reads the whole MCFG table;
`mmu.asm` gains `plat_map_wc`; `ena_mock.asm` (724) is the device model of
`tests/ena_mock.s` as an x86-64 Linux program, checked by the ARM driver's
`ena_test.py` unchanged. ENA comes before virtio-net in the driver table;
the metadata client picks AWS from the card's name, as on ARM.

- **Write-combining LLQ** (`plat_map_wc`): PAT entry 1 becomes WC on every
  core (`cpu_regs_init`, as Linux's layout), and the LLQ BAR's pages get
  PWT alone; a 2 MiB page the BAR covers only in part is split into 4 KiB
  pages that keep the rest uncacheable. An entry is sixteen 64-bit stores
  and an SFENCE before the doorbell (`ena_llq_put`), since the doorbell is
  an uncacheable store that may pass combined ones.
- **No SMMU code:** x86 instances give the guest no IOMMU; DMA to the
  image's own memory worked as it is.
- **Found on the first EC2 boots** (none of it in QEMU's tables):
  - the MCFG table of a c7i.large has two entries for segment 0 with the
    same base, buses 1-0x23 and 0x24-0x2a, and the ENA function is on bus
    0x27. `pci_ecam` read the first entry only and never saw the card; it
    now joins every entry with the same base and segment. Bus 0 (the
    440FX chipset, the NVMe and VGA functions) is in none of them and stays
    out of reach without the 0xCF8 ports, which the ENA does not need.
  - the firmware leaves the ENA BARs at 0, as Graviton's does: `pci_bar_fix`
    (ARM's) sets each to the start of the parent bridge's window, memory
    for the registers (0xc8700000, 8 KiB), prefetchable for the LLQ
    (0x1a2000000, 256 KiB, above the identity map, so `plat_map_mmio`
    maps it first). `pci_bar_size` sizes a BAR before it is placed.

A boot on a c7i.large (`trace=1`, the PCI list and admin dumps cut):

    clock: TSC 2400000 kHz from hv; sources kHz: hv 2400000 hpet 2399992 pmtimer 2400094 pit 2399997 stall 2400121
    power: ACPI fixed power button and sleep button (power off), PM1 event block at port 0x000000000000b000
    pci: ecam 0000000140100000 buses 1-42
    ena: PCI function (bus/dev/fn) 0000000000002700
    ena: register BAR 00000000c8700000
    ena: memory BAR (LLQ) 00000001a2000000
    ena: memory BAR write-combining (0 = yes) 0000000000000000
    ena: TX queue created: entries 0000000000000020
    ena: TX queue created: LLQ 0000000000000001
    ena: up, link assumed up (no link query without events), features 00000000942059f6
    net: ena, mac 0e:ff:e5:19:df:f3
    net: address 172.31.62.12 mask 255.255.240.0 gateway 172.31.48.1
    metadata: no TIE_TOKEN in the AWS user data; the token= of LLM.CFG is used (2 ms)
    http: listening on 172.31.62.12:8080 (bearer token required)

What ran on AWS (us-west-2, an AMI with boot mode `uefi` from a volume a
helper instance wrote the disk image to; Qwen3-0.6B Q8_0 `.asmbin`):

| instance | checked |
|---|---|
| c7i.large | boot, ENA up with the LLQ in write-combining memory (first rung, 32 entries), DHCP, the AWS metadata service, `/healthz`, `/v1/models` with and without the token, a 48-token chat answer (3.2 s), a streamed answer, `/v1/internal/boot`; `/v1/internal/poweroff`: terminated about 6 s later |
| c7a.large | the same boot (TSC 2600000 kHz from `hv`); ten streamed 64-token answers in a row, 66 chunks each; a 40 KB request body (refused 400, too long for the context, after it arrived whole); 775 frames each way, no retransmission, longest poll gap 85 ms; then powered off by the route |

Not run: a byte comparison of the answers with the Linux binary on the same
instance; the host-memory TX rungs on real hardware (the device took the
first LLQ rung each time); larger instance types, more than 2 cores, x2APIC;
the power button pressed by the cloud (stopping an instance through the API
was not available to the account used); a stop mid-answer on AWS. The
repository's EC2 rig (`scripts/baremetal/`) is still arm64-only: these runs
used a helper that wrote a disk image built elsewhere.

## Phase 8: Hyper-V (Azure)

About 2,200 lines: `vmbus.asm` 976, `netvsc.asm` 955, `hv_ic.asm` 195 and
`hv_call.asm` 35 (with `hv.inc`), ports of `vmbus.s`, `netvsc.s`,
`hv_ic.s` and `hv_call.s` with the same channel, ring, NVSP and RNDIS code
and the same messages ([BAREMETAL.md](BAREMETAL.md#azure) has the protocol
notes). netvsc is the last entry of the driver table, after the PCI cards;
`power_init` opens the shutdown channel on Hyper-V where the ACPI fixed
buttons cannot be watched (Azure's FADT marks them control-method devices),
so a machine with the fixed power button keeps it and never touches VMBus.
What differs on x86:

- **Detection:** CPUID instead of the FADT: the hypervisor bit, "Microsoft
  Hv" at leaf 0x40000000, and leaf 0x40000003 offering the VP index, SynIC
  and hypercall MSRs. KVM can show the same leaves to a Windows guest; its
  own signature at 0x40000100 rules that out, so a KVM host never waits on
  a VMBus that is not there.
- **Synthetic registers are MSRs** (guest OS id, hypercall, VP index,
  SCONTROL, SIEFP, SIMP, EOM, SINT2), not `HvGet/SetVpRegisters`; the host
  version is CPUID leaf 0x40000002.
- **Hypercalls go through the hypercall page:** a page of the image's own
  code (`hv_call.asm`), so it is executable in the image's page tables; its
  address in the hypercall MSR makes the hypervisor fill it with VMCALL or
  VMMCALL. rcx the control word, rdx / r8 the input and output pages (or the
  fast inputs), rax the status.
- **SINT2 is unmasked with a vector** (243, Linux's) instead of polling
  mode: a refused MSR value is a #GP on x86, not a status. Interrupts stay
  off on every core, so the interrupt waits in the local APIC and is never
  taken; the message slot is read, cleared and EOM written as on ARM.
- **Fences:** x86 keeps stores in order, so the ring writes need none; an
  MFENCE stands between publishing a ring index and reading the host's
  interrupt mask or pending-send size.

Azure's generation 2 x86 VM has no PCI bus (no MCFG table, nothing at the
0xCF8 ports), no HPET and no PIT: the clock comes from the Hyper-V frequency
MSR (`hv`), cross-checked against the PM timer.

A boot on a Standard_D2ls_v7 (westus2, `trace=1`, the channel list cut):

    acpi: RSDP 0x3fffa014, MADT cpus 2, PM timer port 0x0, SPCR type 0x0 space 0x1 address 0x3f8
    clock: TSC 2600000 kHz from hv; sources kHz: hv 2600000 pmtimer 2600034 stall 2600204
    cpu: 2 of 2 cores started in 13049 us
    hyperv: host 10.0.26102, vp 0, sint2 vector 243
    vmbus: version 5.3, 13 channels
    power: Hyper-V shutdown channel
    pci: no MCFG table and nothing at ports 0xCF8 / 0xCFC: no configuration access
    netvsc: up, nvsp 6.1, receive 1161 x 1806, send 85 x 6144, media connected
    net: netvsc, mac 7c:ed:8d:7a:10:af
    net: address 10.0.0.4 mask 255.255.255.0 gateway 10.0.0.1 (the DHCP server answered DISCOVER number 3)
    metadata: token from the Azure user data (61 ms)
    http: listening on 10.0.0.4:8080 (bearer token required)
    boot ms since entry: exit_boot_services 45 platform_up 1047 engine_ready 1060 nic_up 1089 address_bound 1865 listening 1957

What ran on Azure (westus2, subscription with the default 4-vCPU quotas;
the rig `scripts/baremetal/azure/` with `ARCH=x64`: a fixed VHD, a
generation 2 x64 managed disk, security type Standard, accelerated
networking off, the token as user data):

| VM size | image | checked |
|---|---|---|
| Standard_D2ls_v7 (Intel, 2 vCPU, 4 GiB) | echo engine | boot to listening 2.0 s after entry; the token from the user data (61 ms); `/healthz`, `/v1/models` with and without the token (401), the echo answer, a streamed answer; `az vm stop`: seen 1.8 s after the command, off; `az vm restart`: arrives as a shutdown (Azure restarts the VM itself), as on ARM |
| Standard_D2s_v7 (Intel, 2 vCPU, 8 GiB) | Qwen3-0.6B Q8_0 `.asmbin` | the model read through the firmware in 36.6 s (643 MB, 17.6 MB/s from a StandardSSD disk), listening 38.0 s after entry and 38 s after `az vm create` returned; `/readyz` 200; `/v1/chat/completions` 401 without and with a wrong token; `5-http-test.sh` passed (48-token answer, a streamed one); "What is the capital of France?" answered "Paris" in 0.23 s; 92 tokens in 3.0 s; `/v1/internal/power` names `hyperv`; `az vm stop` seen 1.2 s after the command, `az vm restart` 15.7 s |
| Standard_D2as_v7 (AMD, 2 vCPU, 8 GiB) | the same VHD | `5-http-test.sh` passed (401 without the token, a 48-token answer, a streamed one); 92 tokens in 2.3 s. The serial log of this boot was not kept (the rig reused the previous VM's name and read its log) |
| Standard_D2s_v7 | the 0.6.1 release's Qwen3-0.6B raw image, as given to `1-make-vhd.sh` | `/healthz` 50 s after `az vm create` started (the first read of the model from a new disk took 54 s on another run, 5.3 s on a restart); the token from the user data (64 ms); `5-http-test.sh` passed (401 without the token, a 48-token answer, a streamed one); `az vm stop` seen 1.5 s after the command, `az vm restart` 77 s |

Not run on Azure: a byte comparison of the answers with the Linux binary on
the same VM, larger sizes and more than 2 cores, accelerated networking on,
the v5 sizes (not offered to the subscription used), the released raw image
on D2as_v7.

## Phase 7, first half: virtio-net on Google Cloud's older x86 machine types

Google Cloud's x86 machine types before the third generation (N1, N2,
N2D, E2, C2) give the guest a virtio-net card; the third generation on
(C3, C3D, C4, N4) gives gVNIC only. The virtio-net driver now covers the
two ways that card may be presented:

- **No MCFG table:** an i440FX-style machine (QEMU's `pc`, and as far as
  is known Google Cloud's x86 VMs) has PCI configuration through ports
  0xCF8 / 0xCFC only. `pci_shadow` reads bus 0 through the ports into RAM
  pages laid out as an ECAM window, so the drivers read configuration
  exactly as before; `pci_enable` and `pci_enable_io` write the command
  register through the ports too.
- **Legacy transport:** a transitional device (1af4:1000) without the
  virtio 1.x capabilities is driven through virtio 0.9.5: registers in I/O
  BAR 0, the queue size the device's own (128 of its descriptors used), one
  contiguous ring per queue named by its page frame number, a 10-byte
  `virtio_net_hdr`, MAC the only feature. A device with the capabilities
  keeps the modern transport.
- **The token:** virtio-net names no cloud, so the metadata client also
  takes Google Cloud when the FADT's OEM id is "Google".

The Google Cloud rig (`scripts/baremetal/gcp/`) takes `ARCH=x86_64`: an
X86_64 image with `UEFI_COMPATIBLE` and without `GVNIC`, instances with
`nic-type=VIRTIO_NET` on Persistent Disk. gVNIC on x86 (C3 and later, the
second half of phase 7) is not built.

What ran on Google Cloud (us-central1-a, the 0.6.1 release's Qwen3-0.6B
Q8_0 raw image through `1-prebuilt.sh`, no external address, the token as
user data, reached through an IAP tunnel):

| machine type | checked |
|---|---|
| n2-standard-2 (Intel, 2 vCPU, 8 GB) | the firmware boots the image; virtio-net up, an address by DHCP; the token from the user data (3 ms); the model read through the firmware in 4.4 s (6.5 s after a restart), listening 5.1 s after entry; `5-http-test.sh` passed (`/healthz`, 401 without the token, `/v1/models`, a 48-token answer equal to the Azure VM's, a streamed one); `gcloud compute instances stop`: the image answered the power-button request and powered off (17 s), `/healthz` again 18 s after a start; clock: TSC 2800035 kHz from the PM timer; console on COM1 (`get-serial-port-output`) |

Not run on Google Cloud: N1, N2D, E2 and C2, more than 2 cores, a byte
comparison with the Linux binary on the same instance.

## Hosting the x86 engine (phase 4)

What is built (`engine/linux_abi.asm` 706 lines, `engine/asmllm.asm`
674) follows the plan below. Where it differs or adds:

- The engine's objects are those of `make inference` (`build/*.o`,
  `FAST_Q8`, the default AVX2 build), linked into the PE image as they are:
  they address everything RIP-relative, and their 64-bit absolute words
  are `R_X86_64_RELATIVE` entries that `efi_entry` applies, so the link
  needed no change on either side and no symbol clashes.
- `SYSCALL` is armed on every core that runs guest code: the boot core in
  `la_start`, a core taking a cloned thread in `la_thread`. A clone copies
  the parent's saved registers (rax 0, the new stack) and starts them on a
  parked core; one child is in flight at a time.
- The guest's vector state is saved with `XSAVE` (all enabled components;
  `FXSAVE` without `OSXSAVE`) around the fd 0 / 1 hooks and while the
  platform runs between frames, since the platform's own code (the chat
  API's doubles) uses SSE registers.
- `futex` wait is `plat_event_wait` on the platform's event sequence, read
  before the compare (no lost wake-up); `sched_setaffinity` answers 0;
  `/sys` and cgroup paths answer `-ENOENT`, after which the engine uses
  the cores it is given (`threads=`, or every core).
- The model file is read whole (`LOAD_WHOLE`, the payload in
  `/v1/internal/boot`, nothing in `loaded`), registered under its `model=`
  name (compared without case: FAT names come in capitals), and the
  engine's `mmap` of it is the payload itself.
- `asmllm.asm` is `asmllm.s` without the ARM loader path: `engine_load`
  returns `LOAD_WHOLE`, `engine_init` starts the guest with
  `asm-llm -m NAME [-t N] [-c N] --worker [--slots N] [engine= words]` and
  runs it until READY. The x86 engine's slots (the default AVX2 build,
  Qwen3 with Q8_0 weights; one slot otherwise) run requests together as on
  ARM ([BAREMETAL.md](BAREMETAL.md#requests-at-once)); each slot's KV cache
  is its own, so memory grows with `slots=`.
- The mode comes from `engine=` as on ARM: `--exact` (the engine's
  default), `--fast` or `--fast-prompt`. The platform turns on the AVX-512
  state in XCR0, so the fast kernels run on CPUs with AVX-512 VNNI; AMX
  stays off (the guest's `arch_prctl` answers `-ENOSYS`), and the VNNI
  kernels give the same bytes. Without AVX-512 VNNI the fast modes run on
  the AVX2 kernels, as in the Linux binary, with the same bytes.
  `make test-baremetal-modes-x86` compares each mode with the Linux binary:
  under QEMU's TCG CPU model (no AVX-512) on the AVX2 kernels, with
  `BMX_QEMU="qemu-system-x86_64 -accel kvm"` on a host with AVX-512 VNNI on
  the VNNI ones (c7i with nested virtualization: all 24 cases identical).
- Speed under QEMU's TCG is not the image's: the engine's AVX2 kernels run
  at about 2 s per token of the synthetic models, in the image and for the
  Linux binary under `qemu-x86_64` alike (a second for 494 tokens on the
  host). A 494-token answer streamed in 1071 s at 4 cores with every token
  arriving; the server test leaves out its two requests of hundreds of
  tokens on x86 and shortens the long-answer check to 120 tokens.
- Not yet: the Qwen3.5 engine (the `QWEN35` build of the same sources,
  `build/asm-llm-qwen35`), GGUF files and the big model through the image;
  a load step like ARM's (reading the file into the kernels' layouts);
  ring 3.

The plan, as written before the work:

What the x86 engine (`01-qwen3-inference/main.asm` and `shared/*.asm`)
needs from an operating system: argv, the `syscall` instruction for 17
Linux system calls (`read`, `write`, `close`, `fstat`, `openat`, `mmap`,
`munmap`, `madvise`, `clone`, `futex`, `sched_yield`, `sched_getaffinity`,
`sched_setaffinity`, `clock_gettime`, `ppoll`, `exit`, `exit_group`), a
thread pool built on `clone` + `futex` (`shared/threads.asm`, which also
reads `/sys/devices/system/cpu` and the cgroup files to place threads), and
in `--worker` mode the framed protocol on fd 0 / 1 that the Go server
speaks.

How upstream's OS hosts it: not as a program. `02-baremetal-os` assembles
`math`, `matmul`, `tokenizer`, `transformer` and `ctxshift` with
`-DBARE_METAL` and links them against its own `runtime.asm` (bump
`sys_mmap_anon` / `sys_munmap`, `sys_clock_ns`, the string helpers) and
`smp.asm` (its own `tp_matmul_q8_0`, `tp_gqa_attn`, `tp_deltanet`), under
its own console chat loop. That build leaves out `main.asm`, `threads.asm`,
`gguf.asm` and `pretok.asm`, so it has no worker mode, no GGUF loading, no
pre-tokenizer, no Llama / Qwen2 support, and its output is checked against
the Linux binary only on its own `verify_os.py` prompts.

The plan is the ARM image's approach instead: the Linux objects unchanged,
run as a guest, with a system call layer.

- `engine/linux_abi.asm`: `EFER.SCE` on, `LSTAR` pointing at a handler,
  `STAR` with the image's selectors, `FMASK` clearing IF / DF / TF. The
  engine stays at ring 0: `syscall` works from CPL 0 (RIP in RCX, RFLAGS in
  R11, no stack switch), so the handler steps below the 128-byte red zone,
  serves the call from `plat_*`, and returns with `push r11; popfq; jmp rcx`
  (`sysret` would drop to ring 3). Files are in memory (the payload after
  `LOAD_WHOLE`, and the engine's `mmap` of it returns the payload itself:
  zero copy); anonymous `mmap` is `plat_alloc`; `clone` starts the child on
  a parked core with the child's stack (`plat_cpu_start`); `futex` wait
  spins with PAUSE on the word, `futex` wake is a store the spinner sees;
  `sched_getaffinity` answers the started cores; `openat` of `/sys` and
  cgroup paths answers `-ENOENT` (`threads.asm` has failure paths for both
  lookups; that they end in "every core, no placement" is to be checked); `ppoll` and `read` / `write` on fd 0 / 1 are the
  worker frames, queued in memory. An unknown call returns `-ENOSYS`.
- `engine/asmllm.asm`: the glue of `aarch64/baremetal/engine/asmllm.s`:
  GENERATE frames from the chat request (template from the engine's READY),
  TOKEN / DONE frames back to `GR_EMIT`, cancel through `GR_POLL`.
- The load step: the ARM engine has a loader that reads the file in pieces
  through `ENV_READ` into its kernel layouts; the x86 engine maps the file
  and converts at load. Phase 4 starts with `LOAD_WHOLE` (the file once in
  memory, in its 2 MiB-aligned allocation; the engine's own conversions,
  e.g. GGUF Q4_K to its layout, as on Linux); a load step like ARM's is
  later work if memory or boot time call for it.
- Running at ring 3 (user pages, a TSS, `sysret`) would isolate the engine
  from the platform; it costs page-table work and buys nothing the ARM image
  has. Ring 0 first.

## Network cards per cloud

A driver is the ARM `nic.s` record: `probe`, `tx`, `rx`, the MAC, optional
`retry` and `json`; all polled. PCI configuration through ECAM (the MCFG
table: q35 has it at 0xE0000000), with ports 0xCF8 / 0xCFC as the fallback
on machines without an MCFG (bus 0 only, [Phase 7](#phase-7-first-half-virtio-net-on-google-clouds-older-x86-machine-types)).

| cloud | card | x86 notes | from |
|---|---|---|---|
| QEMU, KVM hosts; Google Cloud N1, N2, N2D, E2, C2 (older shapes) | virtio-net: modern PCI (1af4:1041, or 1af4:1000 with the capabilities), else the legacy transport (1af4:1000, I/O BAR 0) | the same device as on ARM, plus the legacy transport ARM does not need; no IOMMU to bypass. Google Cloud not run yet | `virtio_net.asm` |
| AWS Nitro x86 (c7i, m7i, c7a, ...) | ENA (1d0f:ec20 / ec21) | the same device and admin queue as on Graviton; no SMMU code (none needed on a c7i or c7a); the LLQ BAR write-combining through PAT entry 1 (`plat_map_wc`); BARs placed as on ARM; the MCFG table read whole ([Phase 6](#phase-6-ena-on-aws-nitro-x86)) | `ena.asm`, from `ena.s` |
| Azure x86 (generation 2 VMs) | netvsc on VMBus | the same VMBus / NVSP / RNDIS protocol. Hypercalls through the hypercall page (a page of the image's code) instead of HVC; SynIC through MSRs instead of `HvSetVpRegisters`; SINT2 unmasked with a vector, never taken, instead of polling mode ([Phase 8](#phase-8-hyper-v-azure)). Shutdown through the same integration channel. Accelerated networking (Mellanox / MANA VF) unused, as on ARM. Runs on Standard_D2ls_v7 | `vmbus.asm`, `netvsc.asm`, `hv_ic.asm` |
| Google Cloud x86, third generation on (C3, C3D, C4, N4, ...) | gVNIC (1ae0:0042) | not built yet. The same queue formats. DQO's "MSI-X vectors that lead nowhere" become what iPXE does on x86: an MSI address in the 0xFEE00000 window, interrupts left off at the core, instead of the ARM ITS address | `gvnic.s` (1979) |

## What is shared with the ARM platform, and what is rewritten

No object code can be shared across the two instruction sets, and the
rules keep the image to assembly, so every A64 file is rewritten in nasm.
What carries over unchanged:

- the structure: file per concern, the same function names, record
  layouts and offsets (`bm.inc` of both platforms define the same `CFG_*`,
  `ENV_*`, `GR_*`, `BOOT_*`, `NICD_*`, `T_*`), the same console messages, so
  the logs and the test harnesses read both;
- `LLM.CFG` (the same parser and keys, done) and the disk image script
  (shared, done);
- the A64 sources as the specification: the protocol logic (ARP, IPv4,
  ICMP, DHCP, TCP and its eight-record table, HTTP, the chat API's JSON,
  the metadata token client, the power routes) has been through the TCP,
  security and metadata test rigs and the cloud runs; a line-by-line port
  keeps those behaviours instead of rediscovering them;
- the Python test rigs (`bm_test.py`, `tcp_test.py`, `sec_test.py`,
  `md_test.py`): they drive a machine over its serial console and network;
  they need a `--arch x86` switch for the QEMU command line (q35, OVMF in
  pflash, `-cpu max`) and nothing else;
- the device-model tests (`ena_mock.s`, `gvnic_mock.s`, `hv_mock.s`): their
  Python halves decode descriptors and are reusable; the mock halves are A64
  programs run under `qemu-aarch64` and need x86 counterparts (or the x86
  drivers built as Linux programs against an x86 mock).

Expected sizes of the ports, from the A64 line counts (phase 1 is 4000 lines of nasm, 4270 with `bm.inc` and the linker
script, against 3100 for the corresponding ARM files; most of the
difference is the clock sources and the 16 / 32-bit start sequence, which
ARM does not need, so the ports below are counted at about the A64 length):

| A64 file(s) | lines | x86 |
|---|---:|---|
| `pci.s`, `nic.s`, `virtio_net.s` | 904 | phase 2, about 900 |
| `net.s` (Ethernet, ARP, IPv4, ICMP, UDP, DHCP) | 806 | phase 2, about 800 |
| `tcp.s`, `http.s`, `api.s`, `boot.s` JSON | 3542 | phase 3, about 3500 |
| `engine/linux_abi.s`, `engine/asmllm.s` | 1326 | phase 4, about 1300 |
| `metadata.s`, `power.s` (x86: the ACPI fixed power button in PM1 status instead of GED / PL061) | 2060 | phase 5, about 1500 |
| `ena.s`, `ena_mmio.s` | 1184 | phase 6, about 1200 |
| `gvnic.s`, `gvnic_mmio.s` | 2005 | phase 7, about 2000 |
| `hv_call.s`, `vmbus.s`, `netvsc.s`, `hv_ic.s` | 2232 | phase 8, about 2300 |

## Test plan

Each row of the ARM verification tables
([BAREMETAL.md](BAREMETAL.md#verified-under-qemu)) and its x86 counterpart:

| ARM row | x86 | phase | state |
|---|---|---|---|
| boots, cores, pool | `test-baremetal-boot-x86`: 1, 2, 4 cores, the pool with every core | 1 | passes |
| console output against the Linux binary, exact / fast builds, models x prompts x cores | `test-baremetal-console-x86`: `bm_test.py console --arch x86` against `build/asm-llm` | 4 | passes |
| models: Q4_K, Q4_0, Qwen3.5, GGUF | `test-baremetal-models-x86`: Q4_K and Q4_0; Qwen3.5 and GGUF later | 4 | Q4_K, Q4_0 pass |
| HTTP against `server/` driving the Linux binary | `test-baremetal-server-x86`: `bm_test.py server --arch x86` | 4 | passes (curl cases not run here) |
| HTTP server alone (large bodies, slow clients, 6 clients, token, static address, boot JSON) | `bm_test.py echo --arch x86` | 3 | passes |
| TCP against a peer that loses and repeats segments | `tcp_test.py --arch x86` | 3 | passes |
| malformed frames and requests, fuzz | `sec_test.py --arch x86` | 3 | passes |
| token from stand-in AWS / Azure / Google metadata services | `test-baremetal-md-x86`: `md_test.py --arch x86` | 5 | passes |
| stop request: `system_powerdown` over QMP, power routes, `stop_ms` | `test-baremetal-power-x86`: `bm_test.py power --arch x86` (q35's power button is the ACPI fixed event) | 5 | passes (an intermittent loss, see [limits](#not-tested-and-limits)) |
| ARP, DHCP, ICMP | DHCP under QEMU user networking; ping from a peer on a QEMU socket network (user networking does not carry pings to the guest) | 2 | passes |
| ENA, gVNIC, Hyper-V against device models | the Python decoders with x86 mock programs | 6, 7, 8 | ENA passes; Hyper-V's mock not ported (the driver ran on Azure instead); gVNIC not built |
| virtio-net's legacy transport, configuration through ports 0xCF8 / 0xCFC | `test-baremetal-boot-x86`: QEMU's `pc` machine (no MCFG) and `disable-modern=on` cards, DHCP and the HTTP server | 7 | passes |
| big model (644 MB synthetic, Q4_K 424 MB) | the same files, `--arch x86` | 4 | |
| cloud runs (EC2, Azure, Google Cloud scripts) | x86 instance types in the same scripts | 6 to 9 | EC2 (a helper, not the rig), Azure (the rig, `ARCH=x64`) and Google Cloud (the rig, `ARCH=x86_64`) run |

## Phases

Sizes are lines of nasm and the test work with them, by comparison with
what the ARM pieces took; the order puts something that serves HTTP under
QEMU first, then the engine, then one cloud at a time.

| phase | what | size | state |
|---|---|---|---|
| 1 | platform: UEFI entry and exit, page tables, console, ACPI, cores, pool, clock, power-off, echo engine, build / image / run targets, boot test | 4000 + 250 test | done |
| 2 | PCI (ECAM), `plat_map_mmio`, virtio-net, Ethernet / ARP / IPv4 / ICMP / UDP / DHCP; DHCP under user networking and ping over a socket network in the boot test | 1500 + 140 test (the CF8 fallback left out) | done |
| 3 | TCP, HTTP, chat API, `/v1/internal/boot`, a stand-in for the stop request; `bm_test.py`, `tcp_test.py`, `sec_test.py` with `--arch x86` and the echo engine | 4300 + 200 test | done |
| 4 | the x86 engine: `linux_abi.asm`, `asmllm.asm`; console and server tests against the Linux binary, Q4_K / Q4_0 models (GGUF, Qwen3.5 and the big model left for later) | 1380 + 60 test | done |
| 5 | metadata token client, stop / reboot (PM1 fixed power button, Hyper-V shutdown channel later with phase 8), power routes; `md_test.py`, power tests | 1800 + 230 test | done |
| 6 | ENA (AWS x86), WC mapping for LLQ; device-model test; runs on c7i and c7a with AMI boot mode `uefi` | 1600 + 724 test (the repository's EC2 rig left arm64-only) | done |
| 7 | virtio-net on the older shapes (legacy transport, configuration through the 0xCF8 ports, Google's tables name the cloud), image import with `UEFI_COMPATIBLE`; then gVNIC (Google Cloud x86, C3 on) and `UEFI_COMPATIBLE,GVNIC` | 250 + scripts so far; gVNIC about 2000 | virtio-net half done, run on Google Cloud (n2-standard-2); gVNIC not built |
| 8 | Hyper-V x86 (hypercall page, SynIC MSRs, VMBus, netvsc, shutdown channel); Azure generation 2 x86 VHD | 2200 + scripts (the host-model test left out) | done, run on Azure |
| 9 | cold start and Linux baseline on x86 instance types; docs, verification tables | scripts and runs | |

## Verified under QEMU

`qemu-system-x86_64` 8.2.2 (TCG), OVMF 2024.02 (`OVMF_CODE_4M.fd`), q35,
NVMe boot disk, `-cpu max`, on a two-core x86-64 host
(`make test-baremetal-boot-x86`; every case also checks that no exception
was printed and that QEMU exited by itself after the power-off):

| | result |
|---|---|
| 1, 2 and 4 cores: firmware lines, page tables, clock, local APIC, cores started, platform line, pool check, engine line, the echo answer, `[exit 0]` | pass; every core took part in the pool |
| `x2apic=1` | the image says this CPU has no x2APIC: QEMU 8.2's TCG does not offer it (even with `+x2apic`). The x2APIC path has not run anywhere |
| a 3 MB payload file read whole (`LOAD_WHOLE`) | pass (`payload 3145851 bytes`) |
| 5 GiB of RAM (3 GiB of it above 4 GiB) | identity map of 7168 MiB, 36864 bytes of tables; pass |
| `clock=pmtimer`, `clock=pit` | picked as named; pass |
| `max_tokens=2` | two 16-byte pieces, stop reason length |
| `mode=server` without a network card | `net: no supported network card`, boot summary, console prompt; a typed line answered; Ctrl-D powers off |
| DHCP under QEMU's user network, with the transitional card and with a modern-only one (`disable-legacy=on`) | 10.0.2.15 / 255.255.255.0 / gateway 10.0.2.2, the ACK seen on the console; Ctrl-D powers off. Both cards' BARs at 0xC0_0000_0000, mapped by `plat_map_mmio` |
| DHCP and the HTTP server with a legacy-only card (`disable-modern=on`: the legacy transport), and on QEMU's `pc` machine (i440FX, no MCFG table: bus 0 through ports 0xCF8 / 0xCFC) with the transitional and the legacy-only card; on `pc` with `x-oem-id=Google` the token is asked of Google's metadata service | pass (`make test-baremetal-boot-x86`) |
| a peer on a QEMU socket network, `ip=10.0.2.15/24` (modern-only card) | ARP request answered; echo requests of 0, 56, 1000 and 1372 bytes answered with the payload, IP and ICMP checksums right and the addresses swapped; one with a broken IP checksum not answered; ARP for another address not answered; answering still after them; Ctrl-D powers off |
| `trace=1`: HPET, PM timer and PIT within 2% of each other | pass, with up to five boots allowed (see [Clock](#clock-clockasm)); after the rebase onto 804fc26, on a host with a load average of 16, the first three boots each had one reference 2.2 to 2.7 times off |
| `make test-baremetal-echo-x86` (4 cores): the echo engine's answer, a stream, a 119 KB answer and a 1.5 MB event stream past the 64 KB send buffer, `max_tokens`; then on a boot with `token=`, `name=`, `max_tokens=` and `ip=` / `gw=`: no DHCP, six token cases (401 with `WWW-Authenticate`), `/healthz` open and `/v1/models` closed without it, the configured default `max_tokens`, a 200 KB body, 413 over the limit, 400 for chunked bodies and a lower-case method, 431 for 17 KB of headers, a request in 7-byte pieces, `Expect: 100-continue`, six clients at once, a client gone mid-stream, an idle connection, the `/v1/internal/boot` JSON (milestones in order, memory, cpus, power, the card's counters), `POST /v1/internal/poweroff` answering a waiter on `/v1/internal/power/event` and powering off by itself; without a token the power routes refused | pass |
| `make test-baremetal-tcp-x86`: ARP, 400 requests on their own connections, a lost SYN-ACK, a SYN twice and a lost handshake ACK, a port scan, abandoned handshakes, port reuse while lingering, clients that reset or vanish, 24 connections at once; the counters | pass (slowest of 400 requests 0.035 s, 24 connections answered within 2.1 s) |
| `make test-baremetal-sec-x86` (seed 1, 20 s of fuzz): empty `token=`, control characters in the path kept off the console, 76 malformed frames and stray segments, 34 malformed requests and 54 odd JSON bodies, slowloris reset at the 30 s deadline, a slow reader and a trickling linger given up, the fuzz pass | pass |
| the chat API against the ARM image: 55 requests to both echo images (`threads=1`), digests compared | identical |
| `make test-baremetal-power-x86` (phase 5): QEMU's `system_powerdown` idle at 1 and 2 cores, the poweroff route (no token 403, wrong token 401, GET 405, then off with `onexit=halt`), `/v1/internal/power` and the boot JSON's copy, a waiter on the power event told for the button, `power=pm1:0x600`, the reboot route (reset, listening again) and the poweroff route, a third waiter 503, the event route without the token 401, a stop with a stalled client (`stop_ms=500`), the console prompt, `power=off`, a port with nothing there; then with the asm-llm image: new connections refused after the stop, a JSON answer run out (`stop_ms=60000`), JSON and streamed answers cut at `stop_ms=300` and 0, each powering off after | 36 pass |
| `make test-ena-x86` (phase 6): `ena_mock` (the device model, an x86-64 Linux program) and `ena_test.py` of the ARM driver: the four device modes (no LLQ; LLQ; LLQ under 256 entries refused; every LLQ queue refused), register order, admin commands field by field, 200 frames over each TX ring placement, a full ring with completions held, 67 received frames, ids and phase bits over several wraps | 4 modes, 426 to 442 checks each |
| `make test-baremetal-md-x86`: the 17 cases of `md_test.py` (IMDSv2 and IMDSv1, Azure base64, Google chunked and too big, none, empty, unreachable, silent, no ARP, status 500, bad and empty tokens, `metadata=off`, virtio-net with `auto`) | 102 pass |
| `make test-baremetal-console-x86` (phase 4): the asm-llm engine image, `synth-s1-v2` and `synth-s3-v2`, 1 and 4 cores (`threads=` the same), three prompts each, bytes on the console against `build/asm-llm` on the host | 12 of 12 identical |
| `make test-baremetal-models-x86`: Q4_K (`synth-q1-q4k`) and Q4_0 (`synth-q2-q40`), the same 12 cases | 12 of 12 identical |
| `make test-baremetal-server-x86` (4 cores, `synth-s1-v2`): `/healthz`, `/readyz`, `/v1/models`, three refused paths, the request list against the Go front end driving `build/asm-llm` (all but the two long ones, see [Hosting](#hosting-the-x86-engine-phase-4)), logprobs refused, then the HTTP-alone checks with the real engine (200 KB body refused as too long for the context, 413, 7-byte pieces, six clients, a client gone mid-stream, an idle connection, a 120-token answer twice, the boot JSON with the model read whole) and the token cases | 56 pass; the two curl cases could not run (this host's `curl` is a stub of another job) |
| the `default max_tokens` request alone, streamed, 4 cores | 494 tokens in 1071 s, every one arriving (about 2 s each, as for the Linux binary under `qemu-x86_64`): slow under TCG, not a hang |
| `make test-baremetal-multi-x86` (4 cores, `slots=4`, `queue=4`): the ARM image's `multi_test.py` cases with shorter answers ([BAREMETAL.md](BAREMETAL.md#verified-under-qemu)) | every answer at once the bytes it had alone, chunk for chunk; streams interleaved; health answered during generation; 503 `queue_full` past the queue; gone clients; a Q4_K model one slot; stalled and slow readers |
| `make test-baremetal-boot-x86` after phase 3: the DHCP and ping cases wait for `http: listening`, and Ctrl-D (the stop stand-in) still powers off | pass |
| `make test-baremetal-echo-a64`, and `tcp_test.py` on the ARM echo image (cases `arp`, `plain`), after the `--arch` change to the shared rigs | pass |
| ARM images after the shared change to `mkimage.sh` | `make baremetal-a64` (fast build and echo) builds; the image's ESP still holds `\EFI\BOOT\BOOTAA64.EFI` |

## Not tested and limits

- Hardware: c7i.large and c7a.large on AWS (phase 6), Standard_D2ls_v7, D2s_v7 and D2as_v7 on
  Azure (phase 8) and n2-standard-2 on Google Cloud (phase 7), 2 cores
  each; the rest is TCG. gVNIC, cores beyond 4, x2APIC, the `cpuid` clock
  source, the ACPI S5 fallback and the reboot path have not run.
- Azure: accelerated networking stays off in the rig; with it on, the
  host offers a MANA or Mellanox function beside netvsc, which this image
  leaves unused (`netvsc: the host has a VF ...` on the console), but that
  has not run. A restart request reached the image as a shutdown (Azure
  restarts the VM itself), as on ARM. Hyper-V's host-model test
  (`hv_mock.s`) has no x86 counterpart.
- The engine has run the synthetic models (fp16 v2, Q4_K, Q4_0) under TCG
  and Qwen3-0.6B Q8_0 on AWS, Azure and Google Cloud (answers read as sense, not compared byte for
  byte): no GGUF, no Qwen3.5, no big model through the image yet, and no
  speed figure that means anything.
- The network stack has met QEMU's user network, the test peers (which
  lose, repeat and garble on purpose) and the AWS VPC of two short runs: no
  DHCP renewal (half the lease) observed.
- The sleep button has not been pressed: QEMU has no way to press q35's
  (and its FADT marks it a control-method device), so `sleep_button=` and
  the bit 9 path have not run. The X_PM1a_EVT_BLK path and a control-method
  power button have not met a real table.
- Intermittent, not solved: a stop by the power button in the middle of a
  real-engine answer, with a second connection refused meanwhile, loses the
  answer in about one run of three under QEMU 8.2 TCG (the client sees the
  connection closed with no response). At power-off the TX ring shows the
  answer's frames published (avail index 8) but not taken (used index 4), and
  QEMU's trace shows the last queue notification with no `virtqueue_pop`
  after it: the device stopped taking frames, not the image sending them.
  Masking the 8259s and every IOAPIC entry, notifying on every frame, a 3 s
  drain, the modern-only card and a futex spin without PAUSE all leave the
  rate unchanged; with `power=off` (the button pressed, not seen) it does not
  happen. Without the extra connection it is rarer;
  `make test-baremetal-power-x86` (which has none during its cut cases)
  passed in full on its last runs. Left for a look at QEMU's
  `virtio_net_handle_tx_bh` (`tx_waiting` left set) or a run under KVM.
- The metadata client has met the stand-in services of `md_test.py`, the
  AWS service with no user data (the `token=` fall-back) and the Azure and
  Google Cloud services with a `TIE_TOKEN=` line; real AWS user data has
  not run.
- Requests at once: under TCG only, as on ARM; no load on hardware.
- 64 cores at most (`MAX_CPUS`), as on ARM.
- Cores that never answer the start-up IPIs are left out after 200 ms; a
  machine where the firmware's MADT lists absent cores waits that long.
- Idle cores spin (PAUSE). On a dedicated instance that costs nothing; on
  a burstable one (T-family credits) it would burn them. HLT with a wake-up
  IPI, or MONITOR / MWAIT where offered, are the alternatives.
- The 10 ms INIT wait is the conservative figure of the MP specification;
  Linux skips it on modern CPUs (from memory), which would save 10 ms of
  boot.

## What needs real hardware

| | where |
|---|---|
| that OVMF-derived firmware of each cloud boots the image (PE without real relocations, ImageBase 0) | EC2 x86 seen (c7i, c7a), Azure generation 2 seen (Standard_D2ls_v7); Google Cloud UEFI seen (n2-standard-2) |
| which clock source each cloud offers (Nitro and Google: CPUID 0x40000010? HPET? PM timer? Azure: the Hyper-V frequency MSR), and whether the TSC is invariant and in step across cores | Nitro x86: `hv` (2400000 kHz on a c7i, 2600000 on a c7a), with HPET, PM timer and PIT present and within 0.005 %; Azure: `hv` (2600000 kHz on a D2ls_v7), PM timer within 0.002 %, no HPET or PIT; Google (n2-standard-2): the TSC timed against the PM timer, 2800035 kHz |
| x2APIC: large EC2 and Google types start in x2APIC mode (more than 255 ids) | EC2 / Google types with many vCPUs, or KVM with `-cpu host,+x2apic` |
| COM1 as the serial console on each cloud, or the SPCR's address | EC2 x86: COM1, read with `get-console-output`; Azure: the SPCR names COM1 (I/O 0x3f8), read as boot diagnostics; Google: COM1, read with `get-serial-port-output` |
| ACPI power-off and the stop signal on each cloud | power-off seen on EC2 x86 (the route); Azure's `az vm stop` / `restart` through the shutdown channel seen; Google's `instances stop` seen as the ACPI power button (n2-standard-2) |
| ENA LLQ with WC mapping on Nitro x86 (seen on c7i, c7a); netvsc on Hyper-V x86 (seen on Azure); virtio-net on Google's N2 (seen) / E2; gVNIC on C3 / C4 | phase 7 |
| real timing of the start-up IPIs and the boot | any of the above, or KVM |

## Decisions Jordan can overturn

Taken as planned so that the work can go on; each can be reversed, at the
cost given.

1. **Where the image lives:** `x86/baremetal/` beside `aarch64/baremetal/`.
   The alternative was under `02-baremetal-os/` with upstream's OS. Moving
   it is a rename and the Makefile section.
2. **How the engine runs:** the Linux objects of `01-qwen3-inference/` and
   `shared/` unchanged, through a system call layer (phase 4), as on ARM:
   one engine, worker mode, GGUF, the same output as the Linux binary. The
   alternative is upstream's `-DBARE_METAL` link (smaller, but no worker
   mode, no GGUF, no pre-tokenizer, and a second code path in
   `transformer.asm` to keep). Done in phase 4.
3. **Ring 0** for the engine: `syscall` from CPL 0, the handler returning
   by `jmp rcx`. Ring 3 (user pages, a TSS, `sysret`) would isolate the
   engine from the platform; it can be added under the same system call
   layer.
4. **Clock:** trust CPUID leaf 0x15 or the hypervisor's figure (leaf
   0x40000010, the Hyper-V frequency MSR) when present, with one reference
   measured as a cross-check; measure (HPET, then PM timer, then PIT; 30 ms)
   only without them. `clock=` names a source; always measuring is a change
   to `clock_init`'s order.
5. **The PE header in `link.ld`**, not in an assembly file: x86-64 `ld`
   refuses the header's 32-bit absolute relocations in a PIE. The
   alternative is a two-step link that assembles the header from `nm`
   output.

Still open:

6. **Idle cores:** spin with PAUSE (done), HLT plus an IPI, or MWAIT where
   offered (burstable instance types would want one of the last two).
7. **The INIT wait:** keep 10 ms, or skip it on modern CPUs and under
   hypervisors.
8. **Engines and the console:** `echo.asm` prints its pool check with
   `kputs`; the ARM `echo.s` prints nothing.
9. **PCI without an MCFG table** (ports 0xCF8 / 0xCFC): write it now, or
   when a cloud machine type turns out to need it.
