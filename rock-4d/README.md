> The tok/s and NPU numbers in this folder are the contributor's measurements on his own board; the project has not reproduced them.
> The scripts in `setup/` change the boot kernel and are not needed to build or run the engine.

# Radxa ROCK 4D (RK3576): ARMv8.0 CPU build + 6 TOPS NPU

This folder is the board support package for the Radxa ROCK 4D (RK3576,
4x Cortex-A72 + 4x Cortex-A53). It builds the AArch64 engine with
`A64_PORTABLE=1` (the CPU has no dotprod and no LSE atomics) and documents
the NPU path through [charsiu](https://github.com/gahingwoo/charsiu), a
runtime for the RK3576 NPU on the mainline `rocket` driver.

Measured on Armbian 26.11.4, kernel `7.3.6-edge-rockchip64`, governor
`performance`, Qwen3-0.6B:

| Path | Weights | Threads | Decode tok/s |
|---|---|---:|---:|
| **CPU, this engine** | Q4_0 + Q4 LM head | 1 / 2 / 4 / 7 / 8 | **5.9 / 11.3 / 18.6 / 21.9 / 20.3** |
| CPU, this engine | Q4_0 + Q8 LM head | 7 | 17.7 |
| CPU, this engine | Q4_K + Q8 LM head | 7 | 17.5 |
| CPU, this engine | Q8_0 | 7 | 13.5 |
| **NPU, charsiu** | Qwen3-0.6B int4, 256-wide groups | 4 A72 | **20.7** (raw completion) |
| **NPU, charsiu** | Llama-3.2-1B int4 | 4 A72 | **20.1** (chat) |
| Raspberry Pi 5, same engine | Q8_0 | 1 / 2 / 4 | 15.82 / 18.84 / 16.26 |

The CPU build is the project's own engine and is faster than the Pi 5
reproduction. The NPU runs the same Qwen3 model through charsiu; the engine
itself remains CPU-only.

## 0. Prerequisites

- Radxa ROCK 4D, Armbian 26.11.4 (trixie) or newer, 8 GB recommended.
- Root (`sudo`) and network.
- **If your only network is the onboard AIC8800 USB Wi-Fi and you are on
  SSH, do step 2 before rebooting.** The edge kernel needs its DKMS module
  rebuilt or the board will boot without network.

The scripts refuse to run on a different board model. Back up anything you
care about; they install packages and change the boot kernel.

## 1. Install the NPU-capable kernel

The vendor 6.1 kernel's `rknpu` driver fails to probe on RK3576
(`Failed to prepare clk 'clk_npu': -71`). The NPU works with Armbian's edge
kernel (7.3.6 at the time of writing), whose `rocket` driver and DTB enable
both NPU cores and both IOMMUs.

```bash
sudo ./rock-4d/setup/setup-kernel-npu.sh
```

If SSH runs over the AIC8800 USB Wi-Fi, rebuild its module for the new
kernel **now**, before rebooting:

```bash
sudo ./rock-4d/setup/setup-wifi-aic8800.sh
```

Then reboot:

```bash
sudo reboot
```

After the reboot:

```bash
uname -r                       # 7.3.6-edge-rockchip64
ls -l /dev/accel/accel0        # present, group render
lsmod | grep -E 'rocket|aic8800'
```

## 2. Performance settings

```bash
sudo ./rock-4d/setup/setup-perf.sh
```

This gives `/dev/cpu_dma_latency` to the `render` group (charsiu holds it
while the NPU is open) and sets the CPU governor to `performance`.

## 3. NPU: Qwen3-0.6B and Llama-3.2-1B

Install charsiu (Armbian package) and fetch a GGUF:

```bash
sudo apt install charsiu
mkdir -p ~/.charsiu/models
curl -L -o ~/.charsiu/models/Qwen3-0.6B-Q4_0.gguf \
  https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf
```

The default charsiu int4 group is 1024 inputs, which decodes Qwen3-0.6B at
~27 tok/s but destroys its quality. A 256-wide group recovers usable raw
completion at ~20.7 tok/s. Create the config and run:

```bash
./rock-4d/setup/setup-charsiu-config.sh
charsiu --config ~/.charsiu/config-qwen3-06b-256.ini bench
charsiu --config ~/.charsiu/config-qwen3-06b-256.ini \
  -p "The capital of France is" -n 32 -q
```

Use `-p` (raw completion) for Qwen3 at int4; its chat template repeats
tokens at this quantisation. For coherent chat, fetch Llama-3.2-1B and use
the normal config:

```bash
curl -L -o ~/.charsiu/models/Llama-3.2-1B-Instruct-Q4_0.gguf \
  https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0.gguf
charsiu "Explain how a CPU cache works in 3 concise sentences." -n 96 -q
```

## 4. CPU: build the engine for Cortex-A72

No cross compiler, no libc, no nasm. The AArch64 engine uses GNU `as`/`ld`.

```bash
./rock-4d/build.sh
```

This builds:

```
build/rock-4d/a64/exact/asm-llm   # exact Q8 + Q4, byte-identical to x86
build/rock-4d/a64/fast/asm-llm    # fast Q8 + Q4, no sdot/LSE instructions
```

`A64_CHUNKS_PER_THREAD=32` matters on this board: the default dynamic
claim rate spends too much time in LL/SC atomics. Q4_0 went from 15.2 to
~21.9 tok/s at `-t 7`.

Export the weights (see [`models.md`](models.md) for the full commands):

```bash
python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 \
  --out models/qwen3-0.6b-q4_0-embed.asmbin --quant q4_0 --embed-quant q4_0
```

Run:

```bash
./build/rock-4d/a64/fast/asm-llm \
  -m models/qwen3-0.6b-q4_0-embed.asmbin \
  -p "Explain how a CPU cache works in 3 concise sentences." -n 128 -t 7
```

`-t 7` is the sweet spot: 7 workers on 8 CPUs, leaving one for the OS.
`-t 8` is slower; `-t 4` uses only the A72 cluster (18.6 tok/s).

## 5. Benchmark

```bash
MODEL_DIR=$PWD/models ./rock-4d/bench.sh
```

It measures 1/2/4/7/8 threads with the same prompt/length as the Pi 5
reproduction in upstream issue #76, for every `.asmbin` present. See
[`results.md`](results.md) for the recorded numbers, methodology and
caveats.

## 6. Tests

`make test-math-a64` is self-contained. The byte-identical x86 comparisons
need a golden pack recorded on an x86-64 host:

```bash
# On an x86-64 Linux host, in this tree:
make golden-pack
# copy build/golden-a64.tar.gz to the ROCK 4D, then:
./rock-4d/test.sh build/golden-a64.tar.gz
```

`test.sh` runs the supported suites for this build: math, the kernel golden
vectors, the end-to-end matrix (Q4_0 and Q4_K models included), the fast
build's kernels and end-to-end matrix, every model type in both builds, cpus,
worker and the thread pool stress. Results from the development board, from
before the exact build ran Q4 models (so Q8 only):

- math: pass, same error bounds as the original build.
- kernel goldens: 27,326 / 27,326 non-Q4 groups byte-identical (the
  `test_math` group is covered by `test-math-a64`; 4 of its 60 payloads
  differ only in NaN payload bits, also in the unmodified A64 exact build).
- end-to-end non-Q4 matrix: 308 / 308 cases byte-identical (67.6 MB).
- `cpus_test`: 298 / 298.
- `worker_test`: all groups.
- `tp_stress`: all configurations.

Q4 in the fast build was verified numerically on the board: on the real
Qwen3-0.6B Q4_0 model the x86 engine and this build generate the same
tokens, with logits cosine 0.9994918 and the same argmax/top-5.

The exact build runs Q4_0 and Q4_K models with the bytes of the default
exact build and of x86: its Q4 kernels are the default build's, with the
`sdot` total computed by ARMv8.0 instructions. That is tested under
`qemu-aarch64 -cpu cortex-a72` (the Q4 cases of the end-to-end matrix) and on
Graviton2 (real Qwen3-1.7B Q4_0 and Q4_K_M files against the default build
at several thread counts), not yet on this board.

If the golden pack was recorded under `qemu-x86_64` instead of native x86,
run `./rock-4d/test.sh --qemu-goldens build/golden-a64.tar.gz`: the x86
thread pool cannot create threads under qemu-user and reports `threads=1`,
so the e2e comparison ignores that informational field.

## 7. Notes

- Both portable builds support Q8_0, Q4_0 and Q4_K models, with the Q8 or
  Q4 embedding of v4 files.
- The 6.1 vendor kernel is kept installed. If the edge kernel ever fails to
  boot, restore from another machine:
  `ln -sf vmlinuz-6.1.172-vendor-rk35xx /boot/Image` (and the matching
  `dtb`/`uInitrd` symlinks).
- The AIC8800 Wi-Fi is a USB device; a cold boot needs its DKMS module for
  the running kernel. Ethernet or a local console is the fallback.
- The board sits at 80-84 °C under sustained decode; the numbers above are
  with the governor at `performance`, not throttled.
