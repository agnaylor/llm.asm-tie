# --- Cross-platform toolchain detection ---
# Linux  : GNU binutils (ld, objcopy) supports all ELF and linker-script flags natively.
# macOS  : Apple ld/objcopy only targets Mach-O; use LLVM (ld.lld, llvm-objcopy) or mold.
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  LLVM_BIN := $(firstword \
    $(wildcard /opt/homebrew/opt/llvm/bin) \
    $(wildcard /usr/local/opt/llvm/bin) \
    $(wildcard /opt/local/libexec/llvm-devel/bin) \
    $(wildcard /opt/local/libexec/llvm-21/bin) \
    $(wildcard /opt/local/libexec/llvm-19/bin) \
    $(wildcard /opt/local/libexec/llvm-18/bin) \
    $(wildcard /opt/local/libexec/llvm-17/bin) \
    $(patsubst %/,%,$(dir $(shell command -v ld.lld 2>/dev/null))) \
  )
  OS_LD   := $(if $(LLVM_BIN),$(LLVM_BIN)/ld.lld,ld.lld)
  OBJCOPY := $(if $(LLVM_BIN),$(LLVM_BIN)/llvm-objcopy,llvm-objcopy)
  LD      := $(if $(shell command -v mold 2>/dev/null),mold,$(OS_LD))
else
  LD      := ld
  OBJCOPY := objcopy
  OS_LD   := ld
endif

NASM := nasm

LDFLAGS := --gc-sections -s -z noexecstack -z noseparate-code
BUILD   := build

# MODEL_ARCH selects the bare-metal kernel: qwen3 (default, .asmbin v1/v2, Qwen3-0.6B) or
# qwen35 (-DQWEN35=1, .asmbin v3, Qwen3.5-2B: DeltaNet + gated attention). `make os-qwen35` builds the latter.
MODEL_ARCH ?= qwen3
ifeq ($(MODEL_ARCH),qwen35)
OS_SUFFIX := -qwen35
MODEL     ?= models/qwen35-2b-q8_0-v3.asmbin
# the ~2 GB module needs a 4G guest
RAM       ?= 4G
endif

# Portable defaults (override on CLI, e.g. make inference FAST_Q8=0)
FAST_Q8 ?= 1
AVX1    ?= 0
# SSE2=1: x86-64 BASELINE build of the bare-metal OS only (`make os`): no AVX/AVX2/FMA/F16C/
# SSSE3 at all, so it runs on any x86-64 CPU (Core 2, Athlon 64/Phenom, ...). Implies
# FAST_Q8=1 and uses shared/matmul_sse2.asm. The Linux phases are not ported:
#   make BUILD=build-sse2 SSE2=1 os
SSE2    ?= 0
ifeq ($(SSE2),1)
FAST_Q8 := 1
MATMUL_SRC := matmul_sse2
ifeq ($(AVX1),1)
$(error SSE2=1 and AVX1=1 are different baselines; pick one)
endif
else
MATMUL_SRC := matmul
endif
MODEL   ?= models/qwen3-0.6b-q8_0.asmbin
DATA    ?= data/tinyshakespeare.txt
SMP     ?= 16
RAM     ?= 2G
CMDLINE ?=
CHAT_SESSIONS ?= 1
# TLOG=1: bare-metal kernel with the token log and /tlog (tlog= tlog_wrap= boot options). Built in its
# own directory; without it the kernel has none of its code.
TLOG ?= 0

ifneq ($(words $(CHAT_SESSIONS)),1)
$(error CHAT_SESSIONS must be one integer from 1 to 4)
endif
ifeq ($(filter 1 2 3 4,$(CHAT_SESSIONS)),)
$(error CHAT_SESSIONS must be an integer from 1 to 4)
endif

# Host architecture. On x86_64 the targets below build the x86 projects. On
# aarch64, inference / test-math / check / all build the A64 port of project
# 01 instead (see "AArch64 port" below); projects 02-05 are x86-64 only.
#
# Compile-time kernel toggles:
#   FAST_Q8=1|0    x86 only: INT8xINT8 AVX2 kernel (default) or FP32 activations
#   AVX1=1         x86 only: Sandy Bridge / Ivy Bridge build (no AVX2, FMA, F16C;
#                  Q8_0 files only: no Q4 kernels, no Qwen3.5 build)
#   SSE2=1         x86 only: baseline build of the bare-metal OS (see above)
#   A64_EXACT=0|1  AArch64 only: fast kernel (default, Q8_VARIANT=rt|n) or the kernel
#                  that is bit-exact with the x86 FAST_Q8=1 build
HOST_ARCH := $(shell uname -m)

# Stamp file tracks FAST_Q8 / AVX1 / SSE2 compile-time toggles so toggling rebuilds cleanly
FAST_Q8_STAMP := $(BUILD)/.cfg_q8_$(FAST_Q8)_avx1_$(AVX1)_sse2_$(SSE2)
CHAT_SESSIONS_STAMP := $(BUILD)/.chat_sessions_$(CHAT_SESSIONS)

# --- Shared x86-64 NASM modules ---
SHARED_DIR := shared
AFLAGS     := -f elf64 -DFAST_Q8=$(FAST_Q8) -DAVX1=$(AVX1) -I$(SHARED_DIR)/

# --- Phase 1: Qwen3-0.6B Linux Inference Engine (static ELF) ---
P1_DIR  := 01-qwen3-inference
TARGET  := $(BUILD)/asm-llm
TEST    := $(BUILD)/test_math
TEST_Q4 := $(BUILD)/test_q4

P1_SHARED_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/threads.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/pretok.o \
	$(BUILD)/transformer.o \
	$(BUILD)/gguf.o \
	$(BUILD)/arch.o \
	$(BUILD)/jgram.o

P1_OBJS := $(P1_SHARED_OBJS) $(BUILD)/main.o

TEST_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_math.o

# Qwen3.5 build of the same engine (x86_64 hosts; rules in the Phase 1 section)
Q35_BUILD  := $(BUILD)/q35
Q35_TARGET := $(BUILD)/asm-llm-qwen35
Q35_AFLAGS := -f elf64 -DFAST_Q8=1 -DQWEN35=1 -I$(SHARED_DIR)/
Q35_OBJS   := $(foreach o,syscalls math matmul threads tokenizer pretok transformer gguf jgram main,$(Q35_BUILD)/$(o).o)

TEST_Q4_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_q4.o

TEST_Q8B := $(BUILD)/test_q8b
TEST_Q8B_OBJS := $(BUILD)/syscalls.o $(BUILD)/math.o $(BUILD)/matmul.o $(BUILD)/test_q8b.o
TEST_Q4KF := $(BUILD)/test_q4kf
TEST_Q4KF_OBJS := $(BUILD)/syscalls.o $(BUILD)/math.o $(BUILD)/matmul.o $(BUILD)/test_q4kf.o
TEST_Q8F := $(BUILD)/test_q8f
TEST_Q8F_OBJS := $(BUILD)/syscalls.o $(BUILD)/math.o $(BUILD)/matmul.o $(BUILD)/test_q8f.o

# --- Phase 2: Bare-Metal Bootable LLM OS (Multiboot 1 kernel) ---
P2_DIR     := 02-baremetal-os
ifeq ($(TLOG),1)
OS_SUFFIX := $(OS_SUFFIX)-tlog
endif
OS_BUILD   := $(BUILD)/os$(OS_SUFFIX)
OS_ELF64   := $(OS_BUILD)/asm-llm-os.elf64
OS_ELF     := $(BUILD)/asm-llm-os$(OS_SUFFIX).elf
OS_ISO     := $(BUILD)/asm-llm-os$(OS_SUFFIX).iso
OS_AFLAGS  := -f elf64 -DBARE_METAL -DFAST_Q8=$(FAST_Q8) -DAVX1=$(AVX1) -DSSE2=$(SSE2) -DMAX_CHAT_SESSIONS=$(CHAT_SESSIONS) -DTLOG=$(TLOG) -I$(SHARED_DIR)/ -I$(P2_DIR)/
ifeq ($(MODEL_ARCH),qwen35)
OS_AFLAGS  += -DQWEN35=1
ifneq ($(AVX1)$(SSE2),00)
$(error MODEL_ARCH=qwen35 has no AVX1=1 or SSE2=1 build (the Qwen3.5 kernels need AVX2 + FMA + F16C))
endif
endif
OS_LDFLAGS := -m elf_x86_64 -T $(P2_DIR)/linker.ld --gc-sections -s -z max-page-size=0x1000 -z noexecstack

OS_OBJS := \
	$(OS_BUILD)/boot.o \
	$(OS_BUILD)/drivers.o \
	$(OS_BUILD)/fbcon.o \
	$(OS_BUILD)/runtime.o \
	$(OS_BUILD)/smp.o \
	$(OS_BUILD)/cpupm.o \
	$(OS_BUILD)/kernel.o \
	$(OS_BUILD)/math.o \
	$(OS_BUILD)/matmul.o \
	$(OS_BUILD)/tokenizer.o \
	$(OS_BUILD)/transformer.o \
	$(OS_BUILD)/ctxshift.o \
	$(OS_BUILD)/usb2ps2.o \
	$(OS_BUILD)/xhci.o \
	$(OS_BUILD)/xhci_drivers_hid.o
ifeq ($(TLOG),1)
OS_OBJS += $(OS_BUILD)/tlog.o $(OS_BUILD)/tlogcmd.o
endif

# --- Phase 3: Pure x86-64 Mini-GPT Training & Inference Engine (static ELF) ---
P3_DIR       := 03-minigpt-train
TRAIN_BUILD  := $(BUILD)/train
TRAIN_TARGET := $(BUILD)/asm-gpt-train
TRAIN_AFLAGS := -f elf64 -I$(SHARED_DIR)/ -I$(P3_DIR)/

TRAIN_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(TRAIN_BUILD)/sgemm.o \
	$(TRAIN_BUILD)/kernels.o \
	$(TRAIN_BUILD)/model.o \
	$(TRAIN_BUILD)/tui.o \
	$(TRAIN_BUILD)/main.o

.PHONY: all inference inference-qwen35 test-math test-q4 check os os-qwen35 os-check os-iso os-iso-dual os-run isa-check train train-check check-all export-check qwen3-8b-check pretok-check clean

ifneq ($(HOST_ARCH),aarch64)

all: inference $(TEST) os train

# --- Phase 1 Targets ---
# MODEL_ARCH=qwen35 builds the Qwen3.5 engine (build/asm-llm-qwen35, below) instead.
ifeq ($(MODEL_ARCH),qwen35)
inference: $(Q35_TARGET)
else
inference: $(TARGET)
endif

test-math: $(TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(FAST_Q8_STAMP): | $(BUILD)
	rm -f $(BUILD)/.cfg_* $(BUILD)/.fast_q8_* && touch $@

$(CHAT_SESSIONS_STAMP): | $(BUILD)
	rm -f $(BUILD)/.chat_sessions_* && touch $@

$(BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_math.o: $(P1_DIR)/test_math.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(TARGET): $(P1_OBJS)
	$(LD) $(LDFLAGS) $(P1_OBJS) -o $@

$(TEST): $(TEST_OBJS)
	$(LD) $(LDFLAGS) $(TEST_OBJS) -o $@

$(BUILD)/pretok.o $(Q35_BUILD)/pretok.o: $(SHARED_DIR)/unicode.inc
$(BUILD)/matmul.o $(Q35_BUILD)/matmul.o $(OS_BUILD)/matmul.o: $(SHARED_DIR)/matmul_fast.inc $(SHARED_DIR)/matmul_q4kv.inc $(SHARED_DIR)/matmul_q4ka.inc $(SHARED_DIR)/matmul_q4kf.inc $(SHARED_DIR)/matmul_q4kfa.inc $(SHARED_DIR)/matmul_q4kf2.inc $(SHARED_DIR)/matmul_q6k.inc $(SHARED_DIR)/matmul_q8e.inc $(SHARED_DIR)/matmul_mx.inc
$(BUILD)/transformer.o $(Q35_BUILD)/transformer.o $(OS_BUILD)/transformer.o: $(SHARED_DIR)/gemma.inc $(SHARED_DIR)/gptoss.inc $(SHARED_DIR)/granite.inc

# Q4_0 / Q4_K x86 kernels against a NumPy reference (python3 + numpy)
$(BUILD)/test_q4.o: $(P1_DIR)/test_q4.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD) q4-avx-guard
	$(NASM) $(AFLAGS) $< -o $@

$(TEST_Q4): $(TEST_Q4_OBJS) | q4-avx-guard
	$(LD) $(LDFLAGS) $(TEST_Q4_OBJS) -o $@

.PHONY: q4-avx-guard
q4-avx-guard:
	@test "$(AVX1)" != 1 -a "$(SSE2)" != 1 || { echo "test-q4 has no AVX1/SSE2 build (Q4 kernels need AVX2+FMA+F16C)" >&2; exit 2; }

.PHONY: test-q4
test-q4: $(TEST_Q4)
	$(PYTHON) scripts/test_q4.py --bin $(TEST_Q4)

# Structured output: the grammar code (shared/jgram.asm) against the reference
# model (scripts/jgram_ref.py) through a test binary; test-jgram runs the ARM
# code (aarch64/jgram.s, under A64_RUN) beside it and compares the bytes.
TEST_JGRAM := $(BUILD)/test_jgram
$(BUILD)/test_jgram.o: $(P1_DIR)/test_jgram.asm | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(TEST_JGRAM): $(BUILD)/test_jgram.o $(BUILD)/jgram.o
	$(LD) $(LDFLAGS) $^ -o $@

.PHONY: test-jgram-x86 test-jgram
test-jgram-x86: $(TEST_JGRAM)
	$(PYTHON) scripts/test_jgram.py --bin $(TEST_JGRAM)

test-jgram: $(TEST_JGRAM) $(A64_JGRAM_TEST)
	$(PYTHON) scripts/test_jgram.py --bin $(TEST_JGRAM) --run "" --bin $(A64_JGRAM_TEST) --run "$(A64_RUN)"

# The schema compiler fuzzed against the reference, with time and memory
# limits (scripts/fuzz_jgram.py): adversarial and random schemas, walks of the
# accepted ones; FUZZ_VOCAB (an .asmbin or .gguf) also times the costliest
# masks on that vocabulary. fuzz-jgram-a64 is beside test-jgram-a64.
FUZZ_ARGS ?=
.PHONY: fuzz-jgram-x86
fuzz-jgram-x86: $(TEST_JGRAM)
	$(PYTHON) scripts/fuzz_jgram.py --bin $(TEST_JGRAM) $(if $(FUZZ_VOCAB),--vocab-from $(FUZZ_VOCAB)) $(FUZZ_ARGS)

# Batched Q8_0 kernels byte for byte: AVX2, AVX-512 VNNI (where the CPU has
# it) and the 1-token kernel (python3 + numpy). Q8B_FLAGS=--need-vnni fails
# on a CPU without VNNI; make bench-q8b times the two batched kernels.
Q8B_FLAGS ?=
$(BUILD)/test_q8b.o: $(P1_DIR)/test_q8b.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD) q4-avx-guard
	$(NASM) $(AFLAGS) $< -o $@

$(TEST_Q8B): $(TEST_Q8B_OBJS) | q4-avx-guard
	$(LD) $(LDFLAGS) $(TEST_Q8B_OBJS) -o $@

.PHONY: test-q8b bench-q8b test-q4kv bench-q4kv
test-q8b: $(TEST_Q8B)
	$(PYTHON) scripts/test_q8b.py --bin $(TEST_Q8B) $(Q8B_FLAGS)

bench-q8b: $(TEST_Q8B)
	$(PYTHON) scripts/test_q8b.py --bin $(TEST_Q8B) --bench

# Q4_K batched prefill (q4kv_batch_range, AVX-512 VNNI) and the AVX-512 VNNI
# 1-token kernel (q4k1v_body) against the AVX2 paths, Q4_0 the AVX2 path
# against the 1-token kernel, byte for byte; make bench-q4kv times them.
test-q4kv: $(TEST_Q8B)
	$(PYTHON) scripts/test_q4kv.py --bin $(TEST_Q8B) $(Q8B_FLAGS)

bench-q4kv: $(TEST_Q8B)
	$(PYTHON) scripts/test_q4kv.py --bin $(TEST_Q8B) --bench

# Fast Q4_K prompt chunks (q4kf, --fast / --fast-prompt) against a reference
# of their arithmetic, and the exact kernel for the tokens after q4kf_nf;
# make bench-q4kf times q4kf against the exact batched kernel.
$(BUILD)/test_q4kf.o: $(P1_DIR)/test_q4kf.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD) q4-avx-guard
	$(NASM) $(AFLAGS) $< -o $@

$(TEST_Q4KF): $(TEST_Q4KF_OBJS) | q4-avx-guard
	$(LD) $(LDFLAGS) $(TEST_Q4KF_OBJS) -o $@

.PHONY: test-q4kf bench-q4kf
test-q4kf: $(TEST_Q4KF)
	$(PYTHON) scripts/test_q4kf.py --bin $(TEST_Q4KF) $(Q8B_FLAGS)

bench-q4kf: $(TEST_Q4KF)
	$(PYTHON) scripts/test_q4kf.py --bin $(TEST_Q4KF) --bench

# Fast-mode kernels (--fast, shared/matmul_fast.inc) byte for byte: the batched
# kernel (AMX where the CPU has AMX-INT8, and VNNI) and the 1-token kernel
# against the reference row kernel, and against the ARM fast build's kernel
# (kt_a64-v19, the A5 family, under $(A64_RUN)) on the same inputs.
# Q8F_FLAGS=--need-amx fails on a CPU without AMX; make bench-q8f times them.
Q8F_FLAGS ?=
$(BUILD)/test_q8f.o: $(P1_DIR)/test_q8f.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD) q4-avx-guard
	$(NASM) $(AFLAGS) $< -o $@

$(TEST_Q8F): $(TEST_Q8F_OBJS) | q4-avx-guard
	$(LD) $(LDFLAGS) $(TEST_Q8F_OBJS) -o $@


check: $(TARGET)
	ls -la $(TARGET)
	file $(TARGET)
	readelf -d $(TARGET) || true
	wc -l $(SHARED_DIR)/*.asm $(SHARED_DIR)/*.inc $(P1_DIR)/*.asm

# Qwen3.5 build of the Linux engine: the same sources with -DQWEN35=1 (reads
# .asmbin v3 only), objects in build/q35. FAST_Q8=1 only.
#   make inference-qwen35   or   make inference MODEL_ARCH=qwen35
$(Q35_BUILD):
	mkdir -p $(Q35_BUILD)

$(Q35_BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc | $(Q35_BUILD)
	$(NASM) $(Q35_AFLAGS) $< -o $@

$(Q35_BUILD)/transformer.o: $(SHARED_DIR)/moe.inc

$(Q35_BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc | $(Q35_BUILD)
	$(NASM) $(Q35_AFLAGS) $< -o $@

$(Q35_TARGET): $(Q35_OBJS)
	$(LD) $(LDFLAGS) $(Q35_OBJS) -o $@

inference-qwen35: $(Q35_TARGET)

# --- Phase 2 Targets ---
$(OS_BUILD):
	mkdir -p $(OS_BUILD)

$(OS_BUILD)/%.o: $(P2_DIR)/%.asm $(P2_DIR)/os_constants.inc $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/fbcon.o: $(P2_DIR)/font8x8.inc

$(OS_BUILD)/boot.o $(OS_BUILD)/kernel.o: $(P2_DIR)/uefi_handoff.inc

# both are assembled with MAX_CHAT_SESSIONS: tlogcmd.o picks the current session's ring with it
$(OS_BUILD)/kernel.o $(OS_BUILD)/tlogcmd.o: $(CHAT_SESSIONS_STAMP)

$(OS_BUILD)/math.o: $(SHARED_DIR)/math.asm $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/matmul.o: $(SHARED_DIR)/$(MATMUL_SRC).asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tokenizer.o: $(SHARED_DIR)/tokenizer.asm $(SHARED_DIR)/constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/ctxshift.o: $(SHARED_DIR)/ctxshift.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tlog.o: $(SHARED_DIR)/tlog/tlog.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tlogcmd.o: $(P2_DIR)/tlog/tlogcmd.asm $(P2_DIR)/os_constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(foreach m,usb2ps2 xhci xhci_drivers_hid,$(OS_BUILD)/$(m).o): $(OS_BUILD)/%.o: $(SHARED_DIR)/usb/%.asm $(SHARED_DIR)/usb/xhci.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) -I$(SHARED_DIR)/usb/ $< -o $@

$(OS_BUILD)/transformer.o: $(SHARED_DIR)/transformer.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_ELF64): $(OS_OBJS) $(P2_DIR)/linker.ld
	$(OS_LD) $(OS_LDFLAGS) $(OS_OBJS) -o $@

$(OS_ELF): $(OS_ELF64)
	$(OBJCOPY) -O elf32-i386 $< $@

os: $(OS_ELF)

os-qwen35:
	$(MAKE) os MODEL_ARCH=qwen35

os-check: $(OS_ELF)
	ls -la $(OS_ELF)
	file $(OS_ELF)
	readelf -S $(OS_ELF)
	readelf -l $(OS_ELF)
	readelf -d $(OS_ELF) || true
	wc -l $(P2_DIR)/*.asm $(P2_DIR)/*.inc $(P2_DIR)/linker.ld

os-iso: $(OS_ELF)
	bash scripts/mkiso.sh "$(OS_ELF)" "$(MODEL)" "$(OS_ISO)" '$(CMDLINE)'

# Scan built binaries for instructions outside the selected baseline.
#   AVX1=1: Phase 1 + Phase 2 binaries against the AVX1 (Sandy Bridge) profile
#   SSE2=1: the Phase 2 kernel against the x86-64 SSE2 profile
# need-isa comes first, so a run without AVX1=1 / SSE2=1 stops before it rebuilds anything
ifeq ($(SSE2),1)
isa-check: need-isa $(OS_ELF)
	python3 scripts/check_isa.py --profile sse2 $(OS_ELF)
else
isa-check: need-isa $(TARGET) $(OS_ELF)
	python3 scripts/check_isa.py --profile avx1 $(TARGET) $(OS_ELF)
endif

.PHONY: need-isa
need-isa:
	@test "$(AVX1)" = 1 -o "$(SSE2)" = 1 || { echo "isa-check needs AVX1=1 or SSE2=1 (it scans the AVX1 / SSE2 binaries)" >&2; exit 2; }

# One ISO with a GRUB menu: MODEL on the default kernel (Qwen3) and MODEL2 on the qwen35 kernel
# (Qwen3.5-2B); needs a 4G+ VM
MODEL2  ?= models/qwen35-2b-q8_0-v3.asmbin
os-iso-dual:
	$(MAKE) os
	$(MAKE) os-qwen35
	KERNEL2=$(BUILD)/asm-llm-os-qwen35.elf MODEL2="$(MODEL2)" bash scripts/mkiso.sh $(BUILD)/asm-llm-os.elf "$(MODEL)" $(BUILD)/asm-llm-os-dual.iso '$(CMDLINE)'

os-run: $(OS_ELF)
	qemu-system-x86_64 -enable-kvm -cpu host -m $(RAM) -smp $(SMP) \
		-kernel $(OS_ELF) -initrd "$(MODEL)" \
		-append '$(CMDLINE)' -nographic

# --- Phase 3 Targets ---
$(TRAIN_BUILD):
	mkdir -p $(TRAIN_BUILD)

$(TRAIN_BUILD)/%.o: $(P3_DIR)/%.asm $(P3_DIR)/train_constants.inc $(SHARED_DIR)/constants.inc | $(TRAIN_BUILD)
	$(NASM) $(TRAIN_AFLAGS) $< -o $@

$(TRAIN_TARGET): $(TRAIN_OBJS)
	$(LD) $(LDFLAGS) $(TRAIN_OBJS) -o $@

train: $(TRAIN_TARGET)

# Phase 3 has its own AVX2 + FMA kernels; an AVX1 math.o would make a mixed, untested trainer
$(TRAIN_TARGET): | avx1-guard
.PHONY: avx1-guard
avx1-guard:
	@test "$(AVX1)" != 1 || { echo "Phase 3 (train) has no AVX1 build; build it without AVX1=1" >&2; exit 2; }

train-check: $(TRAIN_TARGET)
	ls -la $(TRAIN_TARGET)
	file $(TRAIN_TARGET)
	readelf -d $(TRAIN_TARGET) || true
	readelf -S $(TRAIN_TARGET)
	wc -l $(P3_DIR)/*.asm $(P3_DIR)/*.inc

check-all: check os-check train-check

# Upstream's Qwen3-8B shape/stride/untied-head contract; no large weights needed.
qwen3-8b-check:
	python3 scripts/test_qwen3_8b_geometry.py

# Exporter on fabricated checkpoints (no real weights): single file vs shards,
# tied lm_head.weight, an untied lm_head, engine loads the result.
export-check: qwen3-8b-check $(TARGET)
	python3 scripts/test_export.py --work $(BUILD)/export-test --engine $(TARGET)
	python3 scripts/test_verify_export_qwen35.py --work $(BUILD)/verify-qwen35-test

else
# --- aarch64 host: the documented top-level targets build the A64 port ---
# build/asm-llm and build/test_math are copies of the A64 binaries selected by
# A64_EXACT / Q8_VARIANT (defined in the AArch64 section).

all: inference test-math
	@echo "all: built project 01 for aarch64; 02-baremetal-os and 03-minigpt-train are x86-64 only (skipped)"

inference: $(TARGET)

test-math: $(TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(TARGET): $(BUILD)/a64/asm-llm | $(BUILD)
	cp $< $@

$(TEST): $(BUILD)/a64/test_math | $(BUILD)
	cp $< $@

check: $(TARGET)
	ls -la $(TARGET)
	file $(TARGET)
	readelf -d $(TARGET) || true
	wc -l aarch64/*.s aarch64/*.inc

check-all: check
	@echo "check-all: os-check and train-check are x86-64 only (skipped)"

os os-check os-iso os-run train train-check:
	@echo "make $@: x86-64 only (host is $(HOST_ARCH))"; exit 1

endif

# =============================================================================
# AArch64 port of project 01 (aarch64/, design and test notes in aarch64/DESIGN.md)
# =============================================================================
# Cross build on x86_64 (binutils A64_PREFIX, runner A64_RUN) or native build on
# aarch64 (no prefix needed, no runner). Explicit *-a64 targets work on both.
#
#   1. Toolchain and host          5. End-to-end tests (x86 recordings)
#   2. Engine build modes          6. Thread pool: tiny-spin builds, stress, soak
#   3. Engine binaries, variants   7. Fast-mode tests
#   4. Kernel golden tests         8. Worker mode, benchmark, front end, images

# --- 1. Toolchain and host ---------------------------------------------------
ifeq ($(HOST_ARCH),aarch64)
A64_PREFIX  ?=
A64_RUN     ?=
else
A64_PREFIX  ?= aarch64-linux-gnu-
A64_RUN     ?= qemu-aarch64 -cpu max
endif
X86_RUN     ?=
A64_AS      := $(A64_PREFIX)as
A64_LD      := $(A64_PREFIX)ld
A64_OBJCOPY := $(A64_PREFIX)objcopy
A64_NM      := $(A64_PREFIX)nm
A64_MARCH   ?= -march=armv8.2-a+dotprod+lse
# A64_PORTABLE=1: ARMv8.0-A build (no dotprod, no LSE) for Cortex-A72/A53
# boards such as the Radxa ROCK 4D. The exact kernel still produces the same
# bytes as x86: Q8DOT is an exact SDOT replacement, and the thread pool uses
# LL/SC instead of LSE atomics. The fast build takes Q8_VARIANT 1, 2 or 15
# (matmul.s refuses to assemble the four-row and the run-time-selected kernels)
# and runs Q4_0 / Q4_K, as the exact build does (with the default exact build's bytes).
# One BUILD directory holds the objects of one setting: every A64 object
# depends on a stamp that changes with A64_PORTABLE.
A64_PORTABLE ?= 0
ifeq ($(A64_PORTABLE),1)
A64_MARCH    := -march=armv8-a
A64_PORTABLE_DEFSYM := --defsym A64_PORTABLE=1
else ifeq ($(A64_PORTABLE),0)
A64_PORTABLE_DEFSYM :=
else
$(error A64_PORTABLE must be 0 or 1)
endif
A64_CLANG   ?= clang
PYTHON      ?= python3
GO          ?= $(shell command -v go 2>/dev/null || echo /usr/local/go/bin/go)
DOCKER      ?= docker
A64_DIR     := aarch64
A64_BUILD   := $(BUILD)/a64
A64_ASFLAGS := $(A64_MARCH) $(A64_PORTABLE_DEFSYM) $(if $(TFB_PF),--defsym TFB_PF_MAX=$(TFB_PF)) -I$(A64_DIR)
A64_LDFLAGS := -static -z noexecstack
A64_P1_LDFLAGS := -static $(LDFLAGS)

.PHONY: FORCE
FORCE:

$(A64_BUILD):
	mkdir -p $(A64_BUILD)

A64_PSTAMP  := $(A64_BUILD)/portable.stamp
$(A64_PSTAMP): FORCE | $(A64_BUILD)
	@echo '$(A64_PORTABLE)' | cmp -s - $@ || echo '$(A64_PORTABLE)' > $@

# Mode-independent objects: aarch64/*.s, and the test drivers in aarch64/tests/
$(A64_BUILD)/%.o: $(A64_DIR)/%.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

$(A64_BUILD)/transformer.o: $(A64_DIR)/moe.inc $(A64_DIR)/gemma.inc $(A64_DIR)/gptoss.inc
$(A64_BUILD)/%.o: $(A64_DIR)/tests/%.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

# --- 2. Engine build modes ---------------------------------------------------
# Q8 kernel (only matmul.o depends on it; assembled per mode into its own dir):
#   (default)     both, chosen at run time: --exact (the default), --fast,
#                 --fast-prompt, as on x86 (mmdual.s)       -> build/a64/dual/
#   A64_EXACT=1   the exact kernel only (smaller)            -> build/a64/exact/
#   A64_EXACT=0   the fast kernel only, Q8_VARIANT=rt|n      -> build/a64/fast/
#                 rt (default): run-time kernel selection (matmul.s Q8_RTSEL,
#                 q8sel.inc); n: one fixed variant
#   every variant in Q8_VARIANTS                              -> build/a64/var/
#   the run-time selection build, whatever Q8_VARIANT is      -> build/a64/rt/
# The golden tests (test-kernels-a64, test-e2e-a64) always use the exact kernel.
A64_EXACT   ?=
Q8_VARIANT  ?= rt
ifeq ($(A64_PORTABLE),1)
ifeq ($(Q8_VARIANT),rt)
$(warning A64_PORTABLE=1: run-time kernel selection needs SDOT; using Q8_VARIANT=15)
Q8_VARIANT := 15
endif
ifneq ($(filter 1 2 15,$(Q8_VARIANT)),$(Q8_VARIANT))
$(error A64_PORTABLE=1 supports Q8_VARIANT 1, 2 and 15 only: variants 16/19 (Q8_R=4) use v30/v31 as accumulators, which the portable SDOT emulation needs as scratch)
endif
endif
Q8_VARIANTS := 1 2 15 16 19
A64_MODE    := $(if $(filter 1,$(A64_EXACT)),exact,$(if $(filter 0,$(A64_EXACT)),fast,dual))
A64_XDIR    := $(A64_BUILD)/exact
A64_FDIR    := $(A64_BUILD)/fast
A64_VDIR    := $(A64_BUILD)/var
A64_RDIR    := $(A64_BUILD)/rt
A64_DDIR    := $(A64_BUILD)/dual
A64_MM_DEPS := $(A64_DIR)/matmul.s $(A64_DIR)/q8il.inc $(A64_DIR)/q8sel.inc $(A64_DIR)/q4.inc \
               $(A64_DIR)/q4il.inc $(A64_DIR)/q4ck.inc $(A64_DIR)/q4cm.inc $(A64_DIR)/q4kb.inc $(A64_DIR)/q4kp.inc $(A64_DIR)/q4kq8.inc $(A64_DIR)/q4kpm.inc $(A64_DIR)/q6k.inc $(A64_DIR)/mx.inc $(A64_DIR)/constants.inc
Q8_FAST_DEFSYM := $(if $(filter rt,$(Q8_VARIANT)),--defsym Q8_RTSEL=1,--defsym Q8_VARIANT=$(Q8_VARIANT))
# objcopy makes matmul's file-local shared state visible to the test drivers only
KT_GLOBALS  := --globalize-symbol=q8_xq --globalize-symbol=q8_xs --globalize-symbol=g_fp16_scales \
               --globalize-symbol=q8_xsum

$(A64_XDIR) $(A64_FDIR) $(A64_VDIR) $(A64_RDIR) $(A64_DDIR):
	mkdir -p $@

# Both modes in one object: matmul.s assembled exact and fast with A64_DUAL
# (the data the engine reads directly left to mmdual.s), every defined global
# renamed mx_* / mf_*, linked with the stubs of mmdual.s.
$(A64_DDIR)/mx.o: $(A64_MM_DEPS) $(A64_PSTAMP) | $(A64_DDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=1 --defsym A64_DUAL=1 $< -o $@.tmp
	$(A64_NM) -g --defined-only $@.tmp | awk '{print $$3" mx_"$$3}' > $@.syms
	$(A64_OBJCOPY) --redefine-syms=$@.syms $@.tmp $@
	rm -f $@.tmp $@.syms

$(A64_DDIR)/mf.o: $(A64_MM_DEPS) $(A64_FDIR)/.variant_$(Q8_VARIANT) $(A64_PSTAMP) | $(A64_DDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=0 $(Q8_FAST_DEFSYM) --defsym A64_DUAL=1 $< -o $@.tmp
	$(A64_NM) -g --defined-only $@.tmp | awk '{print $$3" mf_"$$3}' > $@.syms
	$(A64_OBJCOPY) --redefine-syms=$@.syms $@.tmp $@
	rm -f $@.tmp $@.syms

$(A64_DDIR)/mmdual.o: $(A64_DIR)/mmdual.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_DDIR)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

$(A64_DDIR)/matmul.o: $(A64_DDIR)/mx.o $(A64_DDIR)/mf.o $(A64_DDIR)/mmdual.o
	$(A64_LD) -r $^ -o $@

$(A64_XDIR)/matmul.o: $(A64_MM_DEPS) $(A64_PSTAMP) | $(A64_XDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=1 $< -o $@

$(A64_FDIR)/.variant_$(Q8_VARIANT): | $(A64_FDIR)
	rm -f $(A64_FDIR)/.variant_* && touch $@

$(A64_FDIR)/matmul.o: $(A64_MM_DEPS) $(A64_FDIR)/.variant_$(Q8_VARIANT) $(A64_PSTAMP) | $(A64_FDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=0 $(Q8_FAST_DEFSYM) $< -o $@

$(A64_RDIR)/matmul.o: $(A64_MM_DEPS) $(A64_PSTAMP) | $(A64_RDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=0 --defsym Q8_RTSEL=1 $< -o $@

$(A64_RDIR)/matmul_t.o: $(A64_RDIR)/matmul.o
	$(A64_OBJCOPY) $(KT_GLOBALS) $< $@

$(A64_VDIR)/matmul-v%.o: $(A64_MM_DEPS) $(A64_PSTAMP) | $(A64_VDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=0 --defsym Q8_VARIANT=$* $< -o $@

$(A64_XDIR)/matmul_t.o: $(A64_XDIR)/matmul.o
	$(A64_OBJCOPY) $(KT_GLOBALS) $< $@

$(A64_VDIR)/matmul_t-v%.o: $(A64_VDIR)/matmul-v%.o
	$(A64_OBJCOPY) $(KT_GLOBALS) $< $@

.PRECIOUS: $(A64_VDIR)/matmul-v%.o $(A64_VDIR)/matmul_t-v%.o

# Thread-pool knobs (assemble time, defaults in threads.s; DESIGN.md "Tuning knobs"):
#   A64_SPIN_LIMIT=N         poll-count cap, workers and join (default 1000000)
#   A64_SPIN_US=N            fixed worker spin budget, microseconds (default: chosen
#                            at tp_init, 500 if threads <= usable CPUs, else 50)
#   A64_JOIN_SPIN_US=N       fixed main-thread join spin budget (default: as above)
#   A64_STATIC_PARTITION=1   x86 static per-tid partition instead of dynamic claiming
#   A64_MM_CHUNK_MIN=N       min rows per matmul chunk (default 16)
#   A64_CHUNKS_PER_THREAD=N  target matmul chunks per thread (default 4)
#   A64_ATTN_CHUNK=N         heads per attention chunk (default 1)
#   A64_POOL=0               the shared claim word instead of per-thread ranges
#   A64_NCH=N                chunks per thread's range (default 4)
#   A64_STEAL_WIN=N          ranges a thread takes leftovers from, its own included (default 8)
#   A64_MM_UNIT_SHIFT=N      matmul ranges and chunks in units of 2^N rows (default 2)
#   A64_SPIN_ISB=1           isb in the workers' wait for a job (default 0)
#   A64_TP_PROF=1            timing build: per-job times to stderr at tp_shutdown
# A stamp file rebuilds threads.o when the set of values changes.
A64_TP_KNOBS    := A64_SPIN_LIMIT A64_SPIN_US A64_JOIN_SPIN_US A64_STATIC_PARTITION \
                   A64_MM_CHUNK_MIN A64_CHUNKS_PER_THREAD A64_ATTN_CHUNK \
                   A64_POOL A64_NCH A64_STEAL_WIN A64_TP_PROF A64_SPIN_ISB A64_MM_UNIT_SHIFT
A64_SPIN_DEFSYM := $(foreach k,$(A64_TP_KNOBS),$(if $(strip $($(k))),--defsym $(k)=$(strip $($(k)))))

$(A64_BUILD)/spin.stamp: FORCE | $(A64_BUILD)
	@echo '$(strip $(A64_SPIN_DEFSYM))' | cmp -s - $@ || echo '$(strip $(A64_SPIN_DEFSYM))' > $@

$(A64_BUILD)/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc $(A64_BUILD)/spin.stamp $(A64_PSTAMP) | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $(strip $(A64_SPIN_DEFSYM)) $< -o $@

# --- 3. Engine binaries, variants --------------------------------------------
#   build/a64/asm-llm                  A64_EXACT-selected binary (relinked on mode change)
#   build/a64/exact/asm-llm, fast/     both modes side by side (fast uses Q8_VARIANT)
#   build/a64/var/{asm-llm,q8_bench,kt_a64}-vN   every Q8_VARIANTS entry (+ q8_bench-exact)
A64_TARGET       := $(A64_BUILD)/asm-llm
A64_EXACT_TARGET := $(A64_XDIR)/asm-llm
A64_DUAL_TARGET  := $(A64_DDIR)/asm-llm
A64_FAST_TARGET  := $(A64_FDIR)/asm-llm
A64_P1_OBJS      := $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_BUILD)/$(A64_MODE)/matmul.o \
                    $(A64_BUILD)/threads.o $(A64_BUILD)/tokenizer.o $(A64_BUILD)/pretok.o $(A64_BUILD)/transformer.o \
                    $(A64_BUILD)/loader.o $(A64_BUILD)/gguf.o $(A64_BUILD)/arch.o $(A64_BUILD)/jgram.o \
                    $(A64_BUILD)/main.o
A64_COMMON_OBJS  := $(filter-out %/matmul.o,$(A64_P1_OBJS))
# same link order as A64_P1_OBJS, so build/a64/asm-llm equals the per-mode binary
A64_P1_TMPL      := $(foreach o,$(A64_P1_OBJS),$(if $(filter %/matmul.o,$(o)),@MM@,$(o)))
A64_OBJS         := $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_XDIR)/matmul.o
A64_KT           := $(A64_BUILD)/kt_a64
A64_TESTMATH     := $(A64_BUILD)/test_math
A64_VAR_LLM      := $(foreach v,$(Q8_VARIANTS),$(A64_VDIR)/asm-llm-v$(v))
A64_VAR_BENCH    := $(foreach v,$(Q8_VARIANTS),$(A64_VDIR)/q8_bench-v$(v)) $(A64_VDIR)/q8_bench-exact
A64_VAR_KT       := $(foreach v,$(Q8_VARIANTS),$(A64_VDIR)/kt_a64-v$(v))

.PHONY: inference-a64 inference-a64-exact inference-a64-fast check-a64 a64-objs a64-variants \
        q8-bench-a64 check-a64-clang check-a64-clang-fast

inference-a64: $(A64_TARGET)
inference-a64-exact: $(A64_EXACT_TARGET)
inference-a64-fast: $(A64_FAST_TARGET)

$(A64_BUILD)/.mode_$(A64_MODE): | $(A64_BUILD)
	rm -f $(A64_BUILD)/.mode_* && touch $@

$(A64_TARGET): $(A64_P1_OBJS) $(A64_BUILD)/.mode_$(A64_MODE)
	$(A64_LD) $(A64_P1_LDFLAGS) $(A64_P1_OBJS) -o $@

$(A64_EXACT_TARGET): $(subst @MM@,$(A64_XDIR)/matmul.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

$(A64_FAST_TARGET): $(subst @MM@,$(A64_FDIR)/matmul.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

$(A64_DUAL_TARGET): $(subst @MM@,$(A64_DDIR)/matmul.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

$(A64_VDIR)/asm-llm-v%: $(subst @MM@,$(A64_VDIR)/matmul-v%.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

$(A64_RDIR)/asm-llm: $(subst @MM@,$(A64_RDIR)/matmul.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

# Kernel-test drivers of the run-time selection build: kt_a64 with every call
# forced to one kernel (tests/kt_sel.s, KT_KERNEL = index in RT_KERNELS, which
# is the kernel id order of q8sel.inc).
RT_KERNELS := r1legacy r1none r2pf512 il16sdot il8mmla il4sdot
RT_KID_r1legacy := 0
RT_KID_r1none   := 1
RT_KID_r2pf512  := 2
RT_KID_il16sdot := 3
RT_KID_il8mmla  := 4
RT_KID_il4sdot  := 5

$(A64_RDIR)/kt_sel-%.o: $(A64_DIR)/tests/kt_sel.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_RDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym KT_KERNEL=$(RT_KID_$*) $< -o $@

$(A64_RDIR)/kt_a64-%: $(A64_BUILD)/kt_a64.o $(A64_RDIR)/kt_sel-%.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_RDIR)/matmul_t.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

.PRECIOUS: $(A64_RDIR)/kt_sel-%.o

# The same for the Q4 kernels (ids of q8sel.inc); the Q8 kernel stays r2pf512.
Q4_KERNELS := q4r1 q4il
Q4_KID_q4r1 := 0
Q4_KID_q4il := 1

$(A64_RDIR)/kt_selq4-%.o: $(A64_DIR)/tests/kt_sel.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_RDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym KT_KERNEL=2 --defsym KT_Q4KERNEL=$(Q4_KID_$*) $< -o $@

$(A64_RDIR)/kt_a64-q4%: $(A64_BUILD)/kt_a64.o $(A64_RDIR)/kt_selq4-q4%.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_RDIR)/matmul_t.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

.PRECIOUS: $(A64_RDIR)/kt_selq4-%.o

$(A64_VDIR)/q8_bench-v%: $(A64_BUILD)/q8_bench.o $(A64_BUILD)/syscalls.o $(A64_VDIR)/matmul-v%.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_VDIR)/q8_bench-exact: $(A64_BUILD)/q8_bench.o $(A64_BUILD)/syscalls.o $(A64_XDIR)/matmul.o | $(A64_VDIR)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

# q8_bench on the run-time selection build: the Q4 kernels by name (q4r1, q4il)
$(A64_RDIR)/q8_bench: $(A64_BUILD)/q8_bench.o $(A64_BUILD)/syscalls.o $(A64_RDIR)/matmul.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_VDIR)/kt_a64-v%: $(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_VDIR)/matmul_t-v%.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_KT): $(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_XDIR)/matmul_t.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_TESTMATH): $(A64_BUILD)/test_math.o $(A64_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

a64-objs: $(A64_OBJS)
a64-variants: $(A64_VAR_LLM) $(A64_VAR_BENCH) $(A64_VAR_KT)
q8-bench-a64: $(A64_VAR_BENCH) $(A64_RDIR)/q8_bench

# Tunable kernel (Q8_VARIANT=0, knobs in matmul.s "Tunable build"); several
# names coexist, only matmul.o is per name:
#   make tune-a64 TUNE_NAME=r1-pf512 TUNE="Q8T_R=1 Q8T_LEGACYPF=0 Q8T_PFD=512"
#   -> build/a64/tune/<name>/{asm-llm,q8_bench} (+ kt_a64 via tune-kt-a64)
TUNE_NAME   ?= default
TUNE        ?=
A64_TDIR    := $(A64_BUILD)/tune/$(TUNE_NAME)
TUNE_DEFSYM := --defsym A64_EXACT=0 --defsym Q8_VARIANT=0 $(foreach d,$(TUNE),--defsym $(d))

.PHONY: tune-a64 tune-kt-a64

$(A64_TDIR)/tune.stamp: FORCE
	@mkdir -p $(A64_TDIR)
	@echo '$(strip $(TUNE_DEFSYM))' | cmp -s - $@ || echo '$(strip $(TUNE_DEFSYM))' > $@

$(A64_TDIR)/matmul.o: $(A64_MM_DEPS) $(A64_TDIR)/tune.stamp $(A64_PSTAMP)
	$(A64_AS) $(A64_ASFLAGS) $(TUNE_DEFSYM) $< -o $@

$(A64_TDIR)/matmul_t.o: $(A64_TDIR)/matmul.o
	$(A64_OBJCOPY) $(KT_GLOBALS) $< $@

$(A64_TDIR)/asm-llm: $(subst @MM@,$(A64_TDIR)/matmul.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

$(A64_TDIR)/q8_bench: $(A64_BUILD)/q8_bench.o $(A64_BUILD)/syscalls.o $(A64_TDIR)/matmul.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_TDIR)/kt_a64: $(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_TDIR)/matmul_t.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

tune-a64: $(A64_TDIR)/asm-llm $(A64_TDIR)/q8_bench
	@echo "tune-a64: $(A64_TDIR) [$(strip $(TUNE))]"
tune-kt-a64: $(A64_TDIR)/kt_a64

check-a64: $(A64_TARGET)
	ls -la $(A64_TARGET)
	file $(A64_TARGET)
	readelf -d $(A64_TARGET) || true
	wc -l $(A64_DIR)/*.s $(A64_DIR)/*.inc

# Every A64 source, and matmul.s in every fast variant, must also assemble with
# clang's integrated assembler.
check-a64-clang: check-a64-clang-fast | $(A64_BUILD)
	mkdir -p $(A64_BUILD)/clang
	@set -e; for f in $(A64_DIR)/*.s $(A64_DIR)/tests/*.s; do \
		echo "clang -c $$f"; \
		$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) -c $$f \
			-o $(A64_BUILD)/clang/$$(basename $$f .s).o; \
	done
	@echo "clang -c $(A64_DIR)/threads.s (A64_SPIN_US=123 A64_JOIN_SPIN_US=77)"
	@$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) \
		-Wa,-defsym,A64_SPIN_US=123 -Wa,-defsym,A64_JOIN_SPIN_US=77 -c $(A64_DIR)/threads.s \
		-o $(A64_BUILD)/clang/threads-fixed.o
	@set -e; for f in threads transformer main; do \
		echo "clang -c $(A64_DIR)/$$f.s (A64_TRACE=1)"; \
		$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) \
			-Wa,-defsym,A64_TRACE=1 -c $(A64_DIR)/$$f.s -o $(A64_BUILD)/clang/$$f-trace.o; \
	done
	@echo "check-a64-clang: all A64 sources assemble with clang"

check-a64-clang-fast: | $(A64_BUILD)
	mkdir -p $(A64_BUILD)/clang
	@set -e; for v in $(Q8_VARIANTS); do \
		echo "clang -c $(A64_DIR)/matmul.s (A64_EXACT=0 Q8_VARIANT=$$v)"; \
		$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) \
			-Wa,-defsym,A64_EXACT=0 -Wa,-defsym,Q8_VARIANT=$$v -c $(A64_DIR)/matmul.s \
			-o $(A64_BUILD)/clang/matmul-v$$v.o; \
	done
	@echo "clang -c $(A64_DIR)/matmul.s (A64_EXACT=0 Q8_RTSEL=1)"
	@$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) \
		-Wa,-defsym,A64_EXACT=0 -Wa,-defsym,Q8_RTSEL=1 -c $(A64_DIR)/matmul.s -o $(A64_BUILD)/clang/matmul-rt.o
	@set -e; for c in $(TUNE_TESTS); do \
		echo "clang -c $(A64_DIR)/matmul.s (tunable $$c)"; \
		$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) \
			-Wa,-defsym,A64_EXACT=0 -Wa,-defsym,Q8_VARIANT=0 \
			$$(echo $${c#*/} | tr , '\n' | sed 's/^/-Wa,-defsym,/') -c $(A64_DIR)/matmul.s \
			-o $(A64_BUILD)/clang/matmul-tune.o; \
	done
	@echo "check-a64-clang-fast: all fast variants assemble with clang"

# --- 4. Kernel golden tests --------------------------------------------------
# Step 1 (x86 host: nasm, AVX2/FMA/F16C, or X86_RUN): run the x86 kernels and
# write portable golden vectors to $(GOLDEN). Step 2 (any host, python3 stdlib):
# compare the A64 kernels byte for byte. On x86 step 1 runs automatically;
# elsewhere $(GOLDEN) must already exist (make golden-pack on x86; on aarch64
# make test-a64-native GOLDEN=<tarball> runs every suite from it).
# KERNEL=name[,name] selects groups.
GOLDEN      ?= $(BUILD)/golden
KERNEL      ?=
KT_X86      := $(BUILD)/kt/x86

.PHONY: golden-x86 golden-kernels-pack test-kernels-a64 test-kernels-a64-list test-math-a64

$(KT_X86):
	mkdir -p $(KT_X86)

# -DQWEN35=1: math.asm then also holds the Qwen3.5 kernels (the Qwen3 ones
# assemble to the same code either way). Rebuilt when the driver changes, so
# objects from before the driver used those kernels are not reused.
$(KT_X86)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(A64_DIR)/tests/kt_x86.asm | $(KT_X86)
	$(NASM) -f elf64 -DFAST_Q8=1 -DQWEN35=1 -I$(SHARED_DIR)/ $< -o $@

$(KT_X86)/matmul_t.o: $(KT_X86)/matmul.o
	$(OBJCOPY) $(KT_GLOBALS) $< $@

$(KT_X86)/kt_x86.o: $(A64_DIR)/tests/kt_x86.asm $(SHARED_DIR)/constants.inc | $(KT_X86)
	$(NASM) -f elf64 -I$(SHARED_DIR)/ $< -o $@

$(KT_X86)/test_math.o: $(P1_DIR)/test_math.asm $(SHARED_DIR)/constants.inc | $(KT_X86)
	$(NASM) -f elf64 -DFAST_Q8=1 -I$(SHARED_DIR)/ $< -o $@

$(KT_X86)/kt_x86: $(KT_X86)/kt_x86.o $(KT_X86)/syscalls.o $(KT_X86)/math.o $(KT_X86)/matmul_t.o
	$(LD) -z noexecstack $^ -o $@

$(KT_X86)/test_math: $(KT_X86)/test_math.o $(KT_X86)/syscalls.o $(KT_X86)/math.o $(KT_X86)/matmul.o
	$(LD) -z noexecstack $^ -o $@

$(GOLDEN)/MANIFEST.json: $(KT_X86)/kt_x86 $(KT_X86)/test_math $(A64_DIR)/tests/gen_golden.py
	rm -rf $(GOLDEN)
	$(PYTHON) -W ignore $(A64_DIR)/tests/gen_golden.py --x86 $(KT_X86)/kt_x86 \
		--test-math $(KT_X86)/test_math --x86-run "$(X86_RUN)" --out $(GOLDEN)

golden-x86: $(GOLDEN)/MANIFEST.json

golden-kernels-pack: $(GOLDEN)/MANIFEST.json
	tar czf $(BUILD)/golden.tar.gz -C $(dir $(GOLDEN)) $(notdir $(GOLDEN))
	@ls -la $(BUILD)/golden.tar.gz

ifeq ($(HOST_ARCH),x86_64)
GOLDEN_DEP := $(GOLDEN)/MANIFEST.json
else
GOLDEN_DEP := golden-check
endif

# Other hosts never record: say what is missing instead of failing later.
.PHONY: golden-check golden-e2e-check
golden-check:
	@test -f $(GOLDEN)/MANIFEST.json || { echo "missing $(GOLDEN)/MANIFEST.json: kernel goldens are recorded on x86 (make golden-pack there, then make test-a64-native GOLDEN=<tarball> here)"; exit 1; }
golden-e2e-check:
	@test -f $(GOLDEN_E2E)/MANIFEST.json || { echo "missing $(GOLDEN_E2E)/MANIFEST.json: e2e recordings and synthetic models are made on x86 (make golden-pack there, then make test-a64-native GOLDEN=<tarball> here)"; exit 1; }

test-kernels-a64: $(A64_KT) $(A64_TESTMATH) $(GOLDEN_DEP)
	$(PYTHON) $(A64_DIR)/tests/cmp_golden.py --a64 $(A64_KT) --test-math $(A64_TESTMATH) \
		--a64-run "$(A64_RUN)" --golden $(GOLDEN) --kernel "$(KERNEL)"

test-kernels-a64-list:
	$(PYTHON) $(A64_DIR)/tests/cmp_golden.py --a64 $(A64_KT) --golden $(GOLDEN) --list

# Accuracy of the A64 kernels against the NumPy references in scripts/test_math.py
# (byte equality with x86 test_math is part of test-kernels-a64).
test-math-a64: $(A64_TESTMATH)
	printf '#!/bin/sh\nexec $(A64_RUN) "%s" "$$@"\n' "$(abspath $(A64_TESTMATH))" > $(A64_BUILD)/test_math.run
	chmod +x $(A64_BUILD)/test_math.run
	$(PYTHON) scripts/test_math.py $(A64_BUILD)/test_math.run

# --- 5. End-to-end tests (aarch64/tests/e2e.py) ------------------------------
# Step 1 (x86 host): synthetic models + x86 recordings -> $(GOLDEN_E2E).
# Step 2 (any host, python3 stdlib): the A64 binary over the same matrix, byte
# compare. E2E=<regex> selects cases ($$ for a literal $), E2E_JOBS=N parallel
# runs, E2E_TIMEOUT seconds per invocation.
GOLDEN_E2E  ?= $(BUILD)/golden-e2e
E2E         ?=
E2E_JOBS    ?=
E2E_FLAGS   ?=
ifeq ($(strip $(A64_RUN)),)
E2E_TIMEOUT ?= 40
else
E2E_TIMEOUT ?= 600
endif
E2E_PY      := $(A64_DIR)/tests/e2e.py
SYNTH_PY    := $(A64_DIR)/tests/gen_synth_model.py

.PHONY: golden-e2e-x86 golden-e2e-pack test-e2e-a64 test-e2e-a64-list

$(GOLDEN_E2E)/MANIFEST.json: $(TARGET) $(SYNTH_PY) $(E2E_PY)
	@test "$(HOST_ARCH)" = x86_64 || { echo "golden-e2e-x86 records the x86 binary: x86_64 host only"; exit 1; }
	@test "$(FAST_Q8)" = 1 || { echo "golden-e2e-x86 needs FAST_Q8=1"; exit 1; }
	rm -rf $(GOLDEN_E2E)
	$(PYTHON) $(SYNTH_PY) --out $(GOLDEN_E2E)/models
	$(PYTHON) $(E2E_PY) record --bin $(TARGET) --run "$(X86_RUN)" --golden $(GOLDEN_E2E) \
		--timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

golden-e2e-x86: $(GOLDEN_E2E)/MANIFEST.json

golden-e2e-pack: $(GOLDEN_E2E)/MANIFEST.json
	tar czf $(BUILD)/golden-e2e.tar.gz -C $(dir $(GOLDEN_E2E)) $(notdir $(GOLDEN_E2E))
	@ls -la $(BUILD)/golden-e2e.tar.gz

ifeq ($(HOST_ARCH),x86_64)
GOLDEN_E2E_DEP := $(GOLDEN_E2E)/MANIFEST.json
else
GOLDEN_E2E_DEP := golden-e2e-check
endif

test-e2e-a64: $(A64_EXACT_TARGET) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(E2E_PY) compare --bin $(A64_EXACT_TARGET) --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter "$(E2E)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS)) $(E2E_FLAGS)

test-e2e-a64-list:
	$(PYTHON) $(E2E_PY) list --golden $(GOLDEN_E2E)

# --- 5b. Qwen3.5 (.asmbin v3) --------------------------------------------------
# Same flow as section 5 with its own golden directory: gen_synth_model.py
# --arch qwen35 writes the v3 fixtures, the x86 Qwen3.5 build
# (build/asm-llm-qwen35) is recorded over e2e.py's qwen35 matrix, and the A64
# engine (one binary for v1 / v2 / v3) is compared with it.
#   test-q35-e2e-a64     exact build, byte for byte against the x86 recordings
#   test-q35-fast-a64    fast build against the recordings (fast_e2e.py rules)
#   test-q35-rt-a64      every selectable kernel, then every kernel with the
#                        NUMA copy, against the V19 engine: same bytes
#   test-q35-ref         engines against the numpy reference of the model
#                        (aarch64/tests/q35_ref.py; python3 + numpy)
#   test-q35-worker-a64  worker protocol on a v3 model (test-q35-worker-x86:
#                        the x86 Qwen3.5 build)
#   test-q35-server      HTTP front end on a v3 model (needs Go; -x86 likewise)
#   (test-export, section 8, also exports a fabricated Qwen3.5 checkpoint)
#   test-q35-a64         all of the a64 ones
# Q35=<regex> selects cases, as E2E does in section 5.
GOLDEN_Q35 ?= $(BUILD)/golden-q35
Q35        ?=
Q35_REF_PY := $(A64_DIR)/tests/q35_ref.py

.PHONY: golden-q35-x86 golden-q35-check test-q35-e2e-a64 test-q35-fast-a64 test-q35-rt-a64 test-q35-ref \
        test-q35-worker-a64 test-q35-worker-x86 test-q35-server test-q35-server-x86 test-q35-a64

$(GOLDEN_Q35)/MANIFEST.json: $(Q35_TARGET) $(SYNTH_PY) $(E2E_PY)
	@test "$(HOST_ARCH)" = x86_64 || { echo "golden-q35-x86 records the x86 binary: x86_64 host only"; exit 1; }
	rm -rf $(GOLDEN_Q35)
	$(PYTHON) $(SYNTH_PY) --arch qwen35 --out $(GOLDEN_Q35)/models
	$(PYTHON) $(E2E_PY) record --matrix qwen35 --bin $(Q35_TARGET) --run "$(X86_RUN)" --golden $(GOLDEN_Q35) \
		$(if $(E2E_JOBS),-j $(E2E_JOBS))

golden-q35-x86: $(GOLDEN_Q35)/MANIFEST.json

golden-q35-check:
	@test -f $(GOLDEN_Q35)/MANIFEST.json || { echo "missing $(GOLDEN_Q35)/MANIFEST.json: the Qwen3.5 recordings and models are made on x86 (make golden-pack there, then make test-a64-native GOLDEN=<tarball> here)"; exit 1; }

ifeq ($(HOST_ARCH),x86_64)
GOLDEN_Q35_DEP := $(GOLDEN_Q35)/MANIFEST.json
else
GOLDEN_Q35_DEP := golden-q35-check
endif

test-q35-e2e-a64: $(A64_EXACT_TARGET) $(GOLDEN_Q35_DEP)
	$(PYTHON) $(E2E_PY) compare --bin $(A64_EXACT_TARGET) --run "$(A64_RUN)" --golden $(GOLDEN_Q35) \
		--filter "$(Q35)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

test-q35-fast-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(GOLDEN_Q35_DEP)
	$(PYTHON) $(FAST_E2E_PY) --fast $(A64_FAST_TARGET) --exact $(A64_EXACT_TARGET) --run "$(A64_RUN)" \
		--golden $(GOLDEN_Q35) --filter "$(Q35)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

test-q35-rt-a64: $(A64_RDIR)/asm-llm $(A64_VDIR)/asm-llm-v19 $(GOLDEN_Q35_DEP)
	$(PYTHON) $(RT_SEL_PY) e2e --rt $(A64_RDIR)/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 \
		--kernels "$(RT_KERNELS)" --run "$(A64_RUN)" --golden $(GOLDEN_Q35) --filter "$(Q35)" \
		--timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))
	$(PYTHON) $(RT_SEL_PY) e2e --rt $(A64_RDIR)/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --rt-args="--numa-interleave=1" \
		--kernels "$(RT_KERNELS)" --run "$(A64_RUN)" --golden $(GOLDEN_Q35) --filter "$(Q35)" \
		--timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

test-q35-ref: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(if $(filter x86_64,$(HOST_ARCH)),$(Q35_TARGET)) $(GOLDEN_Q35_DEP)
	$(PYTHON) $(Q35_REF_PY) --models $(GOLDEN_Q35)/models \
		$(if $(filter x86_64,$(HOST_ARCH)),--engine "x86=$(X86_RUN) $(Q35_TARGET)") \
		--engine "a64-exact=$(A64_RUN) $(A64_EXACT_TARGET)" --engine "a64-fast=$(A64_RUN) $(A64_FAST_TARGET)"

# The two .asmbin version 3 layouts (Qwen3.5 / Qwen3 with Q4 tensors) against
# every engine: each x86 build refuses the other layout by name, ARM runs
# both, files that mix the two are one error line everywhere.
.PHONY: test-v3-cross
test-v3-cross: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET)) $(GOLDEN_E2E_DEP) $(GOLDEN_Q35_DEP)
	$(PYTHON) $(A64_DIR)/tests/v3_cross.py --models $(GOLDEN_E2E)/models --models35 $(GOLDEN_Q35)/models \
		$(if $(filter x86_64,$(HOST_ARCH)),--x86 $(TARGET) --x86-q35 $(Q35_TARGET) --x86-run "$(X86_RUN)") \
		--a64 a64-exact=$(A64_EXACT_TARGET) --a64 a64-fast=$(A64_FAST_TARGET) --a64-run "$(A64_RUN)"

test-q35-worker-a64: $(WORKER_BIN) $(GOLDEN_Q35_DEP)
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --arch qwen35 --bin $(WORKER_BIN) --models $(GOLDEN_Q35)/models \
		--run "$(A64_RUN)" $(WORKER_ARGS)

test-q35-worker-x86: $(Q35_TARGET) $(GOLDEN_Q35_DEP)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --arch qwen35 --bin $(Q35_TARGET) --models $(GOLDEN_Q35)/models \
		--run "$(X86_RUN)" $(WORKER_ARGS)

# The HTTP front end with a v3 model: its chat template uses the ids of the
# engine's READY frame (go test, as test-server).
test-q35-server: $(A64_TARGET) $(GOLDEN_Q35_DEP)
	cd server && ASMLLM_ENGINE=$(abspath $(A64_TARGET)) ASMLLM_MODEL=$(abspath $(GOLDEN_Q35))/models/synth-q1-v3.asmbin \
		ENGINE_RUN="$(A64_RUN)" $(GO_ENV) $(GO) test -count=1 ./...

test-q35-server-x86: $(Q35_TARGET) $(GOLDEN_Q35_DEP)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	cd server && ASMLLM_ENGINE=$(abspath $(Q35_TARGET)) ASMLLM_MODEL=$(abspath $(GOLDEN_Q35))/models/synth-q1-v3.asmbin \
		ENGINE_RUN="$(X86_RUN)" $(GO_ENV) $(GO) test -count=1 ./...

test-q35-a64: test-q35-e2e-a64 test-q35-fast-a64 test-q35-rt-a64 test-q35-ref test-q35-worker-a64

# --- 6. Thread pool: tiny-spin builds, stress driver, isolation, soak ---------
# build/a64/tiny/ binaries use A64_SPIN_LIMIT=$(A64_TINY_SPIN), which sends
# nearly every wait through both futex sleep/wake paths.
A64_TINY_SPIN    ?= 2
A64_TINY         := $(A64_BUILD)/tiny
A64_P1_TINY_OBJS := $(filter-out $(A64_BUILD)/threads.o %/matmul.o,$(A64_P1_OBJS)) $(A64_XDIR)/matmul.o $(A64_TINY)/threads.o

.PHONY: inference-a64-tiny test-e2e-a64-tiny test-tp-stress-a64 test-tp-stress-a64-all soak-a64 \
        tp-stress-vars test-tp-stress-var tp-stress-plant test-tp-stress-plant test-tp-stress-plant-all

$(A64_TINY):
	mkdir -p $(A64_TINY)

$(A64_TINY)/spin.stamp: FORCE | $(A64_TINY)
	@echo '$(A64_TINY_SPIN)' | cmp -s - $@ || echo '$(A64_TINY_SPIN)' > $@

$(A64_TINY)/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc $(A64_TINY)/spin.stamp $(A64_PSTAMP) | $(A64_TINY)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_SPIN_LIMIT=$(A64_TINY_SPIN) $< -o $@

$(A64_TINY)/asm-llm: $(A64_P1_TINY_OBJS)
	$(A64_LD) $(A64_P1_LDFLAGS) $(A64_P1_TINY_OBJS) -o $@

inference-a64-tiny: $(A64_TINY)/asm-llm

# Whole e2e matrix with the tiny-spin binary (futex path on almost every job).
test-e2e-a64-tiny: $(A64_TINY)/asm-llm $(GOLDEN_E2E_DEP)
	$(PYTHON) $(E2E_PY) compare --bin $(A64_TINY)/asm-llm --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter "$(E2E)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS)) $(E2E_FLAGS)

# Pool stress driver (aarch64/tests/tp_stress.s). Parameters:
#   TP_THREADS  pool size (default 8)        TP_SECONDS  duration (default 10)
#   TP_ITERS    max jobs, 0 = no limit        TP_MIX      mixed | matmul | attn
#   TP_SIZE     mixed | small | large         TP_PAUSE_US / TP_PAUSE_EVERY  sleep
#               TP_PAUSE_US us after every TP_PAUSE_EVERY jobs (0 = never)
#   TP_REINIT   tp_shutdown + tp_init every N jobs (0 = never)
#   TP_SEED     RNG seed                      TP_SPIN     normal | tiny (binary)
#   TP_ARGS     extra raw arguments
# Stress binaries link a debug-instrumented pool (A64_TP_DEBUG=1: per-thread
# state words + claim log, dumped on watchdog / mismatch); asm-llm never does.
TP_THREADS     ?= 8
TP_SECONDS     ?= 10
TP_ITERS       ?= 0
TP_MIX         ?= mixed
TP_SIZE        ?= mixed
TP_PAUSE_US    ?= 0
TP_PAUSE_EVERY ?= 0
TP_REINIT      ?= 0
TP_SEED        ?= 1
TP_SPIN        ?= normal
TP_ARGS        ?=
TP_STRESS_OBJS := $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_XDIR)/matmul.o \
                  $(A64_BUILD)/transformer.o $(A64_BUILD)/loader.o $(A64_BUILD)/gguf.o $(A64_BUILD)/pretok.o \
                  $(A64_BUILD)/arch.o
TP_STRESS_BIN  := $(if $(filter tiny,$(TP_SPIN)),$(A64_TINY),$(A64_BUILD))/tp_stress
TP_RUN_ARGS     = -t $(TP_THREADS) -s $(TP_SECONDS) -i $(TP_ITERS) -m $(TP_MIX) -z $(TP_SIZE) \
                  -p $(TP_PAUSE_US) -P $(TP_PAUSE_EVERY) -r $(TP_REINIT) -S $(TP_SEED) $(TP_ARGS)

$(A64_BUILD)/threads_dbg.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc $(A64_BUILD)/spin.stamp $(A64_PSTAMP) | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $(strip $(A64_SPIN_DEFSYM)) --defsym A64_TP_DEBUG=1 $< -o $@

$(A64_TINY)/threads_dbg.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc $(A64_TINY)/spin.stamp $(A64_PSTAMP) | $(A64_TINY)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_SPIN_LIMIT=$(A64_TINY_SPIN) --defsym A64_TP_DEBUG=1 $< -o $@

$(A64_BUILD)/tp_stress: $(A64_BUILD)/tp_stress.o $(A64_BUILD)/threads_dbg.o $(TP_STRESS_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_TINY)/tp_stress: $(A64_BUILD)/tp_stress.o $(A64_TINY)/threads_dbg.o $(TP_STRESS_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

test-tp-stress-a64: $(TP_STRESS_BIN)
	$(A64_RUN) $(TP_STRESS_BIN) $(TP_RUN_ARGS)

# Usable-CPU count, spin budget choice and default -t (tests/cpus_test.py):
# cpus_probe links the normal pool, cpus_probe-fixed one with explicit
# A64_SPIN_US / A64_JOIN_SPIN_US (budgets must stay fixed).
$(A64_BUILD)/threads_fixed.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_SPIN_US=123 --defsym A64_JOIN_SPIN_US=77 $< -o $@

$(A64_BUILD)/cpus_probe: $(A64_BUILD)/cpus_probe.o $(A64_BUILD)/threads.o $(TP_STRESS_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_BUILD)/cpus_probe-fixed: $(A64_BUILD)/cpus_probe.o $(A64_BUILD)/threads_fixed.o $(TP_STRESS_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

.PHONY: test-cpus-a64
test-cpus-a64: $(A64_BUILD)/cpus_probe $(A64_BUILD)/cpus_probe-fixed $(A64_TARGET) $(WORKER_DEP)
	$(PYTHON) $(A64_DIR)/tests/cpus_test.py --probe $(A64_BUILD)/cpus_probe \
		--probe-fixed $(A64_BUILD)/cpus_probe-fixed --bin $(A64_TARGET) \
		--model $(WORKER_MODELS)/synth-s1-v2.asmbin --run "$(A64_RUN)"

# Fixed short preset over both builds (hot spin, pauses, re-init, futex path,
# oversubscription). TP_ALL_SECONDS is per configuration (default 4).
TP_ALL_SECONDS ?= 4
test-tp-stress-a64-all: $(A64_BUILD)/tp_stress $(A64_TINY)/tp_stress
	@set -e; S=$(TP_ALL_SECONDS); N=$(TP_THREADS); \
	for cfg in \
	  "$(A64_BUILD)/tp_stress -t $$N -s $$S" \
	  "$(A64_BUILD)/tp_stress -t $$N -s $$S -z small" \
	  "$(A64_BUILD)/tp_stress -t $$N -s $$S -p 3000 -P 7" \
	  "$(A64_BUILD)/tp_stress -t $$N -s $$S -r 25" \
	  "$(A64_BUILD)/tp_stress -t 64 -s $$S -z small" \
	  "$(A64_TINY)/tp_stress -t $$N -s $$S" \
	  "$(A64_TINY)/tp_stress -t $$N -s $$S -p 200 -P 3 -r 40" \
	  "$(A64_TINY)/tp_stress -t 33 -s $$S -z small -r 50" \
	  "$(A64_BUILD)/tp_stress -t 1 -s 1" ; do \
	  echo "+ $$cfg"; $(A64_RUN) $$cfg; done
	@echo "test-tp-stress-a64-all: all configurations passed"

# Mechanism-isolation variants of the stress driver, for bisecting on hardware:
#   make test-tp-stress-var TPV=<name> [TP_THREADS=8 TP_SECONDS=30 ...]
# -> build/a64/tpv/<name>/tp_stress. Every variant is A64_TP_DEBUG=1 except dyn-nodbg.
#   dyn       default pool (dynamic claiming, both sleep paths)
#   static    x86 static partition (A64_STATIC_PARTITION=1)
#   nosleep   dynamic, nobody ever futex-sleeps (pure spin on both sides)
#   wsleep    dynamic, only workers may sleep (main join spins forever)
#   jsleep    dynamic, only the main-thread join may sleep (workers spin forever)
#   <name>-tiny  same with A64_SPIN_LIMIT=2 (sleep paths taken almost always)
#   dyn-nodbg default pool without debug instrumentation
TPV              ?= dyn
TPV_DEFS_dyn     :=
TPV_DEFS_static  := A64_STATIC_PARTITION=1
TPV_DEFS_nosleep := A64_WORKER_SLEEP=0 A64_JOIN_SLEEP=0
TPV_DEFS_wsleep  := A64_JOIN_SLEEP=0
TPV_DEFS_jsleep  := A64_WORKER_SLEEP=0
TPV_BASE         := dyn static nosleep wsleep jsleep
$(foreach n,$(TPV_BASE),$(eval TPV_DEFS_$(n)-tiny := $(TPV_DEFS_$(n)) A64_SPIN_LIMIT=$(A64_TINY_SPIN)))
TPV_NAMES        := $(TPV_BASE) $(addsuffix -tiny,$(TPV_BASE)) dyn-nodbg

$(A64_BUILD)/tpv/dyn-nodbg/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc $(A64_PSTAMP)
	mkdir -p $(@D)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

$(A64_BUILD)/tpv/%/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc $(A64_PSTAMP)
	mkdir -p $(@D)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_TP_DEBUG=1 $(foreach d,$(TPV_DEFS_$*),--defsym $(d)) $< -o $@

$(A64_BUILD)/tpv/%/tp_stress: $(A64_BUILD)/tp_stress.o $(A64_BUILD)/tpv/%/threads.o $(TP_STRESS_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

tp-stress-vars: $(foreach n,$(TPV_NAMES),$(A64_BUILD)/tpv/$(n)/tp_stress)

test-tp-stress-var: $(A64_BUILD)/tpv/$(TPV)/tp_stress
	$(A64_RUN) $< $(TP_RUN_ARGS)

# Planted concurrency bugs (aarch64/tests/plant_bugs.py patches a copy of
# threads.s per bug; debug-instrumented): build/a64/plant/<bug>/tp_stress.
#   make tp-stress-plant ; make test-tp-stress-plant PLANT=<bug> [TP_*=...]
#   python3 aarch64/tests/plant_bugs.py --list
PLANT          ?= b13_claim_trusts_ctl_M
PLANT_PY       := $(A64_DIR)/tests/plant_bugs.py

tp-stress-plant: $(A64_BUILD)/tp_stress.o $(TP_STRESS_OBJS)
	$(PYTHON) $(PLANT_PY) --build --src $(A64_DIR)/threads.s --out $(A64_BUILD)/plant \
		--as "$(A64_AS) $(A64_ASFLAGS)" --ld "$(A64_LD) $(A64_LDFLAGS)" \
		--objs "$(A64_BUILD)/tp_stress.o $(TP_STRESS_OBJS)"

test-tp-stress-plant: tp-stress-plant
	$(A64_RUN) $(A64_BUILD)/plant/$(PLANT)/tp_stress $(TP_RUN_ARGS)

# Every planted bug with its own arguments for TP_SECONDS: each logic bug must be caught, the
# controls must pass, the ordering bugs are reported (plant_bugs.py --run).
test-tp-stress-plant-all: tp-stress-plant
	$(PYTHON) $(PLANT_PY) --run --out $(A64_BUILD)/plant --runner "$(A64_RUN)" --seconds $(TP_SECONDS)

# Full-binary soak: loops the thread-determinism e2e invocations at many -t
# values for SOAK_SECONDS, byte-comparing every run against the x86 golden.
# SOAK_SPIN=tiny uses the tiny-spin binary.
SOAK_SECONDS ?= 30
SOAK_THREADS ?= 1 2 3 4 5 6 7 8 12 16 17 18
SOAK_FILTER  ?=
SOAK_SEED    ?= 1
SOAK_JOBS    ?= 1
SOAK_SPIN    ?= normal
SOAK_BIN     := $(if $(filter tiny,$(SOAK_SPIN)),$(A64_TINY)/asm-llm,$(A64_EXACT_TARGET))

soak-a64: $(SOAK_BIN) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(E2E_PY) soak --bin $(SOAK_BIN) --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--seconds $(SOAK_SECONDS) --threads "$(SOAK_THREADS)" --filter "$(SOAK_FILTER)" \
		--seed $(SOAK_SEED) -j $(SOAK_JOBS) --timeout $(E2E_TIMEOUT)

# --- 7. Fast-mode tests ------------------------------------------------------
# Kernel tests (golden inputs vs exact within the derived bound, V1 byte-identical,
# row independence, family equivalence) and end to end; planted matmul bugs.
FAST_PY       := $(A64_DIR)/tests/fast_kernels.py
FAST_E2E_PY   := $(A64_DIR)/tests/fast_e2e.py
BUGS_PY       := $(A64_DIR)/tests/plant_matmul_bugs.py
FAST_VARIANTS ?= $(Q8_VARIANTS)

.PHONY: test-fast-a64 test-fast-kernels-a64 test-fast-e2e-a64 test-fast-bugs-a64 test-a64-modes

test-fast-kernels-a64: $(A64_KT) $(foreach v,$(FAST_VARIANTS),$(A64_VDIR)/kt_a64-v$(v)) $(GOLDEN_DEP)
	$(PYTHON) $(FAST_PY) --exact-kt $(A64_KT) --var-dir $(A64_VDIR) --variants "$(FAST_VARIANTS)" \
		--a64-run "$(A64_RUN)" --golden $(GOLDEN)

test-fast-e2e-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(FAST_E2E_PY) --fast $(A64_FAST_TARGET) --exact $(A64_EXACT_TARGET) --fast-args="--no-q4k-batch" --run "$(A64_RUN)" \
		--golden $(GOLDEN_E2E) --filter "$(E2E)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS)) $(E2E_FLAGS)

test-fast-a64: test-fast-kernels-a64 test-fast-e2e-a64

# x86 fast-mode kernels against the ARM fast build's kernel (see test_q8f.o above)
.PHONY: test-q8f bench-q8f
test-q8f: $(TEST_Q8F) $(A64_VDIR)/kt_a64-v19
	$(PYTHON) scripts/test_q8f.py --bin $(TEST_Q8F) --a64-kt $(A64_VDIR)/kt_a64-v19 --a64-run "$(A64_RUN)" $(Q8F_FLAGS)

bench-q8f: $(TEST_Q8F)
	$(PYTHON) scripts/test_q8f.py --bin $(TEST_Q8F) --bench

# x86 --fast against the ARM fast build end to end: the e2e matrix recorded with
# the ARM fast build (under $(A64_RUN) on x86) into $(GOLDEN_FAST), less usage
# and argument errors and Q4 models (x86 fast mode is Q8_0 only); every case
# then runs on the x86 engine with --fast and must give the same bytes.
GOLDEN_FAST ?= $(BUILD)/golden-fast
GOLDEN_FAST_FILTER := ^(?!usage-|err-)(?!.*q4)
.PHONY: golden-fast-a64 test-fast-e2e-x86
$(GOLDEN_FAST)/MANIFEST.json: $(A64_FAST_TARGET) $(SYNTH_PY) $(E2E_PY)
	rm -rf $(GOLDEN_FAST)
	$(PYTHON) $(SYNTH_PY) --out $(GOLDEN_FAST)/models
	$(PYTHON) $(E2E_PY) record --bin $(A64_FAST_TARGET) --run "$(A64_RUN)" --golden $(GOLDEN_FAST) \
		--filter '$(GOLDEN_FAST_FILTER)' --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

golden-fast-a64: $(GOLDEN_FAST)/MANIFEST.json

# What does not depend on the CPU behaves the same on both engines: usage text,
# refusals (error line, exit status), each mode's bytes, the other engine's
# --kernel names (scripts/arch_parity_test.py). x86-64 host with AVX-512 VNNI;
# the A64 binary runs under qemu.
.PHONY: test-arch-parity
GGUF_DIR ?= $(BUILD)/gguf
test-arch-parity: $(TARGET) $(Q35_TARGET) $(A64_DUAL_TARGET) $(GOLDEN_E2E_DEP) $(GGUF_DIR)/gguf.json
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ runs both engines: x86_64 host only"; exit 1; }
	$(PYTHON) scripts/arch_parity_test.py --x86 $(TARGET) --x86-q35 $(Q35_TARGET) --a64 $(A64_DUAL_TARGET) \
		--models $(GOLDEN_E2E)/models --run "$(A64_RUN)" --gguf-dir $(GGUF_DIR)

# The default (both-mode) binary: no flag and --exact give the exact build's
# bytes, --fast the fast build's, --fast-prompt --fast's prompt logits and the
# exact kernels' tokens after (aarch64/tests/dual_test.py); one-mode builds
# refuse the other modes.
.PHONY: test-dual-a64
test-dual-a64: $(A64_DUAL_TARGET) $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(A64_DIR)/tests/dual_test.py --dual $(A64_DUAL_TARGET) --exact $(A64_EXACT_TARGET) \
		--fast $(A64_FAST_TARGET) --models $(GOLDEN_E2E)/models --run "$(A64_RUN)"

test-fast-e2e-x86: $(TARGET) $(GOLDEN_FAST)/MANIFEST.json
	$(PYTHON) scripts/x86_fast_e2e.py --bin $(TARGET) --golden $(GOLDEN_FAST) $(if $(E2E_JOBS),-j $(E2E_JOBS))

# x86 --fast-prompt (fast kernels while reading a prompt, exact ones while
# generating) on the synthetic models: prompt logits are --fast's, the bytes do
# not depend on threads, --no-batch, AMX or --chat turns (AVX-512 VNNI host).
.PHONY: test-fast-prompt-x86
test-fast-prompt-x86: $(TARGET) $(GOLDEN_E2E)/MANIFEST.json
	$(PYTHON) scripts/x86_fast_prompt_test.py --bin $(TARGET) --models $(GOLDEN_E2E)/models

# x86 --fast-native (--fast-prompt, and generating reads Q6_K rows as the
# file has them) on the synthetic GGUF files: the bytes do not depend on
# threads, AMX or --chat turns; a file without Q6_K matrices gives
# --fast-prompt's (AVX-512 VNNI host). ARM against x86: test-arch-parity.
.PHONY: test-fast-native-x86
test-fast-native-x86: $(TARGET) $(GGUF_DIR)/gguf.json
	$(PYTHON) scripts/x86_fast_native_test.py --bin $(TARGET) --dir $(GGUF_DIR)

# Tunable kernel: name/knob,knob,... ; each config is checked by fast_kernels.py
# (parts A and B) for byte-identity with V2 (A2) or V19 (A5). The tunables
# that name a variant must also assemble to that variant's exact .text.
TUNE_TESTS ?= r1-none/Q8T_LEGACYPF=0 \
              r1-pf/Q8T_LEGACYPF=0,Q8T_PFD=512,Q8T_PFHINT=2,Q8T_PFSTEP=128,Q8T_PFSCALE=1,Q8T_PFNEXT=1,Q8T_UNROLL=8 \
              r2/Q8T_R=2,Q8T_PFD=256,Q8T_PFHINT=1,Q8T_PFNEXT=1 \
              r2-u8/Q8T_R=2,Q8T_PFD=1024,Q8T_PFSTEP=128,Q8T_PFSCALE=1,Q8T_UNROLL=8,Q8T_LEGACYPF=0,Q8T_R1_PFD=512 \
              r4-u8/Q8T_R=4,Q8T_PFD=1024,Q8T_PFHINT=3,Q8T_PFSCALE=1,Q8T_PFNEXT=1,Q8T_PFNEXT_BYTES=512,Q8T_UNROLL=8,Q8T_R1_PFSCALE=1,Q8T_R1_PFNEXT=1 \
              a5-r1/Q8T_ARITH=5,Q8T_LEGACYPF=0,Q8T_PFD=512,Q8T_PFSCALE=1,Q8T_UNROLL=8 \
              a5-r2-u8/Q8T_ARITH=5,Q8T_R=2,Q8T_PFD=512,Q8T_PFNEXT=1,Q8T_UNROLL=8 \
              a5-r4/Q8T_ARITH=5,Q8T_R=4,Q8T_PFD=128,Q8T_PFHINT=2,Q8T_PFSCALE=1,Q8T_R1_PFD=256 \
              il8-mmla/Q8T_REPACK=1,Q8T_REPACK_TEST=1,Q8T_IL=8,Q8T_MMLA=1 \
              il8-sdot/Q8T_REPACK=1,Q8T_REPACK_TEST=1,Q8T_IL=8 \
              il16-sdot/Q8T_REPACK=1,Q8T_REPACK_TEST=1,Q8T_IL=16 \
              il32-sdot/Q8T_REPACK=1,Q8T_REPACK_TEST=1,Q8T_IL=32,Q8T_R=4
TUNE_SAME  := 2/ 15/Q8T_R=2,Q8T_PFD=512,Q8T_PFSCALE=1 16/Q8T_R=4,Q8T_PFD=256,Q8T_PFSCALE=1 \
              19/Q8T_ARITH=5,Q8T_R=4,Q8T_PFD=256,Q8T_PFSCALE=1

# Repacked (interleaved) engine builds must give the same bytes as the V19
# build on the whole e2e matrix (all thread counts, chat, logit dumps).
REPACK_E2E ?= il8-mmla/Q8T_REPACK=1,Q8T_MMLA=1 il16-sdot/Q8T_REPACK=1,Q8T_IL=16
.PHONY: test-repack-e2e-a64
test-repack-e2e-a64: $(A64_VDIR)/asm-llm-v19 $(GOLDEN_E2E_DEP)
	@set -e; for c in $(REPACK_E2E); do n=e2e-$${c%%/*}; o=$$(echo $${c#*/} | tr , ' '); \
		$(MAKE) --no-print-directory tune-a64 TUNE_NAME=$$n TUNE="$$o"; \
		$(PYTHON) $(A64_DIR)/tests/same_bytes.py --a $(A64_VDIR)/asm-llm-v19 --b $(A64_BUILD)/tune/$$n/asm-llm \
			--run "$(A64_RUN)" --golden $(GOLDEN_E2E) --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS)); done

.PHONY: test-tune-a64
test-tune-a64: $(A64_KT) $(A64_VDIR)/kt_a64-v2 $(A64_VDIR)/kt_a64-v19 \
               $(foreach v,2 15 16 19,$(A64_VDIR)/matmul-v$(v).o) $(GOLDEN_DEP)
	@set -e; for c in $(TUNE_SAME); do v=$${c%%/*}; \
		$(MAKE) --no-print-directory $(A64_BUILD)/tune/same-v$$v/matmul.o TUNE_NAME=same-v$$v TUNE="$$(echo $${c#*/} | tr , ' ')"; \
		$(A64_OBJCOPY) -O binary -j .text $(A64_BUILD)/tune/same-v$$v/matmul.o $(A64_BUILD)/tune/same-v$$v/text.bin; \
		$(A64_OBJCOPY) -O binary -j .text $(A64_VDIR)/matmul-v$$v.o $(A64_BUILD)/tune/same-v$$v/text-v.bin; \
		cmp $(A64_BUILD)/tune/same-v$$v/text.bin $(A64_BUILD)/tune/same-v$$v/text-v.bin; \
		echo "PASS  tunable [$${c#*/}] assembles to V$$v's .text"; done
	@set -e; ex=""; for c in $(TUNE_TESTS); do n=test-$${c%%/*}; o=$$(echo $${c#*/} | tr , ' '); \
		$(MAKE) --no-print-directory tune-kt-a64 TUNE_NAME=$$n TUNE="$$o"; \
		f=2; case "$$o" in *Q8T_ARITH=5*|*Q8T_REPACK=1*) f=5;; esac; \
		ex="$$ex $$n:$$f:$(A64_BUILD)/tune/$$n/kt_a64"; done; \
	$(PYTHON) $(FAST_PY) --exact-kt $(A64_KT) --var-dir $(A64_VDIR) --variants "2 19" --tuned "$$ex" \
		--a64-run "$(A64_RUN)" --golden $(GOLDEN)

# Prompt-chunk trace build (build/a64/trace/asm-llm): the run-time selection
# build with threads.s, transformer.s and main.s assembled with A64_TRACE=1,
# plus trace.s. Per prompt chunk it prints the main thread's wall time and each
# thread's busy time and rows per job kind on stderr (aarch64/DESIGN.md,
# "Prompt-chunk trace build"). No other binary contains any of it.
A64_TRDIR := $(A64_BUILD)/trace
A64_TR_SRCS := $(A64_BUILD)/threads.o $(A64_BUILD)/transformer.o $(A64_BUILD)/main.o
A64_TR_OBJS := $(subst @MM@,$(A64_RDIR)/matmul.o,$(foreach o,$(A64_P1_TMPL),$(if $(filter $(A64_TR_SRCS),$(o)),$(A64_TRDIR)/$(notdir $(o)),$(o)))) \
               $(A64_TRDIR)/trace.o
.PHONY: inference-a64-trace
inference-a64-trace: $(A64_TRDIR)/asm-llm

$(A64_TRDIR):
	mkdir -p $@

$(A64_TRDIR)/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc $(A64_BUILD)/spin.stamp $(A64_PSTAMP) | $(A64_TRDIR)
	$(A64_AS) $(A64_ASFLAGS) $(strip $(A64_SPIN_DEFSYM)) --defsym A64_TRACE=1 $< -o $@

$(A64_TRDIR)/%.o: $(A64_DIR)/%.s $(A64_DIR)/constants.inc $(A64_PSTAMP) | $(A64_TRDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_TRACE=1 $< -o $@

$(A64_TRDIR)/asm-llm: $(A64_TR_OBJS)
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

# Run-time kernel selection build (build/a64/rt): every kernel it can select
# must give V19's bytes. Kernel level: fast_kernels.py parts A and B on kt_a64
# forced to each kernel (family A5, byte-identical with V19). End to end: the
# whole e2e matrix with --kernel <each> and without, against the V19 engine.
# Selection: the MIDR table via --midr, the i8mm fallback and error paths
# (RT_RUN_NOI8MM: runner for a CPU without i8mm; empty skips those checks).
ifeq ($(strip $(A64_RUN)),)
RT_RUN_NOI8MM ?=
else
RT_RUN_NOI8MM ?= qemu-aarch64 -cpu neoverse-n1
endif
RT_SEL_PY := $(A64_DIR)/tests/rt_sel.py
.PHONY: inference-a64-rt test-rt-kernels-a64 test-rt-e2e-a64 test-rt-sel-a64 test-rt-a64 test-rt-plant-a64
inference-a64-rt: $(A64_RDIR)/asm-llm

test-rt-kernels-a64: $(A64_KT) $(A64_VDIR)/kt_a64-v2 $(A64_VDIR)/kt_a64-v19 \
                     $(foreach k,$(RT_KERNELS),$(A64_RDIR)/kt_a64-$(k)) $(GOLDEN_DEP)
	$(PYTHON) $(FAST_PY) --exact-kt $(A64_KT) --var-dir $(A64_VDIR) --variants "2 19" \
		--tuned "$(foreach k,$(RT_KERNELS),rt-$(k):5:$(A64_RDIR)/kt_a64-$(k))" \
		--a64-run "$(A64_RUN)" --golden $(GOLDEN)

test-rt-e2e-a64: $(A64_RDIR)/asm-llm $(A64_VDIR)/asm-llm-v19 $(GOLDEN_E2E_DEP)
	$(PYTHON) $(RT_SEL_PY) e2e --rt $(A64_RDIR)/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --rt-args="--no-q4k-batch" \
		--kernels "$(RT_KERNELS)" --run "$(A64_RUN)" --golden $(GOLDEN_E2E) --filter "$(E2E)" \
		--timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

test-rt-sel-a64: $(A64_RDIR)/asm-llm $(A64_EXACT_TARGET) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(RT_SEL_PY) sel --rt $(A64_RDIR)/asm-llm --exact $(A64_EXACT_TARGET) \
		--model $(GOLDEN_E2E)/models/synth-s3-v2.asmbin --q4-model $(GOLDEN_E2E)/models/synth-q0-q40e.asmbin \
		--run "$(A64_RUN)" \
		$(if $(strip $(RT_RUN_NOI8MM)),--run-noi8mm "$(RT_RUN_NOI8MM)")

test-rt-a64: test-rt-sel-a64 test-rt-kernels-a64 test-rt-e2e-a64

# The startup line of both engines (docs/USAGE.md "The cpu line") against one
# grammar (scripts/tie parse_cpu_line): ARM64 chips through --midr (and
# RT_RUN_NOI8MM), x86-64 natively on an x86_64 host (and X86_RUN_NOVNNI: a
# runner for a CPU without AVX-512 VNNI). test-tie-chip: tie chip and tie chip
# --bench on a small GGUF file, with the x86 engine natively (x86_64 host) and
# the ARM64 one (A64_RUN: under qemu-user), and on a CPU without i8mm
# (RT_RUN_NOI8MM: il8mmla refused).
CPU_LINE_PY    := $(A64_DIR)/tests/cpu_line_test.py
X86_RUN_NOVNNI ?= $(if $(filter x86_64,$(HOST_ARCH)),$(if $(shell command -v qemu-x86_64 2>/dev/null),qemu-x86_64 -cpu Haswell-noTSX))
CPU_LINE_X86   := $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET))
.PHONY: test-cpu-line test-tie-chip
test-cpu-line: $(A64_DUAL_TARGET) $(A64_RDIR)/asm-llm $(A64_EXACT_TARGET) $(CPU_LINE_X86) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(CPU_LINE_PY) line --a64 $(A64_DUAL_TARGET) --a64-rt $(A64_RDIR)/asm-llm \
		--a64-exact $(A64_EXACT_TARGET) --run "$(A64_RUN)" \
		$(if $(strip $(RT_RUN_NOI8MM)),--run-noi8mm "$(RT_RUN_NOI8MM)") \
		$(if $(CPU_LINE_X86),--x86 $(TARGET) --x86-q35 $(Q35_TARGET) \
			$(if $(strip $(X86_RUN_NOVNNI)),--x86-run-novnni "$(X86_RUN_NOVNNI)")) \
		--model $(GOLDEN_E2E)/models/synth-s3-v2.asmbin --q4-model $(GOLDEN_E2E)/models/synth-q0-q40e.asmbin

test-tie-chip: $(A64_DUAL_TARGET) $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET)) $(GGUF_DIR)/gguf.json
	$(if $(filter x86_64,$(HOST_ARCH)),$(PYTHON) $(CPU_LINE_PY) bench --engine $(TARGET) \
		--model $(GGUF_DIR)/synth-g4-mix.gguf)
	$(PYTHON) $(CPU_LINE_PY) bench --engine $(A64_DUAL_TARGET) --run "$(A64_RUN)" \
		--model $(GGUF_DIR)/synth-g4-mix.gguf
	$(if $(strip $(RT_RUN_NOI8MM)),$(PYTHON) $(CPU_LINE_PY) bench --engine $(A64_DUAL_TARGET) \
		--run "$(RT_RUN_NOI8MM)" --model $(GGUF_DIR)/synth-g4-mix.gguf)

# Planted bug in one selectable kernel (il16sdot: one sdot reads the wrong
# activation half). test-rt-kernels-a64 and test-rt-e2e-a64 must fail for
# il16sdot and pass for the other kernels; the target fails if they do not.
RT_PLANT_OLD := sdot    v26.4s, v6.16b, v1.16b
RT_PLANT_NEW := sdot    v26.4s, v6.16b, v0.16b
test-rt-plant-a64: $(A64_BUILD)/kt_a64.o $(A64_COMMON_OBJS) $(A64_KT) $(A64_VDIR)/kt_a64-v2 \
                   $(A64_VDIR)/kt_a64-v19 $(A64_VDIR)/asm-llm-v19 $(GOLDEN_DEP) $(GOLDEN_E2E_DEP)
	@set -e; d=$(A64_BUILD)/rtplant; rm -rf $$d; mkdir -p $$d; \
	cp $(A64_DIR)/matmul.s $(A64_DIR)/q8sel.inc $$d/; \
	test "$$(grep -c '$(RT_PLANT_OLD)' $(A64_DIR)/q8il.inc)" = 1; \
	sed 's/$(RT_PLANT_OLD)/$(RT_PLANT_NEW)/' $(A64_DIR)/q8il.inc > $$d/q8il.inc; \
	$(A64_AS) $(A64_MARCH) -I$$d -I$(A64_DIR) --defsym A64_EXACT=0 --defsym Q8_RTSEL=1 $$d/matmul.s -o $$d/matmul.o; \
	$(A64_OBJCOPY) $(KT_GLOBALS) $$d/matmul.o $$d/matmul_t.o; \
	$(A64_LD) $(A64_P1_LDFLAGS) $(subst @MM@,$$d/matmul.o,$(A64_P1_TMPL)) -o $$d/asm-llm; \
	for k in $(RT_KERNELS); do \
		$(MAKE) --no-print-directory $(A64_RDIR)/kt_sel-$$k.o; \
		$(A64_LD) $(A64_LDFLAGS) $(A64_BUILD)/kt_a64.o $(A64_RDIR)/kt_sel-$$k.o $(A64_BUILD)/syscalls.o \
			$(A64_BUILD)/math.o $$d/matmul_t.o -o $$d/kt_a64-$$k; done; \
	echo "== planted: il16sdot only, kernel level (must FAIL for rt-il16sdot only)"; \
	for k in $(RT_KERNELS); do \
		if $(PYTHON) $(FAST_PY) --exact-kt $(A64_KT) --var-dir $(A64_VDIR) --variants "2 19" \
			--tuned "rt-$$k:5:$$d/kt_a64-$$k" --a64-run "$(A64_RUN)" --golden $(GOLDEN) > $$d/kt-$$k.log 2>&1; \
		then r=pass; else r=fail; fi; echo "   kernel test rt-$$k: $$r"; \
		if [ $$k = il16sdot ]; then [ $$r = fail ]; else [ $$r = pass ]; fi; done; \
	echo "== planted: e2e (must FAIL for --kernel il16sdot only)"; \
	if $(PYTHON) $(RT_SEL_PY) e2e --rt $$d/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --kernels "$(RT_KERNELS)" \
		--run "$(A64_RUN)" --golden $(GOLDEN_E2E) --filter '$(if $(E2E),$(E2E),^tdet-)' --timeout $(E2E_TIMEOUT) \
		$(if $(E2E_JOBS),-j $(E2E_JOBS)) > $$d/e2e.log 2>&1; then echo "   e2e passed (wrong)"; exit 1; fi; \
	grep '^PASS\|^FAIL' $$d/e2e.log | sed 's/^/   /'; \
	test "$$(grep -c '^FAIL' $$d/e2e.log)" = 1; grep -q '^FAIL  --kernel il16sdot' $$d/e2e.log; \
	echo "test-rt-plant-a64: the planted il16sdot bug is caught by both tests, the other kernels pass"

# --- 7a. Q4 weights (.asmbin v3: Q4_0, Q4_K; q4.inc, q4il.inc) ----------------
# The exact Q4 kernels and the loader are covered by the golden suites above:
# test-kernels-a64 (groups quantize_x_q4, dequant_row_q4_0, matmul_q4_0_range,
# matmul_q4k_range) and test-e2e-a64 (cases q4-*, tdet-q4-*, err-q4-*); the
# fast build against exact by test-fast-e2e-a64 (same cases). Here:
#   test-q4-kernels-a64  fast Q4 kernels (plain, and q4r1 / q4il of the
#                        run-time selection build) on the golden Q4 inputs
#                        and on random matrices: identical bytes, row
#                        independence, derived bound vs exact
#   test-q4-e2e-a64      the Q4 e2e cases with --q4-kernel <each>, without
#                        and with the NUMA copy, identical to the V19 engine;
#                        the worker's Q4 group with --q4-kernel q4il
#   test-q4-rss-a64      one copy of the Q4 matrices, whatever the kernel
#   test-q4-plant-a64    planted bugs in the exact Q4_K kernel, the q4il
#                        kernel and the Q4_K repack are each caught
Q4_PY         := $(A64_DIR)/tests/fast_q4_kernels.py
Q4_E2E_FILTER ?= ^q4-|^tdet-q4
Q4_KT_FAST    := --kt plain-v19:$(A64_VDIR)/kt_a64-v19 --kt plain-v2:$(A64_VDIR)/kt_a64-v2 \
                 $(foreach k,$(Q4_KERNELS),--kt rt-$(k):$(A64_RDIR)/kt_a64-$(k))
# Structured output on ARM: aarch64/jgram.s against scripts/jgram_ref.py
A64_JGRAM_TEST := $(A64_BUILD)/jgram_test
$(A64_JGRAM_TEST): $(A64_BUILD)/jgram_test.o $(A64_BUILD)/jgram.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

.PHONY: test-jgram-a64
test-jgram-a64: $(A64_JGRAM_TEST)
	$(PYTHON) scripts/test_jgram.py --bin $(A64_JGRAM_TEST) --run "$(A64_RUN)"

.PHONY: fuzz-jgram-a64
fuzz-jgram-a64: $(A64_JGRAM_TEST)
	$(PYTHON) scripts/fuzz_jgram.py --bin $(A64_JGRAM_TEST) --run "$(A64_RUN)" \
		$(if $(FUZZ_VOCAB),--vocab-from $(FUZZ_VOCAB)) $(FUZZ_ARGS)

.PHONY: test-q4-a64 test-q4-kernels-a64 test-q4-e2e-a64 test-q4-rss-a64 test-q4-plant-a64

test-q4-kernels-a64: $(A64_KT) $(A64_VDIR)/kt_a64-v19 $(A64_VDIR)/kt_a64-v2 \
                     $(foreach k,$(Q4_KERNELS),$(A64_RDIR)/kt_a64-$(k)) $(GOLDEN_DEP)
	$(PYTHON) $(Q4_PY) --exact-kt $(A64_KT) $(Q4_KT_FAST) --a64-run "$(A64_RUN)" --golden $(GOLDEN)

test-q4-e2e-a64: $(A64_RDIR)/asm-llm $(A64_VDIR)/asm-llm-v19 $(GOLDEN_E2E_DEP)
	$(PYTHON) $(RT_SEL_PY) e2e --rt $(A64_RDIR)/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --rt-args="--no-q4k-batch" \
		--kernels "$(foreach k,$(Q4_KERNELS),q4:$(k))" --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter '$(if $(E2E),$(E2E),$(Q4_E2E_FILTER))' --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))
	$(PYTHON) $(RT_SEL_PY) e2e --rt $(A64_RDIR)/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --rt-args="--numa-interleave=1 --no-q4k-batch" \
		--kernels "$(foreach k,$(Q4_KERNELS),q4:$(k))" --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter '$(if $(E2E),$(E2E),$(Q4_E2E_FILTER))' --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --bin $(A64_RDIR)/asm-llm --models $(GOLDEN_E2E)/models \
		--run "$(A64_RUN)" --group q4 --engine-args "--q4-kernel q4il --kernel il16sdot"

# Version 4 header (upstream's Q4 layout) against the version 3 Q4 fixtures,
# and the refusal of a non-zero output head offset (tests/q4_v4.py)
.PHONY: test-q4-v4-a64
test-q4-v4-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET)
	$(PYTHON) $(A64_DIR)/tests/q4_v4.py --models $(GOLDEN_E2E)/models --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET)

# q4kb (prompt chunks x Q4_K with i8mm, aarch64/q4kb.inc) byte for byte against
# the Python reference of its arithmetic (kt_q4kb driver on the fast build's
# matmul.o; needs i8mm: qemu -cpu max or Graviton3 and later).
A64_KTQ4KB := $(A64_BUILD)/kt_q4kb
$(A64_BUILD)/kt_q4kb.o: $(A64_DIR)/tests/kt_q4kb.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@
$(A64_KTQ4KB): $(A64_BUILD)/kt_q4kb.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_FDIR)/matmul.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@
.PHONY: test-q4kb-a64
test-q4kb-a64: $(A64_KTQ4KB)
	$(PYTHON) $(A64_DIR)/tests/q4kb_test.py --bin $(A64_KTQ4KB) --run "$(A64_RUN)"

# q4kp / q4kq (the same arithmetic with sdot, on the file layout / the q4il
# copy, aarch64/q4kp.inc) and q4kpm (smmla on the file layout, q4kpm.inc):
# the same reference, and on a CPU without i8mm (Graviton2 / Neoverse N1).
A64_KTQ4KP := $(A64_BUILD)/kt_q4kp
A64_KTQ4KQ := $(A64_BUILD)/kt_q4kq
A64_KTQ4KPM := $(A64_BUILD)/kt_q4kpm
A64_RUN_N1 ?= $(if $(A64_RUN),qemu-aarch64 -cpu neoverse-n1,)
$(A64_BUILD)/kt_q4kp.o: $(A64_DIR)/tests/kt_q4kp.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@
$(A64_KTQ4KP): $(A64_BUILD)/kt_q4kp.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_FDIR)/matmul.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@
$(A64_BUILD)/kt_q4kq.o: $(A64_DIR)/tests/kt_q4kq.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@
$(A64_KTQ4KQ): $(A64_BUILD)/kt_q4kq.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_FDIR)/matmul.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@
$(A64_BUILD)/kt_q4kpm.o: $(A64_DIR)/tests/kt_q4kpm.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@
$(A64_KTQ4KPM): $(A64_BUILD)/kt_q4kpm.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_FDIR)/matmul.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@
.PHONY: test-q4kp-a64
test-q4kp-a64: $(A64_KTQ4KP) $(A64_KTQ4KQ) $(A64_KTQ4KPM)
	$(PYTHON) $(A64_DIR)/tests/q4kb_test.py --bin $(A64_KTQ4KPM) --run "$(A64_RUN)"
	$(PYTHON) $(A64_DIR)/tests/q4kb_test.py --sdot --bin $(A64_KTQ4KP) --run "$(A64_RUN)"
	$(PYTHON) $(A64_DIR)/tests/q4kb_test.py --sdot --bin $(A64_KTQ4KQ) --run "$(A64_RUN)"
	$(if $(A64_RUN_N1),$(PYTHON) $(A64_DIR)/tests/q4kb_test.py --sdot --bin $(A64_KTQ4KP) --run "$(A64_RUN_N1)")
	$(if $(A64_RUN_N1),$(PYTHON) $(A64_DIR)/tests/q4kb_test.py --sdot --bin $(A64_KTQ4KQ) --run "$(A64_RUN_N1)")

test-q4-a64: test-q4-kernels-a64 test-q4-e2e-a64 test-q4-rss-a64 test-q4-v4-a64 test-q4kb-a64 test-q4kp-a64

# Planted bugs, each in a copy of the sources (build/a64/q4plant/<name>):
#   exact-q4k   exact Q4_K kernel subtracts the wrong half of the min term:
#               the golden kernel test must fail for matmul_q4k_range only and
#               the exact e2e run for a Q4_K model only
#   q4il        q4il kernel: one code vector meets the wrong activations: the
#               fast Q4 kernel test must fail for rt-q4il only, the e2e run
#               for --q4-kernel q4il only
#   q4k-repack  Q4_K repack takes a min's high bits from the wrong place: as
#               q4il, visible only through Q4_K matrices
Q4_PLANT_X_OLD  := fsub    v17.4s, v17.4s, v25.4s
Q4_PLANT_X_NEW  := fsub    v17.4s, v17.4s, v24.4s
Q4_PLANT_IL_OLD := Q4IV    80, 1, 3, 1
Q4_PLANT_IL_NEW := Q4IV    80, 1, 3, 2
Q4_PLANT_RP_OLD := ubfx    w11, w20, \#18, \#2
Q4_PLANT_RP_NEW := ubfx    w11, w20, \#16, \#2
Q4_PLANT_SRCS   := matmul.s q8il.inc q8sel.inc q4.inc q4il.inc
test-q4-plant-a64: $(A64_BUILD)/kt_a64.o $(A64_COMMON_OBJS) $(A64_KT) $(A64_TESTMATH) $(A64_VDIR)/kt_a64-v19 \
                   $(A64_VDIR)/kt_a64-v2 $(A64_VDIR)/asm-llm-v19 $(foreach k,$(Q4_KERNELS),$(A64_RDIR)/kt_selq4-$(k).o) \
                   $(GOLDEN_DEP) $(GOLDEN_E2E_DEP)
	@set -e; d=$(A64_BUILD)/q4plant/exact-q4k; rm -rf $(A64_BUILD)/q4plant; mkdir -p $$d; \
	for f in $(Q4_PLANT_SRCS); do cp $(A64_DIR)/$$f $$d/; done; \
	test "$$(grep -c '$(Q4_PLANT_X_OLD)' $(A64_DIR)/q4.inc)" = 1; \
	sed 's/$(Q4_PLANT_X_OLD)/$(Q4_PLANT_X_NEW)/' $(A64_DIR)/q4.inc > $$d/q4.inc; \
	$(A64_AS) $(A64_MARCH) -I$$d -I$(A64_DIR) --defsym A64_EXACT=1 $$d/matmul.s -o $$d/matmul.o; \
	$(A64_OBJCOPY) $(KT_GLOBALS) $$d/matmul.o $$d/matmul_t.o; \
	$(A64_LD) $(A64_LDFLAGS) $(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $$d/matmul_t.o -o $$d/kt_a64; \
	$(A64_LD) $(A64_P1_LDFLAGS) $(subst @MM@,$$d/matmul.o,$(A64_P1_TMPL)) -o $$d/asm-llm; \
	echo "== planted: exact Q4_K kernel (golden kernel test must FAIL for matmul_q4k_range only)"; \
	if $(PYTHON) $(A64_DIR)/tests/cmp_golden.py --a64 $$d/kt_a64 --a64-run "$(A64_RUN)" --golden $(GOLDEN) \
		--kernel matmul_q4k_range > $$d/kt-q4k.log 2>&1; then echo "   matmul_q4k_range passed (wrong)"; exit 1; fi; \
	echo "   matmul_q4k_range: fail"; \
	$(PYTHON) $(A64_DIR)/tests/cmp_golden.py --a64 $$d/kt_a64 --a64-run "$(A64_RUN)" --golden $(GOLDEN) \
		--kernel matmul_q4_0_range,matmul_q8_0_range,dequant_row_q4_0,quantize_x_q4 > $$d/kt-other.log 2>&1; \
	echo "   matmul_q4_0_range, matmul_q8_0_range, dequant_row_q4_0, quantize_x_q4: pass"; \
	echo "== planted: exact e2e (must FAIL on the Q4_K models only)"; \
	if $(PYTHON) $(E2E_PY) compare --bin $$d/asm-llm --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter '^q4-q1-q4k-dump-logits$$' --timeout $(E2E_TIMEOUT) > $$d/e2e-q4k.log 2>&1; then \
		echo "   Q4_K case passed (wrong)"; exit 1; fi; \
	echo "   q4-q1-q4k-dump-logits: fail"; \
	$(PYTHON) $(E2E_PY) compare --bin $$d/asm-llm --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter '^q4-q2-q40-dump-logits$$|^s1-v2-dump-logits$$' --timeout $(E2E_TIMEOUT) > $$d/e2e-other.log 2>&1; \
	echo "   q4-q2-q40-dump-logits, s1-v2-dump-logits: pass"
	@set -e; for b in q4il q4k-repack; do d=$(A64_BUILD)/q4plant/$$b; mkdir -p $$d; \
	for f in $(Q4_PLANT_SRCS); do cp $(A64_DIR)/$$f $$d/; done; \
	if [ $$b = q4il ]; then \
		test "$$(grep -c '$(Q4_PLANT_IL_OLD)' $(A64_DIR)/q4il.inc)" = 1; \
		sed 's/$(Q4_PLANT_IL_OLD)/$(Q4_PLANT_IL_NEW)/' $(A64_DIR)/q4il.inc > $$d/q4il.inc; \
		bad="q4_0 q4_k"; kf='^tdet-q4-q2-q40-greedy-t[13]$$|^tdet-q4-q1-q4k-greedy-t[13]$$'; \
	else \
		test "$$(grep -c '$(Q4_PLANT_RP_OLD)' $(A64_DIR)/q4il.inc)" = 1; \
		sed 's/$(Q4_PLANT_RP_OLD)/$(Q4_PLANT_RP_NEW)/' $(A64_DIR)/q4il.inc > $$d/q4il.inc; \
		bad="q4_k"; kf='^tdet-q4-q1-q4k-greedy-t[13]$$'; \
	fi; \
	! cmp -s $(A64_DIR)/q4il.inc $$d/q4il.inc; \
	$(A64_AS) $(A64_MARCH) -I$$d -I$(A64_DIR) --defsym A64_EXACT=0 --defsym Q8_RTSEL=1 $$d/matmul.s -o $$d/matmul.o; \
	$(A64_OBJCOPY) $(KT_GLOBALS) $$d/matmul.o $$d/matmul_t.o; \
	$(A64_LD) $(A64_P1_LDFLAGS) $(subst @MM@,$$d/matmul.o,$(A64_P1_TMPL)) -o $$d/asm-llm; \
	for k in $(Q4_KERNELS); do \
		$(A64_LD) $(A64_LDFLAGS) $(A64_BUILD)/kt_a64.o $(A64_RDIR)/kt_selq4-$$k.o $(A64_BUILD)/syscalls.o \
			$(A64_BUILD)/math.o $$d/matmul_t.o -o $$d/kt_a64-$$k; done; \
	echo "== planted: $$b, kernel level (must FAIL for rt-q4il only)"; \
	for k in $(Q4_KERNELS); do \
		if $(PYTHON) $(Q4_PY) --exact-kt $(A64_KT) --kt plain-v19:$(A64_VDIR)/kt_a64-v19 --kt rt-$$k:$$d/kt_a64-$$k \
			--a64-run "$(A64_RUN)" --golden $(GOLDEN) > $$d/kt-$$k.log 2>&1; then r=pass; else r=fail; fi; \
		echo "   fast Q4 kernel test rt-$$k: $$r"; \
		if [ $$k = q4il ]; then [ $$r = fail ]; else [ $$r = pass ]; fi; done; \
	echo "== planted: $$b, e2e (must FAIL for --q4-kernel q4il only)"; \
	if $(PYTHON) $(RT_SEL_PY) e2e --rt $$d/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --kernels "q4:q4r1 q4:q4il" \
		--run "$(A64_RUN)" --golden $(GOLDEN_E2E) --filter "$$kf" --timeout $(E2E_TIMEOUT) \
		$(if $(E2E_JOBS),-j $(E2E_JOBS)) > $$d/e2e.log 2>&1; then echo "   e2e passed (wrong)"; exit 1; fi; \
	grep '^PASS\|^FAIL' $$d/e2e.log | sed 's/^/   /'; \
	test "$$(grep -c '^FAIL' $$d/e2e.log)" = 1; grep -q '^FAIL  --q4-kernel q4il' $$d/e2e.log; \
	done; \
	echo "test-q4-plant-a64: every planted Q4 bug is caught by the kernel test and the e2e test of its kernel only"

# NUMA weight copy (q8sel.inc q8_numa_init, q8il.inc q8_register): forced on
# under qemu (set_mempolicy fails there with ENOSYS; the copy is still made).
# rt_sel.py numa: copy made or not per option / node list, set_mempolicy calls,
# rejection by other builds; then the e2e matrix with --numa-interleave=1 for
# every kernel against V19.
.PHONY: test-numa-a64
test-numa-a64: $(A64_RDIR)/asm-llm $(A64_VDIR)/asm-llm-v19 $(A64_EXACT_TARGET) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(RT_SEL_PY) numa --rt $(A64_RDIR)/asm-llm --exact $(A64_EXACT_TARGET) \
		--model $(GOLDEN_E2E)/models/synth-s1-v2.asmbin --run "$(A64_RUN)"
	$(PYTHON) $(RT_SEL_PY) e2e --rt $(A64_RDIR)/asm-llm --v19 $(A64_VDIR)/asm-llm-v19 --rt-args="--numa-interleave=1 --no-q4k-batch" \
		--kernels "$(RT_KERNELS)" --run "$(A64_RUN)" --golden $(GOLDEN_E2E) --filter "$(E2E)" \
		--timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

# A model file larger than 4 GiB (tests/bigfile_test.py): sparse copy of
# synth-s1-v2 with the embedding straddling 2^32 and the layers above it; every
# engine / kernel / NUMA copy must print the same bytes as on the original, and
# the file cut short must be rejected. Needs ~4.3 GB of apparent file size
# (about 21 MB on disk on a file system with sparse files).
.PHONY: test-bigfile
test-bigfile: $(A64_EXACT_TARGET) $(A64_RDIR)/asm-llm $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET)) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(A64_DIR)/tests/bigfile_test.py --src $(GOLDEN_E2E)/models/synth-s1-v2.asmbin --dir $(BUILD)/bigfile \
		$(if $(filter x86_64,$(HOST_ARCH)),--bin "x86=$(TARGET)") \
		--bin "a64-exact=$(A64_EXACT_TARGET)|$(A64_RUN)" \
		$(foreach k,$(RT_KERNELS),--bin "a64-rt=$(A64_RDIR)/asm-llm|$(A64_RUN)|--kernel $(k)") \
		--bin "a64-rt=$(A64_RDIR)/asm-llm|$(A64_RUN)|--numa-interleave=1"

# One copy of the weights whatever the kernel (loader.s):
# tests/rss_test.py on a model with large layers (gen_synth_model.py --shapes
# rss, python3 + numpy; made on x86 and shipped in the golden-pack tarball).
GOLDEN_RSS ?= $(BUILD)/golden-rss
RSS_DEP    := $(if $(and $(filter-out x86_64,$(HOST_ARCH)),$(wildcard $(GOLDEN_RSS)/models.json)),,$(GOLDEN_RSS)/models.json)
.PHONY: test-rss-a64 rss-model
$(GOLDEN_RSS)/models.json: $(SYNTH_PY)
	$(PYTHON) $(SYNTH_PY) --out $(GOLDEN_RSS) --shapes rss --fp16-only

rss-model: $(GOLDEN_RSS)/models.json

test-rss-a64: $(A64_RDIR)/asm-llm $(RSS_DEP)
	$(PYTHON) $(A64_DIR)/tests/rss_test.py --bin $(A64_RDIR)/asm-llm \
		--model $(GOLDEN_RSS)/synth-rss-v2.asmbin --run "$(A64_RUN)"

# The same for a model with Q4_K layers and a Q4_0 embedding (q4il).
test-q4-rss-a64: $(A64_RDIR)/asm-llm $(RSS_DEP)
	$(PYTHON) $(A64_DIR)/tests/rss_test.py --bin $(A64_RDIR)/asm-llm \
		--model $(GOLDEN_RSS)/synth-rss-q4k.asmbin --q4 --run "$(A64_RUN)"

# Each mutant of matmul.s must make the fast tests fail.
test-fast-bugs-a64: $(A64_KT) $(A64_EXACT_TARGET) $(A64_BUILD)/kt_a64.o $(A64_COMMON_OBJS) $(GOLDEN_DEP) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(BUGS_PY) --src $(A64_DIR)/matmul.s --out $(A64_BUILD)/bugs --as "$(A64_AS) $(A64_ASFLAGS)" \
		--ld "$(A64_LD)" --objcopy "$(A64_OBJCOPY) $(KT_GLOBALS)" --kt-objs "$(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o" \
		--llm-objs "$(A64_COMMON_OBJS)" --llm-ldflags "$(A64_P1_LDFLAGS)" --exact-kt $(A64_KT) \
		--exact $(A64_EXACT_TARGET) --a64-run "$(A64_RUN)" --golden $(GOLDEN) --golden-e2e $(GOLDEN_E2E) \
		--timeout $(E2E_TIMEOUT)

# Everything: exact golden tests + fast-mode tests.
test-a64-modes: test-kernels-a64 test-e2e-a64 test-fast-a64

# --- 7b. Native runs on an aarch64 host from x86-made goldens ---------------
# x86:      make golden-pack   -> build/golden-a64.tar.gz: kernel goldens
#           (golden/), e2e recordings + synthetic models (golden-e2e/), the
#           RSS-test model (golden-rss/), the Qwen3.5 recordings + models
#           (golden-q35/): everything the a64 suites read.
# aarch64:  make test-a64-native GOLDEN=build/golden-a64.tar.gz [NATIVE_SUITES="e2e rt"]
#           unpacks it to build/golden-native/ and runs every a64 suite
#           (scripts/test_a64_native.sh: one PASS / FAIL / SKIP line each,
#           logs in build/native-logs/, exit 1 on any failure). Nothing is
#           recorded; qemu-only checks print SKIP.
GOLDEN_PACK   := $(BUILD)/golden-a64.tar.gz
NATIVE_SUITES ?=
.PHONY: golden-pack test-a64-native
golden-pack: $(GOLDEN)/MANIFEST.json $(GOLDEN_E2E)/MANIFEST.json $(GOLDEN_RSS)/models.json $(GOLDEN_Q35)/MANIFEST.json
	@test "$(HOST_ARCH)" = x86_64 || { echo "golden-pack records with the x86 binary: x86_64 host only"; exit 1; }
	rm -rf $(BUILD)/golden-pack && mkdir -p $(BUILD)/golden-pack
	ln -s $(abspath $(GOLDEN)) $(BUILD)/golden-pack/golden
	ln -s $(abspath $(GOLDEN_E2E)) $(BUILD)/golden-pack/golden-e2e
	ln -s $(abspath $(GOLDEN_RSS)) $(BUILD)/golden-pack/golden-rss
	ln -s $(abspath $(GOLDEN_Q35)) $(BUILD)/golden-pack/golden-q35
	tar czhf $(GOLDEN_PACK) -C $(BUILD)/golden-pack golden golden-e2e golden-rss golden-q35
	@ls -la $(GOLDEN_PACK)

test-a64-native:
	@case "$(GOLDEN)" in *.tar.gz|*.tgz) ;; *) echo "usage: make test-a64-native GOLDEN=<golden-a64.tar.gz from make golden-pack on x86>"; exit 2;; esac
	MAKE="$(MAKE)" GO="$(GO)" sh scripts/test_a64_native.sh $(GOLDEN) $(NATIVE_SUITES)

print-%:
	@echo '$($*)'

# --- 8. Worker mode, benchmark, HTTP front end, container images --------------
# Synthetic models for the worker and server tests: the e2e recordings' copy
# when present, otherwise generated into build/synth (python3 + numpy).
SYNTH_DIR     := $(BUILD)/synth
WORKER_MODELS ?= $(if $(wildcard $(GOLDEN_E2E)/models/synth-s1-v2.asmbin),$(GOLDEN_E2E)/models,$(SYNTH_DIR))
WORKER_BIN    ?= $(A64_TARGET)
WORKER_ARGS   ?=
WORKER_DEP    := $(if $(filter $(SYNTH_DIR),$(WORKER_MODELS)),$(SYNTH_DIR)/models.json)

.PHONY: tie-attest test-attest synth-models test-worker-a64 test-worker-x86 test-slots-a64 test-slots-x86 test-spec-a64 test-spec-x86 bench-a64 server test-server \
        test-server-x86 test-server-arch-a64 test-server-arch-x86 \
        image-eval image-server image-test

$(SYNTH_DIR)/models.json: $(SYNTH_PY)
	$(PYTHON) $(SYNTH_PY) --out $(SYNTH_DIR)

synth-models: $(SYNTH_DIR)/models.json

# Worker protocol tests (aarch64/tests/worker_test.py, python3 stdlib):
# WORKER_ARGS="--group cancel,fuzz --fuzz-iters 2000" etc.
test-worker-a64: $(WORKER_BIN) $(WORKER_DEP)
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --bin $(WORKER_BIN) --models $(WORKER_MODELS) \
		--run "$(A64_RUN)" $(WORKER_ARGS)

# Batched decode (fast build): --batch B against single runs, chunked prompt
# reading against one token at a time (aarch64/DESIGN.md, "Batched decode"),
# per Q8 and Q4 kernel and in the exact build.
test-batch-a64: $(A64_FAST_TARGET) $(A64_EXACT_TARGET) $(WORKER_DEP)
	$(PYTHON) $(A64_DIR)/tests/batch_test.py --bin $(A64_FAST_TARGET) --exact $(A64_EXACT_TARGET) --models $(WORKER_MODELS) \
		$(if $(wildcard $(GOLDEN_Q35)/models/synth-q2-v3.asmbin),--models35 $(GOLDEN_Q35)/models) --run "$(A64_RUN)"

# Worker slots (--slots): requests side by side against one at a time, in the fast build with il8mmla
# (every group, i8mm CPUs), and in the default binary's --exact and --fast with the kernel it picks.
test-slots-a64: $(A64_FAST_TARGET) $(A64_DUAL_TARGET) $(WORKER_DEP)
	$(PYTHON) $(A64_DIR)/tests/slots_test.py --bin $(A64_FAST_TARGET) --models $(WORKER_MODELS) \
		$(if $(wildcard $(GOLDEN_Q35)/models/synth-q1-v3.asmbin),--q35-models $(GOLDEN_Q35)/models) --run "$(A64_RUN)"
	for m in --exact --fast --fast-prompt; do \
		$(PYTHON) $(A64_DIR)/tests/slots_test.py --bin $(A64_DUAL_TARGET) --kernel "" --engine-args=$$m \
			--group equal,cancel,unsupported,exclusive,decide --models $(WORKER_MODELS) --run "$(A64_RUN)" || exit 1; done

# Worker slots on the x86 engine (default build; x86_64 host); the Qwen3.5
# build is checked to keep one slot when the Qwen3.5 fixtures exist, and
# REAL_MODEL=<Qwen3 Q8_0 .asmbin> adds a real model.
test-slots-x86: $(TARGET) $(WORKER_DEP) $(if $(wildcard $(GOLDEN_Q35)/models/synth-q1-v3.asmbin),$(Q35_TARGET))
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/slots_test.py --bin $(TARGET) --kernel "" --models $(WORKER_MODELS) \
		$(if $(wildcard $(GOLDEN_Q35)/models/synth-q1-v3.asmbin),--q35-bin $(Q35_TARGET) --q35-models $(GOLDEN_Q35)/models) \
		$(if $(REAL_MODEL),--real-model $(abspath $(REAL_MODEL))) --run "$(X86_RUN)"

# Speculative decoding (SPEC frames, aarch64/DESIGN.md "Speculative
# decoding"): greedy generation verifying a draft's tokens against the target
# alone, token ids and stop reasons. Drafts: the target itself with every
# third draft changed (verify passes end at every place), the target itself
# (every draft kept), another model of the vocabulary (none kept), and a
# p_min. The Qwen3.5 fixtures (DeltaNet state rollback) when present.
SPEC_PY     = $(PYTHON) $(A64_DIR)/tests/spec_test.py --threads 2 --max 40 -k 6 \
              --prompt "Explain how a CPU cache works." --prompt "List five uses of copper."
SPEC_MODELS = synth-s1-v2 synth-q1-q4k synth-q1-mixk synth-q2-q40
define spec_run
	for m in $(SPEC_MODELS); do for a in $(2); do \
		$(SPEC_PY) --engine $(1) --run "$(3)" --engine-args="$$a" --target $(WORKER_MODELS)/$$m.asmbin \
			--draft $(WORKER_MODELS)/$$m.asmbin --perturb 3 || exit 1; done; done
	$(SPEC_PY) --engine $(1) --run "$(3)" --target $(WORKER_MODELS)/synth-s1-v2.asmbin --draft $(WORKER_MODELS)/synth-s1-v2.asmbin
	$(SPEC_PY) --engine $(1) --run "$(3)" --target $(WORKER_MODELS)/synth-s1-v2.asmbin --draft $(WORKER_MODELS)/synth-s3-v2.asmbin
	$(SPEC_PY) --engine $(1) --run "$(3)" --target $(WORKER_MODELS)/synth-q1-q4k.asmbin --draft $(WORKER_MODELS)/synth-q1-q4k.asmbin \
		--perturb 4 --pmin 0.5
endef
test-spec-a64: $(A64_TARGET) $(WORKER_DEP)
	$(call spec_run,$(A64_TARGET),--exact --fast,$(A64_RUN))
	$(if $(wildcard $(GOLDEN_Q35)/models/synth-q2-v3.asmbin),for m in synth-q1-v3 synth-q3-v3 synth-q6-v3-q40; do \
		for p in 0 3; do $(SPEC_PY) --engine $(A64_TARGET) --run "$(A64_RUN)" --target $(GOLDEN_Q35)/models/$$m.asmbin \
			--draft $(GOLDEN_Q35)/models/$$m.asmbin --perturb $$p || exit 1; done; done)

test-spec-x86: $(TARGET) $(WORKER_DEP)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(call spec_run,$(TARGET),"" $(if $(shell grep -m1 -o avx512_vnni /proc/cpuinfo 2>/dev/null),--fast),$(X86_RUN))

# Same tests against the x86 engine (build/asm-llm; x86_64 host).
test-worker-x86: $(TARGET) $(WORKER_DEP)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --bin $(TARGET) --models $(WORKER_MODELS) \
		--run "$(X86_RUN)" $(WORKER_ARGS)

# SCORE and LOGPROBS frames: the exact A64 build and the x86 build give the same
# payload bytes (x86_64 host). SCORE_Q35=1 adds the Qwen3.5 fixtures and build.
.PHONY: test-score-cross
test-score-cross: $(A64_EXACT_TARGET) $(TARGET) $(WORKER_DEP) $(if $(SCORE_Q35),$(Q35_TARGET) $(GOLDEN_Q35_DEP))
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ runs the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --bin $(A64_EXACT_TARGET) --models $(WORKER_MODELS) \
		--run "$(A64_RUN)" --group score,logprobs --score-out $(BUILD)/score-a64.bin
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --bin $(TARGET) --models $(WORKER_MODELS) \
		--run "$(X86_RUN)" --group score,logprobs --score-out $(BUILD)/score-x86.bin
	cmp $(BUILD)/score-a64.bin $(BUILD)/score-x86.bin
ifneq ($(SCORE_Q35),)
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --arch qwen35 --bin $(A64_EXACT_TARGET) --models $(GOLDEN_Q35)/models \
		--run "$(A64_RUN)" --group score,logprobs --score-out $(BUILD)/score35-a64.bin
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --arch qwen35 --bin $(Q35_TARGET) --models $(GOLDEN_Q35)/models \
		--run "$(X86_RUN)" --group score,logprobs --score-out $(BUILD)/score35-x86.bin
	cmp $(BUILD)/score35-a64.bin $(BUILD)/score35-x86.bin
endif
	@echo "test-score-cross: SCORED and LOGPROBS bytes identical"

# Kev checkpoints: the exporter's --kev (LoRA merge, head file) and the
# restricted head.pt reader, on a fabricated checkpoint (python3 + numpy).
.PHONY: test-kev-export
test-kev-export:
	$(PYTHON) scripts/kev/test_kev_export.py --work $(BUILD)/kev-export-test

# POINT frames (hidden vectors): the exact A64 build and the x86 builds give
# the same HIDDEN payload bytes, on the Qwen3 fixtures and on the Qwen3.5 ones
# (x86_64 host).
.PHONY: test-point-cross
test-point-cross: $(A64_EXACT_TARGET) $(TARGET) $(Q35_TARGET) $(WORKER_DEP) $(GOLDEN_Q35_DEP)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ runs the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --bin $(A64_EXACT_TARGET) --models $(WORKER_MODELS) \
		--run "$(A64_RUN)" --group point --point-out $(BUILD)/point-a64.bin
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --bin $(TARGET) --models $(WORKER_MODELS) \
		--run "$(X86_RUN)" --group point --point-out $(BUILD)/point-x86.bin
	cmp $(BUILD)/point-a64.bin $(BUILD)/point-x86.bin
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --arch qwen35 --bin $(A64_EXACT_TARGET) --models $(GOLDEN_Q35)/models \
		--run "$(A64_RUN)" --group point --point-out $(BUILD)/point35-a64.bin
	$(PYTHON) $(A64_DIR)/tests/worker_test.py --arch qwen35 --bin $(Q35_TARGET) --models $(GOLDEN_Q35)/models \
		--run "$(X86_RUN)" --group point --point-out $(BUILD)/point35-x86.bin
	cmp $(BUILD)/point35-a64.bin $(BUILD)/point35-x86.bin
	@echo "test-point-cross: HIDDEN bytes identical"

# Default thread count of the x86 engine (aarch64/tests/x86_threads_test.py):
# fake cgroup trees, --cpus and taskset against the harness rule.
.PHONY: test-threads-x86
test-threads-x86: $(TARGET) $(WORKER_DEP)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/x86_threads_test.py --bin $(TARGET) \
		--model $(WORKER_MODELS)/synth-s1-v2.asmbin --run "$(X86_RUN)"

# Exporter (scripts/test_export.py): fabricated checkpoints (scripts/make_synth_hf.py),
# single file vs shards vs the exporter at EXPORT_REF (byte-identical), an untied
# lm_head; on an x86_64 host also x86 vs A64 exact on the exported files.
EXPORT_REF ?= 47808f6
# The exporter of the upstream change that defined .asmbin v3 (Qwen3.5), for
# the byte comparison; skipped with a SKIP line when the commit is not in this
# clone.
EXPORT_REF35 ?= b8f5612
# Upstream's exporter with Qwen3.5 Q4_0 slots (#116), for the byte comparison of those files
EXPORT_REF35Q4 ?= 22f9298
.PHONY: test-export
Q4_EXPORT_REF ?= $(COMPAT_REF)
test-export: $(if $(filter x86_64,$(HOST_ARCH)),$(TARGET) $(Q35_TARGET) $(A64_EXACT_TARGET))
	mkdir -p $(BUILD)/export-test
	@git cat-file -e $(EXPORT_REF)^{commit} 2>/dev/null \
		|| { test "$$(git rev-parse --is-shallow-repository)" = true && echo "test-export: shallow clone, fetching history" && git fetch -q --unshallow; } \
		|| { echo "test-export: $(EXPORT_REF) is not in this clone"; exit 1; }
	git show $(EXPORT_REF):scripts/export_weights.py > $(BUILD)/export-test/export_weights_ref.py
	rm -f $(BUILD)/export-test/export_weights_ref35.py $(BUILD)/export-test/export_weights_q4ref.py
	-git show $(EXPORT_REF35):scripts/export_weights.py > $(BUILD)/export-test/export_weights_ref35.py 2>/dev/null \
		|| rm -f $(BUILD)/export-test/export_weights_ref35.py
	-git show $(Q4_EXPORT_REF):scripts/export_weights.py > $(BUILD)/export-test/q4ref.tmp 2>/dev/null \
		&& mv $(BUILD)/export-test/q4ref.tmp $(BUILD)/export-test/export_weights_q4ref.py
	rm -f $(BUILD)/export-test/export_weights_up35q4.py
	-git show $(EXPORT_REF35Q4):scripts/export_weights.py > $(BUILD)/export-test/up35q4.tmp 2>/dev/null \
		&& mv $(BUILD)/export-test/up35q4.tmp $(BUILD)/export-test/export_weights_up35q4.py
	$(PYTHON) scripts/test_export.py --work $(BUILD)/export-test --old $(BUILD)/export-test/export_weights_ref.py \
		$$(test -s $(BUILD)/export-test/export_weights_q4ref.py && echo --q4-ref $(BUILD)/export-test/export_weights_q4ref.py) \
		$(if $(filter x86_64,$(HOST_ARCH)),--engines $(TARGET) $(A64_EXACT_TARGET) --run "$(A64_RUN)") \
		$$(test -f $(BUILD)/export-test/export_weights_ref35.py && echo --old35 $(BUILD)/export-test/export_weights_ref35.py) \
		$$(test -f $(BUILD)/export-test/export_weights_up35q4.py && echo --up35q4 $(BUILD)/export-test/export_weights_up35q4.py) \
		$(if $(filter x86_64,$(HOST_ARCH)),--engines35 $(Q35_TARGET) $(A64_EXACT_TARGET))

# Model files and engines of this tree against upstream's at one pinned
# commit, both ways (scripts/test_compat.py): same files from both exporters,
# each side's files in the other side's engine. The pin is the head of
# upstream pull request #64 (Q4 files as version 4); when the commit is not
# in this clone the target prints SKIP and how to fetch it:
#   git fetch https://github.com/alesha-pro/llm.asm.git pull/64/head
# x86-64 hosts only (upstream's engine is built and run here).
COMPAT_REF ?= cecd4bf95997e935b615c4cd9db12844a433a678
COMPAT_DIR := $(BUILD)/compat
.PHONY: test-compat
ifeq ($(HOST_ARCH),x86_64)
test-compat: $(TARGET) $(A64_EXACT_TARGET)
	@if ! git cat-file -e $(COMPAT_REF)^{commit} 2>/dev/null; then \
		echo "SKIP test-compat: upstream commit $(COMPAT_REF) is not in this clone"; \
		echo "     (git fetch https://github.com/alesha-pro/llm.asm.git pull/64/head)"; \
	else \
		rm -rf $(COMPAT_DIR)/upstream && mkdir -p $(COMPAT_DIR)/upstream && \
		git archive $(COMPAT_REF) | tar -x -C $(COMPAT_DIR)/upstream && \
		$(PYTHON) scripts/test_compat.py --work $(COMPAT_DIR)/work --upstream $(COMPAT_DIR)/upstream \
			--x86 $(TARGET) --a64 $(A64_EXACT_TARGET) --run "$(A64_RUN)"; \
	fi
else
test-compat:
	@echo "SKIP test-compat: needs an x86-64 host (upstream's engine is built and run)"
endif

# Decode benchmark (scripts/bench_compare.sh; sh + awk only, see its header).
#   make bench-a64 MODEL=models/qwen3-0.6b-q8_0.asmbin [BENCH_THREADS="1 2 4 8 16 32 64"]
#        [BENCH_ROUNDS=5] [BENCH_NGEN=64] [VARIANTS="15 16 19 2 exact"]
#        [LLAMA_BENCH=/path/llama-bench GGUF=/path/model.gguf] [BENCH_OUT=dir] [OVERSUB=1]
BENCH_THREADS ?= 1 2 4 8 16 32 64
BENCH_ROUNDS  ?= 5
BENCH_NGEN    ?= 64
BENCH_OUT     ?=
VARIANTS      ?=
LLAMA_BENCH   ?=
GGUF          ?=
OVERSUB       ?= 0
A64_MODE_NAME := $(if $(filter 1,$(A64_EXACT)),exact,$(if $(filter rt,$(Q8_VARIANT)),fast-rt,fast-v$(Q8_VARIANT)))
# the default build has both modes: benchmark its fast kernels (the one-mode fast build)
A64_BENCH_BIN := $(if $(filter dual,$(A64_MODE)),$(A64_FAST_TARGET),$(A64_TARGET))
BENCH_BINS    := $(if $(strip $(VARIANTS)),$(foreach v,$(VARIANTS),$(if $(filter exact,$(v)),$(A64_EXACT_TARGET),$(if $(filter fast,$(v)),$(A64_FAST_TARGET),$(A64_VDIR)/asm-llm-v$(v)))),$(A64_BENCH_BIN))

bench-a64: $(BENCH_BINS)
	MODEL="$(MODEL)" ENGINE="$(A64_BENCH_BIN)" MODE="$(A64_MODE_NAME)" VARIANTS="$(VARIANTS)" \
	BUILD_DIR="$(A64_BUILD)" THREADS="$(BENCH_THREADS)" ROUNDS="$(BENCH_ROUNDS)" NGEN="$(BENCH_NGEN)" \
	RUN="$(A64_RUN)" LLAMA_BENCH="$(LLAMA_BENCH)" GGUF="$(GGUF)" OVERSUB="$(OVERSUB)" \
	$(if $(BENCH_OUT),OUT="$(BENCH_OUT)") sh scripts/bench_compare.sh

# Q8_0 vs Q4_0 vs Q4_K on one machine (scripts/bench_q4.sh, see its header):
#   make bench-q4-a64 MODELS="q8_0=a.asmbin q4_0=b.asmbin q4_k=c.asmbin" [Q4_BENCH_KERNELS="auto q4r1 q4il"]
#        [BENCH_THREADS=..] [BENCH_ROUNDS=5] [BENCH_NGEN=64] [LLAMA_BENCH=/path/llama-bench
#        GGUFS="gguf-q4_k_m=x.gguf gguf-q4_0=y.gguf"] [BENCH_OUT=dir] [OVERSUB=1]
# Also runs the kernel micro-benchmark (build/a64/rt/q8_bench).
MODELS            ?=
GGUFS             ?=
Q4_BENCH_KERNELS  ?= auto q4r1 q4il
.PHONY: bench-q4-a64
bench-q4-a64: $(A64_RDIR)/asm-llm $(A64_RDIR)/q8_bench
	MODELS="$(MODELS)" ENGINE="$(A64_RDIR)/asm-llm" Q4_KERNELS="$(Q4_BENCH_KERNELS)" \
	THREADS="$(BENCH_THREADS)" ROUNDS="$(BENCH_ROUNDS)" NGEN="$(BENCH_NGEN)" RUN="$(A64_RUN)" \
	LLAMA_BENCH="$(LLAMA_BENCH)" GGUFS="$(GGUFS)" OVERSUB="$(OVERSUB)" MICRO="$(A64_RDIR)/q8_bench" \
	$(if $(BENCH_OUT),OUT="$(BENCH_OUT)") sh scripts/bench_q4.sh

# HTTP front end (server/, Go standard library only). With -tags attest it
# adds attestation (go-tpm, go-sev-guest; docs/ATTESTATION.md).
#   build/server/server              host build
#   build/server/server-linux-arm64  static linux/arm64 build
#   build/server/server-linux-amd64  static linux/amd64 build
#   build/server/server-attest-linux-ARCH  the same with -tags attest
# test-server: go vet + unit tests + an integration test that drives the real
# A64 engine (under A64_RUN when cross) with a synthetic model; test-server-x86
# the same with the x86 engine (x86_64 host).
SERVER_SRC := $(wildcard server/*.go server/internal/attest/*.go) server/go.mod
# Without HOME (cloud-init, some CI runners) go has no build cache directory.
GO_ENV     := $(if $(HOME)$(GOCACHE),,GOCACHE=$(abspath $(BUILD))/gocache)

server: $(BUILD)/server/server $(BUILD)/server/server-linux-arm64 $(BUILD)/server/server-linux-amd64

$(BUILD)/server/server: $(SERVER_SRC)
	cd server && $(GO_ENV) CGO_ENABLED=0 $(GO) build -trimpath -o ../$@ .

$(BUILD)/server/server-linux-%: $(SERVER_SRC)
	cd server && $(GO_ENV) CGO_ENABLED=0 GOOS=linux GOARCH=$* $(GO) build -trimpath -ldflags="-s -w" -o ../$@ .

$(BUILD)/server/server-attest-linux-%: $(SERVER_SRC)
	cd server && $(GO_ENV) CGO_ENABLED=0 GOOS=linux GOARCH=$* $(GO) build -trimpath -tags attest -ldflags="-s -w" -o ../$@ .

# tie-attest: the attestation verifier (scripts/tie verify --attest) for this host.
# test-attest: the attestation tests against the TCG reference TPM (go-tpm-tools'
# simulator; needs cgo and libcrypto headers, e.g. libssl-dev) and
# go-sev-guest's test-only AMD signer.
tie-attest: $(BUILD)/tie-attest

$(BUILD)/tie-attest: $(SERVER_SRC) $(wildcard server/internal/attest/verify/*.go server/cmd/tie-attest/*.go)
	cd server && $(GO_ENV) CGO_ENABLED=0 $(GO) build -trimpath -o ../$@ ./cmd/tie-attest

test-attest:
	cd server && $(GO_ENV) $(GO) vet -tags tpmsim,attest ./...
	cd server && $(GO_ENV) CGO_ENABLED=1 $(GO) test -count=1 -tags tpmsim ./internal/... ./cmd/...
	cd server && $(GO_ENV) CGO_ENABLED=1 $(GO) test -count=1 -tags tpmsim,attest -run 'Attest|TLS' .

test-server: $(A64_TARGET) $(WORKER_DEP)
	cd server && $(GO_ENV) $(GO) vet ./...
	cd server && ASMLLM_ENGINE=$(abspath $(A64_TARGET)) ASMLLM_MODEL=$(abspath $(WORKER_MODELS))/synth-s1-v2.asmbin \
		ENGINE_RUN="$(A64_RUN)" $(GO_ENV) $(GO) test -count=1 ./...

# test-server-arch-a64: the server with real Llama 3.x / Qwen2 / Qwen2.5 / Phi-4-mini GGUF files
# (TestIntegrationArchGGUF): "What is the capital of France?" through
# /v1/chat/completions gives the CLI's answer and tokens, ends at the
# template's end of turn, and streams with two slots. Minutes per file under
# emulation.
#   make test-server-arch-a64 ARCH_GGUF="Llama-3.2-1B-Instruct-Q8_0.gguf qwen2.5-0.5b-instruct-q8_0.gguf"
test-server-arch-a64: $(A64_TARGET)
	@test -n "$(strip $(ARCH_GGUF))" || { echo "$@: give ARCH_GGUF=\"file.gguf ...\""; exit 1; }
	cd server && ASMLLM_ENGINE=$(abspath $(A64_TARGET)) ASMLLM_ARCH_GGUF="$(abspath $(ARCH_GGUF))" \
		ENGINE_RUN="$(A64_RUN)" $(GO_ENV) $(GO) test -count=1 -timeout 2h -v -run '^TestIntegrationArchGGUF$$' .

# The same with the x86 engine (default build; x86_64 host), natively.
#   make test-server-arch-x86 ARCH_GGUF="Llama-3.2-1B-Instruct-Q8_0.gguf qwen2.5-0.5b-instruct-q8_0.gguf"
test-server-arch-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	@test -n "$(strip $(ARCH_GGUF))" || { echo "$@: give ARCH_GGUF=\"file.gguf ...\""; exit 1; }
	cd server && ASMLLM_ENGINE=$(abspath $(TARGET)) ASMLLM_ARCH_GGUF="$(abspath $(ARCH_GGUF))" \
		ENGINE_RUN="$(X86_RUN)" $(GO_ENV) $(GO) test -count=1 -timeout 2h -v -run '^TestIntegrationArchGGUF$$' .

test-server-x86: $(TARGET) $(WORKER_DEP)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	cd server && $(GO_ENV) $(GO) vet ./...
	cd server && ASMLLM_ENGINE=$(abspath $(TARGET)) ASMLLM_MODEL=$(abspath $(WORKER_MODELS))/synth-s1-v2.asmbin \
		ENGINE_RUN="$(X86_RUN)" $(GO_ENV) $(GO) test -count=1 ./...

# Structured output end to end (scripts/test_structured.py): extraction
# requests with response_format through the Go front end on a real Qwen3
# model, at 1 and 4 threads; STRUCTURED_OUT=file writes the replies' hashes
# (CI compares x86 with arm64). test-structured-perf times the engine alone.
#   make test-structured REAL_MODEL=models/qwen3-0.6b-q8_0.asmbin
.PHONY: test-structured test-structured-perf
test-structured: $(TARGET) $(BUILD)/server/server
	@test -n "$(REAL_MODEL)" || { echo "$@: give REAL_MODEL=<Qwen3 .asmbin or .gguf>"; exit 1; }
	$(PYTHON) scripts/test_structured.py server --engine $(TARGET) --server $(BUILD)/server/server \
		--model $(abspath $(REAL_MODEL)) --threads 1,4 $(if $(STRUCTURED_OUT),--out $(STRUCTURED_OUT))

test-structured-perf: $(TARGET)
	@test -n "$(REAL_MODEL)" || { echo "$@: give REAL_MODEL=<Qwen3 .asmbin or .gguf>"; exit 1; }
	$(PYTHON) scripts/test_structured.py perf --engine $(TARGET) --model $(abspath $(REAL_MODEL)) --threads 4

# Container images (Dockerfile): linux/amd64 ships the x86 engine, linux/arm64
# the A64 engine; every build step runs on the build platform (no emulation).
# WEIGHTS: directory with the Hugging Face files of a Qwen3 model with tied
# embeddings (0.6B, 1.7B, 4B; one model.safetensors or shards) or one
# pre-exported .asmbin. HF_DOWNLOAD=1 downloads HF_REPO from huggingface.co
# instead (then WEIGHTS may be absent). MODEL_NAME sets the server image's
# model id (default qwen3-0.6b), e.g. for Qwen3-1.7B:
#   make image-server WEIGHTS=models/qwen3-1.7b-bf16 MODEL_NAME=qwen3-1.7b TAG=qwen3-1.7b
#   make image-eval / image-server     one platform, PLATFORM (default: the host's),
#                                      loaded into the local image store as IMAGE:TAG-eval|-server
#   make image-eval-multi / image-server-multi IMAGE=registry/name:tag
#                                      one multi-arch tag (PLATFORMS) pushed with buildx;
#                                      OCI_OUT=file.tar writes an OCI layout archive instead
#   make image-test                    worker + server tests inside a PLATFORM build
# ATTEST=1: the server image's front end built with -tags attest
# (attestation, docs/ATTESTATION.md); default 0, none in the image.
IMAGE        ?= asm-llm
TAG          ?= latest
WEIGHTS      ?= models/qwen3-0.6b-bf16
HF_DOWNLOAD  ?= 0
HF_REPO      ?=
MODEL_NAME   ?=
DOCKER_FLAGS ?=
PLATFORM     ?= linux/$(if $(filter aarch64,$(HOST_ARCH)),arm64,amd64)
PLATFORMS    ?= linux/amd64,linux/arm64
OCI_OUT      ?=
ATTEST       ?= 0
# server-fetch: the image without its model, which downloads it on first start
SERVER_TARGET ?= server
comma        := ,
IMAGE_BUILD_ARGS = --build-arg FAST_Q8=$(FAST_Q8) --build-arg A64_EXACT=$(A64_EXACT) \
                --build-arg Q8_VARIANT=$(Q8_VARIANT) --build-arg HF_DOWNLOAD=$(HF_DOWNLOAD) --build-arg ATTEST=$(ATTEST) \
                $(if $(HF_REPO),--build-arg HF_REPO=$(HF_REPO)) $(if $(MODEL_NAME),--build-arg MODEL_NAME=$(MODEL_NAME)) \
                $(if $(wildcard $(WEIGHTS)),--build-context hf-weights=$(WEIGHTS)) $(DOCKER_FLAGS)
IMAGE_ARGS    = --platform $(PLATFORM) $(IMAGE_BUILD_ARGS)
MULTI_ARGS    = --platform $(PLATFORMS) $(IMAGE_BUILD_ARGS) \
                $(if $(OCI_OUT),--output type=oci$(comma)dest=$(OCI_OUT),--push)

.PHONY: image-eval-multi image-server-multi image-multi-check

image-eval:
	$(DOCKER) build $(IMAGE_ARGS) --target eval -t $(IMAGE):$(TAG)-eval .

image-server:
	$(DOCKER) build $(IMAGE_ARGS) --target $(SERVER_TARGET) -t $(IMAGE):$(TAG)-server .

image-multi-check:
	@test -n "$(OCI_OUT)" || case "$(IMAGE)" in */*:*) ;; *) \
		echo "pushing a multi-arch image needs IMAGE=registry/name:tag (or OCI_OUT=file.tar)"; exit 1;; esac

image-eval-multi: image-multi-check
	$(DOCKER) buildx build $(MULTI_ARGS) --target eval -t $(IMAGE) .

image-server-multi: image-multi-check
	$(DOCKER) buildx build $(MULTI_ARGS) --target $(SERVER_TARGET) -t $(IMAGE) .

# The release scripts (scripts/dist/) against stand-ins for cosign, docker,
# make, aws: verify.sh's wait for a lagging registry, build-push.sh taking up
# its own version tag, publish-aws.sh's checks. No registry, no cloud.
.PHONY: test-dist
test-dist:
	sh scripts/dist/test.sh

# Runs the worker and server tests (make test-worker-x86 test-server-x86 or
# test-worker-a64 test-server) inside a PLATFORM build, on that platform.
image-test:
	$(DOCKER) build --platform $(PLATFORM) --progress=plain --target test $(DOCKER_FLAGS) .

# --pretok against the reference tokenizer (Hugging Face `tokenizers`; skipped
# without it) and the default against plain BPE, on a fabricated model.
pretok-check: $(TARGET)
	$(PYTHON) scripts/test_pretok.py $(TARGET)

clean:
	rm -rf $(BUILD)

# --- 9. Bare-metal UEFI image (aarch64/baremetal/, docs/BAREMETAL.md) ------------------
# Platform objects (model-agnostic, aarch64/baremetal/platform/) are built once.
# BM_ENGINE picks the engine objects linked with them:
#   asmllm  the inference engine of aarch64/*.s, its Linux objects unchanged,
#           run through engine/linux_abi.s; A64_EXACT / Q8_VARIANT as for the
#           Linux binary (build/a64/bm/asmllm-dual by default; -exact, -fast);
#           engine=--exact / --fast / --fast-prompt in LLM.CFG picks the mode
#   echo    engine/echo.s: no model, for platform tests (build/a64/bm/echo)
#
#   make baremetal-a64 [BM_ENGINE=..] [A64_EXACT=1]    -> .../BOOTAA64.EFI
#   make baremetal-image-a64 MODEL=x.asmbin [BM_CFG=file]  -> .../disk.img (GPT + ESP)
#   make baremetal-run-a64 MODEL=x.asmbin               boot it under QEMU, serial on stdio
#   make test-baremetal-a64                             QEMU boots compared with the Linux binary
#   make test-ena-a64 / test-gvnic-a64                  ENA / gVNIC driver against a device model
#   make test-baremetal-tcp-a64                         TCP against a peer that loses and repeats segments
#   make test-baremetal-sec-a64                         malformed frames and requests, slow clients, a fuzz pass
#   make test-baremetal-md-a64                          token from a stand-in AWS, Azure, Google metadata service
#   make test-baremetal-wx-a64                          W^X and guard pages: deliberate faults (test image)
#   make test-baremetal-net-a64                         SipHash, ISNs, SYN cookies, DHCP and ARP checks
#   make test-baremetal-multi-a64                       requests at once in the engine's slots, queue, slow readers
#   make test-baremetal-big-a64                         644 MB model
#   make test-hyperv-a64                                VMBus, netvsc, shutdown channel against a host model
BM_DIR      := $(A64_DIR)/baremetal
BM_BUILD    := $(A64_BUILD)/bm
BM_ENGINE   ?= asmllm
BM_PLAT_SRC := pe efi cfg util acpi console kernel mmu smp main boot power pci nic virtio_net ena ena_mmio gvnic gvnic_mmio smmu \
               hv_call vmbus netvsc hv_ic net tcp http api metadata siphash
BM_PLAT_OBJS := $(foreach o,$(BM_PLAT_SRC),$(BM_BUILD)/platform/$(o).o)
BM_ASMLLM   := $(BM_BUILD)/engine/linux_abi.o $(BM_BUILD)/engine/asmllm.o \
               $(subst $(A64_BUILD)/transformer.o,$(BM_BUILD)/engine/transformer.o,$(subst @MM@,,$(filter-out @MM@,$(A64_P1_TMPL))))
BM_ENG_asmllm-exact := $(BM_ASMLLM) $(A64_XDIR)/matmul.o
BM_ENG_asmllm-fast  := $(BM_ASMLLM) $(A64_FDIR)/matmul.o
BM_ENG_asmllm-dual  := $(BM_ASMLLM) $(A64_DDIR)/matmul.o
BM_ENG_echo := $(BM_BUILD)/engine/echo.o
BM_TAG      := $(BM_ENGINE)$(if $(filter asmllm,$(BM_ENGINE)),-$(A64_MODE))
BM_EFI      := $(BM_BUILD)/$(BM_TAG)/BOOTAA64.EFI
BM_ASFLAGS  := -march=armv8.2-a+lse -I$(BM_DIR)/platform
BM_CFG      ?= $(BM_DIR)/llm.cfg
BM_SMP      ?= 4
BM_RAM      ?= 2G
BM_PORT     ?= 8080
BM_QEMU     ?= qemu-system-aarch64
BM_FW       ?= $(firstword $(wildcard /usr/share/qemu-efi-aarch64/QEMU_EFI.fd /usr/share/AAVMF/AAVMF_CODE.fd /usr/share/edk2/aarch64/QEMU_EFI.fd))
BM_TEST_MODELS ?= $(WORKER_MODELS)/synth-s1-v2.asmbin $(WORKER_MODELS)/synth-s3-v1.asmbin
BM_TEST_SMP ?= 1,4
BM_TEST_PY  := $(BM_DIR)/tests/bm_test.py

.PHONY: baremetal-a64 baremetal-image-a64 baremetal-run-a64 test-baremetal-a64 \
        test-baremetal-console-a64 test-baremetal-server-a64 test-baremetal-echo-a64 test-ena-a64 test-gvnic-a64 test-baremetal-big-a64 test-baremetal-models-a64 \
        test-baremetal-power-a64 test-power-scan-a64 test-baremetal-big-q4k-a64 test-hyperv-a64 \
        test-baremetal-load-a64 test-baremetal-tcp-a64 test-baremetal-sec-a64 test-baremetal-md-a64 \
        test-baremetal-wx-a64 test-baremetal-net-a64 test-baremetal-multi-a64
baremetal-a64: $(BM_EFI)

$(BM_BUILD)/platform/%.o: $(BM_DIR)/platform/%.s $(BM_DIR)/platform/bm.inc $(BM_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) $< -o $@

$(BM_BUILD)/engine/%.o: $(BM_DIR)/engine/%.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) $< -o $@

# the engine's transformer.s with BM_KV: KV caches for the slots asked for, not
# TFB_MAX, since a mapping is committed memory here (the Linux objects stay as they are)
$(BM_BUILD)/engine/transformer.o: $(A64_DIR)/transformer.s $(A64_DIR)/moe.inc $(A64_DIR)/gemma.inc $(A64_DIR)/gptoss.inc $(A64_DIR)/constants.inc $(A64_PSTAMP)
	@mkdir -p $(dir $@)
	$(A64_AS) $(A64_ASFLAGS) --defsym BM_KV=1 $< -o $@

# $(1) = image tag: link platform + engine at address 0 as a PIE, flatten to PE32+
define BM_IMAGE_RULES
$(BM_BUILD)/$(1)/image.elf: $$(BM_PLAT_OBJS) $$(BM_ENG_$(1)) $$(BM_DIR)/platform/link.ld
	@mkdir -p $$(dir $$@)
	$$(A64_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $$(BM_DIR)/platform/link.ld $$(BM_PLAT_OBJS) $$(BM_ENG_$(1)) -o $$@

$(BM_BUILD)/$(1)/BOOTAA64.EFI: $(BM_BUILD)/$(1)/image.elf
	$$(A64_OBJCOPY) -O binary $$< $$@
	truncate -s %4096 $$@
	@ls -l $$@
endef
$(foreach t,asmllm-exact asmllm-fast asmllm-dual echo,$(eval $(call BM_IMAGE_RULES,$(t))))

# The test image of the memory protection: the platform assembled with
# BM_SELFTEST (selftest.s, LLM.CFG selftest=) and the echo engine. Never shipped.
BM_ST_OBJS := $(foreach o,$(BM_PLAT_SRC) selftest,$(BM_BUILD)/platform-st/$(o).o)
$(BM_BUILD)/platform-st/%.o: $(BM_DIR)/platform/%.s $(BM_DIR)/platform/bm.inc $(BM_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) --defsym BM_SELFTEST=1 $< -o $@
$(BM_BUILD)/selftest/image.elf: $(BM_ST_OBJS) $(BM_ENG_echo) $(BM_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(A64_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BM_DIR)/platform/link.ld $(BM_ST_OBJS) $(BM_ENG_echo) -o $@
$(BM_BUILD)/selftest/BOOTAA64.EFI: $(BM_BUILD)/selftest/image.elf
	$(A64_OBJCOPY) -O binary $< $@
	truncate -s %4096 $@

# Disk image: GPT, one FAT32 EFI system partition with the image, LLM.CFG and
# the model as MODEL.BIN (the default model= name).
baremetal-image-a64: $(BM_EFI)
	sh $(BM_DIR)/mkimage.sh $(BM_BUILD)/$(BM_TAG)/disk.img $(BM_EFI) $(BM_CFG) \
		$(if $(filter echo,$(BM_ENGINE)),,"$(MODEL)" MODEL.BIN)

# Serial console on stdio, HTTP on 127.0.0.1:$(BM_PORT). Ctrl-A X leaves QEMU.
baremetal-run-a64: baremetal-image-a64
	$(BM_QEMU) -M virt -cpu max -smp $(BM_SMP) -m $(BM_RAM) -bios $(BM_FW) \
		-drive if=none,file=$(BM_BUILD)/$(BM_TAG)/disk.img,format=raw,id=d0 \
		-device nvme,drive=d0,serial=bm0,bootindex=0 \
		-netdev user,id=n0,hostfwd=tcp:127.0.0.1:$(BM_PORT)-:8080 -device virtio-net-pci,netdev=n0 \
		-nographic

# Console: every model x core count x machine (EL1 GICv2, GICv3, EL2), generated
# bytes equal to the Linux binary's, in the exact and in the fast build.
test-baremetal-console-a64: $(BM_BUILD)/asmllm-exact/BOOTAA64.EFI $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI \
                            $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) console --efi $(BM_BUILD)/asmllm-exact/BOOTAA64.EFI --linux $(A64_EXACT_TARGET) \
		--run "$(A64_RUN)" $(foreach m,$(BM_TEST_MODELS),--model $(m)) --smp $(BM_TEST_SMP) \
		--machine "virt;virt,gic-version=3;virt,virtualization=on"
	$(PYTHON) $(BM_TEST_PY) console --efi $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI --linux $(A64_FAST_TARGET) \
		--run "$(A64_RUN)" $(foreach m,$(BM_TEST_MODELS),--model $(m)) --smp $(BM_TEST_SMP) \
		--machine "virt;virt,gic-version=3;virt,virtualization=on"

# Server: the same requests to the bare-metal machine and to the Go front end
# driving the Linux binary; answers must agree.
test-baremetal-server-a64: $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI $(A64_FAST_TARGET) $(BUILD)/server/server $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) server --efi $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI --linux $(A64_FAST_TARGET) \
		--run "$(A64_RUN)" --model $(firstword $(BM_TEST_MODELS)) --smp $(BM_TEST_SMP) \
		--go-server $(BUILD)/server/server

# The other model formats the engine reads, fast build: Q4_K and Q4_0 weights
# (.asmbin v3 with a layer table) and Qwen3.5 (.asmbin v3), console output
# against the Linux binary; then the HTTP comparison on the Qwen3.5 model,
# whose chat template ids come from the engine.
BM_MORE_MODELS ?= $(WORKER_MODELS)/synth-q1-q4k.asmbin $(WORKER_MODELS)/synth-q2-q40.asmbin \
                  $(GOLDEN_Q35)/models/synth-q1-v3.asmbin
test-baremetal-models-a64: $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI $(A64_FAST_TARGET) $(BUILD)/server/server $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) console --efi $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI --linux $(A64_FAST_TARGET) \
		--run "$(A64_RUN)" $(foreach m,$(BM_MORE_MODELS),--model $(m)) --smp $(BM_TEST_SMP)
	$(PYTHON) $(BM_TEST_PY) server --efi $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI --linux $(A64_FAST_TARGET) \
		--run "$(A64_RUN)" --model $(GOLDEN_Q35)/models/synth-q1-v3.asmbin --smp $(BM_TEST_SMP) \
		--go-server $(BUILD)/server/server

# --- GGUF (aarch64/gguf.s) -----------------------------------------------------
# gen_gguf.py writes small Qwen3-shaped GGUF files (python3 + numpy);
# gguf_test.py requires the engine to print for each the bytes it prints for
# the .asmbin scripts/gguf_to_asmbin.py makes of it (exact build, fast build
# with every kernel), and to refuse the broken ones with their one line.
#   make test-gguf-a64
#   make test-gguf-quant     the script's conversions against the gguf package and export_weights.py
#                            (python3 + numpy only; part of test-gguf-a64)
#   make test-gguf-real-a64 GGUF=x.gguf [GGUF_ASMBIN=export.asmbin]   a real file (slow under emulation)
GGUF_DIR ?= $(BUILD)/gguf
.PHONY: test-gguf-a64 test-gguf-real-a64 test-gguf-quant
$(GGUF_DIR)/gguf.json: $(A64_DIR)/tests/gen_gguf.py $(A64_DIR)/tests/qwen3_chat_template.jinja \
                       $(A64_DIR)/tests/qwen35_chat_template.jinja $(wildcard $(A64_DIR)/tests/qwen3_chat_template_*.jinja) \
                       $(A64_DIR)/tests/smollm2_chat_template.jinja $(A64_DIR)/tests/granite31_chat_template.jinja
	$(PYTHON) $(A64_DIR)/tests/gen_gguf.py --out $(GGUF_DIR)

test-gguf-quant:
	$(PYTHON) $(A64_DIR)/tests/gguf_quant_test.py

test-gguf-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(GGUF_DIR)/gguf.json test-gguf-quant
	$(PYTHON) $(A64_DIR)/tests/gguf_test.py --dir $(GGUF_DIR) --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET)

# --- Mixture of experts (aarch64/moe.inc; GGUF qwen35moe, Qwen3.6-35B-A3B) ---
# gen_moe_gguf.py writes small qwen35moe files (router ties, Q8_0 and Q4_K_M-shaped
# experts, grouped DeltaNet heads, refusals); moe_test.py runs the exact and fast
# builds against scripts/gguf_ref.py, across thread counts and prompt modes.
#   make test-moe-a64
MOE_DIR ?= $(BUILD)/moe
.PHONY: test-moe-a64
$(MOE_DIR)/moe.json: $(A64_DIR)/tests/gen_moe_gguf.py $(A64_DIR)/tests/gen_gguf.py \
                     $(A64_DIR)/tests/qwen36_chat_template.jinja
	$(PYTHON) $(A64_DIR)/tests/gen_moe_gguf.py --out $(MOE_DIR)

test-moe-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(MOE_DIR)/moe.json
	$(PYTHON) $(A64_DIR)/tests/moe_test.py --dir $(MOE_DIR) --run "$(A64_RUN)" \
		--bin $(A64_EXACT_TARGET) --bin $(A64_FAST_TARGET)

# The ARMv8.0 build (A64_PORTABLE=1, built in its own directory) on Q8_0, Q4_0 and Q4_K models,
# .asmbin and GGUF, under a CPU model without dotprod and LSE: nothing ends with SIGILL, and
# the exact build gives the bytes of PORTABLE_REF, the default exact build, run under A64_RUN
# (aarch64/tests/portable_test.py; PORTABLE_REF= leaves that out, as on a CPU without dotprod).
#   make test-portable-a64 [PORTABLE_RUN="qemu-aarch64 -cpu cortex-a72"]
PORTABLE_BUILD  ?= $(BUILD)/portable
PORTABLE_REF    ?= $(A64_EXACT_TARGET)
PORTABLE_RUN    ?= $(if $(strip $(A64_RUN)),qemu-aarch64 -cpu cortex-a72)
PORTABLE_MAKE    = $(MAKE) --no-print-directory A64_PORTABLE=1 Q8_VARIANT=15 BUILD=$(PORTABLE_BUILD) \
                   A64_RUN="$(PORTABLE_RUN)"
.PHONY: test-portable-a64 portable-a64 test-portable-guard-a64
portable-a64:
	$(PORTABLE_MAKE) inference-a64-exact inference-a64-fast

# matmul.s itself refuses the kernels the ARMv8.0 build cannot hold (four rows per pass, run-time
# selection), whichever target asks for them; the one- and two-row variants assemble.
PORTABLE_REFUSED := var/matmul-v16.o var/matmul-v19.o rt/matmul.o tune/r4/matmul.o
test-portable-guard-a64:
	$(PORTABLE_MAKE) -s $(foreach v,1 2 15,$(PORTABLE_BUILD)/a64/var/matmul-v$(v).o)
	@for o in $(PORTABLE_REFUSED); do \
		if $(PORTABLE_MAKE) -s TUNE_NAME=r4 TUNE="Q8T_R=4" $(PORTABLE_BUILD)/a64/$$o > $(PORTABLE_BUILD)/guard.log 2>&1; then \
			echo "FAIL  $$o assembled in an A64_PORTABLE build"; exit 1; fi; \
		grep -q 'Error: A64_PORTABLE: ' $(PORTABLE_BUILD)/guard.log || { cat $(PORTABLE_BUILD)/guard.log; exit 1; }; \
		echo "PASS  $$o refused: $$(grep -o 'A64_PORTABLE: .*' $(PORTABLE_BUILD)/guard.log | head -1)"; \
	done

# The fast ARMv8.0 kernels give the bytes of the same variant's sdot build: the kernel drivers
# on the golden inputs and on random matrices (fast_kernels.py; the portable V1 also equals the
# exact kernel, that is x86; fast_q4_kernels.py: the Q4 kernels of both builds side by side
# under A64_RUN, which runs either, then the portable ones against the portable exact driver
# under PORTABLE_RUN), then the engines on the e2e matrix (same_bytes.py). The sdot build runs under
# A64_RUN, the portable build under PORTABLE_RUN. PORTABLE_E2E filters the cases.
PORTABLE_VARIANTS := 1 2 15
PORTABLE_E2E      ?= $(E2E)
PORTABLE_VDIR     := $(PORTABLE_BUILD)/a64/var
.PHONY: test-portable-fast-a64 test-portable-fast-kernels-a64 test-portable-fast-e2e-a64
test-portable-fast-kernels-a64: $(A64_KT) $(foreach v,$(PORTABLE_VARIANTS),$(A64_VDIR)/kt_a64-v$(v)) $(GOLDEN_DEP)
	$(PORTABLE_MAKE) $(foreach v,$(PORTABLE_VARIANTS),$(PORTABLE_VDIR)/kt_a64-v$(v)) $(PORTABLE_BUILD)/a64/kt_a64
	$(PYTHON) $(FAST_PY) --exact-kt $(A64_KT) --var-dir $(A64_VDIR) --variants "$(PORTABLE_VARIANTS)" \
		--tuned "$(foreach v,$(PORTABLE_VARIANTS),portable-v$(v):$(if $(filter 1,$(v)),1,2):$(PORTABLE_VDIR)/kt_a64-v$(v))" \
		--a64-run "$(A64_RUN)" --tuned-run "$(PORTABLE_RUN)" --golden $(GOLDEN)
	$(PYTHON) $(Q4_PY) --exact-kt $(A64_KT) --kt v2:$(A64_VDIR)/kt_a64-v2 \
		$(foreach v,$(PORTABLE_VARIANTS),--kt portable-v$(v):$(PORTABLE_VDIR)/kt_a64-v$(v)) \
		--a64-run "$(A64_RUN)" --golden $(GOLDEN)
	$(PYTHON) $(Q4_PY) --exact-kt $(PORTABLE_BUILD)/a64/kt_a64 \
		$(foreach v,$(PORTABLE_VARIANTS),--kt portable-v$(v):$(PORTABLE_VDIR)/kt_a64-v$(v)) \
		--a64-run "$(PORTABLE_RUN)" --golden $(GOLDEN)

test-portable-fast-e2e-a64: $(foreach v,$(PORTABLE_VARIANTS),$(A64_VDIR)/asm-llm-v$(v)) $(GOLDEN_E2E_DEP)
	$(PORTABLE_MAKE) $(foreach v,$(PORTABLE_VARIANTS),$(PORTABLE_VDIR)/asm-llm-v$(v))
	@set -e; for v in $(PORTABLE_VARIANTS); do \
		$(PYTHON) $(A64_DIR)/tests/same_bytes.py --a $(A64_VDIR)/asm-llm-v$$v --run "$(A64_RUN)" \
			--b $(PORTABLE_VDIR)/asm-llm-v$$v --run-b "$(PORTABLE_RUN)" --golden $(GOLDEN_E2E) \
			--filter "$(PORTABLE_E2E)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS)); done

test-portable-fast-a64: test-portable-fast-kernels-a64 test-portable-fast-e2e-a64

# The exact ARMv8.0 build against the x86 recordings: every kernel group, the e2e matrix with
# the Q4 models and the Qwen3.5 matrix with its Q4_0 slots (byte-identical, as test-e2e-a64 and
# test-q35-e2e-a64), and test_math against NumPy.
PORTABLE_E2E_EXACT ?=
.PHONY: test-portable-kernels-a64 test-portable-e2e-a64 test-portable-q35-e2e-a64 test-portable-math-a64
test-portable-kernels-a64: $(GOLDEN_DEP)
	$(PORTABLE_MAKE) $(PORTABLE_BUILD)/a64/kt_a64 $(PORTABLE_BUILD)/a64/test_math
	$(PYTHON) $(A64_DIR)/tests/cmp_golden.py --a64 $(PORTABLE_BUILD)/a64/kt_a64 \
		--test-math $(PORTABLE_BUILD)/a64/test_math --a64-run "$(PORTABLE_RUN)" --golden $(GOLDEN)

test-portable-e2e-a64: portable-a64 $(GOLDEN_E2E_DEP)
	$(PYTHON) $(E2E_PY) compare --bin $(PORTABLE_BUILD)/a64/exact/asm-llm --run "$(PORTABLE_RUN)" \
		--golden $(GOLDEN_E2E) --filter '$(PORTABLE_E2E_EXACT)' --timeout $(E2E_TIMEOUT) \
		$(if $(E2E_JOBS),-j $(E2E_JOBS)) $(E2E_FLAGS)

test-portable-q35-e2e-a64: portable-a64 $(GOLDEN_Q35_DEP)
	$(PYTHON) $(E2E_PY) compare --bin $(PORTABLE_BUILD)/a64/exact/asm-llm --run "$(PORTABLE_RUN)" \
		--golden $(GOLDEN_Q35) --filter "$(Q35)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

test-portable-math-a64:
	$(PORTABLE_MAKE) test-math-a64

# The thread pool with LL/SC in place of the LSE instructions: the stress driver's configurations,
# the usable-CPU rule, the worker protocol (the fast ARMv8.0 build).
.PHONY: test-portable-pool-a64
test-portable-pool-a64: $(WORKER_DEP)
	$(PORTABLE_MAKE) test-tp-stress-a64-all
	$(PORTABLE_MAKE) test-cpus-a64 WORKER_MODELS=$(abspath $(WORKER_MODELS))
	$(PORTABLE_MAKE) test-worker-a64 WORKER_MODELS=$(abspath $(WORKER_MODELS))

test-portable-a64: portable-a64 test-portable-guard-a64 $(PORTABLE_REF) $(WORKER_DEP) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(A64_DIR)/tests/portable_test.py --exact $(PORTABLE_BUILD)/a64/exact/asm-llm \
		--fast $(PORTABLE_BUILD)/a64/fast/asm-llm --models $(WORKER_MODELS) --gguf $(GGUF_DIR) \
		$(if $(wildcard $(GOLDEN_Q35)/models/synth-q6-v3-q40.asmbin),--q35-models $(GOLDEN_Q35)/models) \
		$(if $(PORTABLE_REF),--ref-exact $(PORTABLE_REF) --ref-run "$(A64_RUN)") \
		--run "$(PORTABLE_RUN)" --objdump $(A64_PREFIX)objdump

# quality.py (perplexity and per-token agreement with llama.cpp, scripts/quality/) on the generated
# files against the numpy reference; LLAMA_PERPLEXITY=<built llama-perplexity> adds a run with the real one.
.PHONY: test-quality
test-quality: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(GGUF_DIR)/gguf.json
	$(PYTHON) scripts/quality/test_quality.py --dir $(GGUF_DIR) --run "$(A64_RUN)" \
		--fast $(A64_FAST_TARGET) --exact $(A64_EXACT_TARGET) \
		$(if $(LLAMA_PERPLEXITY),--llama-perplexity "$(LLAMA_PERPLEXITY)")

# Llama 3.x, Mistral v0.3, SmolLM2, Qwen2 / Qwen2.5 (Qwen2.5-Coder, DeepSeek-R1-Distill-Qwen),
# Granite 3.x and Phi-4-mini GGUF files: tokenizer, chat template, logits against
# scripts/arch_ref.py (numpy; jinja2 for the template check), a greedy answer. Real files
# only, given by path.
#   make test-arch-a64 ARCH_GGUF="Llama-3.2-1B-Instruct-Q8_0.gguf qwen2.5-0.5b-instruct-q8_0.gguf"
ARCH_GGUF ?=
.PHONY: test-arch-a64 test-arch-tok-a64
test-arch-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET)
	@test -n "$(strip $(ARCH_GGUF))" || { echo "test-arch-a64: give ARCH_GGUF=\"file.gguf ...\""; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/arch_test.py $(foreach f,$(ARCH_GGUF),--gguf $(f)) --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET) $(ARCH_TEST_FLAGS)

# SentencePiece vocabularies (tokenizer.ggml.model llama: Mistral v0.3): small llama files with a
# made-up vocabulary and, with SPM_VOCAB, a real file's (its first megabytes are enough), against
# scripts/arch_ref.py: raw and chat prompt ids, READY, logits, the bytes of a fixed answer, refusals.
#   make test-spm-a64 [SPM_VOCAB=Mistral-7B-Instruct-v0.3-Q8_0.gguf]
SPM_VOCAB ?=
.PHONY: test-spm-a64
test-spm-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET)
	$(PYTHON) $(A64_DIR)/tests/spm_test.py --run "$(A64_RUN)" --bin exact=$(A64_EXACT_TARGET) \
		--bin fast=$(A64_FAST_TARGET) $(if $(SPM_VOCAB),--vocab-from $(SPM_VOCAB)) $(SPM_TEST_FLAGS)

.PHONY: test-spm-x86
test-spm-x86: $(TARGET)
	$(PYTHON) $(A64_DIR)/tests/spm_test.py --run "$(X86_RUN)" --bin x86=$(TARGET) \
		$(if $(SPM_VOCAB),--vocab-from $(SPM_VOCAB)) $(SPM_TEST_FLAGS)

# SmolLM2 and Granite (tokenizer.ggml.pre smollm / refact) without their weights: a small
# random model with a real file's vocabulary, merges, chat template and scales (only the
# file's key / value table is read, so its first megabytes will do), through arch_test.py
# --synth: READY, 100+ tokenizer texts against arch_ref.py and Hugging Face `tokenizers`,
# the chat prompt, logits, two slots.
#   make test-arch-tok-a64 ARCH_TOK="SmolLM2-1.7B-Instruct-Q8_0.gguf granite-3.1-2b-instruct-Q8_0.gguf"
ARCH_TOK     ?=
ARCH_TOK_DIR ?= $(BUILD)/arch-tok
test-arch-tok-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET)
	@test -n "$(strip $(ARCH_TOK))" || { echo "test-arch-tok-a64: give ARCH_TOK=\"file.gguf ...\""; exit 1; }
	@mkdir -p $(ARCH_TOK_DIR)
	$(foreach f,$(ARCH_TOK),$(PYTHON) $(A64_DIR)/tests/gen_gguf.py --out $(ARCH_TOK_DIR) --tokenizer-from $(f) \
		--name $(notdir $(f)).tok.gguf &&) true
	$(PYTHON) $(A64_DIR)/tests/arch_test.py --synth $(foreach f,$(ARCH_TOK),--gguf $(ARCH_TOK_DIR)/$(notdir $(f)).tok.gguf) \
		--run "$(A64_RUN)" --bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET)

# Phi-4-mini's architecture (GGUF phi3) on generated files: READY, logits and greedy tokens
# against scripts/arch_ref.py, chat and raw token ids, refusals (aarch64/tests/phi3_test.py;
# numpy, jinja2 for the template check). PHI3_VOCAB (a Phi-4-mini GGUF file, or its first
# megabytes) adds a small model with the real vocabulary: hand-written, random and
# scripts/eval_texts texts against the reference tokenizer (and Hugging Face tokenizers
# when installed).
#   make test-phi3-a64 [PHI3_VOCAB=microsoft_Phi-4-mini-instruct-Q8_0.gguf]
PHI3_VOCAB ?=
.PHONY: test-phi3-a64
test-phi3-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET)
	$(PYTHON) $(A64_DIR)/tests/phi3_test.py --out $(BUILD)/phi3 --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET) \
		$(if $(PHI3_VOCAB),--vocab-from $(PHI3_VOCAB) $(PRETOK_TEXTS))

# Granite 4.0-H (GGUF granitehybrid: Mamba-2 and attention layers), Granite 4.1 and 4.2
# (granite: the dbrx and granite-docling pre-tokenizers, templates 14 to 16): small generated
# files (aarch64/tests/granite_test.py) against scripts/arch_ref.py: logits after prompts of 5,
# 17 and 40 tokens (Q8_0 and Q4_K / Q5_K / Q6_K matrices, one and two B / C groups), the same
# bytes at 1 and 3 threads, one token at a time and in chunks, and from every exact binary
# given; token ids, chat ids, refusals (experts, RoPE, conv kernel, state size).
#   make test-granite-a64          exact and fast builds (under qemu on x86 hosts)
#   make test-granite-x86          the x86 engine
#   make test-granite-cross        x86-64 host: the x86 engine and the ARM exact and run-time
#                                  builds (exact mode), byte for byte
.PHONY: test-granite-a64 test-granite-x86 test-granite-cross
test-granite-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET)
	$(PYTHON) $(A64_DIR)/tests/granite_test.py --out $(BUILD)/granite --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET)

test-granite-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/granite_test.py --out $(BUILD)/granite-x86 --run "$(X86_RUN)" --bin x86=$(TARGET) \
		--bin "fastx86=$(TARGET) --fast"

test-granite-cross: $(TARGET) $(A64_EXACT_TARGET) $(A64_TARGET) $(A64_FAST_TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ runs the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/granite_test.py --out $(BUILD)/granite-cross --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin rt=$(A64_TARGET) --native x86=$(TARGET) \
		--bin fast=$(A64_FAST_TARGET) --native "fastx86=$(TARGET) --fast"

# Nemotron 3 Nano (GGUF nemotron_h: each layer one Mamba-2, attention or ReLU^2 FFN block;
# nemotron_h_moe: sigmoid-routed experts in the FFN blocks): small generated files
# (aarch64/tests/nemotron_test.py) against scripts/arch_ref.py: logits after prompts of 5, 17
# and 40 tokens (Q5_0 / Q8_0 and Q4_K / Q6_K matrices), the same bytes at 1 and 3 threads, one
# token at a time and in chunks, and from every exact binary given; token ids (tekken, pixtral,
# BOS), chat ids, refusals.
#   make test-nemotron-a64         exact and fast builds (under qemu on x86 hosts)
#   make test-nemotron-x86         the x86 engine
#   make test-nemotron-cross       x86-64 host: the x86 engine and the ARM exact and run-time
#                                  builds (exact mode), byte for byte
.PHONY: test-nemotron-a64 test-nemotron-x86 test-nemotron-cross
test-nemotron-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET)
	$(PYTHON) $(A64_DIR)/tests/nemotron_test.py --out $(BUILD)/nemotron --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET) $(NEMOTRON_TEST_ARGS)

test-nemotron-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/nemotron_test.py --out $(BUILD)/nemotron-x86 --run "$(X86_RUN)" --bin x86=$(TARGET) \
		--bin "fastx86=$(TARGET) --fast" $(NEMOTRON_TEST_ARGS)

test-nemotron-cross: $(TARGET) $(A64_EXACT_TARGET) $(A64_TARGET) $(A64_FAST_TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ runs the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/nemotron_test.py --out $(BUILD)/nemotron-cross --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin rt=$(A64_TARGET) --native x86=$(TARGET) \
		--bin fast=$(A64_FAST_TARGET) --native "fastx86=$(TARGET) --fast" $(NEMOTRON_TEST_ARGS)

# Gemma 4 dense (GGUF gemma4): small generated files (sliding-window and global layers,
# softcapping, a BPE vocabulary with merges; one of Q4_K, Q5_K and Q6_K matrices) against a
# NumPy forward pass of llama.cpp's graph (aarch64/tests/gemma_test.py): token ids, chat ids,
# logits at 24 and 1,100 positions (past the window and one attention chunk), the same bytes at
# 1 and 3 threads and from every binary given, prompts read in chunks against one token at a
# time, refusals (E2B / E4B, 26B-A4B, missing keys).
#   make test-gemma-a64            exact and fast builds (under qemu on x86 hosts)
#   make test-gemma-x86            the x86 engine
#   make test-gemma-cross          x86-64 host: the x86 engine and the ARM exact and run-time
#                                  builds (exact mode), byte for byte
.PHONY: test-gemma-a64 test-gemma-x86 test-gemma-cross
test-gemma-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(A64_TARGET)
	$(PYTHON) $(A64_DIR)/tests/gemma_test.py --out $(BUILD)/gemma --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET) --bin "fastn=$(A64_TARGET) --fast-native"

test-gemma-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/gemma_test.py --out $(BUILD)/gemma-x86 --run "$(X86_RUN)" --bin x86=$(TARGET) \
		--bin "x86avx2=$(TARGET) --kernel avx2" --bin "fastn=$(TARGET) --fast-native"

test-gemma-cross: $(TARGET) $(A64_EXACT_TARGET) $(A64_TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ runs the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/gemma_test.py --out $(BUILD)/gemma-cross --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin rt=$(A64_TARGET) --bin "rtmmla=$(A64_TARGET) --kernel il8mmla" \
		--native x86=$(TARGET) --bin "fastn=$(A64_TARGET) --fast-native" --native "fastnx86=$(TARGET) --fast-native" \
		--native "fastnavx2=$(TARGET) --fast-native --kernel avx2"

# gpt-oss (GGUF gpt-oss): small generated files (MXFP4 experts with top-k routing and the
# clamped SwiGLU, attention sinks, sliding-window and full layers, YaRN RoPE, the harmony
# template and a BPE vocabulary with its special tokens; one file with edge-case MXFP4 scales
# and zero blocks) against a NumPy forward pass of llama.cpp's graph
# (aarch64/tests/gptoss_test.py): token ids, chat ids, logits at 24 and 700 positions, the
# same bytes at 1 and 3 threads and from every binary given, prompts read in chunks against
# one token at a time, refusals.
#   make test-gptoss-a64           exact and fast builds (under qemu on x86 hosts)
#   make test-gptoss-x86           the x86 engine (also with --kernel avx2)
#   make test-gptoss-cross         x86-64 host: the x86 engine and the ARM exact and run-time
#                                  builds (exact mode), byte for byte
.PHONY: test-gptoss-a64 test-gptoss-x86 test-gptoss-cross
test-gptoss-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(A64_TARGET)
	$(PYTHON) $(A64_DIR)/tests/gptoss_test.py --out $(BUILD)/gptoss --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET) --bin "fastn=$(A64_TARGET) --fast-native"

test-gptoss-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/gptoss_test.py --out $(BUILD)/gptoss-x86 --run "$(X86_RUN)" --bin x86=$(TARGET) \
		--bin "x86avx2=$(TARGET) --kernel avx2" --bin "fastn=$(TARGET) --fast-native"

test-gptoss-cross: $(TARGET) $(A64_EXACT_TARGET) $(A64_TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ runs the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/gptoss_test.py --out $(BUILD)/gptoss-cross --run "$(A64_RUN)" \
		--bin exact=$(A64_EXACT_TARGET) --bin rt=$(A64_TARGET) --bin "rtmmla=$(A64_TARGET) --kernel il8mmla" \
		--native x86=$(TARGET) --native "x86avx2=$(TARGET) --kernel avx2" \
		--bin "fastn=$(A64_TARGET) --fast-native" --native "fastnx86=$(TARGET) --fast-native" \
		--native "fastnavx2=$(TARGET) --fast-native --kernel avx2"

test-gguf-real-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET)
	$(PYTHON) $(A64_DIR)/tests/gguf_test.py --real "$(GGUF)" $(if $(GGUF_ASMBIN),--real-asmbin "$(GGUF_ASMBIN)") \
		--run "$(A64_RUN)" --bin exact=$(A64_EXACT_TARGET) --bin fast=$(A64_FAST_TARGET)

# The x86 engines' GGUF loader (shared/gguf.asm, x86-64 hosts): the same generated files, each
# against the .asmbin `scripts/gguf_to_asmbin.py --widen` makes of it (the default build on the
# Qwen3 files, the Qwen3.5 build on the Qwen3.5 ones), and the refusals with the ARM64 engine's
# lines. GGUF_IMAGE=1 (needs gdb) also compares the image the loader builds with that .asmbin.
#   make test-gguf-x86 [GGUF_IMAGE=1] [GGUF_A64=1: Qwen3.5 Q4_K files byte for byte against the ARM64 exact build]
#   make test-gguf-real-x86 GGUF=x.gguf [GGUF_ASMBIN=export.asmbin] [GGUF_IMAGE=1]
# scripts/tie check on the generated files: what it refuses, the chat
# template test and rewrite, and the engine on a rewritten file (same bytes).
.PHONY: test-tie
test-tie: $(TARGET) $(GGUF_DIR)/gguf.json
	$(PYTHON) scripts/test_tie.py --dir $(GGUF_DIR) --bin $(TARGET)

.PHONY: test-gguf-x86 test-gguf-real-x86
$(TARGET)-dbg: $(P1_OBJS)
	$(LD) $(filter-out -s,$(LDFLAGS)) $(P1_OBJS) -o $@
$(Q35_TARGET)-dbg: $(Q35_OBJS)
	$(LD) $(filter-out -s,$(LDFLAGS)) $(Q35_OBJS) -o $@
GGUF_X86_DEP = $(TARGET) $(Q35_TARGET) $(if $(GGUF_IMAGE),$(TARGET)-dbg $(Q35_TARGET)-dbg) \
	$(if $(GGUF_A64),$(A64_EXACT_TARGET))
test-gguf-x86: $(GGUF_X86_DEP) $(GGUF_DIR)/gguf.json
	$(PYTHON) scripts/test_gguf.py --dir $(GGUF_DIR) --bin $(TARGET) --bin35 $(Q35_TARGET) \
		$(if $(GGUF_IMAGE),--image) $(if $(GGUF_A64),--a64 $(A64_EXACT_TARGET) --a64-run "$(A64_RUN)")

# Llama 3.x and Qwen2 / Qwen2.5 GGUF files on the x86 engine (default build): the checks of
# test-arch-a64 (aarch64/tests/arch_test.py against scripts/arch_ref.py), native.
#   make test-arch-x86 ARCH_GGUF="Llama-3.2-1B-Instruct-Q8_0.gguf qwen2.5-0.5b-instruct-q8_0.gguf"
.PHONY: test-arch-x86
test-arch-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	@test -n "$(strip $(ARCH_GGUF))" || { echo "test-arch-x86: give ARCH_GGUF=\"file.gguf ...\""; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/arch_test.py $(foreach f,$(ARCH_GGUF),--gguf $(f)) --run "$(X86_RUN)" \
		--bin x86=$(TARGET) $(ARCH_TEST_FLAGS)

# SmolLM2 and Granite 3.x on the x86 engine (default build): test-arch-tok-a64's generated
# models with each file's tokenizer, native.
#   make test-arch-tok-x86 ARCH_TOK="SmolLM2-1.7B-Instruct-Q8_0.gguf granite-3.1-2b-instruct-Q8_0.gguf"
.PHONY: test-arch-tok-x86
test-arch-tok-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	@test -n "$(strip $(ARCH_TOK))" || { echo "test-arch-tok-x86: give ARCH_TOK=\"file.gguf ...\""; exit 1; }
	@mkdir -p $(ARCH_TOK_DIR)
	$(foreach f,$(ARCH_TOK),$(PYTHON) $(A64_DIR)/tests/gen_gguf.py --out $(ARCH_TOK_DIR) --tokenizer-from $(f) \
		--name $(notdir $(f)).tok.gguf &&) true
	$(PYTHON) $(A64_DIR)/tests/arch_test.py --synth $(foreach f,$(ARCH_TOK),--gguf $(ARCH_TOK_DIR)/$(notdir $(f)).tok.gguf) \
		--run "$(X86_RUN)" --bin x86=$(TARGET)

# Phi-4-mini (GGUF phi3) on the x86 engine (default build): test-phi3-a64's generated files, native.
#   make test-phi3-x86 [PHI3_VOCAB=microsoft_Phi-4-mini-instruct-Q8_0.gguf]
.PHONY: test-phi3-x86
test-phi3-x86: $(TARGET)
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) $(A64_DIR)/tests/phi3_test.py --out $(BUILD)/phi3 --run "$(X86_RUN)" --bin x86=$(TARGET) \
		$(if $(PHI3_VOCAB),--vocab-from $(PHI3_VOCAB) $(PRETOK_TEXTS))

test-gguf-real-x86: $(GGUF_X86_DEP)
	$(PYTHON) scripts/test_gguf.py --real "$(GGUF)" $(if $(GGUF_ASMBIN),--real-asmbin "$(GGUF_ASMBIN)") \
		--bin $(TARGET) --bin35 $(Q35_TARGET) $(if $(GGUF_IMAGE),--image)

# --pretok against the reference tokenizer (Hugging Face `tokenizers`, a Python
# package the test needs; without it the test prints SKIP): the generated GGUF
# files' vocabulary, hand-written cases and scripts/eval_texts, once on a
# Qwen3-shaped file (Qwen3's expression) and once on a Qwen3.5-shaped one
# (Qwen3.5's: combining marks are letters). Defaults and switches of both
# builds on the hand-written cases.
#   make test-pretok-a64 [PRETOK_GGUF=file.gguf] [PRETOK_GGUF35=file.gguf]
#   make test-pretok-a64 PRETOK_GGUF35=small.gguf PRETOK_JSON35=tokenizer.json
#       a real tokenizer.json as the Qwen3.5 reference; small.gguf from
#       gen_gguf.py --tokenizer-from a real Qwen3.5 GGUF (PRETOK_JSON: the same for Qwen3)
PRETOK_GGUF ?= $(GGUF_DIR)/synth-p1.gguf
PRETOK_GGUF35 ?= $(GGUF_DIR)/synth-p35.gguf
PRETOK_TEXTS := --texts $(wildcard scripts/eval_texts/*.txt)
.PHONY: test-pretok-a64
test-pretok-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(A64_DIR)/tests/pretok_test.py --bin $(A64_EXACT_TARGET) --fast $(A64_FAST_TARGET) \
		--gguf $(PRETOK_GGUF) $(if $(PRETOK_JSON),--tokenizer-json $(PRETOK_JSON)) --run "$(A64_RUN)" $(PRETOK_TEXTS)
	$(PYTHON) $(A64_DIR)/tests/pretok_test.py --bin $(A64_EXACT_TARGET) --fast $(A64_FAST_TARGET) \
		--gguf $(PRETOK_GGUF35) $(if $(PRETOK_JSON35),--tokenizer-json $(PRETOK_JSON35)) --run "$(A64_RUN)" $(PRETOK_TEXTS)
	$(PYTHON) $(A64_DIR)/tests/pretok_test.py --bin $(A64_EXACT_TARGET) \
		--gguf $(PRETOK_GGUF35) $(if $(PRETOK_JSON35),--tokenizer-json $(PRETOK_JSON35)) --run "$(A64_RUN)" --asmbin

# The x86 engines' --pretok against the same references, on the .asmbin made of
# the same GGUF files (x86-64 hosts): the default build on the Qwen3 file, the
# Qwen3.5 build on the Qwen3.5 file
.PHONY: test-pretok-x86
test-pretok-x86: $(TARGET) $(Q35_TARGET) $(GGUF_DIR)/gguf.json
	$(PYTHON) $(A64_DIR)/tests/pretok_test.py --bin $(TARGET) --gguf $(PRETOK_GGUF) --asmbin \
		$(if $(PRETOK_JSON),--tokenizer-json $(PRETOK_JSON)) $(PRETOK_TEXTS)
	$(PYTHON) $(A64_DIR)/tests/pretok_test.py --bin $(Q35_TARGET) --gguf $(PRETOK_GGUF35) --asmbin \
		$(if $(PRETOK_JSON35),--tokenizer-json $(PRETOK_JSON35)) $(PRETOK_TEXTS)

# Prompts of more than 8192 bytes: the ids of a piece longer than its room for
# tokens against a BPE in Python on the model's merge table, with and without
# --pretok and with the chat template; prompts of more tokens than the buffer
# (the larger of 8192 and -c) refused (exit status 3). long_ctx.asmbin: a
# context of 8448.
.PHONY: test-long-prompt-x86 test-long-prompt-a64
# TEST_LONG_GGUF="file.gguf ...": real Llama 3.x / Qwen2 GGUF files, their chat templates.
TEST_LONG_GGUF ?=
test-long-prompt-x86: $(TARGET) $(SYNTH_DIR)/models.json
	@test "$(HOST_ARCH)" = x86_64 || { echo "$@ tests the x86 binary: x86_64 host only"; exit 1; }
	$(PYTHON) scripts/test_long_prompt.py --bin $(TARGET) --model $(SYNTH_DIR)/long_ctx.asmbin --run "$(X86_RUN)" \
		$(foreach f,$(TEST_LONG_GGUF),--gguf $(f))
test-long-prompt-a64: $(A64_TARGET) $(SYNTH_DIR)/models.json
	$(PYTHON) scripts/test_long_prompt.py --bin $(A64_TARGET) --model $(SYNTH_DIR)/long_ctx.asmbin --run "$(A64_RUN)" \
		$(foreach f,$(TEST_LONG_GGUF),--gguf $(f))

# Command-line errors (missing value, unknown option, unexpected argument:
# exit status 1 with the usage text) and -h / --help (usage on stdout, exit
# status 0), the same on both engines
.PHONY: test-cli-x86 test-cli-a64
test-cli-x86: $(TARGET)
	ASMLLM_RUN="$(X86_RUN)" $(PYTHON) scripts/test_inference_cli.py $(TARGET)
test-cli-a64: $(A64_TARGET)
	ASMLLM_RUN="$(A64_RUN)" $(PYTHON) scripts/test_inference_cli.py $(A64_TARGET)

# The load step: models streamed into the layouts of forced kernels, files the
# engine refuses, and a case the load step leaves to the engine.
BM_LOAD_MODELS ?= $(WORKER_MODELS)/synth-s1-v2.asmbin $(WORKER_MODELS)/synth-q1-q4k.asmbin \
                  $(WORKER_MODELS)/synth-q0-q40e.asmbin $(GOLDEN_Q35)/models/synth-q1-v3.asmbin \
                  $(GGUF_DIR)/synth-g1.gguf $(GGUF_DIR)/synth-g4-mix.gguf
test-baremetal-load-a64: $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI $(A64_FAST_TARGET) $(GGUF_DIR)/gguf.json $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) load --efi $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI --linux $(A64_FAST_TARGET) \
		--run "$(A64_RUN)" $(foreach m,$(BM_LOAD_MODELS),--model $(m)) --smp 2

# The default (both-mode) image: each mode picked by engine= in LLM.CFG gives the
# Linux binary's bytes with the same flag (released images: engine=--fast).
test-baremetal-dual-a64: $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(A64_DUAL_TARGET) $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) load --efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --linux $(A64_DUAL_TARGET) \
		--run "$(A64_RUN)" $(foreach m,$(BM_TEST_MODELS),--model $(m)) --smp 2 \
		--engine-opts=--fast --engine-opts=--exact --engine-opts=--fast-prompt \
		"--engine-opts=--fast --kernel il16sdot --q4-kernel q4il"

test-baremetal-echo-a64: $(BM_BUILD)/echo/BOOTAA64.EFI
	$(PYTHON) $(BM_TEST_PY) echo --efi $(BM_BUILD)/echo/BOOTAA64.EFI --smp $(BM_TEST_SMP)

# TCP against a peer driven by hand (tests/tcp_test.py): lost and repeated
# segments, port scans, abandoned handshakes, port reuse, resets, bursts
# and, with the real engine at work on an answer, connections opened meanwhile
test-baremetal-tcp-a64: $(BM_BUILD)/echo/BOOTAA64.EFI $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI $(WORKER_DEP)
	$(PYTHON) $(BM_DIR)/tests/tcp_test.py --efi $(BM_BUILD)/echo/BOOTAA64.EFI
	$(PYTHON) $(BM_DIR)/tests/tcp_test.py --efi $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI \
		--model $(firstword $(BM_TEST_MODELS)) busy

# The image against a hostile peer on the same wire (tests/sec_test.py):
# malformed frames, segments, requests and JSON bodies, and a seeded fuzz
# pass of BM_SEC_SECONDS; the image must report no fault and keep answering
BM_SEC_SECONDS ?= 20
BM_SEC_SEED    ?= 1
test-baremetal-sec-a64: $(BM_BUILD)/echo/BOOTAA64.EFI
	$(PYTHON) $(BM_DIR)/tests/sec_test.py --efi $(BM_BUILD)/echo/BOOTAA64.EFI \
		--seconds $(BM_SEC_SECONDS) --seed $(BM_SEC_SEED)

# Memory protection: writes to code and constants and execution of data, heap
# and stack fault; a stack overflow stops at its guard page (EL1 and EL2)
test-baremetal-wx-a64: $(BM_BUILD)/selftest/BOOTAA64.EFI
	$(PYTHON) $(BM_DIR)/tests/wx_test.py --efi $(BM_BUILD)/selftest/BOOTAA64.EFI \
		--machine "virt;virt,virtualization=on"

# Keyed numbers and what the stack accepts from the wire (tests/net_test.py):
# SipHash-2-4 against the reference vectors, ISNs with RNDR and with the
# fallback secret, SYN cookies under a flood, DHCP and ARP from a hostile neighbour
test-baremetal-net-a64: $(BM_BUILD)/echo/BOOTAA64.EFI $(BM_BUILD)/selftest/BOOTAA64.EFI
	$(PYTHON) $(BM_DIR)/tests/net_test.py --efi $(BM_BUILD)/echo/BOOTAA64.EFI \
		--selftest-efi $(BM_BUILD)/selftest/BOOTAA64.EFI

# More than one request at a time (tests/multi_test.py), the shipped image (exact
# mode): requests in the engine's slots against the same requests alone, streamed
# or not; health during a long generation; queue= and its 503; clients that leave;
# a Q4_K model (one slot); slow and stalled readers (echo engine)
test-baremetal-multi-a64: $(BM_BUILD)/echo/BOOTAA64.EFI $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI $(WORKER_DEP)
	$(PYTHON) $(BM_DIR)/tests/multi_test.py --efi $(BM_BUILD)/echo/BOOTAA64.EFI \
		--model-efi $(BM_BUILD)/asmllm-dual/BOOTAA64.EFI --model $(firstword $(BM_TEST_MODELS)) \
		--model1 $(WORKER_MODELS)/synth-q1-q4k.asmbin

# The bearer token from the instance metadata service (tests/md_test.py): a
# stand-in for each cloud's service on the host, reached through QEMU's user
# network; user data with and without TIE_TOKEN, token= of LLM.CFG as fallback,
# no answer, a silent service, no ARP answer, oversized and malformed answers
test-baremetal-md-a64: $(BM_BUILD)/echo/BOOTAA64.EFI
	$(PYTHON) $(BM_DIR)/tests/md_test.py --efi $(BM_BUILD)/echo/BOOTAA64.EFI

# the stop request (power button over QMP, HTTP route) on the GED and PL061 machines
test-baremetal-power-a64: $(BM_BUILD)/echo/BOOTAA64.EFI $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI $(WORKER_DEP) test-power-scan-a64
	$(PYTHON) $(BM_TEST_PY) power --efi $(BM_BUILD)/echo/BOOTAA64.EFI \
		--model-efi $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI --model $(firstword $(BM_TEST_MODELS))

# ENA driver against a device model (tests/ena_mock.s), no hardware: admin
# commands, descriptors and ring arithmetic checked against the reference layouts.
$(BM_BUILD)/ena_mock.o: $(BM_DIR)/tests/ena_mock.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) $< -o $@

$(BM_BUILD)/ena_mock: $(BM_BUILD)/ena_mock.o $(BM_BUILD)/platform/ena.o $(BM_BUILD)/platform/util.o
	$(A64_LD) -static $^ -o $@

test-ena-a64: $(BM_BUILD)/ena_mock
	$(PYTHON) $(BM_DIR)/tests/ena_test.py --bin $(BM_BUILD)/ena_mock --run "$(A64_RUN)"

# power.s's scan of the ACPI tables on tables built by the test (QEMU's and an
# AWS Graviton's layout), as a Linux program
$(BM_BUILD)/power_scan.o: $(BM_DIR)/tests/power_scan.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) -march=armv8.2-a+lse -I$(BM_DIR)/platform $< -o $@
$(BM_BUILD)/power_scan: $(BM_BUILD)/power_scan.o $(BM_BUILD)/platform/power.o $(BM_BUILD)/platform/util.o
	$(A64_LD) -static $^ -o $@
test-power-scan-a64: $(BM_BUILD)/power_scan
	$(PYTHON) $(BM_DIR)/tests/power_test.py --bin $(BM_BUILD)/power_scan --run "$(A64_RUN)"

# VMBus, netvsc and the shutdown channel against a model of the Hyper-V host
# (tests/hv_mock.s + hv_test.py), no Hyper-V: hypercalls, channel messages,
# ring buffers, NVSP and RNDIS checked against the reference layouts.
$(BM_BUILD)/hv_mock.o: $(BM_DIR)/tests/hv_mock.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) $< -o $@

$(BM_BUILD)/hv_mock: $(BM_BUILD)/hv_mock.o $(BM_BUILD)/platform/vmbus.o $(BM_BUILD)/platform/netvsc.o \
                     $(BM_BUILD)/platform/hv_ic.o $(BM_BUILD)/platform/power.o $(BM_BUILD)/platform/util.o
	$(A64_LD) -static $^ -o $@

test-hyperv-a64: $(BM_BUILD)/hv_mock
	$(PYTHON) $(BM_DIR)/tests/hv_test.py --bin $(BM_BUILD)/hv_mock --run "$(A64_RUN)"

# gVNIC driver against a device model (tests/gvnic_mock.s), no hardware: probe
# (PCI, MSI-X), admin commands, both queue formats with either addressing,
# checked against the reference layouts.
$(BM_BUILD)/gvnic_mock.o: $(BM_DIR)/tests/gvnic_mock.s $(BM_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(A64_AS) $(BM_ASFLAGS) $< -o $@

$(BM_BUILD)/gvnic_mock: $(BM_BUILD)/gvnic_mock.o $(BM_BUILD)/platform/gvnic.o $(BM_BUILD)/platform/util.o
	$(A64_LD) -static $^ -o $@

test-gvnic-a64: $(BM_BUILD)/gvnic_mock
	$(PYTHON) $(BM_DIR)/tests/gvnic_test.py --bin $(BM_BUILD)/gvnic_mock --run "$(A64_RUN)"

# A synthetic model with the shape and size of Qwen3-0.6B (644 MB): FAT32 image,
# UEFI load and memory at the real scale, output equal to the Linux binary's.
$(BUILD)/bm-big/q06.asmbin: $(BM_DIR)/tests/big_model.py $(SYNTH_PY)
	@mkdir -p $(dir $@)
	$(PYTHON) $(BM_DIR)/tests/big_model.py $@

test-baremetal-big-a64: $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI $(A64_FAST_TARGET) $(BUILD)/bm-big/q06.asmbin
	$(PYTHON) $(BM_TEST_PY) console --efi $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI --linux $(A64_FAST_TARGET) \
		--run "$(A64_RUN)" --model $(BUILD)/bm-big/q06.asmbin --smp 2 --mem 3G --timeout 600 --prompts 1

# The same shape with Q4_K projections (424 MB), as the exporter writes for --quant q4_k
$(BUILD)/bm-big/q06-q4k.asmbin: $(BM_DIR)/tests/big_model.py $(SYNTH_PY)
	@mkdir -p $(dir $@)
	$(PYTHON) $(BM_DIR)/tests/big_model.py $@ q4k

test-baremetal-big-q4k-a64: $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI $(A64_FAST_TARGET) $(BUILD)/bm-big/q06-q4k.asmbin
	$(PYTHON) $(BM_TEST_PY) console --efi $(BM_BUILD)/asmllm-fast/BOOTAA64.EFI --linux $(A64_FAST_TARGET) \
		--run "$(A64_RUN)" --model $(BUILD)/bm-big/q06-q4k.asmbin --smp 2 --mem 3G --timeout 600 --prompts 1

test-baremetal-a64: test-ena-a64 test-gvnic-a64 test-hyperv-a64 test-baremetal-console-a64 test-baremetal-server-a64 test-baremetal-models-a64 \
                    test-baremetal-echo-a64 test-baremetal-tcp-a64 test-baremetal-power-a64 test-baremetal-load-a64 \
                    test-baremetal-sec-a64 test-baremetal-md-a64 test-baremetal-wx-a64 test-baremetal-net-a64 \
                    test-baremetal-multi-a64

# --- 10. Bare-metal UEFI image, x86-64 (x86/baremetal/, docs/BAREMETAL-X86.md) ----------
# The x86 counterpart of section 9: BOOTX64.EFI, nasm objects linked at address 0 as a PIE
# and flattened to PE32+. Builds on either host (on aarch64: X86_LD=x86_64-linux-gnu-ld).
# Phases 1 to 5: platform (UEFI entry and exit, page tables, console, ACPI, cores, clock),
# PCI, virtio-net, ARP / IPv4 / ICMP / DHCP, TCP, HTTP and the chat API, the power button
# and the metadata token; the model-free engine (build/x86/bm/echo) and the asm-llm
# engine as a guest (build/x86/bm/asmllm).
#
#   make baremetal-x86 [BMX_ENGINE=asmllm]   -> build/x86/bm/echo/BOOTX64.EFI (or .../asmllm/)
#   make baremetal-image-x86 [BMX_CFG=file] [BMX_ENGINE=asmllm MODEL=x.asmbin] -> .../disk.img (GPT + ESP)
#   make baremetal-run-x86 [BM_SMP=4 BM_RAM=2G]   boot it under QEMU (q35, OVMF), serial on stdio
#   make test-baremetal-boot-x86             QEMU boots checked against the serial console
#   make test-baremetal-echo-x86             HTTP server and chat API with the echo engine
#   make test-baremetal-tcp-x86              TCP against a peer that loses and repeats segments
#   make test-baremetal-sec-x86              malformed frames and requests, slow clients, a fuzz pass
#   make test-baremetal-console-x86          the asm-llm engine's console bytes against build/asm-llm
#   make test-baremetal-server-x86           its HTTP answers against the Go front end + build/asm-llm
#   make test-baremetal-models-x86           Q4_K and Q4_0 models, console bytes
#   make test-baremetal-power-x86            the stop request: power button over QMP, HTTP routes
#   make test-baremetal-md-x86               TIE_TOKEN from stand-in metadata services
#   make test-baremetal-wx-x86               W^X and guard pages: deliberate faults (test image)
#   make test-baremetal-net-x86              SipHash, ISNs, SYN cookies, DHCP and ARP checks
#   make test-baremetal-multi-x86            requests at once in the engine's slots, queue, slow readers
BMX_DIR      := x86/baremetal
BMX_BUILD    := $(BUILD)/x86/bm
BMX_ENGINE   ?= echo
BMX_PLAT_SRC := efi cfg util acpi console kernel mmu clock smp boot main pci nic ena ena_mmio virtio_net hv_call vmbus netvsc hv_ic net tcp http api metadata power siphash
BMX_PLAT_OBJS := $(foreach o,$(BMX_PLAT_SRC),$(BMX_BUILD)/platform/$(o).o)
BMX_ENG_echo := $(BMX_BUILD)/engine/echo.o
BMX_ENG_asmllm := $(BMX_BUILD)/engine/linux_abi.o $(BMX_BUILD)/engine/asmllm.o $(P1_OBJS)
BMX_EFI      := $(BMX_BUILD)/$(BMX_ENGINE)/BOOTX64.EFI
BMX_NASM     := $(NASM) -f elf64 -I$(BMX_DIR)/platform/
X86_LD       ?= $(if $(filter x86_64,$(HOST_ARCH)),ld,x86_64-linux-gnu-ld)
# how to run the x86-64 Linux test programs (an emulator on another host)
BMX_MOCK_RUN ?= $(if $(filter x86_64,$(HOST_ARCH)),,qemu-x86_64)
X86_OBJCOPY  ?= $(if $(filter x86_64,$(HOST_ARCH)),objcopy,x86_64-linux-gnu-objcopy)
BMX_CFG      ?= $(BMX_DIR)/llm.cfg
BMX_QEMU     ?= qemu-system-x86_64
BMX_FW       ?= $(firstword $(wildcard /usr/share/OVMF/OVMF_CODE_4M.fd /usr/share/OVMF/OVMF_CODE.fd \
                    /usr/share/ovmf/OVMF.fd /usr/share/edk2/x64/OVMF_CODE.fd /usr/share/edk2/ovmf/OVMF_CODE.fd))
BMX_TEST_PY  := $(BMX_DIR)/tests/boot_test.py

.PHONY: baremetal-x86 baremetal-image-x86 baremetal-run-x86 test-baremetal-boot-x86 \
        test-baremetal-echo-x86 test-baremetal-tcp-x86 test-baremetal-sec-x86 \
        test-baremetal-console-x86 test-baremetal-server-x86 test-baremetal-models-x86 \
        test-baremetal-power-x86 test-baremetal-md-x86 test-ena-x86 test-baremetal-wx-x86 test-baremetal-net-x86 \
        test-baremetal-multi-x86
baremetal-x86: $(BMX_EFI)

$(BMX_BUILD)/platform/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@

$(BMX_BUILD)/engine/%.o: $(BMX_DIR)/engine/%.asm $(BMX_DIR)/platform/bm.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@

# $(1) = image tag: link platform + engine at address 0 as a PIE, flatten to PE32+
define BMX_IMAGE_RULES
$(BMX_BUILD)/$(1)/image.elf: $$(BMX_PLAT_OBJS) $$(BMX_ENG_$(1)) $$(BMX_DIR)/platform/link.ld
	@mkdir -p $$(dir $$@)
	$$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $$(BMX_DIR)/platform/link.ld $$(BMX_PLAT_OBJS) $$(BMX_ENG_$(1)) -o $$@

$(BMX_BUILD)/$(1)/BOOTX64.EFI: $(BMX_BUILD)/$(1)/image.elf
	$$(X86_OBJCOPY) -O binary $$< $$@
	truncate -s %4096 $$@
	@ls -l $$@
endef
$(foreach t,echo asmllm,$(eval $(call BMX_IMAGE_RULES,$(t))))

# The test image of the memory protection: the platform assembled with
# BM_SELFTEST (selftest.asm, LLM.CFG selftest=) and the echo engine. Never shipped.
BMX_ST_OBJS := $(foreach o,$(BMX_PLAT_SRC) selftest,$(BMX_BUILD)/platform-st/$(o).o)
$(BMX_BUILD)/platform-st/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_SELFTEST $< -o $@
$(BMX_BUILD)/selftest/image.elf: $(BMX_ST_OBJS) $(BMX_ENG_echo) $(BMX_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BMX_DIR)/platform/link.ld $(BMX_ST_OBJS) $(BMX_ENG_echo) -o $@
$(BMX_BUILD)/selftest/BOOTX64.EFI: $(BMX_BUILD)/selftest/image.elf
	$(X86_OBJCOPY) -O binary $< $@
	truncate -s %4096 $@

# The Azure confidential VM probe: the platform assembled with BM_CVMPROBE
# (cvmprobe.asm) and the echo engine. Never shipped.
#   make baremetal-image-x86-probe [BMX_CFG=file] -> $(BMX_BUILD)/probe/disk.img
BMX_PR_OBJS := $(foreach o,$(BMX_PLAT_SRC) cvmprobe,$(BMX_BUILD)/platform-probe/$(o).o)
$(BMX_BUILD)/platform-probe/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_CVMPROBE $< -o $@
$(BMX_BUILD)/probe/image.elf: $(BMX_PR_OBJS) $(BMX_ENG_echo) $(BMX_DIR)/platform/link.ld
	@mkdir -p $(dir $@)
	$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $(BMX_DIR)/platform/link.ld $(BMX_PR_OBJS) $(BMX_ENG_echo) -o $@
$(BMX_BUILD)/probe/BOOTX64.EFI: $(BMX_BUILD)/probe/image.elf
	$(X86_OBJCOPY) -O binary $< $@
	truncate -s %4096 $@
.PHONY: baremetal-image-x86-probe
baremetal-image-x86-probe: $(BMX_BUILD)/probe/BOOTX64.EFI
	BOOT_NAME=BOOTX64.EFI sh $(BM_DIR)/mkimage.sh $(BMX_BUILD)/probe/disk.img $< $(BMX_CFG)

# The Azure confidential VM image: the platform assembled with BM_CVM (cvm.asm:
# VMBus through the GHCB page and host-visible memory under an SEV-SNP
# paravisor; attest.asm: measured boot into PCR 15 and GET /v1/attestation
# through the vTPM). Release images are built without it.
#   [LICENSES_DIR=dir] make baremetal-image-x86-cvm [BMX_ENGINE=echo|asmllm] [BMX_CFG=file] [MODEL=file]
#     -> $(BMX_BUILD)/cvm-$(BMX_ENGINE)/disk.img (LICENSES_DIR/BUILD.JSON: the measured manifest)
BMX_CVM_OBJS := $(foreach o,$(BMX_PLAT_SRC) cvm attest,$(BMX_BUILD)/platform-cvm/$(o).o)
$(BMX_BUILD)/platform-cvm/%.o: $(BMX_DIR)/platform/%.asm $(BMX_DIR)/platform/bm.inc $(BMX_DIR)/platform/hv.inc
	@mkdir -p $(dir $@)
	$(BMX_NASM) -DBM_CVM $< -o $@
define BMX_CVM_RULES
$(BMX_BUILD)/cvm-$(1)/image.elf: $$(BMX_CVM_OBJS) $$(BMX_ENG_$(1)) $$(BMX_DIR)/platform/link.ld
	@mkdir -p $$(dir $$@)
	$$(X86_LD) -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
		-T $$(BMX_DIR)/platform/link.ld $$(BMX_CVM_OBJS) $$(BMX_ENG_$(1)) -o $$@
$(BMX_BUILD)/cvm-$(1)/BOOTX64.EFI: $(BMX_BUILD)/cvm-$(1)/image.elf
	$$(X86_OBJCOPY) -O binary $$< $$@
	truncate -s %4096 $$@
endef
$(foreach t,echo asmllm,$(eval $(call BMX_CVM_RULES,$(t))))
.PHONY: baremetal-image-x86-cvm
baremetal-image-x86-cvm: $(BMX_BUILD)/cvm-$(BMX_ENGINE)/BOOTX64.EFI
	BOOT_NAME=BOOTX64.EFI sh $(BM_DIR)/mkimage.sh $(BMX_BUILD)/cvm-$(BMX_ENGINE)/disk.img $< $(BMX_CFG) \
		$(if $(filter echo,$(BMX_ENGINE)),,"$(MODEL)" MODEL.BIN)

baremetal-image-x86: $(BMX_EFI)
	BOOT_NAME=BOOTX64.EFI sh $(BM_DIR)/mkimage.sh $(BMX_BUILD)/$(BMX_ENGINE)/disk.img $(BMX_EFI) $(BMX_CFG) \
		$(if $(filter echo,$(BMX_ENGINE)),,"$(MODEL)" MODEL.BIN)

# Serial console on stdio. Ctrl-A X leaves QEMU. The firmware's variable store is a
# copy beside the image (OVMF_VARS of the same directory as the code).
baremetal-run-x86: baremetal-image-x86
	cp $(dir $(BMX_FW))$(subst CODE,VARS,$(notdir $(BMX_FW))) $(BMX_BUILD)/$(BMX_ENGINE)/vars.fd
	$(BMX_QEMU) -M q35 -cpu max -smp $(BM_SMP) -m $(BM_RAM) \
		-drive if=pflash,format=raw,readonly=on,file=$(BMX_FW) \
		-drive if=pflash,format=raw,file=$(BMX_BUILD)/$(BMX_ENGINE)/vars.fd \
		-drive if=none,file=$(BMX_BUILD)/$(BMX_ENGINE)/disk.img,format=raw,id=d0 \
		-device nvme,drive=d0,serial=bm0,bootindex=0 -nic none -nographic

# Boots under QEMU (TCG), serial log checked: banner, ACPI, exit from boot services,
# console, clock, cores started (1, 2, 4; xAPIC and x2APIC), page tables, the pool,
# the echo engine's answer, power-off; DHCP under user networking; ARP and ping from a
# peer on a socket network.
test-baremetal-boot-x86: $(BMX_BUILD)/echo/BOOTX64.EFI
	$(PYTHON) $(BMX_TEST_PY) --efi $(BMX_BUILD)/echo/BOOTX64.EFI --fw $(BMX_FW) \
		--mkimage $(BM_DIR)/mkimage.sh --qemu "$(BMX_QEMU)"

# The ARM image's HTTP, TCP and hostile-peer rigs (aarch64/baremetal/tests) with
# --arch x86: q35, OVMF in pflash, the echo engine
BMX_TEST_ARGS = --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --efi $(BMX_BUILD)/echo/BOOTX64.EFI
test-baremetal-echo-x86: $(BMX_BUILD)/echo/BOOTX64.EFI
	$(PYTHON) $(BM_TEST_PY) echo $(BMX_TEST_ARGS) --smp $(BM_TEST_SMP)

test-baremetal-tcp-x86: $(BMX_BUILD)/echo/BOOTX64.EFI
	$(PYTHON) $(BM_DIR)/tests/tcp_test.py $(BMX_TEST_ARGS)

test-baremetal-sec-x86: $(BMX_BUILD)/echo/BOOTX64.EFI
	$(PYTHON) $(BM_DIR)/tests/sec_test.py $(BMX_TEST_ARGS) \
		--seconds $(BM_SEC_SECONDS) --seed $(BM_SEC_SEED)

# The real engine (build/x86/bm/asmllm) against the Linux binary build/asm-llm:
# console bytes for every model x core count, and the HTTP answers against the
# Go front end driving the same binary
BMX_TEST_ENG = --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" --efi $(BMX_BUILD)/asmllm/BOOTX64.EFI \
               --linux $(TARGET) --run "$(X86_RUN)"
test-baremetal-console-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) console $(BMX_TEST_ENG) $(foreach m,$(BM_TEST_MODELS),--model $(m)) \
		--smp $(BM_TEST_SMP)

# The three modes through engine= in LLM.CFG: each gives the Linux binary's bytes
# with the same flag. Under TCG (no AVX-512 in QEMU's CPU model) the fast modes run on
# the AVX2 kernels; BMX_QEMU="qemu-system-x86_64 -accel kvm" on a host with AVX-512 VNNI
# runs them on the VNNI ones.
test-baremetal-modes-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) console $(BMX_TEST_ENG) $(foreach m,$(BM_TEST_MODELS),--model $(m)) \
		--smp $(BM_TEST_SMP) --prompts 2 --engine-opts=--exact --engine-opts=--fast --engine-opts=--fast-prompt

test-baremetal-server-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(BUILD)/server/server $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) server $(BMX_TEST_ENG) --model $(firstword $(BM_TEST_MODELS)) \
		--smp $(BM_TEST_SMP) --go-server $(BUILD)/server/server

# The stop request: QEMU's system_powerdown (q35's ACPI fixed power button) and the
# HTTP routes, idle, mid-answer of the real engine, at the console prompt
test-baremetal-power-x86: $(BMX_BUILD)/echo/BOOTX64.EFI $(BMX_BUILD)/asmllm/BOOTX64.EFI $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) power $(BMX_TEST_ARGS) --model-efi $(BMX_BUILD)/asmllm/BOOTX64.EFI \
		--model $(firstword $(BM_TEST_MODELS))

# Memory protection: writes to code and constants and execution of data, heap
# and stack fault; a stack overflow stops at its guard page
test-baremetal-wx-x86: $(BMX_BUILD)/selftest/BOOTX64.EFI
	$(PYTHON) $(BM_DIR)/tests/wx_test.py --arch x86 --fw $(BMX_FW) --qemu "$(BMX_QEMU)" \
		--efi $(BMX_BUILD)/selftest/BOOTX64.EFI

# Keyed numbers and what the stack accepts from the wire, as on ARM
test-baremetal-net-x86: $(BMX_BUILD)/echo/BOOTX64.EFI $(BMX_BUILD)/selftest/BOOTX64.EFI
	$(PYTHON) $(BM_DIR)/tests/net_test.py $(BMX_TEST_ARGS) --selftest-efi $(BMX_BUILD)/selftest/BOOTX64.EFI

# More than one request at a time (tests/multi_test.py, as on ARM); fewer tokens
# per request and a looser bound on a health check: one engine step of the x86
# engine under TCG can take a second. Its timing cases need answers that outlast
# the clients' start; under KVM this small model answers in milliseconds, so CI
# runs it under TCG
BMX_MULTI_ARGS ?= --n 8 --n-health 40 --n-queue 24 --health-max 5
test-baremetal-multi-x86: $(BMX_BUILD)/echo/BOOTX64.EFI $(BMX_BUILD)/asmllm/BOOTX64.EFI $(WORKER_DEP)
	$(PYTHON) $(BM_DIR)/tests/multi_test.py $(BMX_TEST_ARGS) --model-efi $(BMX_BUILD)/asmllm/BOOTX64.EFI \
		--model $(firstword $(BM_TEST_MODELS)) --model1 $(WORKER_MODELS)/synth-q1-q4k.asmbin $(BMX_MULTI_ARGS)

# The bearer token from a stand-in AWS, Azure and Google metadata service on the host
test-baremetal-md-x86: $(BMX_BUILD)/echo/BOOTX64.EFI
	$(PYTHON) $(BM_DIR)/tests/md_test.py $(BMX_TEST_ARGS)

# ENA driver against a device model (x86/baremetal/tests/ena_mock.asm, a
# Linux program), no hardware: the ARM driver's checks (ena_test.py)
$(BMX_BUILD)/ena_mock.o: $(BMX_DIR)/tests/ena_mock.asm
	@mkdir -p $(dir $@)
	$(BMX_NASM) $< -o $@
$(BMX_BUILD)/ena_mock: $(BMX_BUILD)/ena_mock.o $(BMX_BUILD)/platform/ena.o $(BMX_BUILD)/platform/util.o
	$(X86_LD) -static $^ -o $@
test-ena-x86: $(BMX_BUILD)/ena_mock
	$(PYTHON) $(BM_DIR)/tests/ena_test.py --bin $(BMX_BUILD)/ena_mock --run "$(BMX_MOCK_RUN)"

# Q4_K and Q4_0 weights (.asmbin v3 with a layer table), console bytes against the
# Linux binary (Qwen3.5 needs the engine's QWEN35 build: not in this image). The Q4
# kernels run at about 4 s per token under TCG, hence the long timeout per boot.
BMX_MORE_MODELS ?= $(WORKER_MODELS)/synth-q1-q4k.asmbin $(WORKER_MODELS)/synth-q2-q40.asmbin
test-baremetal-models-x86: $(BMX_BUILD)/asmllm/BOOTX64.EFI $(TARGET) $(WORKER_DEP)
	$(PYTHON) $(BM_TEST_PY) console $(BMX_TEST_ENG) $(foreach m,$(BMX_MORE_MODELS),--model $(m)) \
		--smp $(BM_TEST_SMP) --timeout 1200
