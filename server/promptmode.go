package main

import (
	"encoding/binary"
	"io"
	"os"
	"strings"
)

// Engine mode. Both engines take the same flags with the same meaning:
// --exact (their default: the same bytes on every machine and thread count),
// --fast (the fast 8-bit kernels throughout), --fast-prompt (fast while
// reading a prompt, exact while generating) and --fast-native (--fast-prompt,
// and generating reads a GGUF file's Q6_K matrices, and q|k|v groups whose v
// is Q6_K, as the file's rows: fewer bytes per token, more memory). The
// server picks the mode that was measured faster on the CPU, unless the
// operator chose one: TIE_EXACT=1 (-exact), or a mode flag in ENGINE_ARGS
// (--exact, --fast, --fast-prompt, --fast-native, or --kernel avx2 alone,
// which keeps the engine's default, exact).
//   arm64: --fast (Graviton: the fast kernels read and generate faster)
//   x86-64, Intel CPUs with AMX-INT8 (Sapphire Rapids and later):
//          --fast-prompt, prompts 1.3 to 2.9 times as fast (the fast kernels
//          generate no faster there)
//   x86-64, AMD CPUs with AVX-512 VNNI (Zen 4 and later): --fast-native,
//          the prompts of --fast-prompt and faster generating (EPYC 9R14)
//   x86-64 without AVX-512 VNNI (AVX2, FMA and F16C: Zen 3 and earlier,
//          Haswell to Skylake): --fast-native, the AVX2 fast kernels,
//          prompts 1.6 to 1.7 times as fast (EPYC 7763)
//   Intel with AVX-512 VNNI but no AMX (not measured): exact

// cpuField is the value of the first "name : value" line in /proc/cpuinfo,
// "" if there is none.
func cpuField(cpuinfo, name string) string {
	for _, line := range strings.Split(cpuinfo, "\n") {
		k, v, ok := strings.Cut(line, ":")
		if ok && strings.TrimSpace(k) == name {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

// cpuFlags is the flags line of the first CPU in /proc/cpuinfo, nil if unknown.
func cpuFlags(cpuinfo string) map[string]bool {
	v := cpuField(cpuinfo, "flags")
	if v == "" {
		return nil
	}
	m := map[string]bool{}
	for _, f := range strings.Fields(v) {
		m[f] = true
	}
	return m
}

const (
	amdVNNI = "AMD AVX-512 VNNI"
	avx2CPU = "AVX2, no AVX-512 VNNI"
)

// fastPromptCPU says why a fast mode pays on this CPU, "" if none does.
// On AMD with AVX-512 VNNI and on AVX2 CPUs the server starts the engine with
// --fast-native (its prompts are those of --fast-prompt).
// The engine's AVX-512 fast kernels need AVX-512 F, DQ, BW, VL and VNNI; a
// CPU without them runs the AVX2 fast kernels (AVX2, FMA, F16C).
func fastPromptCPU(cpuinfo string) string {
	flags := cpuFlags(cpuinfo)
	for _, f := range []string{"avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512_vnni"} {
		if !flags[f] {
			if flags["avx2"] && flags["fma"] && flags["f16c"] {
				return avx2CPU
			}
			return ""
		}
	}
	if flags["amx_int8"] && flags["amx_tile"] {
		return "AMX-INT8"
	}
	if cpuField(cpuinfo, "vendor_id") == "AuthenticAMD" {
		return amdVNNI
	}
	return ""
}

// userMode is the mode named in ENGINE_ARGS, "" if none.
func userMode(engineArgs string) string {
	f := strings.Fields(engineArgs)
	mode := ""
	for i, a := range f {
		switch a {
		case "--exact":
			mode = "exact"
		case "--fast":
			mode = "fast"
		case "--fast-prompt":
			mode = "fast-prompt"
		case "--fast-native":
			mode = "fast-native"
		case "--kernel":
			if i+1 < len(f) && f[i+1] == "avx2" && mode == "" {
				mode = "exact"
			}
		}
	}
	return mode
}

// choosePromptMode returns the engine arguments to use, the mode and why.
// goarch is runtime.GOARCH, cpuinfo the text of /proc/cpuinfo.
func choosePromptMode(c Config, goarch, cpuinfo string) (args, mode, why string) {
	if m := userMode(c.EngineArgs); m != "" {
		return c.EngineArgs, m, "ENGINE_ARGS"
	}
	if c.Exact {
		return c.EngineArgs, "exact", "TIE_EXACT"
	}
	if c.EngineRun != "" {
		return c.EngineArgs, "exact", "ENGINE_RUN set"
	}
	if goarch == "arm64" {
		return strings.TrimSpace(c.EngineArgs + " --fast"), "fast", "arm64"
	}
	if goarch != "amd64" {
		return c.EngineArgs, "exact", "not x86-64 or arm64"
	}
	cpu := fastPromptCPU(cpuinfo)
	if cpu == "" {
		return c.EngineArgs, "exact", "no fast mode measured on this CPU"
	}
	if qwen35Model(c.ModelPath) {
		return c.EngineArgs, "exact", "Qwen3.5 model"
	}
	if cpu == amdVNNI || cpu == avx2CPU {
		return strings.TrimSpace(c.EngineArgs + " --fast-native"), "fast-native", cpu
	}
	return strings.TrimSpace(c.EngineArgs + " --fast-prompt"), "fast-prompt", cpu
}

func readCPUInfo() string {
	b, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		return ""
	}
	return string(b)
}

func envTrue(name string) bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(name))) {
	case "1", "true", "yes", "on":
		return true
	}
	return false
}

// qwen35Model: a Qwen3.5 model (Kev included). The x86 Qwen3.5 engine reads
// a prompt one token at a time, so --fast-prompt gains nothing there (c7i,
// Qwen3.5-2B, 1,520-token prompt: 48.4 against 48.5 tok/s) and would only
// change the output. An .asmbin of
// the Qwen3.5 layout is version 3 with layer_stride (offset 88) 0; a GGUF
// file says general.architecture qwen35.
func qwen35Model(path string) bool {
	if path == "" {
		return false
	}
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	var h [96]byte
	_, err = io.ReadFull(f, h[:])
	f.Close()
	if err != nil {
		return false
	}
	le := binary.LittleEndian
	switch string(h[:4]) {
	case "ASML":
		return le.Uint32(h[4:]) == 3 && le.Uint64(h[88:]) == 0
	case "GGUF":
		arch, _ := ggufArch(path)
		return arch == "qwen35"
	}
	return false
}
