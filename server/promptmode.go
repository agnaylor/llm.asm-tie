package main

import (
	"encoding/binary"
	"io"
	"os"
	"strings"
)

// Prompt reading mode on x86. The engine's default is exact: the bytes of the
// x86 recordings. On Intel CPUs with AMX-INT8 (Sapphire Rapids and later)
// --fast-prompt reads prompts with the fast 8-bit kernels and generates with
// the exact ones; prompts read about twice as fast, and the output can differ
// slightly from exact mode. The server turns it on by itself on such CPUs
// unless the operator chose a mode: TIE_EXACT=1 (-exact), or a mode flag in
// ENGINE_ARGS (--exact, --fast, --fast-prompt, or --kernel avx2, which the
// fast kernels cannot use).

// cpuFlags is the flags line of the first CPU in /proc/cpuinfo, "" if unknown.
func cpuFlags(cpuinfo string) map[string]bool {
	for _, line := range strings.Split(cpuinfo, "\n") {
		k, v, ok := strings.Cut(line, ":")
		if ok && strings.TrimSpace(k) == "flags" {
			m := map[string]bool{}
			for _, f := range strings.Fields(v) {
				m[f] = true
			}
			return m
		}
	}
	return nil
}

// fastPromptCPU: what the engine's --fast-prompt needs (AVX-512 F, DQ, BW,
// VL and VNNI) plus AMX-INT8, without which the fast path is slower than
// exact (AMD Zen 4 and Intel before Sapphire Rapids).
func fastPromptCPU(flags map[string]bool) bool {
	for _, f := range []string{"amx_int8", "amx_tile", "avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512_vnni"} {
		if !flags[f] {
			return false
		}
	}
	return true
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
	if goarch != "amd64" {
		return c.EngineArgs, "exact", "not x86-64"
	}
	if c.EngineRun != "" {
		return c.EngineArgs, "exact", "ENGINE_RUN set"
	}
	if !fastPromptCPU(cpuFlags(cpuinfo)) {
		return c.EngineArgs, "exact", "no AMX-INT8"
	}
	if qwen35Model(c.ModelPath) {
		return c.EngineArgs, "exact", "Qwen3.5 model"
	}
	return strings.TrimSpace(c.EngineArgs + " --fast-prompt"), "fast-prompt", "AMX-INT8"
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
