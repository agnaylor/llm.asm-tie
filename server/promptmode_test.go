package main

import (
	"encoding/binary"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const (
	spr  = "processor\t: 0\nvendor_id\t: GenuineIntel\nflags\t\t: fpu sse2 avx2 avx512f avx512dq avx512bw avx512vl avx512_vnni amx_bf16 amx_tile amx_int8\n\nprocessor\t: 1\nflags\t\t: fpu\n"
	zen4 = "processor\t: 0\nvendor_id\t: AuthenticAMD\nflags\t\t: fpu sse2 avx2 avx512f avx512dq avx512bw avx512vl avx512_vnni\n"
	icx  = "processor\t: 0\nvendor_id\t: GenuineIntel\nflags\t\t: fpu sse2 avx2 avx512f avx512dq avx512bw avx512vl avx512_vnni\n"
	nova = "processor\t: 0\nflags\t\t: fpu amx_int8 amx_tile avx2 fma f16c\n" // AMX without AVX-512: the AVX2 fast kernels
	zen3 = "processor\t: 0\nvendor_id\t: AuthenticAMD\nflags\t\t: fpu sse2 avx2 fma f16c\n"
	hsw  = "processor\t: 0\nvendor_id\t: GenuineIntel\nflags\t\t: fpu sse2 avx avx2 fma f16c\n"
	nof  = "processor\t: 0\nvendor_id\t: GenuineIntel\nflags\t\t: fpu sse2 avx avx2\n" // no FMA, F16C
)

func TestChoosePromptMode(t *testing.T) {
	for _, tc := range []struct {
		name, args, run, goarch, cpuinfo string
		exact                            bool
		wantArgs, wantMode, wantWhy      string
	}{
		{"spr", "", "", "amd64", spr, false, "--fast-prompt", "fast-prompt", "AMX-INT8"},
		{"spr keeps other args", "--kernel vnni", "", "amd64", spr, false, "--kernel vnni --fast-prompt", "fast-prompt", "AMX-INT8"},
		{"spr TIE_EXACT", "", "", "amd64", spr, true, "", "exact", "TIE_EXACT"},
		{"spr --exact", "--exact", "", "amd64", spr, false, "--exact", "exact", "ENGINE_ARGS"},
		{"spr --fast", "--fast", "", "amd64", spr, false, "--fast", "fast", "ENGINE_ARGS"},
		{"spr --fast-prompt given", "--fast-prompt", "", "amd64", spr, true, "--fast-prompt", "fast-prompt", "ENGINE_ARGS"},
		{"spr --kernel avx2", "--kernel avx2", "", "amd64", spr, false, "--kernel avx2", "exact", "ENGINE_ARGS"},
		{"spr under a runner", "", "qemu-x86_64", "amd64", spr, false, "", "exact", "ENGINE_RUN set"},
		{"zen4", "", "", "amd64", zen4, false, "--fast-native", "fast-native", "AMD AVX-512 VNNI"},
		{"zen4 keeps other args", "-c 4096", "", "amd64", zen4, false, "-c 4096 --fast-native", "fast-native", "AMD AVX-512 VNNI"},
		{"zen4 --fast-prompt", "--fast-prompt", "", "amd64", zen4, false, "--fast-prompt", "fast-prompt", "ENGINE_ARGS"},
		{"spr --fast-native", "--fast-native", "", "amd64", spr, false, "--fast-native", "fast-native", "ENGINE_ARGS"},
		{"arm64 --fast-native", "--fast-native", "", "arm64", "", false, "--fast-native", "fast-native", "ENGINE_ARGS"},
		{"zen4 TIE_EXACT", "", "", "amd64", zen4, true, "", "exact", "TIE_EXACT"},
		{"zen4 --exact", "--exact", "", "amd64", zen4, false, "--exact", "exact", "ENGINE_ARGS"},
		{"zen3", "", "", "amd64", zen3, false, "--fast-native", "fast-native", "AVX2, no AVX-512 VNNI"},
		{"zen3 TIE_EXACT", "", "", "amd64", zen3, true, "", "exact", "TIE_EXACT"},
		{"zen3 --kernel avx2", "--kernel avx2", "", "amd64", zen3, false, "--kernel avx2", "exact", "ENGINE_ARGS"},
		{"haswell", "", "", "amd64", hsw, false, "--fast-native", "fast-native", "AVX2, no AVX-512 VNNI"},
		{"avx2 without fma", "", "", "amd64", nof, false, "", "exact", "no fast mode measured on this CPU"},
		{"ice lake", "", "", "amd64", icx, false, "", "exact", "no fast mode measured on this CPU"},
		{"amx without avx-512", "", "", "amd64", nova, false, "--fast-native", "fast-native", "AVX2, no AVX-512 VNNI"},
		{"no cpuinfo", "", "", "amd64", "", false, "", "exact", "no fast mode measured on this CPU"},
		{"arm64", "", "", "arm64", "", false, "--fast", "fast", "arm64"},
		{"arm64 keeps other args", "-c 4096", "", "arm64", "", false, "-c 4096 --fast", "fast", "arm64"},
		{"arm64 TIE_EXACT", "", "", "arm64", "", true, "", "exact", "TIE_EXACT"},
		{"arm64 --exact", "--exact", "", "arm64", "", false, "--exact", "exact", "ENGINE_ARGS"},
		{"arm64 --fast-prompt", "--fast-prompt", "", "arm64", "", false, "--fast-prompt", "fast-prompt", "ENGINE_ARGS"},
		{"arm64 under a runner", "", "qemu-aarch64", "arm64", "", false, "", "exact", "ENGINE_RUN set"},
		{"riscv64", "", "", "riscv64", "", false, "", "exact", "not x86-64 or arm64"},
	} {
		c := Config{EngineArgs: tc.args, EngineRun: tc.run, Exact: tc.exact}
		args, mode, why := choosePromptMode(c, tc.goarch, tc.cpuinfo)
		if args != tc.wantArgs || mode != tc.wantMode || why != tc.wantWhy {
			t.Errorf("%s: got %q %q %q, want %q %q %q", tc.name, args, mode, why, tc.wantArgs, tc.wantMode, tc.wantWhy)
		}
	}
}

func TestExactFlagAndEnv(t *testing.T) {
	t.Setenv("TIE_EXACT", "1")
	c, _, err := parseConfig(nil, io.Discard)
	if err != nil || !c.Exact {
		t.Fatalf("TIE_EXACT=1: exact %v err %v", c.Exact, err)
	}
	t.Setenv("TIE_EXACT", "0")
	if c, _, err = parseConfig(nil, io.Discard); err != nil || c.Exact {
		t.Fatalf("TIE_EXACT=0: exact %v err %v", c.Exact, err)
	}
	if c, _, err = parseConfig([]string{"-exact"}, io.Discard); err != nil || !c.Exact {
		t.Fatalf("-exact: exact %v err %v", c.Exact, err)
	}
}

func TestPromptModeMetric(t *testing.T) {
	m := NewMetrics()
	m.InFlight, m.QueueDepth = func() int { return 0 }, func() int { return 0 }
	m.EngineUp, m.Restarts = func() bool { return true }, func() uint64 { return 0 }
	var b strings.Builder
	m.Write(&b)
	if strings.Contains(b.String(), "asmllm_prompt_mode") {
		t.Fatal("prompt mode shown without one")
	}
	m.PromptMode = "fast-prompt"
	b.Reset()
	m.Write(&b)
	if !strings.Contains(b.String(), "asmllm_prompt_mode{mode=\"fast-prompt\"} 1\n") {
		t.Fatalf("no prompt mode line:\n%s", b.String())
	}
}

func writeAsmbin(t *testing.T, version uint32, stride uint64) string {
	t.Helper()
	h := make([]byte, 256)
	copy(h, "ASML")
	binary.LittleEndian.PutUint32(h[4:], version)
	binary.LittleEndian.PutUint64(h[88:], stride)
	p := filepath.Join(t.TempDir(), "m.asmbin")
	if err := os.WriteFile(p, h, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestPromptModeQwen35(t *testing.T) {
	q35 := writeAsmbin(t, 3, 0)      // Qwen3.5 layout (Kev too)
	q3 := writeAsmbin(t, 2, 1<<20)   // Qwen3 Q8_0
	q3q4 := writeAsmbin(t, 3, 1<<20) // Qwen3 with Q4 weights: version 3, uniform stride
	for _, tc := range []struct {
		path, mode, why string
	}{
		{q35, "exact", "Qwen3.5 model"},
		{q3, "fast-prompt", "AMX-INT8"},
		{q3q4, "fast-prompt", "AMX-INT8"},
		{filepath.Join(t.TempDir(), "missing"), "fast-prompt", "AMX-INT8"},
	} {
		_, mode, why := choosePromptMode(Config{ModelPath: tc.path}, "amd64", spr)
		if mode != tc.mode || why != tc.why {
			t.Errorf("%s: got %q %q, want %q %q", tc.path, mode, why, tc.mode, tc.why)
		}
		if tc.why == "AMX-INT8" {
			tc.mode, tc.why = "fast-native", "AMD AVX-512 VNNI"
		}
		if _, mode, why := choosePromptMode(Config{ModelPath: tc.path}, "amd64", zen4); mode != tc.mode || why != tc.why {
			t.Errorf("zen4 %s: got %q %q, want %q %q", tc.path, mode, why, tc.mode, tc.why)
		}
	}
	// a user's --fast-prompt still wins on Qwen3.5
	if _, mode, _ := choosePromptMode(Config{ModelPath: q35, EngineArgs: "--fast-prompt"}, "amd64", spr); mode != "fast-prompt" {
		t.Errorf("ENGINE_ARGS --fast-prompt on Qwen3.5: %q", mode)
	}
}
