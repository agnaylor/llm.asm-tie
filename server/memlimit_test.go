package main

import (
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"testing"
)

func TestHeapLimit(t *testing.T) {
	dir := t.TempDir()
	write := func(name, s string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	v2, max, v1, unl := write("v2", "8589934592\n"), write("max", "max\n"), write("v1", "4294967296\n"), write("unl", "9223372036854771712\n")
	for _, c := range []struct {
		files []string
		want  int64
	}{
		{[]string{v2}, 8 << 30},
		{[]string{filepath.Join(dir, "none"), v1}, 4 << 30},
		{[]string{max, v1}, 0}, // v2 present without a limit: none
		{[]string{unl}, 0},
		{nil, 0},
	} {
		if got := cgroupMemLimit(c.files); got != c.want {
			t.Errorf("%v: %d, want %d", c.files, got, c.want)
		}
	}
	old := debug.SetMemoryLimit(-1)
	defer debug.SetMemoryLimit(old)
	t.Setenv("GOMEMLIMIT", "")
	os.Unsetenv("GOMEMLIMIT")
	if got := heapLimit([]string{v2}); got != 2<<30 || debug.SetMemoryLimit(-1) != 2<<30 {
		t.Errorf("heap limit %d, want %d", got, 2<<30)
	}
	debug.SetMemoryLimit(math.MaxInt64)
	t.Setenv("GOMEMLIMIT", "1GiB")
	if got := heapLimit([]string{v2}); got != 0 {
		t.Errorf("with GOMEMLIMIT set: %d, want 0", got)
	}
}
