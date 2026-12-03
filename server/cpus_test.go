package main

import (
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"testing/fstest"
)

func cgFS(files map[string]string) fstest.MapFS {
	m := fstest.MapFS{}
	for k, v := range files {
		m[k] = &fstest.MapFile{Data: []byte(v)}
	}
	return m
}

func TestCgroupCPULimit(t *testing.T) {
	const q, p = "cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us"
	for _, c := range []struct {
		name  string
		files map[string]string
		want  int
	}{
		{"missing", nil, 0},
		{"v2-max", map[string]string{"cpu.max": "max 100000\n"}, 0},
		{"v2-whole", map[string]string{"cpu.max": "200000 100000\n"}, 2},
		{"v2-one", map[string]string{"cpu.max": "100000 100000\n"}, 1},
		{"v2-frac", map[string]string{"cpu.max": "150000 100000\n"}, 2},
		{"v2-small", map[string]string{"cpu.max": "1000 100000\n"}, 1},
		{"v2-frac-big", map[string]string{"cpu.max": "1250000 100000\n"}, 13},
		{"v2-period", map[string]string{"cpu.max": "50000 25000\n"}, 2},
		{"v2-garbage", map[string]string{"cpu.max": "x 100000\n"}, 0},
		{"v2-nospace", map[string]string{"cpu.max": "150000\n"}, 0},
		{"v2-zero-quota", map[string]string{"cpu.max": "0 100000\n"}, 0},
		{"v2-zero-period", map[string]string{"cpu.max": "100000 0\n"}, 0},
		{"v2-empty", map[string]string{"cpu.max": ""}, 0},
		{"v2-20-digits", map[string]string{"cpu.max": "10000000000000000000 100000\n"}, 0},
		{"v1-unlimited", map[string]string{q: "-1\n", p: "100000\n"}, 0},
		{"v1-whole", map[string]string{q: "300000\n", p: "100000\n"}, 3},
		{"v1-frac", map[string]string{q: "250000\n", p: "100000\n"}, 3},
		{"v1-no-period", map[string]string{q: "300000\n"}, 0},
		{"v1-no-quota", map[string]string{p: "100000\n"}, 0},
		{"v1-zero-period", map[string]string{q: "300000\n", p: "0\n"}, 0},
		{"both-v1-smaller", map[string]string{"cpu.max": "400000 100000\n", q: "100000\n", p: "100000\n"}, 1},
		{"both-v2-smaller", map[string]string{"cpu.max": "150000 100000\n", q: "900000\n", p: "100000\n"}, 2},
		{"v2-max-v1", map[string]string{"cpu.max": "max 100000\n", q: "200000\n", p: "100000\n"}, 2},
	} {
		if got := cgroupCPULimit(cgFS(c.files), "0::/\n"); got != c.want {
			t.Errorf("%s: limit %d, want %d", c.name, got, c.want)
		}
	}
}

func TestUsableCPUs(t *testing.T) {
	quota := cgFS(map[string]string{"cpu.max": "250000 100000\n"}) // 3 CPUs
	none := cgFS(nil)
	for _, c := range []struct {
		root     fstest.MapFS
		affinity int
		want     int
	}{
		{none, 8, 8},
		{quota, 8, 3},
		{quota, 2, 2},
		{quota, 0, 3},
		{none, 0, 32},
		{none, 128, 128}, // engineArgv clamps to 64
	} {
		if got := usableCPUs(c.root, "", c.affinity); got != c.want {
			t.Errorf("usableCPUs(affinity %d) = %d, want %d", c.affinity, got, c.want)
		}
	}
}

// A real directory as the root, as the server reads /sys/fs/cgroup.
func TestUsableCPUsDir(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "cpu"), 0o755); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(dir, "cpu", "cpu.cfs_quota_us"), []byte("150000\n"), 0o644)
	os.WriteFile(filepath.Join(dir, "cpu", "cpu.cfs_period_us"), []byte("100000\n"), 0o644)
	if got := usableCPUs(os.DirFS(dir), "", 16); got != 2 {
		t.Fatalf("got %d, want 2", got)
	}
	if got := usableCPUs(os.DirFS(filepath.Join(dir, "absent")), "", 16); got != 16 {
		t.Fatalf("missing root: got %d, want 16", got)
	}
}

// The /proc/self/cgroup walk: the process's own cgroup and each parent.
func TestCgroupCPULimitWalk(t *testing.T) {
	for _, c := range []struct {
		name  string
		files map[string]string
		proc  string
		want  int
	}{
		{"v2-leaf", map[string]string{"a/b/cpu.max": "300000 100000\n"}, "0::/a/b\n", 3},
		{"v2-parent-only", map[string]string{"a/cpu.max": "200000 100000\n", "a/b/cpu.max": "max 100000\n"}, "0::/a/b\n", 2},
		{"v2-deep-min", map[string]string{"a/cpu.max": "500000 100000\n", "a/b/cpu.max": "250000 100000\n",
			"a/b/c/d/cpu.max": "400000 100000\n"}, "0::/a/b/c/d\n", 3},
		{"v2-root-and-leaf", map[string]string{"cpu.max": "100000 100000\n", "a/cpu.max": "400000 100000\n"}, "0::/a\n", 1},
		{"v2-missing-dirs", map[string]string{"cpu.max": "max 100000\n"}, "0::/no/such/dir\n", 0},
		{"v2-unrelated", map[string]string{"x/cpu.max": "100000 100000\n"}, "0::/a/b\n", 0},
		{"v1-cpu", map[string]string{"cpu/s/t/cpu.cfs_quota_us": "200000\n", "cpu/s/t/cpu.cfs_period_us": "100000\n"},
			"5:cpuacct:/q\n4:cpu:/s/t\n0::/\n", 2},
		{"v1-cpu-cpuacct-parent", map[string]string{"cpu,cpuacct/s/cpu.cfs_quota_us": "150000\n",
			"cpu,cpuacct/s/cpu.cfs_period_us": "100000\n", "cpu,cpuacct/s/t/cpu.cfs_quota_us": "-1\n",
			"cpu,cpuacct/s/t/cpu.cfs_period_us": "100000\n"}, "12:pids:/s/t\n3:cpu,cpuacct:/s/t\n", 2},
		{"v1-mount-root-cpuacct", map[string]string{"cpu,cpuacct/cpu.cfs_quota_us": "100000\n",
			"cpu,cpuacct/cpu.cfs_period_us": "100000\n"}, "", 1},
		{"v1-cpuacct-only", map[string]string{"cpu/s/cpu.cfs_quota_us": "100000\n", "cpu/s/cpu.cfs_period_us": "100000\n"},
			"3:cpuacct:/s\n", 0},
		{"v1-no-period", map[string]string{"cpu/s/cpu.cfs_quota_us": "100000\n"}, "4:cpu:/s\n", 0},
		{"v1-and-v2", map[string]string{"cpu/s/cpu.cfs_quota_us": "400000\n", "cpu/s/cpu.cfs_period_us": "100000\n",
			"u/cpu.max": "300000 100000\n"}, "4:cpu,cpuacct:/s\n0::/u\n", 3},
		{"no-proc", map[string]string{"a/cpu.max": "100000 100000\n"}, "", 0},
		{"proc-garbage", map[string]string{"a/cpu.max": "100000 100000\n"}, "nonsense\n0:a\n1::rel/a\n", 0},
		{"proc-no-newline", map[string]string{"a/cpu.max": "100000 100000\n"}, "0::/a", 1},
		{"first-v2-wins", map[string]string{"a/cpu.max": "100000 100000\n", "b/cpu.max": "300000 100000\n"}, "0::/b\n0::/a\n", 3},
		{"trailing-slash", map[string]string{"a/cpu.max": "200000 100000\n"}, "0::/a/b/\n", 2},
	} {
		if got := cgroupCPULimit(cgFS(c.files), c.proc); got != c.want {
			t.Errorf("%s: limit %d, want %d", c.name, got, c.want)
		}
	}
	if got := usableCPUs(cgFS(map[string]string{"a/b/cpu.max": "300000 100000\n"}), "0::/a/b\n", 16); got != 3 {
		t.Errorf("usableCPUs with a nested quota: %d, want 3", got)
	}
}

// A real directory tree and proc file, as the server reads them.
func TestCgroupWalkDir(t *testing.T) {
	dir := t.TempDir()
	scope := filepath.Join(dir, "system.slice", "run-u1.scope")
	if err := os.MkdirAll(scope, 0o755); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(dir, "cpu.max"), []byte("max 100000\n"), 0o644)
	os.WriteFile(filepath.Join(scope, "cpu.max"), []byte("400000 100000\n"), 0o644)
	proc := filepath.Join(dir, "proc-cgroup")
	os.WriteFile(proc, []byte("0::/system.slice/run-u1.scope\n"), 0o644)
	if got := usableCPUs(os.DirFS(dir), readProcCgroup(proc), 64); got != 4 {
		t.Fatalf("got %d, want 4", got)
	}
	if got := readProcCgroup(filepath.Join(dir, "absent")); got != "" {
		t.Fatalf("missing proc file: %q", got)
	}
}

func TestEngineArgvThreads(t *testing.T) {
	old, oldLess := cpuCount, lessOne
	defer func() { cpuCount, lessOne = old, oldLess }()
	c := Config{EnginePath: "/asm-llm", ModelPath: "/m", CtxLen: 2048}
	for _, n := range []struct {
		cpus int
		less bool
		want int
	}{{3, false, 3}, {2, false, 2}, {33, false, 32}, {64, false, 32}, {96, false, 32}, {1, false, 1},
		{16, true, 15}, {4, true, 3}, {2, true, 1}, {1, true, 1}, {34, true, 32}} {
		cpuCount = func() int { return n.cpus }
		lessOne = func() bool { return n.less }
		if a := strings.Join(engineArgv(c), " "); !strings.Contains(a, " -t "+strconv.Itoa(n.want)+" --worker") {
			t.Errorf("cpus %d less %v: argv %q", n.cpus, n.less, a)
		}
	}
	cpuCount = func() int { return 3 }
	c.Threads = 16
	if a := strings.Join(engineArgv(c), " "); !strings.Contains(a, " -t 16 --worker") {
		t.Errorf("THREADS=16: argv %q", a)
	}
	// the default path really consults the quota files of this host
	if got := old(); got < 1 || got > max(runtime.NumCPU(), 1) {
		t.Errorf("cpuCount() = %d, NumCPU %d", got, runtime.NumCPU())
	}
}

func TestPhysicalCores(t *testing.T) {
	sys := fstest.MapFS{}
	for c := range 16 { // 8 cores, two hardware threads each (cpuN and cpuN+8)
		sys["cpu"+strconv.Itoa(c)+"/topology/physical_package_id"] = &fstest.MapFile{Data: []byte("0\n")}
		sys["cpu"+strconv.Itoa(c)+"/topology/core_id"] = &fstest.MapFile{Data: []byte(strconv.Itoa(c%8) + "\n")}
	}
	all := make([]int, 16)
	for i := range all {
		all[i] = i
	}
	for _, c := range []struct {
		cpus []int
		want int
	}{{all, 8}, {all[:8], 8}, {[]int{0, 8}, 1}, {[]int{0, 1}, 2}, {nil, 0}, {[]int{16}, 0}} {
		if got := physicalCores(sys, c.cpus); got != c.want {
			t.Errorf("physicalCores(%v) = %d, want %d", c.cpus, got, c.want)
		}
	}
}
