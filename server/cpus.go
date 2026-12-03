package main

import (
	"io"
	"io/fs"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
)

// cgroupRoot is the cgroup mount; procCgroup names the process's cgroups.
const (
	cgroupRoot = "/sys/fs/cgroup"
	procCgroup = "/proc/self/cgroup"
)

// cpuCount returns the CPU count used for -t when THREADS is 0 (a variable so
// tests can replace it).
var cpuCount = func() int {
	return usableCPUs(os.DirFS(cgroupRoot), readProcCgroup(procCgroup), runtime.NumCPU())
}

// usableCPUs is the engines' usable-CPU count U (aarch64/threads.s
// tp_usable_cpus; shared/threads.asm tp_init): min(CPUs in the affinity mask, cgroup CPU quota), at least
// 1. affinity is runtime.NumCPU(), which on Linux counts the affinity mask;
// 0 = unknown (the engines then use 1, this returns the quota or 32). proc is
// the text of /proc/self/cgroup ("" = unknown).
func usableCPUs(root fs.FS, proc string, affinity int) int {
	n := affinity
	if lim := cgroupCPULimit(root, proc); lim > 0 && (n <= 0 || lim < n) {
		n = lim
	}
	if n <= 0 {
		n = 32
	}
	return n
}

// lessOne reports whether the automatic count leaves one CPU free: when the
// cgroup CPU quota is below the affinity mask's CPU count (it sets U), or
// when the mask's CPUs include SMT siblings (x86 only; aarch64/threads.s
// tp_default_threads, shared/threads.asm tp_auto_threads). A variable so
// tests can replace it.
var lessOne = func() bool {
	if lim := cgroupCPULimit(os.DirFS(cgroupRoot), readProcCgroup(procCgroup)); lim > 0 && lim < runtime.NumCPU() {
		return true
	}
	if runtime.GOARCH != "amd64" {
		return false
	}
	cpus := affinityCPUs()
	c := physicalCores(os.DirFS(sysfsCPU), cpus)
	return c > 0 && c < len(cpus)
}

// sysfsCPU holds cpuN/topology/{physical_package_id,core_id}.
const sysfsCPU = "/sys/devices/system/cpu"

// physicalCores counts the distinct physical_package_id / core_id pairs of
// cpus under sys (shared/threads.asm tp_cores), 0 if cpus is empty or a file
// cannot be read.
func physicalCores(sys fs.FS, cpus []int) int {
	seen := map[[2]int]bool{}
	for _, c := range cpus {
		var key [2]int
		for i, f := range []string{"physical_package_id", "core_id"} {
			b, err := fs.ReadFile(sys, "cpu"+strconv.Itoa(c)+"/topology/"+f)
			if err != nil {
				return 0
			}
			n, err := strconv.Atoi(strings.TrimSpace(string(b)))
			if err != nil {
				return 0
			}
			key[i] = n
		}
		seen[key] = true
	}
	return len(seen)
}

// defaultThreads is the engines' automatic -t for u usable CPUs: one thread
// per CPU, at most 32, one less (at least 1) when less (lessOne).
func defaultThreads(u int, less bool) int {
	if less {
		u--
	}
	return min(32, max(1, u))
}

// readProcCgroup returns at most the first 4095 bytes of the file (what the
// engines read), "" if it cannot be read.
func readProcCgroup(name string) string {
	f, err := os.Open(name)
	if err != nil {
		return ""
	}
	defer f.Close()
	b := make([]byte, 4095)
	n, _ := io.ReadFull(f, b)
	return string(b[:n])
}

// cgroupPaths returns the v2 path ("0::<path>") and the v1 path of the line
// whose controller list holds "cpu" from /proc/self/cgroup text; "" = none.
// Paths must start with '/'; the first match of each kind wins.
func cgroupPaths(proc string) (v2, v1 string) {
	if i := strings.IndexByte(proc, 0); i >= 0 {
		proc = proc[:i]
	}
	for _, line := range strings.Split(proc, "\n") {
		f := strings.SplitN(line, ":", 3)
		if len(f) < 3 || !strings.HasPrefix(f[2], "/") {
			continue
		}
		if f[1] == "" {
			if v2 == "" {
				v2 = f[2]
			}
		} else if v1 == "" && slices.Contains(strings.Split(f[1], ","), "cpu") {
			v1 = f[2]
		}
	}
	return v2, v1
}

// cgroupDirs returns path and each parent directory, without the leading
// '/' (fs.FS names), stopping before the root.
func cgroupDirs(path string) []string {
	var out []string
	for n := len(path); n > 1; {
		out = append(out, path[1:n])
		n = max(strings.LastIndexByte(path[:n], '/'), 0)
	}
	return out
}

// cgroupCPULimit reads the CPU quota under root (the cgroup mount):
// cpu.max (v2: "max <period>" = no limit, "<quota> <period>") and
// cpu.cfs_quota_us with cpu.cfs_period_us under cpu/ and cpu,cpuacct/ (v1:
// -1 = no limit), at the mount root (what a container with its own cgroup
// namespace sees) and in the process's own cgroup directory and each parent
// named by proc (a quota set on the host, e.g. a systemd scope). The limit
// is ceil(quota / period); the smallest one found wins. Unreadable or
// malformed files and a zero quota or period mean no limit (0).
func cgroupCPULimit(root fs.FS, proc string) int {
	limit := 0
	take := func(q, p uint64) {
		if q == 0 || p == 0 {
			return
		}
		if l := int((q + p - 1) / p); l > 0 && (limit == 0 || l < limit) {
			limit = l
		}
	}
	join := func(parts ...string) string {
		var keep []string
		for _, p := range parts {
			if p != "" {
				keep = append(keep, p)
			}
		}
		return strings.Join(keep, "/")
	}
	v2 := func(dir string) {
		if b, ok := readHead(root, join(dir, "cpu.max")); ok && b[0] != 'm' {
			if q, rest, ok := leadingUint(b); ok && len(rest) > 0 && rest[0] == ' ' {
				if p, _, ok := leadingUint(rest[1:]); ok {
					take(q, p)
				}
			}
		}
	}
	v1 := func(dir string) {
		for _, ctl := range []string{"cpu", "cpu,cpuacct"} {
			if b, ok := readHead(root, join(ctl, dir, "cpu.cfs_quota_us")); ok {
				if q, _, ok := leadingUint(b); ok {
					if b, ok := readHead(root, join(ctl, dir, "cpu.cfs_period_us")); ok {
						if p, _, ok := leadingUint(b); ok {
							take(q, p)
						}
					}
				}
			}
		}
	}
	v2("")
	v1("")
	p2, p1 := cgroupPaths(proc)
	for _, d := range cgroupDirs(p2) {
		v2(d)
	}
	for _, d := range cgroupDirs(p1) {
		v1(d)
	}
	return limit
}

// readHead returns the first 63 bytes of a file (what the engine reads);
// false if it cannot be read or is empty.
func readHead(root fs.FS, name string) ([]byte, bool) {
	f, err := root.Open(name)
	if err != nil {
		return nil, false
	}
	defer f.Close()
	b := make([]byte, 63)
	n, err := io.ReadFull(f, b)
	if n == 0 || (err != nil && err != io.ErrUnexpectedEOF && err != io.EOF) {
		return nil, false
	}
	return b[:n], true
}

// leadingUint parses 1 to 19 leading decimal digits.
func leadingUint(b []byte) (uint64, []byte, bool) {
	var v uint64
	i := 0
	for i < len(b) && b[i] >= '0' && b[i] <= '9' {
		if i == 19 {
			return 0, b, false
		}
		v = v*10 + uint64(b[i]-'0')
		i++
	}
	return v, b[i:], i > 0
}
