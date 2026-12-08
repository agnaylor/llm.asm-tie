package main

// A soft limit for the Go heap from the container's memory limit, when
// GOMEMLIMIT is not set: a quarter of it, so the collector works harder long
// before the server could crowd the engine (which holds the model, in the
// same container) out of memory.

import (
	"os"
	"runtime/debug"
	"strconv"
	"strings"
)

var cgroupMemFiles = []string{
	"/sys/fs/cgroup/memory.max",                   // cgroup v2
	"/sys/fs/cgroup/memory/memory.limit_in_bytes", // cgroup v1
}

// cgroupMemLimit: the container's memory limit in bytes; 0 when there is none.
func cgroupMemLimit(files []string) int64 {
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		v, err := strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64)
		if err != nil || v <= 0 || v >= 1<<60 { // "max", or v1's "unlimited" (a huge number)
			return 0
		}
		return v
	}
	return 0
}

// heapLimit sets the Go heap's soft limit when GOMEMLIMIT is unset and the
// container has a memory limit; it returns the limit set (0: none).
func heapLimit(files []string) int64 {
	if _, ok := os.LookupEnv("GOMEMLIMIT"); ok {
		return 0
	}
	c := cgroupMemLimit(files)
	if c == 0 {
		return 0
	}
	limit := max(c/4, 64<<20)
	debug.SetMemoryLimit(limit)
	return limit
}
