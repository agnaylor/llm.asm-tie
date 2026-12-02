package main

import (
	"runtime"
	"syscall"
	"unsafe"
)

// cpuMask is a Linux cpu_set_t for up to 1024 CPUs.
type cpuMask [16]uint64

func getAffinity(m *cpuMask) error {
	_, _, e := syscall.RawSyscall(syscall.SYS_SCHED_GETAFFINITY, 0, unsafe.Sizeof(*m), uintptr(unsafe.Pointer(m)))
	if e != 0 {
		return e
	}
	return nil
}

func setAffinity(m *cpuMask) error {
	_, _, e := syscall.RawSyscall(syscall.SYS_SCHED_SETAFFINITY, 0, unsafe.Sizeof(*m), uintptr(unsafe.Pointer(m)))
	if e != 0 {
		return e
	}
	return nil
}

// affinityCPUs lists the CPUs in this thread's affinity mask, nil if unknown.
func affinityCPUs() []int {
	var m cpuMask
	if getAffinity(&m) != nil {
		return nil
	}
	var cpus []int
	for i := range len(m) * 64 {
		if m[i/64]&(1<<(i%64)) != 0 {
			cpus = append(cpus, i)
		}
	}
	return cpus
}

// startPinned runs start (which forks the engine) on an OS thread whose
// affinity is cpus, so the child and every thread it creates inherit it.
// The thread's own mask is restored afterwards. An empty cpus runs start as is.
func startPinned(cpus []int, start func() error) error {
	if len(cpus) == 0 {
		return start()
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var old, m cpuMask
	if err := getAffinity(&old); err != nil {
		return start()
	}
	for _, c := range cpus {
		if c >= 0 && c < len(m)*64 {
			m[c/64] |= 1 << (c % 64)
		}
	}
	if err := setAffinity(&m); err != nil {
		return err
	}
	err := start()
	if rerr := setAffinity(&old); rerr != nil && err == nil {
		err = rerr
	}
	return err
}
