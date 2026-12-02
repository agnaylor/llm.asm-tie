//go:build !linux

package main

func affinityCPUs() []int { return nil }

func startPinned(_ []int, start func() error) error { return start() }
