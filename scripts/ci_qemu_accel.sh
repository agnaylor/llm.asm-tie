#!/bin/sh
# ci_qemu_accel.sh x86|a64 kvm|tcg -- the QEMU command line of a CI job, as
# QEMU_X86= / QEMU_A64= lines for $GITHUB_ENV. kvm: KVM when the runner has
# /dev/kvm (opened to the runner's user), else TCG with a warning; tcg: TCG.
# The runner's CPU and the choice go to stderr (the job log).
arch=$1 want=$2
case $arch in x86) bin=qemu-system-x86_64 var=QEMU_X86 ;; a64) bin=qemu-system-aarch64 var=QEMU_A64 ;;
    *) echo "usage: $0 x86|a64 kvm|tcg" >&2; exit 2 ;; esac
{
    echo "runner: $(uname -m), $(nproc) CPUs, $(grep -m1 -E 'model name|CPU part' /proc/cpuinfo || true)"
    grep -m1 -E '^(flags|Features)' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx512f|avx512_vnni|avx512vnni|amx_tile|asimddp|sve)$' | tr '\n' ' '
    echo
    ls -l /dev/kvm 2>&1
} >&2
accel=tcg
if [ "$want" = kvm ]; then
    if [ -e /dev/kvm ]; then
        echo 'KERNEL=="kvm", GROUP="kvm", MODE="0666", OPTIONS+="static_node=kvm"' \
            | sudo tee /etc/udev/rules.d/99-kvm4all.rules > /dev/null
        sudo udevadm control --reload-rules
        sudo udevadm trigger --name-match=kvm
        sleep 1
        if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then accel=kvm; fi
    fi
    [ $accel = kvm ] || echo "::warning::no usable /dev/kvm on this runner: TCG" >&2
fi
echo "accelerator: $accel" >&2
if [ $accel = kvm ]; then echo "$var=$bin -accel kvm"; else echo "$var=$bin"; fi
