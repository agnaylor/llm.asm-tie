// ============================================================================
// siphash.s -- SipHash-2-4 (Aumasson and Bernstein, 2012), the network
// stack's secret, and numbers drawn from it.
//
// SipHash is a keyed hash for short inputs: with a secret key its output
// cannot be predicted or forged by someone who sees other outputs. It is
// what TCP's initial sequence numbers (RFC 6528), SYN cookies, the DHCP
// transaction id and the metadata client's ports and sequence numbers are
// made from. It is not used for anything that needs encryption.
//
// The secret (48 bytes: three keys) comes from the CPU's random number
// instruction where it has one (RNDR, FEAT_RNG: Graviton3 and 4, not
// Graviton2); otherwise from a hash of the generic timer's jitter around
// memory accesses, the boot time, the wall clock and the network card's
// address. That fallback is weaker: on a machine without RNDR the keys are
// as unpredictable as those timings. Once the bearer token is known it is
// hashed into the TCP keys too (net_key_mix), which an attacker without the
// token cannot reproduce.
//
//   siphash24(key, data, len) -> 64-bit hash
//   net_secret_init()          fills g_net_key; says where it came from
//   net_rand()                 -> 64 bits: SipHash of the counter and a sequence
//   net_key_mix(data, len)     hashes data into the ISN and cookie keys
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    POOL,           128             // bytes hashed by the fallback
        .equ    JITTER_SAMPLES, 64

        .text
        .global siphash24, net_secret_init, net_rand, net_key_mix, g_net_key

.macro  SIPROUND
        add     x12, x12, x13
        ror     x13, x13, #51                   // rotl 13
        eor     x13, x13, x12
        ror     x12, x12, #32
        add     x14, x14, x15
        ror     x15, x15, #48                   // rotl 16
        eor     x15, x15, x14
        add     x12, x12, x15
        ror     x15, x15, #43                   // rotl 21
        eor     x15, x15, x12
        add     x14, x14, x13
        ror     x13, x13, #47                   // rotl 17
        eor     x13, x13, x14
        ror     x14, x14, #32
.endm

// siphash24(x0 = 16-byte key, x1 = data, x2 = length) -> x0.
// Clobbers x1, x9-x17.
        .type siphash24, %function
siphash24:
        ldp     x9, x10, [x0]                   // k0, k1 (little-endian)
        ldr     x16, =0x736f6d6570736575
        eor     x12, x9, x16                    // v0
        ldr     x16, =0x646f72616e646f6d
        eor     x13, x10, x16                   // v1
        ldr     x16, =0x6c7967656e657261
        eor     x14, x9, x16                    // v2
        ldr     x16, =0x7465646279746573
        eor     x15, x10, x16                   // v3
        lsl     x17, x2, #56                    // last block: length byte on top
        and     x11, x2, #~7
        add     x11, x1, x11                    // end of the whole words
1:      cmp     x1, x11
        b.hs    2f
        ldr     x16, [x1], #8
        eor     x15, x15, x16
        SIPROUND
        SIPROUND
        eor     x12, x12, x16
        b       1b
2:      and     x11, x2, #7                     // the bytes left over
        mov     x10, #0                         // shift
3:      cbz     x11, 4f
        ldrb    w9, [x1], #1
        lsl     x9, x9, x10
        orr     x17, x17, x9
        add     x10, x10, #8
        sub     x11, x11, #1
        b       3b
4:      eor     x15, x15, x17
        SIPROUND
        SIPROUND
        eor     x12, x12, x17
        eor     x14, x14, #0xFF
        SIPROUND
        SIPROUND
        SIPROUND
        SIPROUND
        eor     x0, x12, x13
        eor     x0, x0, x14
        eor     x0, x0, x15
        ret
        .size siphash24, . - siphash24
        .ltorg

// net_secret_init(): g_net_key from RNDR, or from the fallback's pool
        .type net_secret_init, %function
net_secret_init:
        ENTER
        ADRL    x19, g_net_key
        mrs     x9, id_aa64isar0_el1
        lsr     x9, x9, #60                     // RNDR
        cbz     x9, .Lpool
        mov     x20, #0                         // words
        mov     x21, #0                         // failures
1:      cmp     x20, #6
        b.hs    .Lrndr_ok
        mrs     x9, s3_3_c2_c4_0                // RNDR; Z set if it had nothing
        b.eq    2f
        str     x9, [x19, x20, lsl #3]
        add     x20, x20, #1
        b       1b
2:      add     x21, x21, #1
        cmp     x21, #1000
        b.lo    1b
        b       .Lpool                          // it kept failing
.Lrndr_ok:
        KPUTS   "net: keys from RNDR\n"
        b       9f
.Lpool: // timer jitter around memory accesses, boot and wall-clock times,
        // the card's address, the CPU's identity
        ADRL    x20, g_rand_pool
        mrs     x9, cntvct_el0
        LDG     x10, g_boot_t0
        stp     x9, x10, [x20, #0]
        LDG     x9, g_epoch_base
        LDG     x10, g_epoch_cnt
        stp     x9, x10, [x20, #16]
        ADRL    x9, g_nic_mac
        ldr     x9, [x9]
        mrs     x10, midr_el1
        stp     x9, x10, [x20, #32]
        mrs     x9, mpidr_el1
        LDG     x10, g_mem_used
        stp     x9, x10, [x20, #48]
        mov     x21, #0                         // sample
        ADRL    x22, g_mmap_buf                 // memory to touch (64 KiB)
        mov     x23, #0                         // accumulated
3:      cmp     x21, #JITTER_SAMPLES
        b.hs    5f
        isb
        mrs     x9, cntvct_el0
        and     x10, x23, #0xF                  // a varying amount of work
        add     x10, x10, #16
4:      eor     x11, x23, x10, lsl #12
        and     x11, x11, #0xFFC0
        ldr     x12, [x22, x11]
        add     x23, x23, x12
        subs    x10, x10, #1
        b.ne    4b
        isb
        mrs     x10, cntvct_el0
        sub     x10, x10, x9
        eor     x23, x23, x10
        ror     x23, x23, #7
        and     x11, x21, #7
        add     x11, x20, x11, lsl #3
        ldr     x12, [x11, #64]
        add     x12, x12, x10
        eor     x12, x12, x23
        str     x12, [x11, #64]
        add     x21, x21, #1
        b       3b
5:      mov     x21, #0                         // key word i = SipHash(constant i, pool)
6:      ADRL    x0, pool_keys
        add     x0, x0, x21, lsl #4
        mov     x1, x20
        mov     x2, #POOL
        bl      siphash24
        str     x0, [x19, x21, lsl #3]
        add     x21, x21, #1
        cmp     x21, #6
        b.lo    6b
        mov     x0, x20                         // the pool is not kept
        mov     w1, #0
        mov     x2, #POOL
        bl      k_memset
        KPUTS   "net: keys from timer jitter and boot data (this CPU has no RNDR)\n"
9:      LEAVE
        .size net_secret_init, . - net_secret_init

// net_rand() -> x0 = SipHash(rand key, counter value, sequence number).
// Clobbers x1, x2, x9-x17.
        .type net_rand, %function
net_rand:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        mrs     x9, cntvct_el0
        ADRL    x10, g_rand_seq
        mov     x11, #1
        ldaddal x11, x11, [x10]
        stp     x9, x11, [sp, #16]
        ADRL    x0, g_net_key + 32
        add     x1, sp, #16
        mov     x2, #16
        bl      siphash24
        ldp     x29, x30, [sp], #32
        ret
        .size net_rand, . - net_rand

// net_key_mix(x0 = data, x1 = length): each of the ISN and cookie keys'
// words becomes SipHash(the old key with that word's index in, data)
        .type net_key_mix, %function
net_key_mix:
        ENTER   32
        mov     x19, x0
        mov     x20, x1
        ADRL    x21, g_net_key
        ldp     x9, x10, [x21]                  // the old ISN and cookie keys
        ldp     x11, x12, [x21, #16]
        stp     x9, x10, [x29, #96]
        stp     x11, x12, [x29, #112]
        mov     x22, #0
1:      add     x23, x29, #96
        tbz     x22, #1, 2f
        add     x23, x23, #16                   // words 2 and 3: the cookie key
2:      ldr     x9, [x23]
        eor     x9, x9, x22
        str     x9, [x23]
        mov     x0, x23
        mov     x1, x19
        mov     x2, x20
        bl      siphash24
        str     x0, [x21, x22, lsl #3]
        ldr     x9, [x23]
        eor     x9, x9, x22                     // back to the old word
        str     x9, [x23]
        add     x22, x22, #1
        cmp     x22, #4
        b.lo    1b
        add     x0, x29, #96
        mov     w1, #0
        mov     x2, #32
        bl      k_memset
        LEAVE   32
        .size net_key_mix, . - net_key_mix

        .section .rodata
        .balign 8
pool_keys:      .quad 0x0123456789abcdef, 0xfedcba9876543210
                .quad 0x243f6a8885a308d3, 0x13198a2e03707344
                .quad 0xa4093822299f31d0, 0x082efa98ec4e6c89
                .quad 0x452821e638d01377, 0xbe5466cf34e90c6c
                .quad 0xc0ac29b7c97c50dd, 0x3f84d5b5b5470917
                .quad 0x9216d5d98979fb1b, 0xd1310ba698dfb5ac

        .bss
        .balign 16
g_net_key:      .skip 48                        // ISN key, cookie key, rand key
g_rand_seq:     .quad 0
        .balign 16
g_rand_pool:    .skip POOL
