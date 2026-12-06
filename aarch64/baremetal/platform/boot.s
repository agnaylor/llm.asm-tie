// ============================================================================
// boot.s -- how long the boot took and what the memory went to.
//
// boot_mark(index) records, once, the milliseconds since efi_entry (generic
// timer) at a milestone. The figures are printed on the console when the
// server starts listening and again after the first request, and are served
// as JSON at GET /v1/internal/boot.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .text
        .global boot_mark, boot_print, boot_json, boot_mem_mark, g_boot_t0, g_boot_load_ms, g_boot_ms, g_boot_ms

// boot_ms() -> x0 = milliseconds since entry. Clobbers x9-x11.
boot_ms:
        mrs     x9, cntvct_el0
        LDG     x10, g_boot_t0, x11
        sub     x9, x9, x10
        mov     x10, #1000
        mul     x9, x9, x10
        mrs     x10, cntfrq_el0
        udiv    x0, x9, x10
        ret

// boot_mark(w0 = BOOT_* index): first call per index wins. Clobbers x0, x9-x12.
        .type boot_mark, %function
boot_mark:
        ADRL    x12, g_boot_ms
        add     x12, x12, x0, lsl #3
        ldr     x10, [x12]
        cbnz    x10, 1f
        mrs     x9, cntvct_el0
        LDG     x10, g_boot_t0, x11
        sub     x9, x9, x10
        mov     x10, #1000
        mul     x9, x9, x10
        mrs     x10, cntfrq_el0
        udiv    x9, x9, x10
        cmp     x9, #0
        cinc    x9, x9, eq                      // 0 means "not reached"
        str     x9, [x12]
1:      ret
        .size boot_mark, . - boot_mark

// boot_mem_mark(w0 = MEM_* index): remember the bytes allocated so far
boot_mem_mark:
        ADRL    x9, g_boot_mem
        LDG     x10, g_mem_used, x11
        str     x10, [x9, x0, lsl #3]
        ret

// boot_mem_less(w0 = MEM_* index, x1 = bytes): leave bytes out of a mark
// (the stack arena, which mmu_init allocates with the page tables)
        .global boot_mem_less
boot_mem_less:
        ADRL    x9, g_boot_mem
        ldr     x10, [x9, x0, lsl #3]
        sub     x10, x10, x1
        str     x10, [x9, x0, lsl #3]
        ret

// boot_print(w0 = 0: boot summary; 1: first-request line)
        .type boot_print, %function
boot_print:
        ENTER
        mov     w19, w0
        ADRL    x20, g_boot_ms
        ADRL    x21, boot_names
        cbnz    w19, .Lfirst
        KPUTS   "boot ms since entry:"
        mov     x22, #0
1:      ldr     x23, [x20, x22, lsl #3]
        cbz     x23, 2f
        KPUTS   " "
        ldr     x0, [x21, x22, lsl #3]
        bl      kputs
        KPUTS   " "
        mov     x0, x23
        bl      kputu
2:      add     x22, x22, #1
        cmp     x22, #BOOT_FIRST_REQ
        b.lo    1b
        KPUTS   "\nmodel read: "
        bl      boot_rate
        lsr     x0, x0, #20
        bl      kputu
        KPUTS   " MiB/s through the firmware, "
        ADRL    x25, g_load
        ldr     x0, [x25, #LOAD_READ]
        bl      kputu
        KPUTS   " of "
        ldr     x0, [x25, #LOAD_FILE]
        bl      kputu
        KPUTS   " bytes in "
        bl      boot_read_ms
        bl      kputu
        KPUTS   " ms, load step "
        bl      boot_load_ms
        bl      kputu
        KPUTS   " ms\nmemory bytes: payload "
        LDG     x0, g_payload_len
        bl      kputu
        KPUTS   ", loaded "
        ldr     x0, [x25, #LOAD_MEM]
        bl      kputu
        ADRL    x24, g_boot_mem
        KPUTS   ", page tables "
        ldr     x0, [x24, #MEM_PT * 8]
        bl      kputu
        KPUTS   ", engine "
        ldr     x0, [x24, #MEM_ENGINE1 * 8]
        ldr     x9, [x24, #MEM_ENGINE0 * 8]
        sub     x0, x0, x9
        bl      kputu
        KPUTS   ", in use besides payload and loaded "
        LDG     x0, g_mem_used
        bl      kputu
        KPUTS   ", free "
        bl      plat_mem_total
        LDG     x9, g_mem_used
        sub     x0, x0, x9
        bl      kputu
        KPUTS   "\n"
        b       9f
.Lfirst:
        KPUTS   "first request ms since entry: received "
        ldr     x0, [x20, #BOOT_FIRST_REQ * 8]
        bl      kputu
        KPUTS   ", first token "
        ldr     x0, [x20, #BOOT_FIRST_TOKEN * 8]
        bl      kputu
        KPUTS   ", done "
        ldr     x0, [x20, #BOOT_FIRST_DONE * 8]
        bl      kputu
        KPUTS   "\n"
9:      LEAVE
        .size boot_print, . - boot_print

// boot_rate() -> x0 = bytes per second of the firmware's reads of the payload
// file (time inside the read calls only; 0 if unknown)
boot_rate:
        ADRL    x9, g_load
        ldr     x10, [x9, #LOAD_TICKS]
        mov     x0, #0
        cbz     x10, 1f
        ldr     x0, [x9, #LOAD_READ]
        mrs     x11, cntfrq_el0
        umulh   x12, x0, x11                    // (the product can pass 64 bits)
        cbnz    x12, 2f
        mul     x0, x0, x11
        udiv    x0, x0, x10
1:      ret
2:      udiv    x0, x0, x10
        mul     x0, x0, x11
        ret

// boot_read_ms() -> x0 = milliseconds inside the firmware's read calls
boot_read_ms:
        ADRL    x9, g_load
        ldr     x0, [x9, #LOAD_TICKS]
        mov     x10, #1000
        mul     x0, x0, x10
        mrs     x10, cntfrq_el0
        udiv    x0, x0, x10
        ret

// boot_load_ms() -> x0 = milliseconds of the whole load step: the reads and
// what the engine did with the bytes (0 if there was no file)
boot_load_ms:
        ADRL    x9, g_boot_ms
        ldr     x0, [x9, #BOOT_MODEL * 8]
        LDG     x10, g_boot_load_ms
        subs    x0, x0, x10
        csel    x0, xzr, x0, lo
        ret

// boot_json(): append the figures to the HTTP body buffer (ob_* of http.s)
        .type boot_json, %function
boot_json:
        ENTER
        ADRL    x20, g_boot_ms
        ADRL    x21, boot_names
        ADRL    x0, s_j_boot
        bl      ob_s
        mov     x22, #0
1:      cbz     x22, 2f
        mov     w0, #','
        bl      ob_c
2:      mov     w0, #'"'
        bl      ob_c
        ldr     x0, [x21, x22, lsl #3]
        bl      ob_s
        ADRL    x0, s_j_colon
        bl      ob_s
        ldr     x0, [x20, x22, lsl #3]
        bl      ob_u
        add     x22, x22, #1
        cmp     x22, #BOOT_COUNT
        b.lo    1b
        ADRL    x0, s_j_up
        bl      ob_s
        bl      boot_ms
        bl      ob_u
        ADRL    x0, s_j_rate
        bl      ob_s
        bl      boot_rate
        bl      ob_u
        ADRL    x25, g_load
        ADRL    x0, s_j_file
        bl      ob_s
        ldr     x0, [x25, #LOAD_FILE]
        bl      ob_u
        ADRL    x0, s_j_read
        bl      ob_s
        ldr     x0, [x25, #LOAD_READ]
        bl      ob_u
        ADRL    x0, s_j_readms
        bl      ob_s
        bl      boot_read_ms
        bl      ob_u
        ADRL    x0, s_j_loadms
        bl      ob_s
        bl      boot_load_ms
        bl      ob_u
        ADRL    x24, g_boot_mem
        ADRL    x0, s_j_mem
        bl      ob_s
        LDG     x0, g_payload_len
        bl      ob_u
        ADRL    x0, s_j_loaded
        bl      ob_s
        ldr     x0, [x25, #LOAD_MEM]
        bl      ob_u
        ADRL    x0, s_j_pt
        bl      ob_s
        ldr     x0, [x24, #MEM_PT * 8]
        bl      ob_u
        ADRL    x0, s_j_engine
        bl      ob_s
        ldr     x0, [x24, #MEM_ENGINE1 * 8]
        ldr     x9, [x24, #MEM_ENGINE0 * 8]
        sub     x0, x0, x9
        bl      ob_u
        ADRL    x0, s_j_used
        bl      ob_s
        LDG     x0, g_mem_used
        bl      ob_u
        ADRL    x0, s_j_free
        bl      ob_s
        bl      plat_mem_total
        LDG     x9, g_mem_used
        sub     x0, x0, x9
        bl      ob_u
        ADRL    x0, s_j_cpus
        bl      ob_s
        bl      plat_ncpus
        bl      ob_u
        ADRL    x0, s_j_threads
        bl      ob_s
        ADRL    x9, g_engine_info
        ldr     x0, [x9, #EI_THREADS]
        bl      ob_u
        ADRL    x0, s_j_power
        bl      ob_s
        bl      power_json
        ADRL    x0, s_j_nic
        bl      ob_s
        bl      nic_json
        ADRL    x0, s_j_end
        bl      ob_s
        LEAVE
        .size boot_json, . - boot_json

        .section .rodata
n_model:        .asciz "model_loaded"
n_ebs:          .asciz "exit_boot_services"
n_plat:         .asciz "platform_up"
n_engine:       .asciz "engine_ready"
n_nic:          .asciz "nic_up"
n_dhcp:         .asciz "address_bound"
n_listen:       .asciz "listening"
n_req:          .asciz "first_request"
n_tok:          .asciz "first_token"
n_done:         .asciz "first_done"
s_j_boot:       .asciz "{\"boot_ms\":{"
s_j_colon:      .asciz "\":"
s_j_up:         .asciz "},\"uptime_ms\":"
s_j_rate:       .asciz ",\"model_read_bytes_per_s\":"
s_j_file:       .asciz ",\"model_file_bytes\":"
s_j_read:       .asciz ",\"model_read_bytes\":"
s_j_readms:     .asciz ",\"model_read_ms\":"
s_j_loadms:     .asciz ",\"model_load_ms\":"
s_j_mem:        .asciz ",\"memory_bytes\":{\"payload\":"
s_j_loaded:     .asciz ",\"loaded\":"
s_j_pt:         .asciz ",\"page_tables\":"
s_j_engine:     .asciz ",\"engine\":"
s_j_used:       .asciz ",\"in_use_besides_payload\":"
s_j_free:       .asciz ",\"free\":"
s_j_cpus:       .asciz "},\"cpus\":"
s_j_threads:    .asciz ",\"threads\":"
s_j_power:      .asciz ",\"power\":"
s_j_nic:        .asciz ",\"nic\":"
s_j_end:        .asciz "}\n"

        .section .data
        .balign 8
boot_names:     .quad n_model, n_ebs, n_plat, n_engine, n_nic, n_dhcp, n_listen, n_req, n_tok, n_done

        .bss
        .balign 8
g_boot_t0:      .quad 0                         // counter at efi_entry
g_boot_load_ms: .quad 0                         // when the payload read began
g_boot_ms:      .skip 8 * BOOT_COUNT
g_boot_mem:     .skip 8 * MEM_COUNT
