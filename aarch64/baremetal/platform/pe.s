// ============================================================================
// pe.s -- PE32+ header of the UEFI application (BOOTAA64.EFI).
//
// The image is linked as an ELF at address 0 (link.ld) and turned into a flat
// file with objcopy -O binary, so every file offset equals its RVA. Two
// sections: .text (code, read/execute) and .data (constants, data, bss:
// read/write). There is no PE relocation table: the code is position
// independent and efi_entry applies the ELF R_AARCH64_RELATIVE entries itself.
// The _pe_* values are absolute symbols computed by link.ld.
// ============================================================================

        .section .pehdr, "a"
        .global _image_base
_image_base:
        .ascii  "MZ"
        .skip   58
        .long   pe_hdr - _image_base            // e_lfanew
pe_hdr:
        .ascii  "PE\0\0"
        .short  0xAA64                          // IMAGE_FILE_MACHINE_ARM64
        .short  2                               // sections
        .long   0, 0, 0
        .short  sect_tab - opt_hdr
        .short  0x0206                          // executable, no line numbers, no debug
opt_hdr:
        .short  0x020B                          // PE32+
        .byte   2, 0x14
        .long   _pe_text_size                   // SizeOfCode
        .long   _pe_data_fsize                  // SizeOfInitializedData
        .long   0
        .long   _pe_entry                       // AddressOfEntryPoint
        .long   _pe_text_rva                    // BaseOfCode
        .quad   0                               // ImageBase
        .long   0x1000                          // SectionAlignment
        .long   0x1000                          // FileAlignment
        .short  0, 0, 0, 0, 0, 0
        .long   0
        .long   _pe_image_size                  // SizeOfImage
        .long   0x1000                          // SizeOfHeaders
        .long   0
        .short  10                              // EFI application
        .short  0x0100                          // NX compatible
        .quad   0, 0, 0, 0
        .long   0
        .long   6                               // data directories
        .quad   0, 0, 0, 0, 0, 0
sect_tab:
        .ascii  ".text\0\0\0"
        .long   _pe_text_size, _pe_text_rva, _pe_text_size, _pe_text_rva
        .long   0, 0
        .short  0, 0
        .long   0x60000020                      // code, execute, read
        .ascii  ".data\0\0\0"
        .long   _pe_data_vsize, _pe_data_rva, _pe_data_fsize, _pe_data_rva
        .long   0, 0
        .short  0, 0
        .long   0xC0000040                      // initialized data, read, write

// An empty writable section at the head of the constants' output section:
// it makes that section writable as far as ld's -z text check is concerned,
// since the constants carry R_AARCH64_RELATIVE relocations that efi_entry
// applies before mmu.s maps them read-only.
        .section .wconst, "aw"
