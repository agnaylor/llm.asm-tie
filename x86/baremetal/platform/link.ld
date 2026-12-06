/* link.ld -- x86-64 bare-metal image: ELF at address 0, flattened to PE32+.
 *
 * The image is linked as a PIE at address 0 and turned into a flat file with
 * objcopy -O binary, so every file offset equals its RVA. Two sections:
 * .text (code, read/execute) and .data (constants, data, bss: read/write).
 * The code is position independent (RIP-relative); efi_entry applies the ELF
 * R_X86_64_RELATIVE entries itself.
 *
 * Page-aligned parts, which mmu.asm maps each with its own permissions:
 * [_text, _etext) code, read/execute; [_etext, _erodata) constants and the
 * relocation tables, read-only once efi_entry has relocated the image;
 * [_erodata, _end) data and bss, read/write, no execute. The ELF segments
 * only tell ld which parts may carry relocations: the constants do, until
 * efi_entry has applied them (.wconst is an empty writable section that
 * makes ld's -z text check accept that; efi.asm).
 *
 * The PE32+ header is written here rather than in an assembly file (as
 * aarch64/baremetal/platform/pe.s does): x86-64 ld refuses the 32-bit
 * absolute relocations its fields would need in a PIE, while data statements
 * of the linker script take the layout's values directly. Its base relocation
 * directory names one empty block, as upstream's loader does, so that firmware
 * treats the image as relocatable.
 */
OUTPUT_FORMAT("elf64-x86-64")
ENTRY(efi_entry)
PHDRS
{
        text PT_LOAD FLAGS(5);
        data PT_LOAD FLAGS(6);
}
SECTIONS
{
        . = 0;
        .pehdr : {
                _image_base = .;
                SHORT(0x5A4D)                   /* "MZ" */
                . = 0x3C;
                LONG(0x40)                      /* e_lfanew */
                LONG(0x00004550)                /* "PE\0\0" */
                SHORT(0x8664)                   /* IMAGE_FILE_MACHINE_AMD64 */
                SHORT(2)                        /* sections */
                LONG(0) LONG(0) LONG(0)
                SHORT(0xA0)                     /* optional header: 112 + 6 directories */
                SHORT(0x0026)                   /* executable, no line numbers, large addresses */
                /* optional header (0x58) */
                SHORT(0x020B)                   /* PE32+ */
                BYTE(2) BYTE(0x14)
                LONG(_etext - _text)            /* SizeOfCode */
                LONG(_edata - _data)            /* SizeOfInitializedData */
                LONG(0)
                LONG(efi_entry)                 /* AddressOfEntryPoint */
                LONG(_text)                     /* BaseOfCode */
                QUAD(0)                         /* ImageBase */
                LONG(0x1000)                    /* SectionAlignment */
                LONG(0x1000)                    /* FileAlignment */
                SHORT(0) SHORT(0) SHORT(0) SHORT(0) SHORT(0) SHORT(0)
                LONG(0)
                LONG(_end)                      /* SizeOfImage */
                LONG(0x1000)                    /* SizeOfHeaders */
                LONG(0)
                SHORT(10)                       /* EFI application */
                SHORT(0)                        /* DllCharacteristics */
                QUAD(0x100000) QUAD(0x1000) QUAD(0x100000) QUAD(0x1000)
                LONG(0)
                LONG(6)                         /* data directories */
                QUAD(0) QUAD(0) QUAD(0) QUAD(0) QUAD(0)  /* export .. security */
                LONG(_pe_reloc) LONG(12)        /* base relocations */
                /* section table (0xF8) */
                QUAD(0x000000747865742E)        /* ".text" */
                LONG(_etext - _text) LONG(_text) LONG(_etext - _text) LONG(_text)
                LONG(0) LONG(0) SHORT(0) SHORT(0)
                LONG(0x60000020)                /* code, execute, read */
                QUAD(0x000000617461642E)        /* ".data" */
                LONG(_end - _data) LONG(_data) LONG(_edata - _data) LONG(_data)
                LONG(0) LONG(0) SHORT(0) SHORT(0)
                LONG(0xC0000040)                /* initialized data, read, write */
                /* one base relocation block without entries (two ABSOLUTE pads) */
                . = ALIGN(4);
                _pe_reloc = .;
                LONG(0) LONG(12) SHORT(0) SHORT(0)
        } :text
        . = ALIGN(0x1000);
        _text = .;
        .text : { *(.text .text.*) } :text
        . = ALIGN(0x1000);
        _etext = .;
        _data = .;
        .rodata : { *(.wconst) *(.rodata .rodata.*) } :data
        .dynamic : { *(.dynamic) }
        .dynsym : { *(.dynsym) }
        .dynstr : { *(.dynstr) }
        .hash : { *(.hash) }
        .gnu.hash : { *(.gnu.hash) }
        .rela.dyn : { _rela = .; *(.rela .rela.*) _erela = .; }
        . = ALIGN(0x1000);
        _erodata = .;
        .data : { *(.data .data.*) *(.got .got.plt) }
        . = ALIGN(0x1000);
        _edata = .;
        .bss : { *(.bss .bss.*) *(COMMON) }
        . = ALIGN(0x1000);
        _end = .;
        /DISCARD/ : { *(.note .note.*) *(.comment) *(.eh_frame) *(.interp) }
}
