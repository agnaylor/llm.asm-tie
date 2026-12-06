/* link.ld -- bare-metal image: ELF at address 0, flattened to PE32+ (pe.s).
 * Page-aligned parts, which mmu.s maps each with its own permissions:
 * [_text, _etext) code, read/execute; [_etext, _erodata) constants and the
 * relocation tables, read-only once efi_entry has relocated the image;
 * [_erodata, _end) data and bss, read/write, no execute.
 * The ELF segments only tell ld which parts may carry relocations: the
 * constants do, until efi_entry has applied them. */
OUTPUT_FORMAT("elf64-littleaarch64")
ENTRY(efi_entry)
PHDRS
{
        text PT_LOAD FLAGS(5);
        data PT_LOAD FLAGS(6);
}
SECTIONS
{
        . = 0;
        .pehdr : { KEEP(*(.pehdr)) } :text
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

        _pe_text_rva   = ABSOLUTE(_text);
        _pe_text_size  = ABSOLUTE(_etext - _text);
        _pe_data_rva   = ABSOLUTE(_data);
        _pe_data_fsize = ABSOLUTE(_edata - _data);
        _pe_data_vsize = ABSOLUTE(_end - _data);
        _pe_image_size = ABSOLUTE(_end);
        _pe_entry      = ABSOLUTE(efi_entry);
}
