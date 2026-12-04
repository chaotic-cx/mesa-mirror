// Copyright (c) 2026 Arm Ltd.
// SPDX-License-Identifier: MIT

use kraid_bindings::*;
use std::io::Write;

use crate::isa::EncodeError;

#[derive(Debug)]
pub enum InvalidInstrError {
    Any,
    Encoding(EncodeError),
}

impl From<std::convert::Infallible> for InvalidInstrError {
    fn from(_err: std::convert::Infallible) -> InvalidInstrError {
        panic!("Infallible can't happen");
    }
}

impl From<EncodeError> for InvalidInstrError {
    fn from(err: EncodeError) -> InvalidInstrError {
        InvalidInstrError::Encoding(err)
    }
}

impl std::fmt::Display for InvalidInstrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InvalidInstrError::Any => write!(f, "Invalid instruction"),
            InvalidInstrError::Encoding(e) => {
                write!(f, "Invalid instruction ({e})")
            }
        }
    }
}

pub mod v9 {
    use kraid_proc_macros::*;
    use rustc_hash::FxHashMap;

    use super::InvalidInstrError;
    use crate::isa::{EncodeError, TryDecode, TryEncode};
    // Import all generated types
    use crate::isa::v9::*;

    trait FauSpecialPageResolver {
        type P0: TryDecode<u8> + std::fmt::Display;
        type P1: TryDecode<u8> + std::fmt::Display;
        type P3: TryDecode<u8> + std::fmt::Display;

        fn get_name(page: u8, idx: u8, arch: u8) -> Result<String, EncodeError>
        where
            EncodeError: From<<Self::P0 as TryDecode<u8>>::Error>,
            EncodeError: From<<Self::P1 as TryDecode<u8>>::Error>,
            EncodeError: From<<Self::P3 as TryDecode<u8>>::Error>,
        {
            match page {
                0 => Self::P0::try_decode(idx, arch)
                    .map(|x| format!("{}", x))
                    .map_err(|e| e.into()),
                1 => Self::P1::try_decode(idx, arch)
                    .map(|x| format!("{}", x))
                    .map_err(|e| e.into()),
                3 => Self::P3::try_decode(idx, arch)
                    .map(|x| format!("{}", x))
                    .map_err(|e| e.into()),
                _ => Err("Invalid fau_page_index".into()),
            }
        }
    }

    struct FauSpecialIndexPage {}
    impl FauSpecialPageResolver for FauSpecialIndexPage {
        type P0 = FauSpecialIndexPage0T;
        type P1 = FauSpecialIndexPage1T;
        type P3 = FauSpecialIndexPage3T;
    }

    enum DecodeStage {
        Inner {
            mask: u64,
            children: &'static [(u64, usize)],
        },
        // (mask, value, instr index)
        Leaf(&'static [(u64, u64, usize)]),
    }

    fn try_decode_table(
        instr: u64,
        arch: u8,
        table: &[DecodeStage],
    ) -> Result<usize, InvalidInstrError> {
        let mut stage_idx = 0;
        'stages: loop {
            match table[stage_idx] {
                DecodeStage::Inner { mask, children } => {
                    let masked = instr & mask;
                    for (val, next) in children {
                        if masked == *val {
                            assert!(stage_idx < *next);
                            stage_idx = *next;
                            continue 'stages;
                        }
                    }
                    // Failed to decode
                    return Err(InvalidInstrError::Any);
                }
                DecodeStage::Leaf(options) => {
                    for (mask, value, instr_idx) in options {
                        let masked = instr & mask;
                        if masked == *value
                            && try_instr(*instr_idx, instr, arch).is_ok()
                        {
                            return Ok(*instr_idx);
                        }
                    }
                    // Failed to decode
                    return Err(InvalidInstrError::Any);
                }
            }
        }
    }

    enum SourceEncodingX<const IS64: bool> {
        Register {
            idx: u8,
            last: bool,
            zext: bool,
        },
        Fau {
            idx: u8,
            page: u8,
            fau32: bool,
            zext: bool,
        },
        SmallConst(SmallConstantT),
        FauSpec {
            word_select: bool,
            name: String,
            zext: bool,
        },
    }

    impl<const IS64: bool> SourceEncodingX<IS64> {
        fn try_decode(
            v: u8,
            arch: u8,
            fau_page_index: u8,
            fau32: bool,
        ) -> std::result::Result<SourceEncodingX<IS64>, EncodeError> {
            if arch > 14 {
                return Err("Only supports up to v14 atm".into());
            }
            /* V14 onwards, bit 0 sets the .zext flag in 64 bit sources */
            let bit0_is_zext = IS64 && arch >= 14;
            let bit0 = (v & 1) != 0;
            let zext = bit0_is_zext && bit0;
            let mode = (v >> 6) & 0b11;
            let mode2 = (v >> 5) & 0b1;
            match (mode, mode2) {
                (0b00, _) | (0b01, _) => Ok(SourceEncodingX::Register {
                    idx: if bit0_is_zext { v & 0x3e } else { v & 0x3f },
                    last: mode != 0,
                    zext,
                }),
                (0b10, _) => Ok(SourceEncodingX::Fau {
                    idx: if bit0_is_zext { v & 0x3e } else { v & 0x3f },
                    page: fau_page_index,
                    fau32,
                    zext,
                }),
                (0b11, 0b0) => {
                    let as_enum =
                        SmallConstantT::try_decode((v & 0x1f) as u8, arch)?;
                    Ok(SourceEncodingX::SmallConst(as_enum))
                }
                (0b11, 0b1) => {
                    let idx32 = (v & 0x1f) >> 1;
                    let name = FauSpecialIndexPage::get_name(
                        fau_page_index,
                        idx32,
                        arch,
                    )?;
                    Ok(SourceEncodingX::FauSpec {
                        word_select: !IS64 && bit0,
                        name,
                        zext,
                    })
                }
                _ => Err("Invalid SourceEncoding".into()),
            }
        }
    }

    impl<const IS64: bool> std::fmt::Display for SourceEncodingX<IS64> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                SourceEncodingX::Register { idx, last, zext } => {
                    let tag = if *last { "^" } else { "" };
                    let zext_tag = if *zext { ".zext" } else { "" };
                    if IS64 {
                        write!(
                            f,
                            "[r{}{}:r{}{}]{}",
                            idx,
                            tag,
                            idx + 1,
                            tag,
                            zext_tag
                        )
                    } else {
                        write!(f, "r{}{}", idx, tag)
                    }
                }
                SourceEncodingX::SmallConst(value) => {
                    write!(f, "{}", value)
                }
                SourceEncodingX::Fau {
                    idx,
                    page,
                    fau32,
                    zext,
                } => {
                    let zext_tag = if *zext { ".zext" } else { "" };
                    if *fau32 {
                        write!(f, "u{}{}", 64 * page + idx, zext_tag)
                    } else {
                        let hl = if IS64 {
                            ""
                        } else if (idx & 0b1) == 1 {
                            ".w1"
                        } else {
                            ".w0"
                        };
                        let idx32 = idx >> 1;
                        write!(f, "u{}{}{}", 32 * page + idx32, hl, zext_tag)
                    }
                }
                SourceEncodingX::FauSpec {
                    name,
                    word_select,
                    zext,
                    ..
                } => {
                    let zext_tag = if *zext { ".zext" } else { "" };
                    let hl = if IS64 {
                        ""
                    } else if *word_select {
                        ".w1"
                    } else {
                        ".w0"
                    };
                    write!(f, "{}{}{}", &name, hl, zext_tag)
                }
            }
        }
    }

    type SourceEncoding = SourceEncodingX<false>;
    type SourceEncoding64 = SourceEncodingX<true>;

    type DecodeResult<T> = Result<Option<Box<T>>, InvalidInstrError>;
    type DecodeFn = fn(
        u32,
        &FxHashMap<&'static str, u32>,
        u8,
        &PrintCtx,
    ) -> DecodeResult<dyn std::fmt::Display>;

    enum LoadFn {
        Physical(fn(u64) -> u32),
        Virtual(
            fn(&FxHashMap<&'static str, u32>, u8) -> Result<u32, EncodeError>,
        ),
    }

    struct Field {
        name: &'static str,
        is_mod: bool,
        load: LoadFn,
        decode: DecodeFn,
    }

    pub struct Instr {
        name: &'static str,
        variant: Option<&'static str>,
        fields: &'static [u32],
    }

    impl Instr {
        /// Iterate over fields in the order they appear in the asm syntax.
        fn iter_fields(&self) -> impl Iterator<Item = &Field> {
            self.fields.iter().map(|idx| &FIELDS[*idx as usize])
        }
    }

    fn try_instr(
        instr_idx: usize,
        val: u64,
        arch: u8,
    ) -> Result<(), InvalidInstrError> {
        print_instr_int(
            &DISASM_TABLE[instr_idx],
            val,
            arch,
            &mut std::io::sink(),
            &Default::default(),
        )
        .map_err(|e| e.into_invalid_instr())
    }

    pub fn print_instr(
        instr: &Instr,
        val: u64,
        arch: u8,
        f: &mut dyn std::io::Write,
        ctx: &PrintCtx,
    ) -> std::io::Result<()> {
        let res = print_instr_int(instr, val, arch, f, ctx);
        match res {
            Err(PrintError::InvalidInstr(e)) => write!(f, "{}", e),
            Err(PrintError::Fmt(_)) => write!(f, "<format error>"),
            Err(PrintError::Io(e)) => Err(e),
            Ok(()) => Ok(()),
        }
    }

    fn print_instr_int(
        instr: &Instr,
        val: u64,
        arch: u8,
        f: &mut dyn std::io::Write,
        ctx: &PrintCtx,
    ) -> Result<(), PrintError> {
        let mut values: FxHashMap<&'static str, u32> = Default::default();

        for field in instr.iter_fields() {
            let LoadFn::Physical(load) = &field.load else {
                continue;
            };
            values.insert(field.name, load(val));
        }

        for field in instr.iter_fields() {
            let LoadFn::Virtual(load) = &field.load else {
                continue;
            };
            values.insert(field.name, load(&values, arch)?);
        }

        write!(f, "{}", instr.name)?;
        if let Some(variant) = instr.variant {
            write!(f, ".{}", variant)?;
        }

        let mut had_non_mod = false;

        for field in instr.iter_fields() {
            if let Some(val) = (field.decode)(
                *values.get(field.name).unwrap(),
                &values,
                arch,
                ctx,
            )? {
                if field.is_mod {
                    write!(f, ".")?;
                } else if had_non_mod {
                    write!(f, ", ")?;
                } else {
                    write!(f, " ")?;
                }
                write!(f, "{val}")?;

                had_non_mod |= !field.is_mod;
            }
        }

        Ok(())
    }

    gen_isa_decode!(9..=14);
}

struct CFileWrapper(*mut FILE);

impl Write for CFileWrapper {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }

        let size = buf.len().try_into().unwrap();
        let nwritten = unsafe {
            fwrite(buf.as_ptr() as *const std::ffi::c_void, 1, size, self.0)
        };

        if nwritten == 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(nwritten as usize)
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        let res = unsafe { fflush(self.0) };
        if res == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    }
}

fn trim_at_first_zero(instrs: &[u64]) -> &[u64] {
    for (idx, instr) in instrs.iter().enumerate() {
        if *instr == 0 {
            return &instrs[0..idx];
        }
    }
    instrs
}

#[unsafe(no_mangle)]
pub extern "C" fn kraid_disassemble(
    fp: *mut FILE,
    code: *const std::ffi::c_void,
    size: usize,
    verbose: bool,
    arch: std::ffi::c_uchar,
) {
    if code == std::ptr::null() || size == 0 {
        return;
    }

    assert!(size % align_of::<u64>() == 0);
    assert!((code as *const u64).is_aligned());

    let raw_slice =
        std::ptr::slice_from_raw_parts(code as *const u64, size / 8);
    // SAFETY: Code is not null and properly aligned.
    let instrs: &[u64] = unsafe { &*raw_slice };
    let instrs = trim_at_first_zero(instrs);

    let args = Args {
        arch: arch.try_into().unwrap(),
        print_hexdump: verbose,
        print_offset: verbose,
    };
    let mut fp_wrap = CFileWrapper(fp);

    // Ignore the result, nothing we can do here if it didn't work.
    let _ = disassemble(&mut fp_wrap, &args, instrs);
}

pub struct Args {
    pub arch: u8,
    pub print_hexdump: bool,
    pub print_offset: bool,
}

pub fn disassemble<W: Write>(
    f: &mut W,
    args: &Args,
    instrs: &[u64],
) -> std::io::Result<()> {
    let arch = args.arch;
    let mut print_ctx = v9::PrintCtx {
        pc_base: 0,
        fau32: false,
    };

    for instr in instrs {
        if args.print_offset {
            write!(f, "{:04x}:    ", print_ctx.pc_base)?;
        }
        if args.print_hexdump {
            write!(f, "{:016x}    ", instr)?;
        }
        match v9::try_decode(*instr, arch) {
            Ok(entry) => {
                v9::print_instr(entry, *instr, arch, f, &print_ctx)?;
                writeln!(f, "")?;
            }
            Err(err) => {
                writeln!(f, "{}", err)?;
            }
        }
        print_ctx.pc_base += 8;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::InvalidInstrError;
    use super::v9::{PrintCtx, print_instr, try_decode};
    use paste::paste;

    fn decode_to_string(
        val: u64,
        arch: u8,
        ctx: PrintCtx,
    ) -> Result<String, InvalidInstrError> {
        let mut buffer = Vec::new();

        match try_decode(val, arch) {
            Ok(instr) => {
                print_instr(instr, val, arch, &mut buffer, &ctx).unwrap();
                let result_string = String::from_utf8(buffer).unwrap();
                Ok(result_string)
            }
            Err(err) => Err(err),
        }
    }

    macro_rules! print_ctx {
        ($( $field:ident = $value:expr ),*) => {{
            let mut ctx: PrintCtx = Default::default();

            $(ctx.$field = $value;);*

            ctx
        }};
    }

    macro_rules! disasm_case {
        ($val:tt, $result:literal, $ctx:expr, $arch:literal) => {
            paste! {
                #[test]
                fn [<decode_ $val>]() {
                    let res = decode_to_string($val, $arch, $ctx);
                    assert!(res.is_ok());
                    assert_eq!(res.unwrap().as_str(), $result);
                }
            }
        };
        ($val:tt, $result:literal, $arch:literal) => {
            disasm_case!($val, $result, Default::default(), $arch);
        };
        ($val:tt, $result:literal, $ctx:expr) => {
            disasm_case!($val, $result, $ctx, 13u8);
        };
        ($val:tt, $result:literal) => {
            disasm_case!($val, $result, Default::default(), 13u8);
        };
    }

    disasm_case!(0x00a4c8d00000c048, "FADD.f32 r8, r8^.abs.neg, k0.neg");

    disasm_case!(
        0x00728a46303b903c,
        "LD_CHECKED_IMM.i96.slot0 @r10:r11:r12, [r60:r61], #0x490, r59"
    );

    disasm_case!(
        0x001fc00000001842,
        "BRANCH r2^, 0xbfb7",
        print_ctx!(pc_base = 0xbeef)
    );

    disasm_case!(0x001fc007fffffe5b, "BRANCH r27^, 0xfffffffffffffff8");

    disasm_case!(
        0x007f40083230fe0a,
        "BLEND.slot0.v4.f32 @r0:r1:r2:r3, [r10:r11], 0x7f8, r48"
    );

    disasm_case!(
        0x007f40043330fe0a,
        "BLEND.slot0.v4.f16 @r0:r1, [r10:r11], 0x7f8, r48"
    );

    disasm_case!(
        0x0920c0041fc70048,
        "ACMPXCHG.i32.slot0.wait0 @r7, @r0:r1, [r8^:r9^], #0x0"
    );

    disasm_case!(0x00b4c9015091c014, "AND.i32.not r9, r20, u8.w1");
    disasm_case!(
        0x00b4c9015091c015,
        "AND.i32.not r9, r21, u17",
        print_ctx!(fau32 = true)
    );

    // This one is ambiguous, the bit pattern matches FMUL_RSCALE as well.
    // It should be decoded as FADD_RSCALE.
    disasm_case!(0x0160c00404c0d001, "FADD_RSCALE.f32 r0, r1, k0.neg, r4");
    // If src1 is not #1.0, then it should become an FMUL_RSCALE.
    disasm_case!(0x0160c00404c00201, "FMUL_RSCALE.f32 r0, r1, r2, r4");
    // And if src2 is not 0 either, it should become FMA_RSCALE.
    disasm_case!(0x0160c00404030201, "FMA_RSCALE.f32 r0, r1, r2, r3.neg, r4");

    disasm_case!(
        0x092540b49ff00085,
        "TEX_FETCH.slot2.wait0.skip.tex2d.dst32.rgba @r48:r49:r50:r51, @r0:r1, u2.zext",
        14u8
    );
}
