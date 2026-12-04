// Copyright © 2026 Collabora, Ltd.
// Copyright © 2026 Arm Ltd.
// SPDX-License-Identifier: MIT

use crate::data_type::DataType;
pub use crate::isa_common::*;
use mesa_util::enum_as_u8::*;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ExecUnit {
    Cvt,
    Fma,
    Msg,
    Sfu,
}

pub struct InstructionSrcInfo<S: EnumAsU8> {
    pub allowed_swizzles: U8EnumSet<S, 2>,
    pub is_src64: bool,
    pub has_abs: bool,
    pub has_neg: bool,
    pub has_not: bool,
    // If it's a staging-register that reads
    // register_format/vecsize
    #[allow(dead_code)]
    pub has_vecsize: bool,
}

impl<S: EnumAsU8> InstructionSrcInfo<S> {
    #[allow(dead_code)]
    pub fn exists(&self) -> bool {
        !self.allowed_swizzles.is_empty()
    }
}

pub struct InstructionDstInfo<L: EnumAsU8> {
    pub is_sr: bool,
    pub allowed_lanes: U8EnumSet<L, 1>,
    // If it's a staging-register that reads
    // register_format/vecsize
    pub has_vecsize: bool,
}

pub struct InstructionInfo<S: EnumAsU8 + 'static, L: EnumAsU8 + 'static> {
    pub exec_unit: ExecUnit,
    pub exec_time: u8,
    pub is_message: bool,
    pub srcs: &'static [InstructionSrcInfo<S>],
    pub sr_src: Option<InstructionSrcInfo<S>>,
    pub dst: Option<InstructionDstInfo<L>>,
}

pub trait Instruction<S: EnumAsU8 + 'static, L: EnumAsU8 + 'static> {
    type Variant;

    fn get_info_for_variant(
        variant: Self::Variant,
        arch: u8,
    ) -> Option<&'static InstructionInfo<S, L>>;

    fn get_info(
        variant: impl TryInto<Self::Variant>,
        arch: u8,
    ) -> Option<&'static InstructionInfo<S, L>> {
        Self::get_info_for_variant(variant.try_into().ok()?, arch)
    }

    fn is_supported(variant: impl TryInto<Self::Variant>, arch: u8) -> bool {
        Self::get_info(variant, arch).is_some()
    }
}

#[derive(Clone, Copy)]
pub struct EncodedSrc<S: Copy> {
    pub encoded: u8,
    pub swizzle: S,
    pub abs: bool,
    pub neg: bool,
    pub not: bool,
}

#[derive(Clone, Copy)]
pub struct EncodedDst<L: Copy> {
    pub reg: u8,
    pub lanes: L,
}

#[derive(Clone, Copy)]
pub struct SrRead {
    pub index: u8,
    #[allow(dead_code)]
    pub count: u8,
    pub data_type: DataType,
}

#[derive(Clone, Copy)]
pub struct SrReadSwizzle<S: Copy> {
    pub index: u8,
    #[allow(dead_code)]
    pub count: u8,
    pub swizzle: S,
}

#[derive(Clone, Copy)]
pub struct SrWrite {
    pub index: u8,
    #[allow(dead_code)]
    pub count: u8,
    pub data_type: DataType,
}

#[derive(Clone, Copy)]
pub struct SrWriteLanes<L: Copy> {
    pub index: u8,
    #[allow(dead_code)]
    pub count: u8,
    pub lanes: L,
}

pub mod v9 {
    use kraid_proc_macros::*;
    gen_isa_encode!(9..=14);
}
