/*
 * Copyright 2026 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "compiler/brw/brw_compiler.h"
#include "compiler/brw/brw_eu.h"
#include "compiler/shader_enums.h"
#include "util/bitset.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/sparse_bitset.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "jay_opcodes.h"

struct jay_shader;

enum PACKED jay_file {
   /** Bit 0 of each file indicates whether it is uniform or not */
   JAY_UNIFORM = 0x1,

   /** General purpose registers: 32-bits values (per SIMT lane or uniform). */
   GPR = 0,
   UGPR = GPR | JAY_UNIFORM,

   /** Memory registers representing spilled values: 32-bits per SIMT lane. */
   MEM = 2,
   /* UMEM defeatured */

   /** Flags (predicates): 1-bit values (per SIMT lane or uniform) */
   FLAG = 4,
   UFLAG = FLAG | JAY_UNIFORM,

   /** Accumulators: 32-bits values (per SIMT lane or uniform) */
   ACCUM = 6,

   /** Address registers */
   J_ADDRESS = 8 | JAY_UNIFORM,

   /* Non-SSA files below: */

   /** "Scalar" ARF register for send gather */
   GATHER = 10 | JAY_UNIFORM,

   /** Inputs within Jay unit tests */
   TEST_FILE = 12,

   /** Architecture registers: direct access scalar */
   J_ARF = 12 | JAY_UNIFORM,

   /* Immediate value */
   J_IMM = 14 | JAY_UNIFORM,

   JAY_FILE_LAST = J_IMM,
   JAY_NUM_SSA_FILES = J_ADDRESS + 1,

   /* Set of files that the main RA (and not eg flag RA) allocates. */
   JAY_NUM_RA_FILES = ACCUM + 1,
   JAY_NUM_GRF_FILES = UGPR + 1,
};
static_assert(JAY_FILE_LAST <= 0b1111, "must fit in 4 bits (see jay_def)");

static inline enum jay_file
jay_normalize_uflag(enum jay_file x)
{
   return x == UFLAG ? FLAG : x;
}

#define jay_foreach_ssa_file(file)                                             \
   for (enum jay_file file = 0; file < JAY_NUM_SSA_FILES; ++file)

/* Value stuffed into the index field of instructions post-RA that are not
 * null (0) but do not have an associated SSA index (as they are post-RA).
 */
#define JAY_SENTINEL (0xffffffffu)

/* Maximum number of words in an jay_def */
#define JAY_MAX_DEF_LENGTH (256)

/* Maximum number of sources/destinations other than for phis */
#define JAY_MAX_SRCS                 (16)
#define JAY_MAX_DESTS                (2)
#define JAY_MAX_OPERANDS             (JAY_MAX_SRCS + JAY_MAX_DESTS)
#define JAY_MAX_FLAGS                (8)
#define JAY_MAX_SAMPLER_MESSAGE_SIZE (11)
#define JAY_MAX_PHYS_GRF             (256)
#define JAY_MAX_ACCUMS               (4)
#define JAY_NR_POSTRA_LIVE           (JAY_MAX_ACCUMS + (JAY_MAX_PHYS_GRF * 2))
#define JAY_MAX_GATHERS              (16)
#define JAY_NUM_UGPR                 (1024)
#define JAY_REG_BITS                 (16)

/* Reserved subregisters of a0 (in 16-bit register units). */
enum jay_address_subreg {
   JAY_ADDR_SEND_DESC = 0,
   JAY_ADDR_SEND_EX_DESC = 2,
   JAY_ADDR_SPILL = 4,
   JAY_ADDR_SHUFFLE_1X1 = 6,
};

/*
 * Represents the size of a single Jay index.
 */
enum jay_size {
   JAY_SIZE_16 = 0,
   JAY_SIZE_32 = 1,
};

/*
 * An jay_def represents a contiguous array of registers or a 32-bit immediate.
 * It is used for sources or (in restricted form) for destinations.
 */
typedef struct jay_def {
   /* Mode-dependent payload.
    *
    * File = IMMEDIATE: Immediate.
    * Collect = false: Base SSA index.
    * Collect = true: Pointer to SSA indices.
    *
    * SSA indices must be unique even across register files, so that we can
    * easily track them all in e.g. a bitfield without needing to have
    * separate data structures for each file.
    *
    * Each index represents a single 32-bit (or 1-bit if a predicate) value in
    * the specified register file. 64-bit or vec4 values use multiple indices.
    *
    * Index 0 is reserved as the null value.
    */
   uint32_t _payload;

   /* After register allocation, the register assigned to this def.
    *
    * Also used for additional pointer bits for collect pre-RA, which is why
    * this is as large as it is. Could be shrunk with more pointer compression.
    */
   unsigned reg:JAY_REG_BITS;

   /** The associated file (must be < JAY_NUM_SSA_FILES for SSA) */
   enum jay_file file:4;

   /* Represents either a negation or a bitwise inversion (depending on the
    * instruction type.)
    */
   bool negate:1;

   /* Represents absolute value (on floating point sources) */
   bool abs:1;

   /* Number of values minus 1 */
   unsigned num_values_m1:8;

   /* If true, collects many discontiguous SSA indices into a single def.
    * Requires file = GPR or file = UGPR. Cannot be used post-RA.
    *
    * Canonical form is required: the indices pointed to by the payload must NOT
    * be contiguous. Also, the payload is not owned by the def: the def may be
    * cheaply copied around, but mutating the payload requires copy-on-write and
    * maintaining the canonical form.
    */
   bool collect:1;

   /* The size of the individual SSA values. Unit for num_values_m1 */
   enum jay_size size:1;
} jay_def;
static_assert(sizeof(jay_def) == 8, "packed");

/*
 * Set the register for a def (called by RA only). This drops the collect
 * indices since we do not have space to encode both simultaneously.
 */
static inline void
jay_set_reg(jay_def *d, unsigned r)
{
   if (d->collect) {
      d->collect = false;
      d->_payload = JAY_SENTINEL;
   }

   d->reg = r;
}

static inline uint32_t
jay_base_index(jay_def d)
{
   assert(d.file != J_IMM && !d.collect);
   return d._payload;
}

/**
 * True if the value is null.
 */
static inline bool
jay_is_null(jay_def d)
{
   return d._payload == 0 && d.file != J_IMM && !d.collect;
}

static inline bool
jay_is_imm(jay_def d)
{
   return d.file == J_IMM;
}

/**
 * True if the def is a 1-bit flag regardless of whether it is uniform.
 */
static inline bool
jay_is_flag(jay_def d)
{
   return d.file == FLAG || d.file == UFLAG;
}

/**
 * Return the number of SSA indices referenced by a jay_def.
 */
static inline unsigned
jay_num_values(jay_def d)
{
   return jay_is_imm(d) || jay_is_null(d) ? 0 : (d.num_values_m1 + 1);
}

/**
 * Convert a size enum to a size in ISA registers. This is just powers of two
 * by construction.
 */
static inline unsigned
jay_size_regs(enum jay_size size)
{
   return 1u << size;
}

/**
 * Convert bit size <--> jay_size
 */
static inline enum jay_size
jay_size_from_bits(unsigned bits)
{
   assert(bits == 16 || bits == 32);
   return bits == 32 ? JAY_SIZE_32 : JAY_SIZE_16;
}

static inline unsigned
jay_size_to_bits(enum jay_size size)
{
   return jay_size_regs(size) * 16;
}

/**
 * Return the number of ISA registers referenced by a jay_def. ISA registers are
 * 16-bit in the new data model.
 */
static inline unsigned
jay_num_regs(jay_def d)
{
   return jay_size_regs(d.size) * jay_num_values(d);
}

/**
 * True if the def is an SSA def (and not, say, an arch register).
 */
static inline bool
jay_is_ssa(jay_def d)
{
   return d.file < JAY_NUM_SSA_FILES;
}

#define jay_foreach_comp(def, c)                                               \
   for (unsigned c = 0; c < jay_num_values(def); ++c)

#define jay_foreach_reg(def, c)                                                \
   for (unsigned c = def.reg; c < def.reg + jay_num_regs(def); ++c)

#define jay_foreach_comp_rev(def, c)                                           \
   for (signed c = jay_num_values(def) - 1; c >= 0; --c)

/*
 * Alias for jay_base_index for use with scalar defs.
 */
static inline uint32_t
jay_index(jay_def d)
{
   assert(jay_num_values(d) == 1);
   return jay_base_index(d);
}

/**
 * Return a reference to the array of indices of a collect source.
 */
static inline uint32_t *
_jay_collect_indices(jay_def d)
{
   assert(d.collect);

   /* reg has upper bits of the pointer */
   uint64_t payload = (((uint64_t) d.reg) << 32) | d._payload;
   return (uint32_t *) (uintptr_t) payload;
}

/**
 * Return the n'th channel of an SSA def.
 *
 * Note: this is specifically read-only. To mutate, use jay_set_channel.
 */
static inline uint32_t
jay_channel(jay_def d, unsigned c)
{
   assert(d.file != J_IMM);
   assert(c <= d.num_values_m1);

   if (likely(!d.collect)) {
      return jay_base_index(d) + c;
   } else {
      return _jay_collect_indices(d)[c];
   }
}

/**
 * Build a contiguous jay_def.
 */
static inline jay_def
jay_contiguous_def(enum jay_file file,
                   unsigned size,
                   uint32_t index,
                   unsigned count)
{
   assert(count > 0 && count <= JAY_MAX_DEF_LENGTH && "max def width");

   return (jay_def) {
      ._payload = index,
      .file = file,
      .num_values_m1 = count - 1,
      .size = jay_size_from_bits(size),
   };
}

/*
 * Construct an jay_def representing contiguous bare registers with no
 * associated SSA index, for use post-RA only.
 */
static inline jay_def
jay_bare_regs(enum jay_file file, unsigned size, uint16_t reg, unsigned count)
{
   assert(count > 0);
   return (jay_def) {
      ._payload = JAY_SENTINEL,
      .reg = reg,
      .file = file,
      .num_values_m1 = count - 1,
      .size = jay_size_from_bits(size),
   };
}

static inline jay_def
jay_bare_reg(enum jay_file file, unsigned size, uint16_t reg)
{
   return jay_bare_regs(file, size, reg, 1);
}

/*
 * Replaces a source, preserving the negate/abs if present.
 */
static inline void
jay_replace_src(jay_def *old, jay_def replacement)
{
   replacement.negate = old->negate;
   replacement.abs = old->abs;
   *old = replacement;
}

static inline jay_def
jay_scalar(enum jay_file file, unsigned size, uint32_t index)
{
   return jay_contiguous_def(file, size, index, 1);
}

static inline jay_def
jay_null()
{
   return jay_scalar(J_ARF, 32, 0);
}

/**
 * Return a contiguous subrange inside an SSA def.
 */
static inline jay_def
jay_extract_range(jay_def def, unsigned chan, unsigned count)
{
   assert(!jay_is_imm(def));
   assert((count == 1 || !def.collect) && "slicing collects unsupported");
   assert(chan + count <= jay_num_values(def));

   uint32_t base = jay_channel(def, chan);
   jay_replace_src(&def,
                   jay_contiguous_def(def.file, jay_size_to_bits(def.size),
                                      base, count));
   return def;
}

/**
 * Return a scalar SSA def equal to a single channel from an SSA def.
 */
static inline jay_def
jay_extract(jay_def def, unsigned chan)
{
   return jay_extract_range(def, chan, 1);
}

/**
 * Construct an immediate source from a raw 32-bit data pattern.
 */
static inline jay_def
jay_imm(uint32_t imm)
{
   return (jay_def) { ._payload = imm, .file = J_IMM };
}

/**
 * True if both jay_defs are equivalent up to source modifiers.
 */
static inline bool
jay_defs_equivalent(jay_def a, jay_def b)
{
   if (a.file != b.file ||
       a.num_values_m1 != b.num_values_m1 ||
       a.collect != b.collect ||
       a.size != b.size)
      return false;

   if (likely(!a.collect)) {
      /* Contiguous or immediate */
      return a._payload == b._payload && a.reg == b.reg;
   } else {
      /* Collect. Component-wise compare. */
      return !memcmp(_jay_collect_indices(a), _jay_collect_indices(b),
                     sizeof(uint32_t) * jay_num_values(a));
   }
}

/**
 * True if both registers are equal (for use post-RA).
 */
static inline bool
jay_regs_equal(jay_def a, jay_def b)
{
   return a.file == b.file &&
          a.num_values_m1 == b.num_values_m1 &&
          a.size == b.size &&
          a.reg == b.reg;
}

/**
 * Construct an immediate from a floating point constant.
 */
static inline jay_def
jay_imm_f(float imm)
{
   return jay_imm(fui(imm));
}

/**
 * Return the negation of a source.
 */
static inline jay_def
jay_negate(jay_def src)
{
   src.negate = !src.negate;
   return src;
}

/**
 * Return the absolute value of a source.
 */
static inline jay_def
jay_abs(jay_def src)
{
   src.negate = false;
   src.abs = true;
   return src;
}

/**
 * Returns true if the given source reads the same value in all lanes.
 */
static inline bool
jay_is_uniform(jay_def d)
{
   return d.file & JAY_UNIFORM;
}

static inline uint32_t
jay_as_uint(jay_def src)
{
   assert(jay_is_imm(src));
   return src._payload;
}

static inline bool
jay_is_zero(jay_def src)
{
   return jay_is_imm(src) && jay_as_uint(src) == 0;
}

/* Chosen so that sized type is the unsized type OR the number bits */
#define JAY_TYPE_BASE_MASK (128 | 2 | 4)

enum PACKED jay_type {
   JAY_TYPE_UNTYPED = 0,
   JAY_TYPE_U = 2,
   JAY_TYPE_S = 4,
   JAY_TYPE_F = 6,
   JAY_TYPE_BF = 128,

   /** Unsigned integers */
   JAY_TYPE_U64 = JAY_TYPE_U | 64,
   JAY_TYPE_U32 = JAY_TYPE_U | 32,
   JAY_TYPE_U16 = JAY_TYPE_U | 16,
   JAY_TYPE_U8 = JAY_TYPE_U | 8,
   JAY_TYPE_U1 = JAY_TYPE_U | 1,

   /** Signed integers */
   JAY_TYPE_S64 = JAY_TYPE_S | 64,
   JAY_TYPE_S32 = JAY_TYPE_S | 32,
   JAY_TYPE_S16 = JAY_TYPE_S | 16,
   JAY_TYPE_S8 = JAY_TYPE_S | 8,
   JAY_TYPE_S1 = JAY_TYPE_S | 1,

   /** IEEE floating point */
   JAY_TYPE_F64 = JAY_TYPE_F | 64,
   JAY_TYPE_F32 = JAY_TYPE_F | 32,
   JAY_TYPE_F16 = JAY_TYPE_F | 16,

   /** Other floating point variants */
   JAY_TYPE_BF16 = JAY_TYPE_BF | 16,
};
static_assert(sizeof(enum jay_type) == 1);

static inline enum jay_type
jay_type(enum jay_type base, unsigned bits)
{
   /* Normalize booleans */
   if (bits == 1) {
      base = JAY_TYPE_U;
   }

   return (enum jay_type)(base | bits);
}

static inline enum jay_type
jay_base_type(enum jay_type t)
{
   return (enum jay_type)(t & JAY_TYPE_BASE_MASK);
}

static inline unsigned
jay_type_size_bits(enum jay_type t)
{
   return t & ~JAY_TYPE_BASE_MASK;
}

static inline unsigned
jay_type_size_B(enum jay_type t)
{
   return jay_type_size_bits(t) / 8;
}

static inline enum jay_type
jay_type_rebase(enum jay_type t, enum jay_type new_base)
{
   return jay_type(new_base, jay_type_size_bits(t));
}

static inline enum jay_type
jay_type_resize(enum jay_type t, unsigned bits)
{
   return jay_type(jay_base_type(t), bits);
}

/**
 * Returns the number of 32-bit values needed to hold a type t.
 */
static inline unsigned
jay_type_vector_length(enum jay_type t)
{
   return jay_type_size_bits(t) == 64 ? 2 : 1;
}

static inline bool
jay_type_is_any_float(enum jay_type t)
{
   return jay_base_type(t) == JAY_TYPE_F || jay_base_type(t) == JAY_TYPE_BF;
}

/**
 * Representation of a shader instruction in the Jay IR.
 */
typedef struct jay_inst {
   struct list_head link;

   enum jay_opcode op;
   enum jay_type type; /**< execution type of the instruction */

   /** Software scoreboarding dependencies */
   gen_swsb dep;

   /** Number of sources */
   uint8_t num_srcs;

   /**
    * Number of sources used for predication. 0 means unpredicated, 1 means
    * predicated with no default values, 2/3 indicates default values.
    */
   uint8_t predication:2;

   /**
    * Indicates a uniform instruction executing on behalf of all active lanes.
    * This is validated against the files of the operands for correctness.
    */
   bool uniform:1;

   /**
    * Indicates a uniform instruction writing a flag but no UGPR that expects
    * the flag to replicate for all SIMD lanes. This is okay in our data model
    * but cannot be inferred from the files, so we have this sideband bit.
    */
   bool broadcast_flag:1;

   /**
    * Indicates a non-uniform instruction reading a flag that is known to be
    * uniform (defined in lane 0). Used for post-RA predication.
    */
   bool reads_uniform_flag:1;

   /**
    * Indicates an instruction writing a flag that must write 0 to bits for
    * inactive lanes (otherwise, inactive lanes get zeroes written). Lowered
    * post-RA, used to accelerate ballots.
    */
   bool zero_inactive:1;

   bool saturate:1;

   /**
    * Indicates the log2 number of SIMD splits. 0 for an instruction that's not
    * split, 1 to split SIMD32 to SIMD16, 2 to split SIMD32 to SIMD8.
    */
   unsigned simd_split:2;

   /*
    * Indicates the offset of the SIMD group executing this instruction in the
    * SIMD width of the instruction. E.g. with simd_offs = 1, simd_split = 1 in
    * a SIMD32 shader, this is equivalent to (16|M16).
    */
   unsigned simd_offs:3;

   uint8_t padding:4;

   gen_condition conditional_mod;

   jay_def cond_flag; /**< conditional flag */
   jay_def dst;

   jay_def src[];
} jay_inst;

static_assert(sizeof(jay_inst) == 24 + (sizeof(uintptr_t) * 2), "packed");

/*
 * Return the number of instruction set defined sources, ignoring implicit
 * predication and accumulator sources.
 */
static inline unsigned
jay_num_isa_srcs(const jay_inst *I)
{
   return I->num_srcs -
          I->predication -
          (I->op == JAY_OPCODE_SEL ||
           I->op == JAY_OPCODE_MACL ||
           I->op == JAY_OPCODE_MACH);
}

static inline bool
jay_uses_implicit_flag(const jay_inst *I)
{
   return I->predication ||
          !jay_is_null(I->cond_flag) ||
          I->op == JAY_OPCODE_SEL;
}

static inline bool
jay_uses_flag(const jay_inst *I)
{
   return jay_is_flag(I->dst) || jay_uses_implicit_flag(I);
}

static inline void
jay_remove_instruction(jay_inst *inst)
{
   list_del(&inst->link);
}

static inline bool
jay_has_src_mods(jay_inst *I, unsigned s)
{
   return jay_opcode_infos[I->op].src_mods & BITFIELD_BIT(s);
}

static inline jay_def *
jay_inst_get_predicate(jay_inst *I)
{
   assert(I->predication);
   return &I->src[I->num_srcs - I->predication];
}

/* Must be included late since it depends on jay_inst but the rest of this file
 * depends on the inline functions it defines.
 */
#include "jay_extra_info.h"

static inline enum jay_type
jay_src_type(const jay_inst *I, unsigned s)
{
   /* Predicates */
   if (s == (unsigned) (I->num_srcs - I->predication) ||
       (I->op == JAY_OPCODE_SEL && s == 2))
      return JAY_TYPE_U1;

   /* Conversions have an explicit source type, use that. */
   if (I->op == JAY_OPCODE_CVT)
      return jay_cvt_src_type(I);

   /* The byte index is 16-bit for all shuffles, the data depends on the type */
   if (I->op == JAY_OPCODE_SHUFFLE && s == 1) {
      return JAY_TYPE_U16;
   }

   if (I->op == JAY_OPCODE_UNPACK ||
       I->op == JAY_OPCODE_EXTRACT_BYTE_PER_8LANES) {
      return JAY_TYPE_U32;
   } else if (I->op == JAY_OPCODE_PACK) {
      return JAY_TYPE_U16;
   }

   /* 16-bit operand */
   if (!jay_type_is_any_float(I->type)) {
      if ((I->op == JAY_OPCODE_MUL_32X16 && s == 1) ||
          (I->op == JAY_OPCODE_MAD && s == 2)) {
         return jay_type_resize(I->type, jay_type_size_bits(I->type) / 2);
      }
   }

   if (I->op == JAY_OPCODE_SEND) {
      if (s < 3)
         return JAY_TYPE_U32;
      else
         return s < jay_send_split(I) ? jay_send_type_0(I) : jay_send_type_1(I);
   }

   /* Shifts are always small even with 64-bit destinations */
   if ((I->op == JAY_OPCODE_SHL ||
        I->op == JAY_OPCODE_SHR ||
        I->op == JAY_OPCODE_ASR) &&
       s == 1)
      return JAY_TYPE_U16;

   /* TODO: Do we want to allow zero-extension generally? */
   if (I->op == JAY_OPCODE_AND_U32_U16)
      return JAY_TYPE_U16;
   else if (I->op == JAY_OPCODE_AND_SN && s == 0)
      return jay_type(JAY_TYPE_S, jay_and_sN_n(I));

   /* Mixed-signedness integer dot product opcode */
   if (I->op == JAY_OPCODE_DP4A_SU && s == 2)
      return JAY_TYPE_U32;

   /* Indirect offset distinct from data type */
   if (I->op == JAY_OPCODE_SHUFFLE && s == 1)
      return JAY_TYPE_U32;

   /* TODO: *maybe* find a less janky way of handling mixed bfloat op type
    * restrictions? this *might* be the "least bad" option
    */
   if (I->type == JAY_TYPE_BF16) {
      /* Bspec 56640: src2 of 3-src instructions cannot be bfloat */
      if (jay_num_isa_srcs(I) == 3 && s == 2)
         return JAY_TYPE_F32;
      /* Bspec 56640: src1 of 2-src instructions involving multiplier
       * cannot be bfloat
       */
      if (jay_num_isa_srcs(I) == 2 && s == 1)
         return JAY_TYPE_F32;
   }

   /* Other instructions inherit the destination type. */
   return I->type;
}

static inline enum jay_type
jay_operand_type(const jay_inst *I, signed idx)
{
   return idx < 0 ? I->type : jay_src_type(I, idx);
}

enum PACKED jay_stride {
   JAY_STRIDE_2 = 0,
   JAY_STRIDE_4,
   JAY_STRIDE_8,
   JAY_NUM_STRIDES,
};

static inline unsigned
jay_stride_to_bits(enum jay_stride s)
{
   assert(s <= JAY_STRIDE_8);
   return 16 << s;
}

enum jay_stride jay_dst_stride_minmax(struct jay_shader *shander, jay_inst *I,
                                      bool do_max);
enum jay_stride jay_src_stride_minmax(struct jay_shader *shader, jay_inst *I,
                                      unsigned s, bool do_max);

#define jay_foreach_ra_file(file)                                              \
   for (enum jay_file file = 0; file < JAY_NUM_RA_FILES; ++file)

#define JAY_PARTITION_BLOCKS (7)

enum jay_block_type {
   JAY_BLOCK_NORMAL,

   /** A block suitable for EOT sends */
   JAY_BLOCK_EOT,

   /** A block reserved for post-RA spill lowering */
   JAY_BLOCK_SPILL,

   JAY_BLOCK_TYPES,
};

struct jay_register_block {
   /** First GRF mapped by this block */
   uint16_t start_grf;

   /** First GPR/UGPR mapped by this block */
   uint16_t start_gpr;

   /** Length of this block in GPRs/UGPRs */
   uint16_t len_gpr;

   /** For GPR blocks, stride of GPRs in this block. */
   enum jay_stride stride;

   /** Special feature of the block */
   enum jay_block_type type:3;

   /** Logarithmic split index. 0 full SIMD, 1 half-SIMD, 2 quarter */
   unsigned split:3;
};
static_assert(sizeof(struct jay_register_block) == 8, "packed");

struct jay_partition {
   struct jay_register_block blocks[JAY_NUM_RA_FILES][JAY_PARTITION_BLOCKS];
   unsigned nr_blocks[JAY_NUM_RA_FILES];

   /** Number of GPR/UGPRs per GRF, times 16. For example, 16 encodes SIMD16
    * 32-bit GPRs on Xe2 (1 GRF = 1 GPR). 256 encodes UGPRs (1 GRF = 16
    * UGPRs). 8 encodes SIMD32 32-bit GPRs on Xe2 (2 GRF = 1 GPR).
    */
   unsigned units_x16[JAY_NUM_RA_FILES];
};

static inline struct jay_register_block
jay_lookup_block(const struct jay_partition *p,
                 unsigned reg,
                 enum jay_file file)
{
   for (unsigned i = 0; i < p->nr_blocks[file]; ++i) {
      struct jay_register_block B = p->blocks[file][i];

      if (reg >= B.start_gpr && reg < B.start_gpr + B.len_gpr) {
         return B;
      }
   }

   UNREACHABLE("invalid reg");
}

/**
 * Representation of a shader in the Jay IR.
 */
typedef struct jay_shader {
   mesa_shader_stage stage;
   struct intel_shader_info info;
   struct list_head functions;
   const struct intel_device_info *devinfo;
   const struct jay_compile_params *params;
   debug_archiver *archiver;
   unsigned spills, fills;
   unsigned payload_gprs, payload_ugprs, push_grfs;

   /**
    * In a fragment shader, whether a helper invocation flag is tracked. Flag RA
    * must reserve the relevant flag.
    */
   bool helpers_tracked;

   /**
    * Efficient 64bit mode (Gfx35+)
    */
   bool use_efficient_64bit;

   /**
    * Ralloc linear context. Since we don't typically free as we go,
    * most allocations should go through this context for efficiency.
    */
   struct linear_ctx *lin_ctx;

   /* Dispatch width of the current compile: 8, 16, or 32. */
   unsigned dispatch_width;

   /**
    * Number of registers used across all functions in the shader. This is the
    * limit that must be allocated for the shader.
    */
   unsigned num_regs[JAY_NUM_SSA_FILES];

   /**
    * Register file partition chosen for the whole shader.
    */
   struct jay_partition partition;

   /** Current compilation phase (for printing & validation) */
   bool post_ra, post_acc;
} jay_shader;

static inline jay_shader *
jay_new_shader(void *memctx, mesa_shader_stage stage)
{
   jay_shader *s = rzalloc(memctx, jay_shader);
   s->stage = stage;
   s->lin_ctx = linear_context(s);
   list_inithead(&s->functions);
   return s;
}

static inline unsigned
jay_grf_size_B(jay_shader *s)
{
   return reg_unit(s->devinfo) * 32;
}

static inline unsigned
jay_ugpr_per_grf(jay_shader *s)
{
   return jay_grf_size_B(s) / 4;
}

static inline unsigned
jay_grf_per_gpr_at_width(jay_shader *s, unsigned width)
{
   assert(reg_unit(s->devinfo) == 1 || reg_unit(s->devinfo) == 2);
   return reg_unit(s->devinfo) == 2 ? (width / 16) : (width / 8);
}

static inline unsigned
jay_grf_per_gpr(jay_shader *s)
{
   return jay_grf_per_gpr_at_width(s, s->dispatch_width);
}

static inline unsigned
jay_ugpr_per_gpr(jay_shader *s)
{
   return jay_ugpr_per_grf(s) * jay_grf_per_gpr(s);
}

static inline unsigned
jay_phys_flag_per_virt(jay_shader *s)
{
   return s->dispatch_width == 32 ? 2 : 1;
}

/*
 * Returns whether an instruction will lower to a SEND post-RA: either a SEND or
 * a spill/fill that has not yet been lowered.
 */
static inline bool
jay_is_send_like(const jay_inst *I)
{
   if (I->op == JAY_OPCODE_MOV)
      return I->dst.file == MEM || I->src[0].file == MEM;
   else
      return I->op == JAY_OPCODE_SEND;
}

static inline bool
jay_inst_is_unordered(const struct intel_device_info *devinfo,
                      const jay_inst *I)
{
   return I->op == JAY_OPCODE_SEND ||
          I->op == JAY_OPCODE_DPAS ||
          (devinfo->ver < 20 && I->op == JAY_OPCODE_MATH) ||
          (devinfo->ver < 20 &&
           (I->type == JAY_TYPE_F64 || jay_src_type(I, 0) == JAY_TYPE_F64));
}

static inline bool
jay_clobbers_address_reg(const jay_inst *I)
{
   return I->op == JAY_OPCODE_SHUFFLE && I->src[1].file == GPR;
}

static inline bool
jay_type_is_float_or_64(enum jay_type type)
{
   return jay_type_is_any_float(type) || jay_type_size_bits(type) == 64;
}

/*
 * Return the required alignment for the register assigned to a destination.
 */
static inline unsigned
jay_dst_alignment(jay_shader *shader, const jay_inst *I)
{
   if (jay_is_flag(I->dst)) {
      return 1;
   }

   unsigned a = 1;

   /* "Destination must be 128-bit aligned for vector immediate types" */
   if (I->op == JAY_OPCODE_LANE_ID_8) {
      a = MAX2(a, 128 / 16);
   }

   /* SENDs write entire GRFs, so align UGPRs to GRFs. Similarly for any
    * instructions involving accumulators:
    *
    *    Register Regioning patterns where register data bit locations are
    *    changed between source and destination are not supported when an
    *    accumulator is used as an implicit source or an explicit source in an
    *    instruction.
    */
   if (I->dst.file == UGPR && (I->op == JAY_OPCODE_SEND ||
                               I->op == JAY_OPCODE_MUL_32 ||
                               I->op == JAY_OPCODE_COARSE_PIXEL_CORNERS)) {

      a = MAX2(a, jay_grf_size_B(shader) / 2);
   }

   /* Dword align fills to match the d16u32 requirements */
   if (I->op == JAY_OPCODE_MOV && I->src[0].file == MEM) {
      a = MAX2(a, 2);
   }

   /* Float and 64-bit source regions must preserve the LSB channel bit location
    * unless using scalar broadcast.
    */
   if ((jay_type_is_any_float(I->type) || jay_type_size_bits(I->type) == 64) &&
       I->uniform &&
       jay_num_regs(I->dst) > (jay_type_size_bits(I->type) / 16)) {
      a = MAX2(a, jay_grf_size_B(shader) / 2);
   }

   /* As above but for GPRs */
   /* Src2 restrictions: When Src2 is not a scalar, Src2 offset and Dst offset
    * must be aligned to the same word.
    */
   if ((jay_type_is_float_or_64(I->type) || I->num_srcs >= 3) &&
       I->dst.file == GPR &&
       (shader->dispatch_width < 32 || !jay_type_is_any_float(I->type))) {
      a = MAX2(a, 2);
   }

   /* Dword align half-float math. The hardware restriction seems a bit more
    * complicated than this but this should be ok.
    */
   if (I->op == JAY_OPCODE_MATH && I->dst.file == UGPR) {
      a = MAX2(a, 2);
   }

   /* "Conversion between HF and Integer must be DWord-aligned" */
   if ((I->type == JAY_TYPE_F16 &&
        !jay_type_is_any_float(jay_src_type(I, 0))) ||

       (jay_src_type(I, 0) == JAY_TYPE_F16 &&
        !jay_type_is_any_float(I->type))) {
      a = MAX2(a, 2);
   }

   /* Undocumented HW restriction: All operands to an operation involving
    * bfloats must be GRF-aligned.
    */
   if (I->type == JAY_TYPE_BF16) {
      a = MAX2(a, I->dst.file == UGPR ? jay_grf_size_B(shader) / 2 : 2);
   }

   /* On Xe3P, align vectorized UGPR binary operations to a whole GRF.
    * This keeps reduction operations using the same alignment for dst/src1.
    */
   if (shader->devinfo->ver >= 35 &&
       I->uniform &&
       jay_num_isa_srcs(I) == 2 &&
       jay_num_values(I->src[1]) > 1) {
      a = MAX2(a, jay_grf_size_B(shader) / 2);
   }

   bool is_any_operand_bf16 = false;
   for (size_t i = 0; i < I->num_srcs; i++) {
      if (jay_src_type(I, i) == JAY_TYPE_BF16) {
         is_any_operand_bf16 = true;
         break;
      }
   }

   if (is_any_operand_bf16 && I->dst.file == UGPR) {
      a = MAX2(a, jay_grf_size_B(shader) / 2);
   }

   /* If any source is 64-bit, align the destination to 64-bit too. As above. */
   return MAX2(a, jay_type_size_bits(jay_src_type(I, 0)) / 16);
}

/*
 * Return the required alignment for the register assigned to a given source.
 */
static inline unsigned
jay_src_alignment(jay_shader *shader, const jay_inst *I, unsigned s)
{
   if (jay_is_flag(I->src[s])) {
      return 1;
   }

   unsigned a = 1;

   /* SENDs operate on entire GRFs at a time, so align UGPRs to GRFs. */
   if (I->op == JAY_OPCODE_SEND && I->src[s].file == UGPR) {
      a = MAX2(a, jay_grf_size_B(shader) / 2);
   }

   /* Float and 64-bit source regions must preserve the LSB channel bit location
    * unless using scalar broadcast.
    */

   if ((jay_type_is_float_or_64(I->type) || s == 2) &&
       I->src[s].file == UGPR &&
       jay_num_regs(I->src[s]) >
          (jay_type_size_bits(jay_src_type(I, s)) / 16)) {
      a = MAX2(a, jay_grf_size_B(shader) / 2);
   }

   /* As above but for GPRs */
   if ((jay_type_is_float_or_64(I->type) || s == 2) &&
       I->src[s].file == GPR &&
       (shader->dispatch_width < 32 || !jay_type_is_any_float(I->type))) {
      a = MAX2(a, 2);
   }

   /* As above more generally for conversions */
   if (jay_type_is_float_or_64(I->type)) {
      a = MAX2(a, jay_type_size_bits(I->type) / 16);
   }

   /* Forbid "mov.u16 r114, r16.2<4>:u8". Special src0 restrictions. */
   if (jay_type_size_bits(jay_src_type(I, s)) == 8 &&
       jay_type_size_bits(I->type) > 8 &&
       s == 0) {
      a = MAX2(a, 2);
   }

   /* "Conversion between HF and Integer must be DWord-aligned" */
   if ((I->type == JAY_TYPE_F16 &&
        !jay_type_is_any_float(jay_src_type(I, s))) ||

       (jay_src_type(I, s) == JAY_TYPE_F16 &&
        !jay_type_is_any_float(I->type))) {
      a = MAX2(a, 2);
   }

   /* Dword align half-float math. The hardware restriction seems a bit more
    * complicated than this but this should be ok.
    */
   if (I->op == JAY_OPCODE_MATH && I->src[s].file == UGPR) {
      a = MAX2(a, 2);
   }

   /* Dword align spills to match the d16u32 requirements */
   if (I->op == JAY_OPCODE_MOV && I->dst.file == MEM) {
      a = MAX2(a, 2);
   }

   /* Undocumented HW restriction: All operands to an operation involving
    * bfloats must be GRF-aligned.
    */
   if (jay_src_type(I, s) == JAY_TYPE_BF16 || I->type == JAY_TYPE_BF16) {
      a = MAX2(a, I->src[s].file == UGPR ? jay_grf_size_B(shader) / 2 : 2);
   }

   return a;
}

unsigned jay_simd_split(const jay_shader *s, const jay_inst *I);

static inline enum jay_type
jay_flag_type_shader(const jay_shader *shader)
{
   /* Flags can only be addressed as UW or UD as ARF sources, so we use 16-bit
    * values for flags even in SIMD8 - going smaller is pointless and opens us
    * up to GEN's many wonderful byte regioning restrictions.
    */
   return jay_type(JAY_TYPE_U, MAX2(shader->dispatch_width, 16));
}

static inline unsigned
jay_simd_width_logical(const jay_shader *s, const jay_inst *I)
{
   /* Handle uniform SENDs with SIMD > 1 (e.g. for txf combining) */
   if (I->op == JAY_OPCODE_SEND && jay_send_explicit_simd_width(I) > 0) {
      return jay_send_explicit_simd_width(I);
   }

   bool simd1 = I->uniform && !I->broadcast_flag;

   /* Execute HALT at the full dispatch to do .all predication */
   simd1 &= !(I->op == JAY_OPCODE_HALT && jay_halt_predicate_all(I));

   unsigned base = simd1 ? 1 : s->dispatch_width;

   /* Handle vectors-of-UGPR operations with special care for bitsizes */
   enum jay_type type = I->type;
   if (type == JAY_TYPE_U1) {
      type = jay_flag_type_shader(s);
   }

   bool dst_size_from_src =
      I->op == JAY_OPCODE_MUL_32_PART || I->op == JAY_OPCODE_MULLH ||
      I->op == JAY_OPCODE_SWAP;
   unsigned type_size_B = jay_type_size_B(type);
   unsigned dst_size_B = dst_size_from_src ? jay_num_regs(I->src[0]) * 2 :
                                             jay_num_regs(I->dst) * 2;
   if (!type_size_B) {
      return base;
   }

   assert(util_is_aligned(dst_size_B, type_size_B));

   /* Special case for dst_size_B = 2, type_size_B = 1, which is scalar since
    * 8-bit gets padded to 16-bit register. This does mean we can't represent
    * i8vec2 in the IR but that should be fine.
    */
   if (base == 1 &&
       dst_size_B > type_size_B &&
       dst_size_B > 2 &&
       I->op != JAY_OPCODE_SEND) {
      assert(util_is_power_of_two_nonzero(dst_size_B));
      base = dst_size_B / type_size_B;
   }

   return base;
}

static inline unsigned
jay_simd_width_physical(jay_shader *s, const jay_inst *I)
{
   return jay_simd_width_logical(s, I) >> I->simd_split;
}

/*
 * Returns whether a given Jay instruction will map to a compressed GEN
 * instruction <==> an execution width exceeding the native SIMD width for
 * the platform. These require special handling.
 */
static inline bool
jay_is_compressed(jay_shader *shader, jay_inst *I)
{
   return jay_simd_width_logical(shader, I) > 8 * reg_unit(shader->devinfo);
}

/**
 * Representation of an (implemented) function in the Jay IR. This corresponds
 * to nir_function_impl in NIR.
 */
typedef struct jay_function {
   struct list_head link;

   /* Parent pointer for convenience */
   struct jay_shader *shader;

   /* Set of SSA indices of defs that are dead immediately after being written
    * (because they are never read but cannot be DCE'd).
    */
   BITSET_WORD *dead_defs;

   /* Register demand metadata calculated & used in RA */
   unsigned demand[JAY_NUM_SSA_FILES];

   unsigned num_blocks;
   struct list_head blocks;
   bool is_entrypoint;

   uint32_t ssa_alloc;
   bool prioritize_pressure;
} jay_function;

static inline jay_function *
jay_new_function(jay_shader *s)
{
   jay_function *f = rzalloc(s, jay_function);
   list_inithead(&f->blocks);

   f->shader = s;
   f->ssa_alloc = 1; /* skip null */

   list_add(&f->link, &s->functions);
   return f;
}

static inline jay_function *
jay_shader_get_entrypoint(jay_shader *s)
{
   /* TODO: Multifunction shaders */
   assert(list_is_singular(&s->functions));
   return list_first_entry(&s->functions, jay_function, link);
}

static inline unsigned
jay_num_flags(jay_shader *shader)
{
   if (shader->devinfo->ver < 20) {
      /* Even in SIMD8 mode, only 4 flags are usable */
      return shader->dispatch_width == 32 ? 2 : 4;
   } else {
      return shader->dispatch_width == 32 ? 4 : 8;
   }
}

static inline unsigned
jay_num_accums(jay_shader *shader)
{
   unsigned total_grf = shader->devinfo->verx10 < 125 ? 2 : 4;
   return total_grf / jay_grf_per_gpr(shader);
}

static inline enum jay_stride
jay_def_stride(const jay_shader *shader, jay_def x)
{
   assert(x.file == GPR);
   return jay_lookup_block(&shader->partition, x.reg, GPR).stride;
}

static inline unsigned
jay_flag_bits(jay_function *func)
{
   /* Flags can only be addressed as UW or UD as ARF sources, so we use 16-bit
    * values for flags even in SIMD8 - going smaller is pointless and opens us
    * up to GEN's many wonderful byte regioning restrictions.
    */
   return MAX2(func->shader->dispatch_width, 16);
}

static inline enum jay_type
jay_flag_type(jay_function *func)
{
   return jay_type(JAY_TYPE_U, jay_flag_bits(func));
}

/* Represents an allocated register number with file in the top 3 bits. */
typedef uint32_t jay_reg;

/**
 * Represents a contiguous set of registers that may be clobbered for lowering
 * swaps. We want to vectorize copy/swaps so having more contiguous temporaries
 * is better than a single one.
 */
struct jay_temp {
   jay_reg reg;
   uint16_t n;
} PACKED;

static_assert(sizeof(struct jay_temp) == 6);

/** Represents a set of registers that may be clobbered for lowering swaps */
struct jay_temp_regs {
   struct jay_temp gpr, gpr2, ugpr;
} PACKED;

/** Optimized dynamic array for storing predecessors/successors */
struct jay_cfg_edge {
   struct util_dynarray arr;
   void *_storage[2];
};

/** Indices of jay_block::cfg_edges */
enum jay_cfg_edge_type {
   JAY_LOGICAL_PREDS  = 0x00,
   JAY_PHYSICAL_PREDS = JAY_LOGICAL_PREDS | JAY_UNIFORM,
   JAY_LOGICAL_SUCCS  = 0x02,
   JAY_PHYSICAL_SUCCS = JAY_LOGICAL_SUCCS | JAY_UNIFORM,
   JAY_CFG_EDGE_MAX,
};

/**
 * A basic block representation
 */
typedef struct jay_block {
   struct list_head link;
   struct list_head instructions;

   /** Control flow graph */
   struct jay_cfg_edge cfg_edges[JAY_CFG_EDGE_MAX];

   /** Index of the block in source order */
   unsigned index;

   /** Liveness analysis results */
   struct u_sparse_bitset live_in;
   struct u_sparse_bitset live_out;

   BITSET_DECLARE(postra_gpr_live_in, JAY_NR_POSTRA_LIVE);
   BITSET_DECLARE(postra_gpr_live_out, JAY_NR_POSTRA_LIVE);

   /* Last-use bit for each non-null index in each source in each instruction in
    * the block, source order, left-to-right.
    */
   BITSET_WORD *last_use;

   /**
    * After register allocation but before going out-of-SSA, registers that
    * are free at the logical end of the block (before phi_src). These will
    * be clobbered by the out-of-SSA pass.
    */
   struct jay_temp_regs temps_out;

   /**
    * Is this block a logical loop header?  If not, all of its predecessors
    * precede it in source order.
    */
   bool loop_header;

   /**
    * Is this a physical loop header, in the sense of using a WHILE instruction?
    * This can be set without loop_header in the case of unconditional
    * termination.
    */
   bool physical_loop_header;

   /**
    * (Post-RA) Is this the jump target to terminate the thread early?
    * After an early exit, the lane masking of non-uniform instructions in
    * this block is unpredictable. See jay_to_binary().
    */
   bool eot_halt_target;

   /** True if all non-exited lanes execute this block together */
   bool uniform;

   /**
    * Normalized factor for how many times this block is estimated to execute,
    * used to weight static cycle count estimates.
    */
   float weight;

   /* Register demand metadata calculated for scheduling use */
   unsigned demand_max[JAY_NUM_SSA_FILES];
   unsigned demand_out[JAY_NUM_SSA_FILES];
} jay_block;

static void
_jay_block_destructor(void *_block)
{
   jay_block *block = (jay_block *) _block;
   for (unsigned i = 0; i < JAY_CFG_EDGE_MAX; ++i) {
      util_dynarray_fini(&block->cfg_edges[i].arr);
   }
}

static inline jay_block *
jay_new_block(jay_function *f, float weight)
{
   jay_block *block = rzalloc(f, jay_block);
   ralloc_set_destructor(block, &_jay_block_destructor);

   for (unsigned i = 0; i < JAY_CFG_EDGE_MAX; ++i) {
      util_dynarray_init_from_stack(&block->cfg_edges[i].arr,
                                    block->cfg_edges[i]._storage,
                                    sizeof(block->cfg_edges[i]._storage));
   }

   list_inithead(&block->instructions);

   block->index = f->num_blocks++;
   block->weight = weight;
   return block;
}

static inline bool
jay_op_is_control_flow(enum jay_opcode op)
{
   return op >= JAY_OPCODE_BRD && op <= JAY_OPCODE_HALT;
}

static inline struct util_dynarray *
jay_predecessors(jay_block *blk, enum jay_file file)
{
   return &blk->cfg_edges[JAY_LOGICAL_PREDS | (file & JAY_UNIFORM)].arr;
}

static inline struct util_dynarray *
jay_successors(jay_block *blk, enum jay_file file)
{
   return &blk->cfg_edges[JAY_LOGICAL_SUCCS | (file & JAY_UNIFORM)].arr;
}

static inline unsigned
jay_num_predecessors(jay_block *blk, enum jay_file file)
{
   return util_dynarray_num_elements(jay_predecessors(blk, file), jay_block *);
}

static inline unsigned
jay_num_successors(jay_block *blk, enum jay_file file)
{
   return util_dynarray_num_elements(jay_successors(blk, file), jay_block *);
}

static inline jay_block *
jay_first_predecessor(jay_block *block, enum jay_file file)
{
   if (jay_num_predecessors(block, file) == 0)
      return NULL;

   return *util_dynarray_element(jay_predecessors(block, file),
                                 struct jay_block *, 0);
}

/* Block worklist helpers */

#define jay_worklist_push_head(w, block) u_worklist_push_head(w, block, index)
#define jay_worklist_push_tail(w, block) u_worklist_push_tail(w, block, index)
#define jay_worklist_peek_head(w) u_worklist_peek_head(w, jay_block, index)
#define jay_worklist_pop_head(w)  u_worklist_pop_head(w, jay_block, index)
#define jay_worklist_peek_tail(w) u_worklist_peek_tail(w, jay_block, index)
#define jay_worklist_pop_tail(w)  u_worklist_pop_tail(w, jay_block, index)

/* Iterators */

#define jay_foreach_function(s, v)                                             \
   list_for_each_entry(jay_function, v, &s->functions, link)

#define jay_foreach_block(f, v)                                                \
   list_for_each_entry(jay_block, v, &f->blocks, link)

#define jay_foreach_block_safe(f, v)                                           \
   list_for_each_entry_safe(jay_block, v, &f->blocks, link)

#define jay_foreach_block_rev(f, v)                                            \
   list_for_each_entry_rev(jay_block, v, &f->blocks, link)

#define jay_foreach_block_safe_rev(f, v)                                       \
   list_for_each_entry_safe_rev(jay_block, v, &f->blocks, link)

#define jay_foreach_block_from(f, from, v)                                     \
   list_for_each_entry_from(jay_block, v, from, &f->blocks, link)

#define jay_foreach_block_from_rev(f, from, v)                                 \
   list_for_each_entry_from_rev(jay_block, v, from, &f->blocks, link)

#define jay_foreach_inst_in_block(block, v)                                    \
   list_for_each_entry(jay_inst, v, &(block)->instructions, link)

#define jay_foreach_inst_in_block_rev(block, v)                                \
   list_for_each_entry_rev(jay_inst, v, &(block)->instructions, link)

#define jay_foreach_inst_in_block_safe(block, v)                               \
   list_for_each_entry_safe(jay_inst, v, &(block)->instructions, link)

#define jay_foreach_inst_in_block_safe_rev(block, v)                           \
   list_for_each_entry_safe_rev(jay_inst, v, &(block)->instructions, link)

#define jay_foreach_inst_in_block_from(block, v, from)                         \
   list_for_each_entry_from(jay_inst, v, from, &(block)->instructions, link)

#define jay_foreach_inst_in_block_from_rev(block, v, from)                     \
   list_for_each_entry_from_rev(jay_inst, v, from, &(block)->instructions, link)

#define jay_foreach_inst_in_func(func, block, v)                               \
   jay_foreach_block(func, block)                                              \
      jay_foreach_inst_in_block(block, v)

#define jay_foreach_inst_in_func_rev(func, block, v)                           \
   jay_foreach_block_rev(func, block)                                          \
      jay_foreach_inst_in_block_rev(block, v)

#define jay_foreach_inst_in_func_safe(func, block, v)                          \
   jay_foreach_block(func, block)                                              \
      jay_foreach_inst_in_block_safe(block, v)

#define jay_foreach_inst_in_func_safe_rev(func, block, v)                      \
   jay_foreach_block_safe_rev(func, block)                                     \
      jay_foreach_inst_in_block_safe_rev(block, v)

#define jay_foreach_inst_in_shader(s, func, inst)                              \
   jay_foreach_function(s, func)                                               \
      jay_foreach_inst_in_func(func, v_block, inst)

#define jay_foreach_inst_in_shader_safe(s, func, inst)                         \
   jay_foreach_function(s, func)                                               \
      jay_foreach_inst_in_func_safe(func, v_block, inst)

#define jay_foreach_successor(blk, v, file)                                    \
   util_dynarray_foreach(jay_successors(blk, file), jay_block *, v)

#define jay_foreach_predecessor(blk, v, file)                                  \
   util_dynarray_foreach(jay_predecessors(blk, file), jay_block *, v)

#define jay_foreach_src(inst, s) for (unsigned s = 0; s < inst->num_srcs; ++s)

#define jay_foreach_src_rev(inst, s)                                           \
   for (signed s = inst->num_srcs - 1; s >= 0; --s)

#define jay_foreach_ssa_src(I, s)                                              \
   jay_foreach_src(I, s)                                                       \
      if (jay_is_ssa(I->src[s]) && !jay_is_null(I->src[s]))

#define jay_foreach_ssa_src_rev(I, s)                                          \
   jay_foreach_src_rev(I, s)                                                   \
      if (jay_is_ssa(I->src[s]) && !jay_is_null(I->src[s]))

#define jay_foreach_index(def, c, idx)                                         \
   jay_foreach_comp(def, c)                                                    \
      for (uint32_t idx = jay_channel(def, c); idx != 0; idx = 0)

#define jay_foreach_index_rev(def, c, idx)                                     \
   jay_foreach_comp_rev(def, c)                                                \
      for (uint32_t idx = jay_channel(def, c); idx != 0; idx = 0)

#define jay_foreach_src_index(I, s, c, i)                                      \
   jay_foreach_ssa_src(I, s)                                                   \
      jay_foreach_index(I->src[s], c, i)

#define jay_foreach_src_index_rev(I, s, c, i)                                  \
   jay_foreach_ssa_src_rev(I, s)                                               \
      jay_foreach_index_rev(I->src[s], c, i)

#define jay_foreach_dst(I, d)                                                  \
   for (unsigned _d = 0; _d < 2; ++_d)                                         \
      for (jay_def d = (_d ? I->cond_flag : I->dst); !jay_is_null(d);          \
           d = jay_null())

#define jay_foreach_dst_index(I, d, i)                                         \
   jay_foreach_dst(I, d)                                                       \
      jay_foreach_index(d, _c, i)

/*
 * Phi iterators take advantage of the known position of phis in the block.
 */
#define jay_foreach_phi_src_in_block(block, phi)                               \
   jay_foreach_inst_in_block_safe_rev(block, phi)                              \
      if (jay_op_is_control_flow(phi->op))                                     \
         continue;                                                             \
      else if (phi->op != JAY_OPCODE_PHI_SRC)                                  \
         break;                                                                \
      else

#define jay_foreach_phi_dst_in_block(block, phi)                               \
   jay_foreach_inst_in_block(block, phi)                                       \
      if (phi->op != JAY_OPCODE_PHI_DST)                                       \
         break;                                                                \
      else

#define jay_foreach_preload(func, preload)                                     \
   jay_foreach_inst_in_block_safe(jay_first_block(func), preload)              \
      if (I->op != JAY_OPCODE_PRELOAD)                                         \
         break;                                                                \
      else

static inline jay_block *
jay_first_block(jay_function *f)
{
   assert(!list_is_empty(&f->blocks));
   return list_first_entry(&f->blocks, jay_block, link);
}

static inline jay_inst *
jay_first_inst(jay_block *block)
{
   if (list_is_empty(&block->instructions))
      return NULL;
   else
      return list_first_entry(&block->instructions, jay_inst, link);
}

static inline jay_block *
jay_first_successor(jay_block *block, enum jay_file file)
{
   if (!jay_num_successors(block, file))
      return NULL;
   else
      return *util_dynarray_element(jay_successors(block, file),
                                    jay_block *, 0);
}

static inline jay_block *
jay_last_block(jay_function *f)
{
   if (list_is_empty(&f->blocks))
      return NULL;
   else
      return list_last_entry(&f->blocks, jay_block, link);
}

static inline jay_inst *
jay_last_inst(jay_block *block)
{
   if (list_is_empty(&block->instructions))
      return NULL;
   else
      return list_last_entry(&block->instructions, jay_inst, link);
}

/**
 * Returns the control flow instruction at the end of a block or NULL.
 */
static inline jay_inst *
jay_block_ending_jump(jay_block *block)
{
   jay_inst *last = NULL;

   jay_foreach_inst_in_block_rev(block, I) {
      if (!jay_op_is_control_flow(I->op)) {
         break;
      }

      last = I;
   }

   return last;
}

static inline jay_block *
jay_next_block(jay_block *block)
{
   return list_first_entry(&(block->link), jay_block, link);
}

static inline bool
jay_cfg_has_edge(jay_block *pred, jay_block *succ, enum jay_file file)
{
   jay_foreach_successor(pred, existing_succ, file) {
      if (succ == *existing_succ) {
         return true;
      }
   }

   return false;
}

static inline void
jay_block_add_successor(jay_block *block, jay_block *succ, enum jay_file file)
{
   /* Prune duplicate successors so the caller doesn't need to worry */
   if (jay_cfg_has_edge(block, succ, file)) {
      return;
   }

   assert(((file & JAY_UNIFORM) || jay_num_successors(block, file) < 2) &&
          "at most 2 logical successors");

   util_dynarray_append(jay_successors(block, file), succ);
   util_dynarray_append(jay_predecessors(succ, file), block);

   /* All logical CFG edges are also physical CFG edges */
   if (file == GPR) {
      jay_block_add_successor(block, succ, UGPR);
   }
}

static inline unsigned
jay_source_last_use_bit(const jay_def *srcs, unsigned src_idx)
{
   assert(jay_is_ssa(srcs[src_idx]) && "precondition");
   unsigned i = 0;

   for (unsigned s = 0; s < src_idx; ++s) {
      if (jay_is_ssa(srcs[s])) {
         jay_foreach_index(srcs[s], c, idx) {
            i++;
         }
      }
   }

   return i;
}

/* Helper to run a pass */
#define JAY_PASS(shader, pass, ...)                                            \
   do {                                                                        \
      pass(shader, ##__VA_ARGS__);                                             \
      jay_archive(shader, #pass, __COUNTER__);                                 \
      jay_validate(shader, #pass);                                             \
   } while (0)

#define JAY_TRY_PASS(shader, pass, ...)                                        \
   ({                                                                          \
      bool _ok = pass(shader, ##__VA_ARGS__);                                  \
      if (_ok) {                                                               \
         jay_archive(shader, #pass, __COUNTER__);                              \
         jay_validate(shader, #pass);                                          \
      }                                                                        \
      _ok;                                                                     \
   })

#define JAY_DEFINE_FUNCTION_PASS(name, per_func)                               \
   void name(jay_shader *s)                                                    \
   {                                                                           \
      jay_foreach_function(s, f) {                                             \
         per_func(f);                                                          \
      }                                                                        \
   }

/* Used for post-RA tracking ranges of all register files */
struct jay_footprint {
   unsigned base, width, stride, count;
};

#define jay_foreach_in_footprint(fp, key)                                      \
   for (unsigned _group = 0; _group < fp.count; ++_group)                      \
      for (unsigned key = fp.base + (_group * fp.stride);                      \
           key < fp.base + (_group * fp.stride) + fp.width; ++key)

/* TODO: Optimize these */
static inline void
jay_footprint_set(BITSET_WORD *bitset, struct jay_footprint fp)
{
   jay_foreach_in_footprint(fp, key) {
      BITSET_SET(bitset, key);
   }
}

static inline bool
jay_footprint_test(BITSET_WORD *bitset, struct jay_footprint fp)
{
   bool x = false;

   jay_foreach_in_footprint(fp, key) {
      x |= BITSET_TEST(bitset, key);
   }

   return x;
}

static inline unsigned
jay_footprint_base(jay_shader *shader, enum jay_file file)
{
   return (file > GPR ? (shader->num_regs[GPR] * jay_grf_per_gpr(shader)) : 0) +
          (file > UGPR ? shader->num_regs[UGPR] : 0) +
          (file > FLAG ? shader->num_regs[FLAG] : 0) +
          (file > ACCUM ? 2 * JAY_MAX_ACCUMS : 0) +
          (file > GATHER ? JAY_MAX_GATHERS : 0);
}

static inline struct jay_footprint
jay_def_to_footprint(jay_function *func,
                     jay_inst *I,
                     jay_def x,
                     enum jay_type type)
{
   struct jay_footprint r = { 0 };

   if (x.file == GPR ||
       x.file == UGPR ||
       x.file == ACCUM ||
       x.file == FLAG ||
       x.file == GATHER) {
      r.base = jay_footprint_base(func->shader, x.file) + x.reg;
      r.count = 1;
      r.width = jay_num_regs(x);

      if (x.file == ACCUM && !jay_type_is_any_float(type)) {
         assert(x.reg == 0 && r.width == 2 && "only acc0 used with integers");
         r.width = (func->shader->dispatch_width < 32) ? 4 : 2;
      }

      if (x.file == GPR) {
         unsigned split = I->simd_split, offs = I->simd_offs;

         /* Cross-lane access needs to wait on the whole subgroup */
         if (jay_opcode_infos[I->op].shuffle) {
            split = 0;
            offs = 0;
         }

         /* Model the GPR block logically from the perspective of a single lane,
          * with the entire block duplicated for each modelled SIMD. This could
          * be optimized later but it's simple and obviously correct.
          */
         r.stride = func->shader->num_regs[GPR];
         r.count = MAX2(jay_grf_per_gpr(func->shader) >> split, 1);
         r.base += (r.stride * r.count * offs);
         r.width = jay_num_regs(x);
      }
   }

   return r;
}

/* Ideally, the compiler output should be deterministic, hashing the block index
 * is a decent way to choose a randomized starting point.
 */
static inline unsigned
hash_block_index(const jay_block *block)
{
   unsigned index = block->index;
   index ^= index >> 16;
   index *= 0x85ebca6b;
   index ^= index >> 13;
   index *= 0xc2b2ae35;
   index ^= index >> 16;
   return index;
}
