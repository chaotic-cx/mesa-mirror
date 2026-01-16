if not devinfo.has_fp8 or not devinfo.has_dpas then
  error("BF8 DPAS requires FP8 and DPAS support")
end

local gen = require("mod/gen")
local matrix = require("mod/matrix")

-- Similar to the constants used for VK_KHR_cooperative_matrix.
local M = 8
local N = 16
local K = 32

local one_bf8 = 0x3C  -- BF8 representation of 1.0

local A = matrix.new(M, K, one_bf8)
local B = matrix.new_diag(K, N, one_bf8)
local C = matrix.new(M, N, 0)

-- Note: when tinkering with values, use set() method to set
-- values, e.g.
--
-- A:set(0, 2, 0x40)

-- Calculate A * B + C.  A and B are BF8 values, C and the result
-- are F values.
--
local buf = alloc(M * N, { fill = 0 })

execute {
  src =
    [[@param autoswsb

]]
    .. gen.mov_grf("ub", 10, A:to_row_major())

    -- For `src1`, the source representing the B matrix, DPAS expects
    -- the values to be in a layout that looks like an "interleaved"
    -- row major.  Elements from `packing_factor` rows are packed
    -- together.
    --
    -- For BF8, OPS_PER_CHAN=4, so packing_factor=4.
    --
    -- See mod/matrix.lua for details on that format.
    --
    .. gen.mov_grf("ub", 20, B:to_interleaved_row_major(4))

    .. gen.mov_grf("f",  30, C:to_row_major())
    .. [[

    dpas.8x8 (16) r40<1>:f r30:f r20:bf8 r10:bf8
    @syncnop

    ]]

    .. gen.write_grfs(40, 8, "buf0")
    .. [[

    @eot

    ]],
}

local r = matrix.from_row_major_buffer(M, N, buf:read(M * N))
r:print("0x%08x")
