if not devinfo.has_bfloat16 then
    error("BF16 conversion is not supported on this device")
end

local f32 = {
    [0] = 0x00000000, -- +0
    0x80000000, -- -0
    0x3f800000, -- 1.0
    0xbf800000, -- -1.0
    0x40000000, -- 2.0
    0xc0000000, -- -2.0
    0x7f800000, -- +Inf
    0xff800000, -- -Inf
    0x7fc00000, -- +qNaN
    0xffc00000, -- -qNaN
    0x00800000, -- Smallest +F32 normal
    0x80800000, -- Smallest -F32 normal
    0x00000001, -- Smallest +F32 subnormal
    0x80000001, -- Smallest -F32 subnormal
    0x00010000, -- Smallest +BF16 subnormal
    0x80010000, -- Smallest -BF16 subnormal
    0x007f0000, -- Largest +BF16 subnormal
    0x807f0000, -- Largest -BF16 subnormal
    0x7f7f0000, -- Largest +BF16 normal
    0xff7f0000, -- Largest -BF16 normal
    0x7f7fffff, -- Largest +F32 normal
    0xff7fffff, -- Largest -F32 normal
    0x3f808000, -- Tie with an even lower BF16 mantissa
    0x3f818000, -- Tie with an odd lower BF16 mantissa
    0x3f807fff, -- Just below the positive tie
    0x3f808001, -- Just above the positive tie
    0xbf808000, -- Negative tie with an even lower BF16 mantissa
    0xbf818000, -- Negative tie with an odd lower BF16 mantissa
    0xbf807fff, -- Just below the negative tie in magnitude
    0xbf808001, -- Just above the negative tie in magnitude
    0x3eaaaaab, -- 1/3
    0xbeaaaaab, -- -1/3
}

local expected_f32 = {
    [0] = f32[0],
    f32[1],
    f32[2],
    f32[3],
    f32[4],
    f32[5],
    f32[6],
    f32[7],
    f32[8],
    f32[9],
    f32[10],
    f32[11],
    0x00000000, -- Underflows to +0.
    0x80000000, -- Underflows to -0.
    f32[14],
    f32[15],
    f32[16],
    f32[17],
    f32[18],
    f32[19],
    0x7f800000, -- Overflows to +Inf.
    0xff800000, -- Overflows to -Inf.
    0x3f800000, -- The even tie rounds down.
    0x3f820000, -- The odd tie rounds up.
    0x3f800000, -- Rounds down below the tie.
    0x3f810000, -- Rounds up above the tie.
    0xbf800000, -- The even negative tie rounds toward zero.
    0xbf820000, -- The odd negative tie rounds away from zero.
    0xbf800000, -- Rounds toward zero below the tie in magnitude.
    0xbf810000, -- Rounds away from zero above the tie in magnitude.
    0x3eab0000, -- Rounds to the nearest BF16 value.
    0xbeab0000, -- Rounds to the nearest BF16 value.
}

local input = alloc(f32, "input")
local count = #input
local expected_bf16 = {}
for i = 0, count - 1 do
    expected_bf16[i] = expected_f32[i] >> 16
end
local result_bf16 = alloc(count + 16, {name = "result_bf16", fill = 0xdeadbeef})
local result_f32 = alloc(count + 16, {name = "result_f32", fill = 0xdeadbeef})

local simd = devinfo.ver >= 20 and 16 or 8
for first = 0, count - 1, simd do
    execute {src = string.format([[
        @param simd %d
        @param autoswsb

        // Preserve F32 output denorms when expanding BF16.
        (W) or (1) cr0.0<1>:ud cr0.0<0;1,0>:ud 0x80:ud

        @id r2
        (W) add (%d) r2:ud r2:ud 0x%x:ud
        @addr r6 input r2
        @load r8 r6

        // The unpacked BF16 destination also works before Gfx35.
        (W) mov (%d) r10<2>:bf r8<8;8,1>:f
        @syncnop
        mov (%d) r40:ud r10<16;8,2>:uw
        @addr r6 result_bf16 r2
        @store r6 r40

        mov (%d) r12<1>:uw r10<16;8,2>:uw
        @syncnop
        (W) mov (%d) r20:f r12<8;8,1>:bf
        @syncnop
        @addr r6 result_f32 r2
        @store r6 r20
        @eot
    ]], simd, simd, first, simd, simd, simd, simd)}
end

for i = 0, count - 1 do
    assert(result_bf16[i] == expected_bf16[i],
           string.format("BF16 mismatch at element %d: got 0x%04x, expected 0x%04x",
                         i, result_bf16[i], expected_bf16[i]))
    assert(result_f32[i] == expected_f32[i],
           string.format("F32 mismatch at element %d: got 0x%08x, expected 0x%08x",
                         i, result_f32[i], expected_f32[i]))
end
for i = count, count + 15 do
    assert(result_bf16[i] == 0xdeadbeef and result_f32[i] == 0xdeadbeef,
           "Changed an output guard")
end
print("BF16: all 32 encodings and F32 round-trip results match")
