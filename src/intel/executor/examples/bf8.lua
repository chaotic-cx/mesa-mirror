if not devinfo.has_fp8 then
    error("BF8 conversion is not supported on this device")
end

local hf = {
    [0] = 0x0000, -- +0
    0x8000, -- -0
    0x0400, -- smallest +normal
    0x8400, -- smallest -normal
    0x7bff, -- largest +normal
    0xfbff, -- largest -normal
    0x7c00, -- +inf
    0xfc00, -- -inf
    0x7e00, -- qNaN
    0x7c01, -- sNaN
    0x0001, -- smallest +subnormal
    0x8001, -- smallest -subnormal
    0x3c00, -- 1.0
    0xbc00, -- -1.0
    0x4000, -- 2.0
    0xc000, -- -2.0
}

local expected_hf = {
    [0] = hf[0],
    hf[1],
    hf[2],
    hf[3],
    0x7c00, -- largest +normal: overflows to +INF
    0xfc00, -- largest -normal: overflows to -INF
    hf[6],
    hf[7],
    0x7fff, -- qNaN: becomes +NaN
    0x7fff, -- sNaN: becomes +NaN
    0x0000, -- smallest +subnormal: underflows to +0
    0x8000, -- smallest -subnormal: underflows to -0
    hf[12],
    hf[13],
    hf[14],
    hf[15],
}

local input = alloc(hf, "input")
local count = #input
local expected_bf8 = {}
for i = 0, count - 1 do
    expected_bf8[i] = expected_hf[i] >> 8
end
local result_bf8 = alloc(count + 16, {name = "result_bf8", fill = 0xdeadbeef})
local result_hf = alloc(count + 16, {name = "result_hf", fill = 0xdeadbeef})

execute {
    src = [[
        @param simd 16
        @param autoswsb

        // Preserve HF output denorms when expanding BF8.
        (W) or (1) cr0.0<1>:ud cr0.0<0;1,0>:ud 0x400:ud

        @id r3
        @addr r6 input r3
        @load r8 r6
        mov (16) r4<1>:uw r8<16;8,2>:uw

        @syncnop
        (W) mov (16) r10<1>:bf8 r4<8;8,1>:hf
        @syncnop
        mov (16) r42<1>:ud r10<8;8,1>:ub
        @addr r8 result_bf8 r3
        @store r8 r42

        (W) mov (16) r11<1>:hf r10<8;8,1>:bf8
        @syncnop
        mov (16) r41<1>:ud r11<2;2,1>:uw
        @addr r6 result_hf r3
        @store r6 r41
        @eot
    ]]
}

for i = 0, count - 1 do
    assert(result_bf8[i] == expected_bf8[i],
           string.format("BF8 mismatch at element %d: got 0x%02x, expected 0x%02x",
                         i, result_bf8[i], expected_bf8[i]))
    assert(result_hf[i] == expected_hf[i],
           string.format("HF mismatch at element %d: got 0x%04x, expected 0x%04x",
                         i, result_hf[i], expected_hf[i]))
end
for i = count, count + 15 do
    assert(result_bf8[i] == 0xdeadbeef and result_hf[i] == 0xdeadbeef,
           "Changed an output guard")
end
print("BF8: all 16 encodings and HF round-trip results match")
