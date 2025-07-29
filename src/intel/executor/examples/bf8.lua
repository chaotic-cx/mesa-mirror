if not devinfo.has_fp8 then
    error("BF8 conversion is not supported on this device")
end

local r = alloc(16)

execute {
    src = [[
        @param simd 16
        @param autoswsb

        @id      r3
        @addr    r6 buf0 r3

        mov (1)  r4<1>:uw     0x0000:uw // +0
        mov (1)  r4.1<1>:uw   0x8000:uw // -0
        mov (1)  r4.2<1>:uw   0x0400:uw // smallest +normal
        mov (1)  r4.3<1>:uw   0x8400:uw // smallest -normal
        mov (1)  r4.4<1>:uw   0x7bff:uw // largest +normal
        mov (1)  r4.5<1>:uw   0xfbff:uw // largest -normal
        mov (1)  r4.6<1>:uw   0x7c00:uw // +inf
        mov (1)  r4.7<1>:uw   0xfc00:uw // -inf
        mov (1)  r4.8<1>:uw   0x7e00:uw // qNaN
        mov (1)  r4.9<1>:uw   0x7c01:uw // sNaN
        mov (1)  r4.10<1>:uw  0x0001:uw // smallest +subnormal
        mov (1)  r4.11<1>:uw  0x8001:uw // smallest -subnormal
        mov (1)  r4.12<1>:uw  0x3c00:uw // 1.0
        mov (1)  r4.13<1>:uw  0xbc00:uw // -1.0
        mov (1)  r4.14<1>:uw  0x4000:uw // 2.0
        mov (1)  r4.15<1>:uw  0xc000:uw // -2.0

        @syncnop
        (W) mov (16) r10<1>:bf8 r4<8;8,1>:hf

        @syncnop
        (W) mov (16) r11<1>:hf r10<8;8,1>:bf8

        @syncnop
        mov (16) r41<1>:ud r11<2;2,1>:uw
        @store r6 r41

        @eot
    ]]
}

expected = {
    [0] = 0x0000, -- +0: preserved
    0x8000, -- -0: preserved
    0x0400, -- smallest +normal: preserved
    0x8400, -- smallest -normal: preserved
    0x7c00, -- largest +normal: overflows to +INF
    0xfc00, -- largest -normal: overflows to -INF
    0x7c00, -- +inf: preserved as +INF
    0xfc00, -- -inf: preserved as -INF
    0x7fff, -- qNaN: becomes +NaN
    0x7fff, -- sNaN: becomes +NaN
    0x0000, -- smallest +subnormal: underflows to +0
    0x8000, -- smallest -subnormal: underflows to -0
    0x3c00, -- 1.0: preserved
    0xbc00, -- -1.0: preserved
    0x4000, -- 2.0: preserved
    0xc000  -- -2.0: preserved
}

print("result (HF bit pattern)")
dump(r, 16)

print("expected (HF bit pattern)")
dump(expected, 16)

for i = 0, 15 do
    if (r[i] & 0xFFFF) ~= (expected[i] & 0xFFFF) then
        error(string.format("Mismatch at lane %d: result=0x%04x expected=0x%04x", i, r[i] & 0xFFFF, expected[i] & 0xFFFF))
    end
end
    print("OK")
