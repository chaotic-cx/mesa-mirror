@localsize 1, 1, 1
@buf 4 (c1.x) 0
mov.u32u32 r0.x, 0x3a306
mov.u32u32 r1.x, c1.x
(rpt5)nop
stg.u32 g[r1.x], r0.x, 1
nop(sy)
end
nop
