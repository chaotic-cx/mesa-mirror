# etnaviv image layout library (eil)

Etnaviv image layout library is a independent small library for working with the various
surface formats supported by Vivante hardware. It provides an API that is intependent
of OpenGL and Vulkan.

It is inspired by intel's isl and a asahi's ail, that aim to do the same
thing.

## Units

Like isl and ail, eil names the unit of a value in a suffix.

**Bytes (B)**: 8 bits.

**Pixels (px)**: The width, height and depth passed to eil. They do not depend
on the sample count.

**Samples (sa)**: With multisampling a pixel has more than one sample. The
padded width and height of a level are counted in samples.

## Image layout

eil only computes. It does not allocate or map memory. A padded size is the
size of a level after it was aligned for the tiling and the resolve engine.

`eil_select_tiling()` chooses the tiling of a new image and
`eil_select_modifier()` the best modifier of a list.

`eil_layout_init()` computes the layout of an image for a given tiling: the
padding, the HALIGN value of the sampler and the offset, stride and size of
every mip level.

The results depend on the features of the GPU core, so these functions take a
`struct etna_core_info`.
