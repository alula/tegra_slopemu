# yuzu shader recompiler and ASTC decoder

The Maxwell shader recompiler from yuzu, used by the GM20B GPU model to
translate guest shaders to Metal's shading language (`backend/msl/`, written
for swvm after yuzu's GLSL backend), and yuzu's ASTC texture decoder.

- Upstream: yuzu, commit 7d9470c2d5f601f50156d2242787a432740068d1 (2024-02-23)
- License: GPL-2.0-or-later, except the ASTC decoder (Apache-2.0); every
  file keeps its SPDX header.

## What was copied

From `src/shader_recompiler`: the top-level headers, `frontend/` (IR and
Maxwell decoder and translator), `ir_opt/` and `backend/bindings.h`. The
GLSL, SPIR-V and GLASM backends, the precompiled headers and the passes for
hosts or features this one is not or has not (64-bit integers in halves,
barriers out of branches, layers as generics, demotes put last, rescaled
targets, verification) are left out, and with them `Profile` and
`HostTranslateInfo`: the only host is Metal.

From `src/video_core/textures`: `astc.cpp` and `astc.h`, the ASTC decoder
(derived from FasTC, Apache-2.0, as noted in its header).

From `src/common`: only the headers the recompiler includes, plus
`logging`, reduced to what it uses.

## Changes from upstream

The code needs nothing beyond the C++20 standard library.

- fmt is replaced by `std::format`. Formatter specializations are
  `std::formatter` with a const `format()`; `fmt::runtime` call sites use
  `std::vformat`.
- `boost::container::small_vector` and `static_vector` are `std::vector`.
  `static_vector` capacities (`MAX_CBUFS`) are not enforced.
- `boost::container::flat_set` is `common/flat_set.h`, a sorted vector.
- `boost::intrusive::list` is `common/intrusive_list.h`. Its `size()` is
  O(1), so `splice` is linear in the moved range.
- `boost::intrusive::set` (CFG blocks) is `common/pointer_set.h`, a
  `std::set` of pointers with a transparent comparator.
- `common/logging/*`: messages go to a callback set with
  `Common::Log::SetLogCallback` (stderr by default). A failed `ASSERT`
  logs and continues; `UNREACHABLE` logs and aborts.
- `bit_field.h` is little-endian only (`BitFieldBE` removed).
- The ASTC decoder uses `common/static_vector.h` instead of
  `boost::container::static_vector`, and decodes on the calling thread
  instead of yuzu's worker threads.
- `ObjectPool` now runs the destructors of pooled objects. Upstream only
  destroys the storage union, which leaks whatever the objects own (Phi
  arguments, associated instructions).
- (swvm) `Environment::ReadTextureHandle`: texture handles are read
  through it (`GetTextureHandle`), so an environment can tell them from
  constant buffer values the translation keeps.
- (swvm) `RuntimeInfo::color_output_types`: what each fragment color
  output's render target holds. The MSL backend declares integer outputs
  for integer targets and writes the shader's raw values to them
  (`as_type`), as the GPU does.
- (swvm) `PatchTexelFetch` (SNORM texels of buffer textures converted from
  integers, as yuzu's OpenGL backend binds them) and with it
  `ReadTexturePixelFormat` are gone: Metal gives them as floats.
