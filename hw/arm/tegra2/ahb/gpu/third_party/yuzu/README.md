# yuzu shader recompiler and ASTC decoder

The Maxwell shader recompiler from yuzu, used by the GM20B GPU model to
translate guest shaders to GLSL, and yuzu's ASTC texture decoder.

- Upstream: yuzu, commit 7d9470c2d5f601f50156d2242787a432740068d1 (2024-02-23)
- License: GPL-2.0-or-later, except the ASTC decoder (Apache-2.0); every
  file keeps its SPDX header.

## What was copied

From `src/shader_recompiler`: the top-level headers, `frontend/` (IR and
Maxwell decoder and translator), `ir_opt/` and `backend/glsl/` plus
`backend/bindings.h`. The SPIR-V and GLASM backends and the precompiled
headers are left out.

From `src/video_core/textures`: `astc.cpp` and `astc.h`, the ASTC decoder
(derived from FasTC, Apache-2.0, as noted in its header).

From `src/common`: only the headers the recompiler includes, plus
`settings` and `logging`, reduced to what it uses.

## Changes from upstream

The code needs nothing beyond the C++20 standard library.

- fmt is replaced by `std::format`. Formatter specializations are
  `std::formatter` with a const `format()`; `fmt::runtime` call sites use
  `std::vformat`.
- `boost::container::small_vector` and `static_vector` are `std::vector`.
  `static_vector` capacities (`MAX_CBUFS`, `MAX_SSBOS`) are not enforced.
- `boost::container::flat_set` is `common/flat_set.h`, a sorted vector.
- `boost::intrusive::list` is `common/intrusive_list.h`. Its `size()` is
  O(1), so `splice` is linear in the moved range.
- `boost::intrusive::set` (CFG blocks) is `common/pointer_set.h`, a
  `std::set` of pointers with a transparent comparator.
- `common/settings.*` only has the fields the recompiler reads.
- `common/logging/*`: messages go to a callback set with
  `Common::Log::SetLogCallback` (stderr by default). A failed `ASSERT`
  logs and continues; `UNREACHABLE` logs and aborts. Adds a `Shader_GLSL`
  log class.
- `bit_field.h` is little-endian only (`BitFieldBE` removed).
- The ASTC decoder uses `common/static_vector.h` instead of
  `boost::container::static_vector`, and decodes on the calling thread
  instead of yuzu's worker threads.
- `ObjectPool` now runs the destructors of pooled objects. Upstream only
  destroys the storage union, which leaks whatever the objects own (Phi
  arguments, associated instructions).
