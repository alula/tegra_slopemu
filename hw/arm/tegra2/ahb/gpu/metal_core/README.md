# GM20B GPU core with a Metal renderer

The GPU core used where Metal is available, a descendant of `../core/` developed in swvm. `../core/`, with its
OpenGL renderer, is used elsewhere. `gpu.c` drives either through `../gpu_core.h`.

- Upstream: https://github.com/AuroraWright/swvm, commit e52057b, from `third_party/tegra_gpu/core/`
- Its shader recompiler is `../third_party/yuzu_msl/` (`third_party/tegra_gpu/yuzu/` there). It differs from
  `../third_party/yuzu/`, which `../core/` uses: it only has the MSL backend, and its IR and passes changed with it.
- License: GPL-2.0-or-later, except Microsoft's tessellator (`d3d11_tessellator.*`, MIT). `settings.*` are reduced from swvm's
  `settings/`, which is GPL-3.0 there, and are used here with its author's permission.

## Changes from upstream

- `tegra_gpu_core_submit` reads GPFIFO entries from the channel's ring (`Core::submit`).
- `metal/renderer.mm` exports the shared Metal device and queue for the display compositor
  (`../../host1x/modules/dc/dc_metal.mm`).
- A method the console's class refuses only ends the channel if the host has `channel_error` (`Channel::refuse`): QEMU
  has no way to tell the guest yet, which would wait for the channel's fences for good.
- `TEGRA_GPU_SHADER_DUMP_DIR` names the shader dump directory if none is set.
- A draw is cut short at `DrawCall::kMostVertices`, and its instances at `kMostTotalVertices` (`ThreedEngine::draw`):
  without `guard`, indirect arguments of garbage are drawn as they are.
- `settings.def` only has the settings the core reads (`SWVM_*` environment variables).

## Host services

QEMU leaves out the optional ones but for the syncpoint waits. In particular there is no `guard`, so render targets
are written to memory at every semaphore release, syncpoint increment and submission end, and no `translate`, so the
GMMU page tables are walked.
