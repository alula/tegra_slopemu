/*
 * Tegra X1 GM20B GPU core.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "core.h"

#ifdef TEGRA_GPU_HAVE_GL
#include "gl/renderer.h"
#endif

#include <chrono>
#include <cstdio>

namespace tegra_gpu {

void Core::submit(const TegraGpuChannelDesc &desc, uint32_t get, uint32_t put)
{
    auto &channel = channels_[desc.id];
    if (!channel || channel->memory().pdb() != desc.pdb ||
        channel->memory().big_page_64k() != desc.big_page_64k) {
        /* New channel, or the channel was bound to another address space. */
        if (channel) {
            targets_.forget(channel->memory());
        }
        channel = std::make_unique<Channel>(*this, desc.id, desc.pdb, desc.big_page_64k);
        channel->memory().set_observer(&targets_);
    }
    channel->submit(desc.gpfifo_base, desc.gpfifo_entries, get, put);
    targets_.flush();
    if (renderer_) {
#ifdef TEGRA_GPU_HAVE_GL
        if (gl_) {
            gl_->run([this] {
                renderer_->flush();
                if (renderer_->capturing()) {
                    renderer_->end_capture();
                }
            });
            return;
        }
#endif
        renderer_->flush();
    }
}

void Core::close_channel(uint32_t id)
{
    auto it = channels_.find(id);
    if (it != channels_.end()) {
        targets_.forget(it->second->memory());
        channels_.erase(it);
    }
}

bool Core::init_gl(const std::string &drm_device)
{
#ifdef TEGRA_GPU_HAVE_GL
    std::string error;
    gl_ = gl::Thread::create(drm_device, error);
    if (!gl_) {
        log("gpu: no OpenGL renderer: %s", error.c_str());
        return false;
    }
    log("gpu: renderer %s", gl_->description().c_str());
    gl_->run([this] { renderer_ = gl::make_renderer(*this); });
    return true;
#else
    (void)drm_device;
    log("gpu: no host renderer: built without OpenGL or Metal");
    return false;
#endif
}

Core::~Core()
{
#ifdef TEGRA_GPU_HAVE_GL
    if (gl_) {
        gl_->run([this] { renderer_.reset(); });
    }
#endif
    renderer_.reset();
}

bool Core::draw(DrawInput &input)
{
    if (!renderer_) {
        return false;
    }
#ifdef TEGRA_GPU_HAVE_GL
    if (gl_) {
        bool drawn = false;
        gl_->run([&] { drawn = renderer_->draw(input); });
        return drawn;
    }
#endif
    return renderer_->draw(input);
}

/* Without a renderer there are no targets: supports_target() is false. */
void Core::upload_target(uint64_t id, uint32_t format, const Surface &surface,
                         const std::vector<uint8_t> *raw)
{
    if (!renderer_) {
        return;
    }
#ifdef TEGRA_GPU_HAVE_GL
    if (gl_) {
        gl_->run([&] { renderer_->upload_target(id, format, surface, raw); });
        return;
    }
#endif
    renderer_->upload_target(id, format, surface, raw);
}

bool Core::read_target(uint64_t id, const Surface &surface, std::vector<uint8_t> &raw)
{
    if (!renderer_) {
        return false;
    }
#ifdef TEGRA_GPU_HAVE_GL
    if (gl_) {
        bool ok = false;
        gl_->run([&] { ok = renderer_->read_target(id, surface, raw); });
        return ok;
    }
#endif
    return renderer_->read_target(id, surface, raw);
}

void Core::clear_target(uint64_t id, const TargetClear &clear)
{
    if (!renderer_) {
        return;
    }
#ifdef TEGRA_GPU_HAVE_GL
    if (gl_) {
        gl_->run([&] { renderer_->clear_target(id, clear); });
        return;
    }
#endif
    renderer_->clear_target(id, clear);
}

bool Core::clear_depth_target(const DepthClear &clear)
{
    if (!renderer_) {
        return false;
    }
#ifdef TEGRA_GPU_HAVE_GL
    if (gl_) {
        bool ok = false;
        gl_->run([&] { ok = renderer_->clear_depth_target(clear); });
        return ok;
    }
#endif
    return renderer_->clear_depth_target(clear);
}

void Core::drop_target(uint64_t id)
{
    if (!renderer_) {
        return;
    }
#ifdef TEGRA_GPU_HAVE_GL
    if (gl_) {
        gl_->run([&] { renderer_->drop_target(id); });
        return;
    }
#endif
    renderer_->drop_target(id);
}

uint64_t Core::timestamp() const
{
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

void Core::vlog(const char *fmt, va_list ap)
{
    char buf[512];
    vsnprintf(buf, sizeof(buf), fmt, ap);
    host_.log(host_.opaque, buf);
}

void Core::log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vlog(fmt, ap);
    va_end(ap);
}

void Core::log_once(const char *fmt, ...)
{
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (logged_.insert(buf).second) {
        host_.log(host_.opaque, buf);
    }
}

} // namespace tegra_gpu

using tegra_gpu::Core;

struct TegraGpuCore {
    Core core;
};

extern "C" {

TegraGpuCore *tegra_gpu_core_new(const TegraGpuHost *host)
{
    return new TegraGpuCore{ Core(*host) };
}

void tegra_gpu_core_free(TegraGpuCore *core)
{
    delete core;
}

bool tegra_gpu_core_init_gl(TegraGpuCore *core, const char *drm_device)
{
    return core->core.init_gl(drm_device ? drm_device : "");
}

void tegra_gpu_core_set_shader_dump_dir(TegraGpuCore *core, const char *dir)
{
    core->core.shaders().set_dump_dir(dir ? dir : "");
}

void tegra_gpu_core_set_trace(TegraGpuCore *core, bool enable)
{
    core->core.set_trace(enable);
}

void tegra_gpu_core_submit(TegraGpuCore *core, const TegraGpuChannelDesc *desc,
                           uint32_t get, uint32_t put)
{
    core->core.submit(*desc, get, put);
}

/* Semaphore acquires and syncpoint waits do not hold a channel's work here. */
bool tegra_gpu_core_resume(TegraGpuCore *core)
{
    return false;
}

void tegra_gpu_core_resume_unsatisfied(TegraGpuCore *core)
{
}

void tegra_gpu_core_go_on(TegraGpuCore *core, uint32_t id)
{
}

bool tegra_gpu_core_channel_waiting(TegraGpuCore *core, uint32_t id)
{
    return false;
}

void tegra_gpu_core_close_channel(TegraGpuCore *core, uint32_t id)
{
    core->core.close_channel(id);
}

} // extern "C"
