/*
 * Tegra X1 GM20B GPU core: headless OpenGL context (EGL).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <memory>
#include <string>

#ifdef _WIN32
#include <windows.h>
#include <epoxy/wgl.h>
#else
#include <epoxy/egl.h>
#endif

namespace tegra_gpu::gl {

/*
 * An OpenGL 4.6 core context with no window system: rendering goes to
 * framebuffer objects only. A context is current on at most one thread.
 */
class Context {
public:
    ~Context();
    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;

    /*
     * Returns nullptr and sets @error if no usable display/context exists.
     * @drm_device selects a GPU by DRM node path (e.g. /dev/dri/renderD128);
     * empty picks one automatically.
     */
    static std::unique_ptr<Context> create(const std::string &drm_device, std::string &error);

    bool make_current();
    void release();

    /* GL_RENDERER / GL_VERSION, and how the display was obtained. */
    const std::string &description() const { return description_; }

private:
    Context() = default;

#ifdef _WIN32
    void *dc_ = nullptr;      // HDC
    void *wnd_ = nullptr;     // HWND
    void *context_ = nullptr; // HGLRC
#else
    EGLDisplay display_ = EGL_NO_DISPLAY;
    EGLContext context_ = EGL_NO_CONTEXT;
#endif
    std::string description_;
};

} // namespace tegra_gpu::gl
