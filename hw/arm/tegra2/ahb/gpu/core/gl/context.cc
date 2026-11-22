/*
 * Tegra X1 GM20B GPU core: headless OpenGL context (EGL).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "context.h"

#include <cstring>
#include <vector>

#include <epoxy/gl.h>

/* EGL_EXT_device_drm_render_node; older epoxy headers lack it. */
#ifndef EGL_DRM_RENDER_NODE_FILE_EXT
#define EGL_DRM_RENDER_NODE_FILE_EXT 0x3377
#endif

namespace tegra_gpu::gl {

namespace {

bool has_extension(const char *list, const char *ext)
{
    if (!list) {
        return false;
    }
    const size_t len = std::strlen(ext);
    for (const char *p = list; (p = std::strstr(p, ext)); p += len) {
        if ((p == list || p[-1] == ' ') && (p[len] == ' ' || p[len] == '\0')) {
            return true;
        }
    }
    return false;
}

/* The EGL display of the device with DRM node @path, or EGL_NO_DISPLAY. */
EGLDisplay open_drm_device(const char *client_exts, const std::string &path)
{
    if (!has_extension(client_exts, "EGL_EXT_device_enumeration") ||
        !has_extension(client_exts, "EGL_EXT_platform_device")) {
        return EGL_NO_DISPLAY;
    }
    EGLint count = 0;
    eglQueryDevicesEXT(0, nullptr, &count);
    std::vector<EGLDeviceEXT> devices(count);
    if (count <= 0 || !eglQueryDevicesEXT(count, devices.data(), &count)) {
        return EGL_NO_DISPLAY;
    }
    for (EGLDeviceEXT dev : devices) {
        if (!has_extension(eglQueryDeviceStringEXT(dev, EGL_EXTENSIONS), "EGL_EXT_device_drm")) {
            continue;
        }
        const char *card = eglQueryDeviceStringEXT(dev, EGL_DRM_DEVICE_FILE_EXT);
        const char *render = has_extension(eglQueryDeviceStringEXT(dev, EGL_EXTENSIONS),
                                           "EGL_EXT_device_drm_render_node")
                             ? eglQueryDeviceStringEXT(dev, EGL_DRM_RENDER_NODE_FILE_EXT)
                             : nullptr;
        if ((card && path == card) || (render && path == render)) {
            return eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT, dev, nullptr);
        }
    }
    return EGL_NO_DISPLAY;
}

/* A display that needs no window system, and how it was found. */
EGLDisplay open_display(const std::string &drm_device, std::string &how)
{
    const char *client_exts = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);

    if (!drm_device.empty()) {
        how = drm_device;
        return open_drm_device(client_exts, drm_device);
    }

    if (has_extension(client_exts, "EGL_MESA_platform_surfaceless")) {
        EGLDisplay dpy = eglGetPlatformDisplayEXT(EGL_PLATFORM_SURFACELESS_MESA,
                                                  EGL_DEFAULT_DISPLAY, nullptr);
        if (dpy != EGL_NO_DISPLAY) {
            how = "surfaceless";
            return dpy;
        }
    }

    if (has_extension(client_exts, "EGL_EXT_device_enumeration") &&
        has_extension(client_exts, "EGL_EXT_platform_device")) {
        EGLint count = 0;
        eglQueryDevicesEXT(0, nullptr, &count);
        std::vector<EGLDeviceEXT> devices(count);
        if (count > 0 && eglQueryDevicesEXT(count, devices.data(), &count)) {
            for (EGLDeviceEXT dev : devices) {
                EGLDisplay dpy = eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT, dev, nullptr);
                if (dpy != EGL_NO_DISPLAY) {
                    how = "device";
                    return dpy;
                }
            }
        }
    }

    how = "default";
    return eglGetDisplay(EGL_DEFAULT_DISPLAY);
}

} // namespace

std::unique_ptr<Context> Context::create(const std::string &drm_device, std::string &error)
{
    std::unique_ptr<Context> ctx(new Context());
    std::string how;

    ctx->display_ = open_display(drm_device, how);
    if (ctx->display_ == EGL_NO_DISPLAY) {
        error = drm_device.empty() ? "no EGL display"
                                   : "no EGL device for DRM node " + drm_device;
        return nullptr;
    }
    EGLint major, minor;
    if (!eglInitialize(ctx->display_, &major, &minor)) {
        ctx->display_ = EGL_NO_DISPLAY;
        error = "eglInitialize failed";
        return nullptr;
    }
    if (!has_extension(eglQueryString(ctx->display_, EGL_EXTENSIONS),
                       "EGL_KHR_surfaceless_context")) {
        error = "EGL_KHR_surfaceless_context not supported";
        return nullptr;
    }
    if (!eglBindAPI(EGL_OPENGL_API)) {
        error = "eglBindAPI(EGL_OPENGL_API) failed";
        return nullptr;
    }

    static const EGLint context_attribs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 4,
        EGL_CONTEXT_MINOR_VERSION, 6,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
        EGL_NONE,
    };
    /* With EGL_KHR_no_config_context no config is needed; fall back to any config. */
    EGLConfig config = EGL_NO_CONFIG_KHR;
    if (!has_extension(eglQueryString(ctx->display_, EGL_EXTENSIONS),
                       "EGL_KHR_no_config_context")) {
        static const EGLint config_attribs[] = {
            EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
            EGL_NONE,
        };
        EGLint n = 0;
        if (!eglChooseConfig(ctx->display_, config_attribs, &config, 1, &n) || n == 0) {
            error = "no EGL config for OpenGL";
            return nullptr;
        }
    }
    ctx->context_ = eglCreateContext(ctx->display_, config, EGL_NO_CONTEXT, context_attribs);
    if (ctx->context_ == EGL_NO_CONTEXT) {
        error = "cannot create an OpenGL 4.6 core context";
        return nullptr;
    }

    if (!ctx->make_current()) {
        error = "eglMakeCurrent failed";
        return nullptr;
    }
    ctx->description_ = std::string(reinterpret_cast<const char *>(glGetString(GL_RENDERER))) +
                        ", OpenGL " +
                        reinterpret_cast<const char *>(glGetString(GL_VERSION)) +
                        " (EGL " + std::to_string(major) + "." + std::to_string(minor) +
                        ", " + how + ")";
    ctx->release();
    return ctx;
}

Context::~Context()
{
    if (display_ != EGL_NO_DISPLAY) {
        if (context_ != EGL_NO_CONTEXT) {
            eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            eglDestroyContext(display_, context_);
        }
        eglTerminate(display_);
    }
}

bool Context::make_current()
{
    return eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, context_);
}

void Context::release()
{
    eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
}

} // namespace tegra_gpu::gl
