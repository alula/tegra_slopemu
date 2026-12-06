/*
 * Tegra X1 GM20B GPU core: headless OpenGL context (EGL, or WGL on Windows).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "context.h"

#include <cstring>
#include <vector>

#include <epoxy/gl.h>

#ifdef _WIN32
#include <windows.h>
#endif

/* EGL_EXT_device_drm_render_node; older epoxy headers lack it. */
#ifndef EGL_DRM_RENDER_NODE_FILE_EXT
#define EGL_DRM_RENDER_NODE_FILE_EXT 0x3377
#endif

namespace tegra_gpu::gl {

#ifndef _WIN32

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

#else // _WIN32: WGL hidden-window context (ANGLE's EGL has no desktop GL).

namespace {

const wchar_t kWndClass[] = L"TegraGpuWgl";

ATOM wnd_class()
{
    static ATOM atom = 0;
    if (!atom) {
        WNDCLASSW wc = {};
        wc.lpfnWndProc = DefWindowProcW;
        wc.hInstance = GetModuleHandleW(nullptr);
        wc.lpszClassName = kWndClass;
        atom = RegisterClassW(&wc);
    }
    return atom;
}

using PFNWGLCREATECONTEXTATTRIBSARBPROC =
    HGLRC (WINAPI *)(HDC, HGLRC, const int *);
using PFNWGLCHOOSEPIXELFORMATARBPROC =
    BOOL (WINAPI *)(HDC, const int *, const FLOAT *, UINT, int *, UINT *);

struct WglProcs {
    PFNWGLCREATECONTEXTATTRIBSARBPROC create_context_attribs = nullptr;
    PFNWGLCHOOSEPIXELFORMATARBPROC choose_pixel_format = nullptr;
};

bool load_wgl_procs(HDC dc, WglProcs &procs, std::string &error)
{
    PIXELFORMATDESCRIPTOR pfd = {};
    pfd.nSize = sizeof(pfd);
    pfd.nVersion = 1;
    pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL;
    pfd.iPixelType = PFD_TYPE_RGBA;
    pfd.cColorBits = 32;
    int fmt = ChoosePixelFormat(dc, &pfd);
    if (!fmt || !SetPixelFormat(dc, fmt, &pfd)) {
        error = "WGL temp SetPixelFormat failed";
        return false;
    }
    HGLRC tmp = wglCreateContext(dc);
    if (!tmp) {
        error = "WGL temp context failed";
        return false;
    }
    if (!wglMakeCurrent(dc, tmp)) {
        error = "WGL temp make_current failed";
        wglDeleteContext(tmp);
        return false;
    }
    procs.create_context_attribs =
        reinterpret_cast<PFNWGLCREATECONTEXTATTRIBSARBPROC>(
            wglGetProcAddress("wglCreateContextAttribsARB"));
    procs.choose_pixel_format =
        reinterpret_cast<PFNWGLCHOOSEPIXELFORMATARBPROC>(
            wglGetProcAddress("wglChoosePixelFormatARB"));
    wglMakeCurrent(nullptr, nullptr);
    wglDeleteContext(tmp);
    if (!procs.create_context_attribs || !procs.choose_pixel_format) {
        error = "WGL_ARB_create_context/pixel_format missing (need Mesa opengl32)";
        return false;
    }
    return true;
}

} // namespace

std::unique_ptr<Context> Context::create(const std::string &drm_device, std::string &error)
{
    (void)drm_device; // No DRM nodes on Windows; the ICD picks the GPU.
    if (!wnd_class()) {
        error = "WGL RegisterClass failed";
        return nullptr;
    }

    // Scratch window to load the WGL extension entry points.
    HWND probe = CreateWindowExW(0, kWndClass, L"", WS_POPUP, 0, 0, 1, 1,
                                 nullptr, nullptr, GetModuleHandleW(nullptr), nullptr);
    if (!probe) {
        error = "WGL probe window failed";
        return nullptr;
    }
    HDC probe_dc = GetDC(probe);
    WglProcs procs;
    bool procs_ok = probe_dc && load_wgl_procs(probe_dc, procs, error);
    if (probe_dc) {
        ReleaseDC(probe, probe_dc);
    }
    DestroyWindow(probe);
    if (!procs_ok) {
        return nullptr;
    }

    HWND wnd = CreateWindowExW(0, kWndClass, L"", WS_POPUP, 0, 0, 1, 1,
                               nullptr, nullptr, GetModuleHandleW(nullptr), nullptr);
    if (!wnd) {
        error = "WGL window failed";
        return nullptr;
    }
    HDC dc = GetDC(wnd);
    if (!dc) {
        error = "WGL GetDC failed";
        DestroyWindow(wnd);
        return nullptr;
    }

    static const int pixel_attribs[] = {
        WGL_DRAW_TO_WINDOW_ARB, GL_TRUE,
        WGL_SUPPORT_OPENGL_ARB, GL_TRUE,
        WGL_DOUBLE_BUFFER_ARB, GL_TRUE,
        WGL_PIXEL_TYPE_ARB, WGL_TYPE_RGBA_ARB,
        WGL_COLOR_BITS_ARB, 32,
        WGL_DEPTH_BITS_ARB, 24,
        WGL_STENCIL_BITS_ARB, 8,
        0,
    };
    int fmt = 0;
    UINT nfmt = 0;
    if (!procs.choose_pixel_format(dc, pixel_attribs, nullptr, 1, &fmt, &nfmt) || !nfmt) {
        error = "WGL pixel format unavailable";
        ReleaseDC(wnd, dc);
        DestroyWindow(wnd);
        return nullptr;
    }
    PIXELFORMATDESCRIPTOR pfd = {};
    DescribePixelFormat(dc, fmt, sizeof(pfd), &pfd);
    if (!SetPixelFormat(dc, fmt, &pfd)) {
        error = "WGL SetPixelFormat failed";
        ReleaseDC(wnd, dc);
        DestroyWindow(wnd);
        return nullptr;
    }

    // Ask 4.6 first (zink); fall back to what llvmpipe offers.
    HGLRC ctx = nullptr;
    for (const int minor : {6, 5, 3}) {
        const int ctx_attribs[] = {
            WGL_CONTEXT_MAJOR_VERSION_ARB, 4,
            WGL_CONTEXT_MINOR_VERSION_ARB, minor,
            WGL_CONTEXT_PROFILE_MASK_ARB, WGL_CONTEXT_CORE_PROFILE_BIT_ARB,
            0,
        };
        ctx = procs.create_context_attribs(dc, nullptr, ctx_attribs);
        if (ctx) {
            break;
        }
    }
    if (!ctx) {
        error = "cannot create an OpenGL 4.3+ core context (tried 4.6/4.5/4.3)";
        ReleaseDC(wnd, dc);
        DestroyWindow(wnd);
        return nullptr;
    }

    std::unique_ptr<Context> out(new Context());
    out->dc_ = dc;
    out->wnd_ = wnd;
    out->context_ = ctx;
    if (!out->make_current()) {
        error = "wglMakeCurrent failed";
        return nullptr;
    }
    out->description_ = std::string(reinterpret_cast<const char *>(glGetString(GL_RENDERER))) +
                        ", OpenGL " +
                        reinterpret_cast<const char *>(glGetString(GL_VERSION)) +
                        " (WGL)";
    out->release();
    return out;
}

Context::~Context()
{
    if (context_) {
        wglMakeCurrent(nullptr, nullptr);
        wglDeleteContext(static_cast<HGLRC>(context_));
    }
    if (dc_) {
        ReleaseDC(static_cast<HWND>(wnd_), static_cast<HDC>(dc_));
    }
    if (wnd_) {
        DestroyWindow(static_cast<HWND>(wnd_));
    }
}

bool Context::make_current()
{
    return wglMakeCurrent(static_cast<HDC>(dc_), static_cast<HGLRC>(context_)) == TRUE;
}

void Context::release()
{
    wglMakeCurrent(nullptr, nullptr);
}

#endif // _WIN32

} // namespace tegra_gpu::gl
