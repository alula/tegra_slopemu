/*
 * Tegra X1 Display Controller: Metal UMA zero-copy compositor (macOS).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#ifndef TEGRA_DC_METAL_H
#define TEGRA_DC_METAL_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TegraDcMetalWindow {
    const void *pixels;
    int width;
    int height;
    int stride;      /* bytes per row */
    int dst_x;
    int dst_y;
    int dst_w;
    int dst_h;
    bool swap_rb;      /* true if source is ABGR/XBGR instead of ARGB/XRGB */
    bool opaque_alpha; /* true for x8r8g8b8 / x8b8g8r8 (alpha channel forced to 255) */
    bool blend_bypass;
    uint8_t k1;
    uint8_t k2;
    uint8_t src_color;
    uint8_t dst_color;
    uint8_t src_alpha;
    uint8_t dst_alpha;
} TegraDcMetalWindow;

typedef struct TegraDcMetalCompositor TegraDcMetalCompositor;

TegraDcMetalCompositor *tegra_dc_metal_new(void *console_key);
void tegra_dc_metal_free(TegraDcMetalCompositor *comp);

/*
 * Composite @num_wins windows back-to-front with background color and @rotate
 * (0, 90, 180, 270) directly into an IOSurface-backed CVPixelBuffer MTLTexture.
 * Returns true if Metal composited the frame (so CPU pixman path can be skipped).
 */
bool tegra_dc_metal_compose(TegraDcMetalCompositor *comp,
                            int panel_w, int panel_h,
                            int con_w, int con_h,
                            int rotate,
                            uint32_t bg_rgba,
                            const uint8_t *cmu_lut_768,
                            const TegraDcMetalWindow *wins,
                            int num_wins);

/* Enable/disable the Metal pixelbuffer for this console (false when falling back to CPU pixman). */
void tegra_dc_metal_set_active(TegraDcMetalCompositor *comp, bool active);

/*
 * Look up the IOSurface-backed CVPixelBufferRef for a QemuConsole pointer.
 * Used by ui/sdl3.c to bind directly via SDL_PROP_TEXTURE_CREATE_METAL_PIXELBUFFER_POINTER.
 */
void *tegra_dc_metal_get_pixelbuffer(void *console_key, int *out_w, int *out_h);

#ifdef __cplusplus
}
#endif

#endif
