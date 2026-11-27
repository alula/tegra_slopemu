/*
 * ARM NVIDIA Tegra2 emulation.
 *
 * Copyright (c) 2014-2015 Dmitry Osipenko <digetx@gmail.com>
 *
 *  This program is free software; you can redistribute it and/or modify it
 *  under the terms of the GNU General Public License as published by the
 *  Free Software Foundation; either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful, but WITHOUT
 *  ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
 *  FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
 *  for more details.
 *
 *  You should have received a copy of the GNU General Public License along
 *  with this program; if not, see <http://www.gnu.org/licenses/>.
 */

#include "tegra_common.h"

#include "qemu/main-loop.h"
#include "hw/ptimer.h"
#include "hw/sysbus.h"
#include "ui/console.h"
#include "sysemu/sysemu.h"

#include "registers/dc.h"
#include "window.h"
#include "dc_rotate.h"
#include "qemu/atomic.h"
#ifdef CONFIG_METAL
#include "dc_metal.h"
#endif

#include "host1x_module.h"
#include "host1x_syncpts.h"

#include "iomap.h"
#include "tegra_trace.h"
#include "../../../../axi/mc/mc.h"

#define TYPE_TEGRA_DC "tegra.dc"
#define TEGRA_DC(obj) OBJECT_CHECK(tegra_dc, (obj), TYPE_TEGRA_DC)

#define WIN_A_CAPS  (CAP_COLOR_PALETTE_BIT          \
                   | CAP_DIGITAL_VIBRANCE_BIT)

#define WIN_B_CAPS  (CAP_COLOR_PALETTE_BIT          \
                   | CAP_DIGITAL_VIBRANCE_BIT       \
                   | CAP_COLOR_SPACE_CONVERSION_BIT \
                   | CAP_HORIZONTAL_FILTERING_BIT   \
                   | CAP_VERTICAL_FILTERING_BIT)

#define WIN_C_CAPS  (CAP_COLOR_PALETTE_BIT          \
                   | CAP_DIGITAL_VIBRANCE_BIT       \
                   | CAP_COLOR_SPACE_CONVERSION_BIT \
                   | CAP_HORIZONTAL_FILTERING_BIT)

typedef struct tegra_dc_state {    SysBusDevice parent_obj;

    QemuConsole *console;
    qemu_irq irq;

    uint32_t disp_width;
    uint32_t disp_height;
    int32_t rotate; /* TEGRA_ROTATE_AUTO (-1) follows the guest, else degrees */
    int shown_rotate; /* effective rotation of the last composed frame */
    uint32_t shown_background;
    pixman_image_t *canvas; /* windows are blended here */
#ifdef CONFIG_METAL
    TegraDcMetalCompositor *metal_comp;
#endif

    /*
     * Color management unit (TRM 25.3.14): each component goes through
     * LUT1 (8 to 12 bits), the CSC matrix, then LUT2 (back to 8 bits).
     * HOS fades its boot logo by rewriting LUT2.
     */
    struct {
        uint32_t csc[9];    /* KRR, KGR, KBR, KRG, KGG, KBG, KRB, KGB, KBB */
        uint32_t lut_mask;
        uint32_t lut1_reg, lut2_reg;
        uint16_t lut1[3][256];
        uint8_t lut2[3][1024];
        uint64_t gen;       /* changes with any of the above */
        uint64_t shown_gen;
    } cmu;

    MemoryRegion iomem;

    dc_regs dc;

    display_window win_a;
    display_window win_b;
    display_window win_c;
    display_window win_d;
    display_window win_t;

    struct host1x_module module;

    uint8_t disp_refresh_rate;
    ptimer_state *ptimer;
} tegra_dc;

static uint64_t last_2d_addr;
static uint32_t last_2d_xform;

enum {
    DC_COM_CMU_CSC_KRR = 0x32a, /* through KBB at 0x332 */
    DC_COM_CMU_LUT_MASK = 0x333,
    DC_COM_CMU_LUT1 = 0x336,
    DC_COM_CMU_LUT2 = 0x337,
};

static uint32_t tegra_dc_cmu_read(tegra_dc *s, uint32_t offset)
{
    switch (offset) {
    case DC_COM_CMU_CSC_KRR ... DC_COM_CMU_CSC_KRR + 8:
        return s->cmu.csc[offset - DC_COM_CMU_CSC_KRR];
    case DC_COM_CMU_LUT_MASK:
        return s->cmu.lut_mask;
    case DC_COM_CMU_LUT1:
        return s->cmu.lut1_reg;
    case DC_COM_CMU_LUT2:
        return s->cmu.lut2_reg;
    default:
        return 0;
    }
}

static void tegra_dc_cmu_write(tegra_dc *s, uint32_t offset, uint32_t value)
{
    uint32_t mask;

    switch (offset) {
    case DC_COM_CMU_CSC_KRR ... DC_COM_CMU_CSC_KRR + 8:
        s->cmu.csc[offset - DC_COM_CMU_CSC_KRR] = value & 0x3ff;
        break;
    case DC_COM_CMU_LUT_MASK:
        s->cmu.lut_mask = value & 0x303;
        break;
    case DC_COM_CMU_LUT1:
        /* Data in 27:16, address in 7:0; the mask picks the channel, 0 is all. */
        s->cmu.lut1_reg = value & 0xff;
        mask = s->cmu.lut_mask & 3;
        for (int c = 0; c < 3; c++) {
            if (!mask || mask == c + 1) {
                s->cmu.lut1[c][value & 0xff] = (value >> 16) & 0xfff;
            }
        }
        break;
    case DC_COM_CMU_LUT2:
        /* Data in 23:16, address in 9:0. */
        s->cmu.lut2_reg = value & 0x3ff;
        mask = (s->cmu.lut_mask >> 8) & 3;
        for (int c = 0; c < 3; c++) {
            if (!mask || mask == c + 1) {
                s->cmu.lut2[c][value & 0x3ff] = (value >> 16) & 0xff;
            }
        }
        break;
    default:
        return;
    }
    s->cmu.gen++;
}

/* 12-bit component to LUT2 index: full precision below 512, then 8.1. */
static inline uint32_t tegra_dc_cmu_zone(uint32_t c)
{
    return c >= 512 ? (c >> 3) + 512 - 64 : c;
}

static inline int32_t tegra_dc_cmu_coef(uint32_t k)
{
    return (int32_t)(k << 22) >> 22; /* signed 1.8 */
}

/* Run the composed picture (a8r8g8b8) through the CMU. */
static void tegra_dc_apply_cmu(tegra_dc *s, pixman_image_t *image)
{
    int w = pixman_image_get_width(image), h = pixman_image_get_height(image);
    int stride = pixman_image_get_stride(image) / 4;
    uint32_t *data = pixman_image_get_data(image);
    int32_t k[9];
    bool diagonal = true;
    uint8_t map[3][256];

    for (int i = 0; i < 9; i++) {
        k[i] = tegra_dc_cmu_coef(s->cmu.csc[i]);
        if (i % 4 && k[i]) {
            diagonal = false;
        }
    }
    /* out[o] = sat(sum over i of k[3 * o + i] * in[i]), in and out R, G, B */
    if (diagonal) {
        bool identity = true;

        for (int c = 0; c < 3; c++) {
            for (int v = 0; v < 256; v++) {
                int32_t x = (k[4 * c] * (int32_t)s->cmu.lut1[c][v]) >> 8;

                map[c][v] = s->cmu.lut2[c][tegra_dc_cmu_zone(MIN(MAX(x, 0), 4095))];
                identity &= map[c][v] == v;
            }
        }
        if (identity) {
            return;
        }
    }
    for (int j = 0; j < h; j++) {
        for (int i = 0; i < w; i++) {
            uint32_t *p = &data[j * stride + i];
            uint32_t in[3] = { (*p >> 16) & 0xff, (*p >> 8) & 0xff, *p & 0xff };
            uint32_t out[3];

            if (diagonal) {
                for (int c = 0; c < 3; c++) {
                    out[c] = map[c][in[c]];
                }
            } else {
                int32_t l[3];

                for (int c = 0; c < 3; c++) {
                    l[c] = s->cmu.lut1[c][in[c]];
                }
                for (int o = 0; o < 3; o++) {
                    int32_t x = (k[3 * o] * l[0] + k[3 * o + 1] * l[1] +
                                 k[3 * o + 2] * l[2]) >> 8;

                    out[o] = s->cmu.lut2[o][tegra_dc_cmu_zone(MIN(MAX(x, 0), 4095))];
                }
            }
            *p = (*p & 0xff000000) | (out[0] << 16) | (out[1] << 8) | out[2];
        }
    }
}

static uint64_t tegra_dc_priv_read(void *opaque, hwaddr offset,
                                   unsigned size)
{
    tegra_dc *s = opaque;
    enum shadow_type st = (s->dc.cmd_state_access.read_mux) ? ASSEMBLY : ACTIVE;
    uint32_t ret = 0;

    offset >>= 2;

    switch (offset) {
    case DC_COM_CMU_CSC_KRR ... DC_COM_CMU_LUT2:
        ret = tegra_dc_cmu_read(s, offset);
        break;
    case 0x0 ... DC_COM_CMU_CSC_KRR - 1:
    case DC_COM_CMU_LUT2 + 1 ... 0x4FF:
        if (offset < 0x80 || offset >= 0x300)
            ret = dc_handler.read(&s->dc, offset);
        else if (tegra_board >= TEGRAX1_BOARD) {
            if (offset < 0xC0)
                ret = read_window(&s->win_d, offset - 0x80 + 0x700, st);
            else if (offset >= 0xC0 && offset < 0x100)
                ret = read_window(&s->win_d, offset - 0xC0 + 0x800, st);
            else if (offset >= 0x100 && offset < 0x140)
                ret = read_window(&s->win_t, offset - 0x100 + 0x700, st);
            else if (offset >= 0x140 && offset < 0x180)
                ret = read_window(&s->win_t, offset - 0x140 + 0x800, st);
            // WINDOW H is RESERVED, so ignore it.
        }
        break;

    case 0x500 ... 0x839:
        ret = s->dc.cmd_display_window_header.window_a_select;
        ret += s->dc.cmd_display_window_header.window_b_select;
        ret += s->dc.cmd_display_window_header.window_c_select;
        if (tegra_board >= TEGRAX1_BOARD) ret += s->dc.cmd_display_window_header.window_d_select;

        /* SW error check.  */
        //g_assert(ret <= 1);

        if (s->dc.cmd_display_window_header.window_a_select) {
            ret = read_window(&s->win_a, offset, st);
            break;
        }

        if (s->dc.cmd_display_window_header.window_b_select) {
            ret = read_window(&s->win_b, offset, st);
            offset += 0x1000;
            break;
        }

        if (s->dc.cmd_display_window_header.window_c_select) {
            ret = read_window(&s->win_c, offset, st);
            offset += 0x2000;
            break;
        }

        if (tegra_board >= TEGRAX1_BOARD && offset >= 0x700 && s->dc.cmd_display_window_header.window_d_select) {
            ret = read_window(&s->win_d, offset, st);
            offset += 0x3000;
            break;
        }
        break;

    case 0xa00 ... 0xbff:
        offset -= 0xa00;

        if (offset <= 0x138) {
            offset = 0x500 + offset;
        } else if (offset >= 0x180 && offset <= 0x199) {
            offset = 0x700 + (offset - 0x180);
        } else if (offset >= 0x1c0 && offset <= 0x1F9) {
            offset = 0x800 + (offset - 0x1c0);
        }

        ret = read_window(&s->win_a, offset, st);
        break;

    case 0xc00 ... 0xdff:
        offset -= 0xc00;

        if (offset <= 0x138) {
            offset = 0x500 + offset;
        } else if (offset >= 0x180 && offset <= 0x199) {
            offset = 0x700 + (offset - 0x180);
        } else if (offset >= 0x1c0 && offset <= 0x1F9) {
            offset = 0x800 + (offset - 0x1c0);
        }

        ret = read_window(&s->win_b, offset, st);
        offset += 0x1000;
        break;

    case 0xe00 ... 0xfff:
        offset -= 0xe00;

        if (offset <= 0x138) {
            offset = 0x500 + offset;
        } else if (offset >= 0x180 && offset <= 0x199) {
            offset = 0x700 + (offset - 0x180);
        } else if (offset >= 0x1c0 && offset <= 0x1F9) {
            offset = 0x800 + (offset - 0x1c0);
        }

        ret = read_window(&s->win_c, offset, st);
        offset += 0x2000;
        break;

    default:
        break;
    }

    TRACE_READ(s->iomem.addr, offset, ret);

    return ret;
}

static void tegra_dc_priv_write(void *opaque, hwaddr offset,
                                uint64_t value, unsigned size)
{
    tegra_dc *s = opaque;
    enum shadow_type st = (s->dc.cmd_state_access.write_mux) ? ASSEMBLY : ACTIVE;
    uint32_t old = tegra_dc_priv_read(s, offset, size);

    offset >>= 2;

    switch (offset) {
    case DC_COM_CMU_CSC_KRR ... DC_COM_CMU_LUT2:
        TRACE_WRITE(s->iomem.addr, offset, old, value);
        tegra_dc_cmu_write(s, offset, value);
        break;
    case DISP_DISP_COLOR_CONTROL_OFFSET:
        TRACE_WRITE(s->iomem.addr, offset, old, value);
        dc_handler.write(&s->dc, offset, value);
        s->cmu.gen++;
        break;
    case 0x0 ... DC_COM_CMU_CSC_KRR - 1:
    case DC_COM_CMU_LUT2 + 1 ... DISP_DISP_COLOR_CONTROL_OFFSET - 1:
    case DISP_DISP_COLOR_CONTROL_OFFSET + 1 ... 0x4FF:
        TRACE_WRITE(s->iomem.addr, offset, old, value);
        if (offset < 0x80 || offset >= 0x300) {
            dc_handler.write(&s->dc, offset, value);

            if (offset == CMD_INT_STATUS_OFFSET) {
                if (!s->dc.cmd_int_status.reg32) {
                    TRACE_IRQ_LOWER(s->iomem.addr, s->irq);
                }
            }

            if (offset == CMD_DISPLAY_COMMAND_OFFSET) {
                cmd_display_command_t old_cmd = { .reg32 = old };

                if (old_cmd.display_ctrl_mode !=
                        s->dc.cmd_display_command.display_ctrl_mode)
                {
                    ptimer_transaction_begin(s->ptimer);
                    switch (s->dc.cmd_display_command.display_ctrl_mode) {
                    case 0:
                        ptimer_stop(s->ptimer);
                        break;
                    case 1:
                        ptimer_set_limit(s->ptimer, 1, 1);
                        ptimer_run(s->ptimer, 0);
                        break;
                    case 2:
                        ptimer_set_limit(s->ptimer, 1, 1);
                        ptimer_run(s->ptimer, 1);
                        break;
                    default:
                        g_assert_not_reached();
                    }
                    ptimer_transaction_commit(s->ptimer);
                }
            }

            if (offset == CMD_STATE_CONTROL_OFFSET) {
                if (s->dc.cmd_state_control.win_a_act_req)
                    latch_window_assembly(&s->win_a);
                if (s->dc.cmd_state_control.win_b_act_req)
                    latch_window_assembly(&s->win_b);
                if (s->dc.cmd_state_control.win_c_act_req)
                    latch_window_assembly(&s->win_c);
                if (tegra_board >= TEGRAX1_BOARD && s->dc.cmd_state_control.win_d_act_req)
                    latch_window_assembly(&s->win_d);
            }
        }
        else if (tegra_board >= TEGRAX1_BOARD) {
            if (offset < 0xC0)
                write_window(&s->win_d, offset - 0x80 + 0x700, value, st);
            else if (offset >= 0xC0 && offset < 0x100)
                write_window(&s->win_d, offset - 0xC0 + 0x800, value, st);
            else if (offset >= 0x100 && offset < 0x140)
                write_window(&s->win_t, offset - 0x100 + 0x700, value, st);
            else if (offset >= 0x140 && offset < 0x180)
                write_window(&s->win_t, offset - 0x140 + 0x800, value, st);
            // WINDOW H is RESERVED, so ignore it.
        }

        break;

    case 0x500 ... 0x839:
        if (s->dc.cmd_display_window_header.window_a_select) {
            TRACE_WRITE(s->iomem.addr, offset, old, value);
            write_window(&s->win_a, offset, value, st);
        }

        if (s->dc.cmd_display_window_header.window_b_select) {
            TRACE_WRITE(s->iomem.addr, offset + 0x1000, old, value);
            write_window(&s->win_b, offset, value, st);
        }

        if (s->dc.cmd_display_window_header.window_c_select) {
            TRACE_WRITE(s->iomem.addr, offset + 0x2000, old, value);
            write_window(&s->win_c, offset, value, st);
        }

        if (tegra_board >= TEGRAX1_BOARD && offset >= 0x700 && s->dc.cmd_display_window_header.window_d_select) {
            TRACE_WRITE(s->iomem.addr, offset + 0x3000, old, value);
            write_window(&s->win_d, offset, value, st);
            break;
        }
        break;

    case 0xa00 ... 0xbff:
        offset -= 0xa00;

        if (offset <= 0x138) {
            offset = 0x500 + offset;
        } else if (offset >= 0x180 && offset <= 0x199) {
            offset = 0x700 + (offset - 0x180);
        } else if (offset >= 0x1c0 && offset <= 0x1F9) {
            offset = 0x800 + (offset - 0x1c0);
        }

        TRACE_WRITE(s->iomem.addr, offset, old, value);
        write_window(&s->win_a, offset, value, st);
        break;

    case 0xc00 ... 0xdff:
        offset -= 0xc00;

        if (offset <= 0x138) {
            offset = 0x500 + offset;
        } else if (offset >= 0x180 && offset <= 0x199) {
            offset = 0x700 + (offset - 0x180);
        } else if (offset >= 0x1c0 && offset <= 0x1F9) {
            offset = 0x800 + (offset - 0x1c0);
        }

        TRACE_WRITE(s->iomem.addr, offset + 0x1000, old, value);
        write_window(&s->win_b, offset, value, st);
        break;

    case 0xe00 ... 0xfff:
        offset -= 0xe00;

        if (offset <= 0x138) {
            offset = 0x500 + offset;
        } else if (offset >= 0x180 && offset <= 0x199) {
            offset = 0x700 + (offset - 0x180);
        } else if (offset >= 0x1c0 && offset <= 0x1F9) {
            offset = 0x800 + (offset - 0x1c0);
        }

        TRACE_WRITE(s->iomem.addr, offset + 0x2000, old, value);
        write_window(&s->win_c, offset, value, st);
        break;

    default:
        TRACE_WRITE(s->iomem.addr, offset, old, value);
        break;
    }
}

static void tegra_dc_priv_reset(DeviceState *dev)
{
    tegra_dc *s = TEGRA_DC(dev);

    dc_handler.reset(&s->dc);
    /* The console no longer shows what was composed: compose again. */
    s->cmu.shown_gen = s->cmu.gen - 1;
    reset_window(&s->win_a);
    reset_window(&s->win_b);
    reset_window(&s->win_c);
    reset_window(&s->win_d);
    reset_window(&s->win_t);
    /* A new boot replays its own 2D composes; forget the previous run's. */
    qatomic_set(&last_2d_addr, 0);
    qatomic_set(&last_2d_xform, 0);
}

static const MemoryRegionOps tegra_dc_mem_ops = {
    .read = tegra_dc_priv_read,
    .write = tegra_dc_priv_write,
    .endianness = DEVICE_NATIVE_ENDIAN,
};

void tegra_dc_pixman_transform_flags(pixman_image_t *image, bool flipx, bool flipy, bool transpose, int *x, int *y, int *width, int *height)
{
    struct pixman_transform transform={};
    pixman_fixed_t fw = pixman_int_to_fixed(*width), fh = pixman_int_to_fixed(*height);
    pixman_transform_init_identity(&transform);

    if (!flipx && !flipy && !transpose) return;

    pixman_transform_rotate(&transform, NULL, transpose ? 0 : -pixman_fixed_1,
                                              flipy ? 0 : (flipx ? pixman_fixed_1 : -pixman_fixed_1));

    if (!flipx && !flipy && transpose)
        pixman_transform_translate(&transform, NULL, 0, fh);
    else
        pixman_transform_translate(&transform, NULL, flipx ? fw : 0,
                                                     flipy ? fh : 0);

    pixman_image_set_transform(image, &transform);

    if (transpose) {
        int tmp = *y;
        *y = *x;
        *x = tmp;
        tmp = *height;
        *height = *width;
        *width = tmp;
    }
}

void tegra_dc_pixman_transform_rotate(pixman_image_t *image, int rotate, int *x, int *y, int *width, int *height)
{
    bool flipx = false, flipy = false, transpose = false;

    switch (rotate) {
    case 90:
        transpose = true;
        break;
    case 180:
        flipx = true;
        flipy = true;
        break;
    case 270:
        flipx = true;
        transpose = true;
        break;
    }

    tegra_dc_pixman_transform_flags(image, flipx, flipy, transpose, x, y, width, height);
}

static inline uint32_t mul255(uint32_t a, uint32_t b)
{
    uint32_t t = a * b + 128;

    return (t + (t >> 8)) >> 8;
}

/*
 * The window's blend factors for one pixel: out = src * src_factor +
 * dst * dst_factor, where K1 and K2 are constant weights and "SRC" and
 * "DST" in the factor names mean the source and destination alpha.
 */
static void tegra_dc_blend_factors(win_blend_select_t sel, uint32_t k1, uint32_t k2,
                                   uint32_t sa, uint32_t da, uint32_t f[4])
{
    switch (sel.src_color) {
    case 0: f[0] = 0; break;
    case 1: f[0] = 255; break;
    case 2: f[0] = k1; break;
    case 3: f[0] = mul255(k1, da); break;
    case 4: f[0] = 255 - mul255(k1, da); break;
    default: f[0] = mul255(k1, sa); break;
    }
    switch (sel.dst_color) {
    case 0: f[1] = 0; break;
    case 1: f[1] = 255; break;
    case 2: f[1] = k1; break;
    case 3: f[1] = k2; break;
    case 4: f[1] = mul255(k1, da); break;
    case 5: f[1] = 255 - mul255(k1, da); break;
    case 6: f[1] = 255 - mul255(k1, sa); break;
    default: f[1] = 255 - k1; break;
    }
    switch (sel.src_alpha) {
    case 0: f[2] = 0; break;
    case 1: f[2] = k1; break;
    default: f[2] = k2; break;
    }
    switch (sel.dst_alpha) {
    case 0: f[3] = 0; break;
    case 1: f[3] = 255; break;
    case 2: f[3] = 255 - mul255(k1, sa); break;
    default: f[3] = k2; break;
    }
}

/* @f: color factors, then the source alpha already weighted and the destination alpha factor. */
static inline uint32_t tegra_dc_blend_pixel(uint32_t sc, uint32_t dc, const uint32_t f[4])
{
    uint32_t a = f[3] ? f[2] + mul255(dc >> 24, f[3]) : f[2];
    uint32_t out = MIN(255, a) << 24;

    if (f[0] == 255 && f[1] == 0) {
        return out | (sc & 0xffffff);
    }
    if (f[1] == 255 && (f[0] == 0 || !(sc & 0xffffff))) {
        return out | (dc & 0xffffff);
    }
    for (int shift = 0; shift < 24; shift += 8) {
        uint32_t c = mul255((sc >> shift) & 0xff, f[0]) + mul255((dc >> shift) & 0xff, f[1]);

        out |= MIN(255, c) << shift;
    }
    return out;
}

/*
 * Blend a window's pixels onto @dst at (@x, @y). @src holds @sw by @sh
 * a8r8g8b8 pixels, or a8b8g8r8 ones if @swap_rb.
 */
static void tegra_dc_blend(pixman_image_t *dst, int x, int y, const uint32_t *src,
                           int sstride, int sw, int sh, bool swap_rb, win_common_regs *r)
{
    win_blend_select_t sel = r->win_blend_layer_control.color_key_select ?
                             r->win_blend_nomatch_select : r->win_blend_match_select;
    uint32_t k1 = r->win_blend_layer_control.k1;
    uint32_t k2 = r->win_blend_layer_control.k2;
    int dw = pixman_image_get_width(dst), dh = pixman_image_get_height(dst);
    int dstride = pixman_image_get_stride(dst) / 4;
    uint32_t *dp = pixman_image_get_data(dst);
    /* Unless a factor reads the destination alpha, they depend on the source alpha only. */
    bool per_pixel = sel.src_color == 3 || sel.src_color == 4 ||
                     sel.dst_color == 4 || sel.dst_color == 5;
    uint32_t table[256][4];

    if (!per_pixel) {
        for (int a = 0; a < 256; a++) {
            tegra_dc_blend_factors(sel, k1, k2, a, 0, table[a]);
            table[a][2] = mul255(a, table[a][2]);
        }
    }
    for (int j = MAX(0, -y); j < sh && y + j < dh; j++) {
        const uint32_t *srow = src + j * sstride;
        uint32_t *drow = dp + (y + j) * dstride + x;

        for (int i = MAX(0, -x); i < sw && x + i < dw; i++) {
            uint32_t sc = srow[i], dc = drow[i];
            uint32_t f[4];

            if (swap_rb) {
                sc = (sc & 0xff00ff00) | ((sc >> 16) & 0xff) | ((sc & 0xff) << 16);
            }
            if (per_pixel) {
                tegra_dc_blend_factors(sel, k1, k2, sc >> 24, dc >> 24, f);
                f[2] = mul255(sc >> 24, f[2]);
                drow[i] = tegra_dc_blend_pixel(sc, dc, f);
            } else {
                drow[i] = tegra_dc_blend_pixel(sc, dc, table[sc >> 24]);
            }
        }
    }
}

/* For formats with 1-bit alpha, the window's weight for each alpha value. */
static void tegra_dc_alpha_1bit(pixman_image_t *image, win_common_regs *r)
{
    uint32_t w0 = r->win_blend_alpha_1bit.weight0 << 24;
    uint32_t w1 = r->win_blend_alpha_1bit.weight1 << 24;
    int w = pixman_image_get_width(image), h = pixman_image_get_height(image);
    int stride = pixman_image_get_stride(image) / 4;
    uint32_t *data = pixman_image_get_data(image);

    for (int j = 0; j < h; j++) {
        for (int i = 0; i < w; i++) {
            uint32_t *p = &data[j * stride + i];

            *p = (*p & 0xffffff) | (*p >> 24 ? w1 : w0);
        }
    }
}

/* Blend a window onto the canvas, both in the panel's own orientation. */
static void tegra_dc_compose_window(pixman_image_t *canvas, display_window *win)
{
    win_common_regs *r = &win->regs_shown;

    if (!r->win_options.win_enable || !win->surface)
        return;

    pixman_image_t *image = win->surface->image;
    int x = r->win_position.h_position;
    int y = r->win_position.v_position;
    int width = MIN((int)r->win_size.h_size, pixman_image_get_width(image));
    int height = MIN((int)r->win_size.v_size, pixman_image_get_height(image));
    pixman_format_code_t format = pixman_image_get_format(image);

    if (r->win_blend_layer_control.blend_bypass) {
        pixman_image_composite(PIXMAN_OP_SRC, image, NULL, canvas,
                               0, 0, 0, 0, x, y, width, height);
        return;
    }

    /* 32-bit pixels with alpha blend straight from the surface. */
    if (format == PIXMAN_a8r8g8b8 || format == PIXMAN_a8b8g8r8) {
        tegra_dc_blend(canvas, x, y, pixman_image_get_data(image),
                       pixman_image_get_stride(image) / 4, width, height,
                       format == PIXMAN_a8b8g8r8, r);
        return;
    }

    pixman_image_t *pixels = pixman_image_create_bits(PIXMAN_a8r8g8b8, width, height,
                                                      NULL, 0);

    pixman_image_composite(PIXMAN_OP_SRC, image, NULL, pixels,
                           0, 0, 0, 0, 0, 0, width, height);
    switch (r->win_color_depth.color_depth) {
    case 5: // B5G5R5A
    case 7: // AB5G5R5
        tegra_dc_alpha_1bit(pixels, r);
        break;
    }
    tegra_dc_blend(canvas, x, y, pixman_image_get_data(pixels),
                   pixman_image_get_stride(pixels) / 4, width, height, false, r);
    pixman_image_unref(pixels);
}

/* Fetch the window's pixels if needed; whether the picture changed. */
static bool tegra_dc_update_window(display_window *win)
{
    bool enabled = win->regs_shown.win_options.win_enable;
    bool changed = enabled != win->shown;

    win->shown = enabled;
    if (enabled) {
        changed |= refresh_window(win);
    }
    return changed;
}

static void tegra_dc_vblank(void *opaque)
{
    tegra_dc *s = opaque;
    bool flag=false;

    if (s->dc.cmd_display_command.display_ctrl_mode == 0) {
        return;
    }

    if (s->dc.cmd_cont_syncpt_vsync.vsync_en) {
        host1x_incr_syncpt(s->dc.cmd_cont_syncpt_vsync.vsync_indx);
    }

    if (s->dc.cmd_int_enable.v_blank_int_enable) {
        s->dc.cmd_int_status.v_blank_int = 1;
        if (s->dc.cmd_int_mask.v_blank_int_mask)
            flag = true;
    }

    if (s->dc.cmd_int_enable.frame_end_int_enable) {
        s->dc.cmd_int_status.frame_end_int = 1;
        if (s->dc.cmd_int_mask.frame_end_int_mask)
            flag = true;
    }

    if (flag)
        TRACE_IRQ_RAISE(s->iomem.addr, s->irq);
}

bool tegra_dc_get_vblank_syncpt(void *opaque, uint32_t *out)
{
    tegra_dc *s = opaque;

    if (s->dc.cmd_display_command.display_ctrl_mode == 0) {
        return false;
    }

    if (s->dc.cmd_cont_syncpt_vsync.vsync_en) {
        *out = s->dc.cmd_cont_syncpt_vsync.vsync_indx;
        return true;
    }

    return false;
}

static void tegra_dc_module_write(struct host1x_module *module,
                                  uint32_t offset, uint32_t data)
{
    tegra_dc *s = module->opaque;

    TRACE_WRITE(module->class_id, offset, data, data);

    dc_handler.write(&s->dc, offset, data);
}

static uint32_t tegra_dc_module_read(struct host1x_module *module,
                                     uint32_t offset)
{
    tegra_dc *s = module->opaque;
    uint32_t ret = dc_handler.read(&s->dc, offset);

    TRACE_READ(module->class_id, offset, ret);

    return ret;
}

void tegra_dc_note_2d_compose(uint64_t dst_addr, uint32_t xform)
{
    qatomic_set(&last_2d_addr, dst_addr);
    qatomic_set(&last_2d_xform, xform);
}

#define TEGRA_DC_MAX_INSTANCES 2
static tegra_dc *dc_instances[TEGRA_DC_MAX_INSTANCES];
static int dc_num_instances;

void tegra_dc_set_rotation_override(int rotate)
{
    for (int i = 0; i < dc_num_instances; i++) {
        dc_instances[i]->rotate = rotate;
    }
}

int tegra_dc_get_rotation_override(void)
{
    if (dc_num_instances > 0) {
        return dc_instances[0]->rotate;
    }
    return TEGRA_ROTATE_AUTO;
}

int tegra_dc_get_effective_rotation(void)
{
    if (dc_num_instances > 0) {
        return dc_instances[0]->shown_rotate;
    }
    return 0;
}

bool tegra_dc_effective_is_auto(void)
{
    return tegra_dc_get_rotation_override() == TEGRA_ROTATE_AUTO;
}

bool tegra_dc_has_display(void)
{
    return dc_num_instances > 0;
}

typedef struct Turn {
    int a, b, c, d; /* [[a b] [c d]] */
} Turn;

static Turn turn_of_xform(uint32_t xf)
{
    int fx = (xf & TEGRA_XF_FLIP_X) ? -1 : 1;
    int fy = (xf & TEGRA_XF_FLIP_Y) ? -1 : 1;
    if (xf & TEGRA_XF_TRANSPOSE) {
        return (Turn){ 0, fy, fx, 0 };
    }
    return (Turn){ fx, 0, 0, fy };
}

static Turn turn_mul(Turn l, Turn r)
{
    return (Turn){ l.a * r.a + l.b * r.c, l.a * r.b + l.b * r.d,
                   l.c * r.a + l.d * r.c, l.c * r.b + l.d * r.d };
}


static int undo_rot(Turn t)
{
    if (t.a * t.d - t.b * t.c != 1) {
        return 0;
    }
    Turn inv = { t.a, t.c, t.b, t.d }; /* a rotation's inverse is its transpose */
    if (inv.a == 0 && inv.b == -1) {
        return 1;
    }
    if (inv.a == -1) {
        return 2;
    }
    if (inv.a == 0 && inv.b == 1) {
        return 3;
    }
    return 0;
}

static int tegra_dc_auto_rotate(tegra_dc *s)
{
    display_window *wins[] = { &s->win_a, &s->win_b, &s->win_c, &s->win_d,
                               &s->win_t };
    display_window *primary = NULL;
    uint64_t primary_area = 0;

    for (unsigned i = 0; i < ARRAY_SIZE(wins); i++) {
        win_common_regs *r = &wins[i]->regs_shown;
        uint64_t area;

        if (!r->win_options.win_enable) {
            continue;
        }
        area = (uint64_t)r->win_size.h_size * r->win_size.v_size;
        if (!primary || area > primary_area) {
            primary = wins[i];
            primary_area = area;
        }
    }
    if (!primary) {
        return 0;
    }

    win_common_regs *r = &primary->regs_shown;
    uint32_t xf = (r->win_options.h_direction ? TEGRA_XF_FLIP_X : 0) |
                  (r->win_options.v_direction ? TEGRA_XF_FLIP_Y : 0) |
                  ((r->win_options.reg32 & BIT(4)) ? TEGRA_XF_TRANSPOSE : 0);
    Turn t = turn_of_xform(xf);

    if (qatomic_read(&last_2d_addr) != 0 &&
        display_window_base_addr(primary) == qatomic_read(&last_2d_addr)) {
        t = turn_mul(t, turn_of_xform(qatomic_read(&last_2d_xform)));
    }
    switch (undo_rot(t)) {
    case 1: return 90;
    case 2: return 180;
    case 3: return 270;
    default: return 0;
    }
}

// NOTE: Blending is not handled.
static void tegra_dc_compose(void *opaque)
{
    tegra_dc *s = opaque;
    display_window *wins[] = { &s->win_a, &s->win_b, &s->win_c, &s->win_d, &s->win_t };
    bool changed = false;

    if (s->dc.cmd_display_command.display_ctrl_mode == 0) {
        return;
    }

    int width = s->dc.disp_disp_active.h_disp_active;
    int height = s->dc.disp_disp_active.v_disp_active;
    int rot = s->rotate == TEGRA_ROTATE_AUTO ? tegra_dc_auto_rotate(s)
                                             : s->rotate;
    int con_width = width, con_height = height;
    if (rot == 90 || rot == 270) {
        con_width = height;
        con_height = width;
    }
    if (rot != s->shown_rotate) {
        printf("%s: view rotation %d -> %d%s\n", __func__, s->shown_rotate, rot,
               s->rotate == TEGRA_ROTATE_AUTO ? " (auto)" : " (manual)");
    }
    s->shown_rotate = rot;

    DisplaySurface *surface = qemu_console_surface(s->console);
    if (!surface || surface_width(surface) != con_width || surface_height(surface) != con_height ||
        s->dc.disp_blend_background_color.reg32 != s->shown_background) {
        changed = true;
    }
    s->shown_background = s->dc.disp_blend_background_color.reg32;
    if (s->cmu.gen != s->cmu.shown_gen) {
        changed = true;
        s->cmu.shown_gen = s->cmu.gen;
    }
    const bool cmu_enable = s->dc.disp_disp_color_control.cmu_enable;
    for (int i = 0; i < ARRAY_SIZE(wins); i++) {
        wins[i]->regs_shown = wins[i]->regs_active;
    }
    qemu_console_resize(s->console, con_width, con_height);

    /*
     * Fetching and composing a frame takes milliseconds, and vCPUs need the
     * BQL for every timer read. The rest runs on the main loop thread, which
     * alone touches the windows' surfaces, the canvas and the console, and
     * reads the registers from the copies above.
     */
    bql_unlock();
    for (int i = 0; i < ARRAY_SIZE(wins); i++) {
        changed |= tegra_dc_update_window(wins[i]);
    }
    /* Nothing to do on a still picture, which is most of the time. */
    if (!changed) {
        bql_lock();
        return;
    }

    if (!s->canvas || pixman_image_get_width(s->canvas) != width ||
        pixman_image_get_height(s->canvas) != height) {
        if (s->canvas) {
            pixman_image_unref(s->canvas);
        }
        s->canvas = pixman_image_create_bits(PIXMAN_a8r8g8b8, width, height, NULL, 0);
    }

    // Fill the image with the background color. pixman color is 16bit.
    pixman_rectangle16_t rect = { .x = 0, .y = 0, .width = width, .height = height };
    pixman_color_t color = { 0 };
    if (tegra_board >= TEGRAX1_BOARD) {
        color = (pixman_color_t) {
            .red = extract32(s->shown_background, 0, 8) << 8,
            .green = extract32(s->shown_background, 8, 8) << 8,
            .blue = extract32(s->shown_background, 16, 8) << 8,
            .alpha = extract32(s->shown_background, 24, 8) << 8,
        };
    }
    pixman_image_fill_rectangles(PIXMAN_OP_SRC, s->canvas, &color, 1, &rect);

    /* Back to front: by layer depth, lower is nearer the front. */
    display_window *order[ARRAY_SIZE(wins)];
    for (int i = 0; i < ARRAY_SIZE(wins); i++) {
        int j = i;

        while (j > 0 && order[j - 1]->regs_shown.win_blend_layer_control.window_layer_depth <
                        wins[i]->regs_shown.win_blend_layer_control.window_layer_depth) {
            order[j] = order[j - 1];
            j--;
        }
        order[j] = wins[i];
    }

#ifdef CONFIG_METAL
    {
        bool metal_ok = true;
        uint8_t cmu_map[3][256];
        const uint8_t *cmu_lut = NULL;

        if (cmu_enable) {
            bool diagonal = true;
            int32_t k[9];
            for (int i = 0; i < 9; i++) {
                k[i] = tegra_dc_cmu_coef(s->cmu.csc[i]);
                if (i % 4 && k[i]) {
                    diagonal = false;
                }
            }
            if (diagonal) {
                bool identity = true;
                for (int c = 0; c < 3; c++) {
                    for (int v = 0; v < 256; v++) {
                        int32_t x = (k[4 * c] * (int32_t)s->cmu.lut1[c][v]) >> 8;
                        cmu_map[c][v] = s->cmu.lut2[c][tegra_dc_cmu_zone(MIN(MAX(x, 0), 4095))];
                        identity &= cmu_map[c][v] == v;
                    }
                }
                if (!identity) {
                    cmu_lut = &cmu_map[0][0];
                }
            } else {
                metal_ok = false;
            }
        }

        TegraDcMetalWindow mwins[ARRAY_SIZE(wins)] = { 0 };
        int nmwins = 0;

        for (int i = 0; metal_ok && i < ARRAY_SIZE(order); i++) {
            display_window *w = order[i];
            win_common_regs *r = &w->regs_shown;
            if (!r->win_options.win_enable || !w->surface) {
                continue;
            }
            pixman_image_t *img = w->surface->image;
            pixman_format_code_t fmt = pixman_image_get_format(img);
            if (fmt != PIXMAN_a8r8g8b8 && fmt != PIXMAN_x8r8g8b8 &&
                fmt != PIXMAN_a8b8g8r8 && fmt != PIXMAN_x8b8g8r8) {
                metal_ok = false;
                break;
            }
            win_blend_select_t sel = r->win_blend_layer_control.color_key_select ?
                                     r->win_blend_nomatch_select : r->win_blend_match_select;
            mwins[nmwins++] = (TegraDcMetalWindow) {
                .pixels = pixman_image_get_data(img),
                .width = pixman_image_get_width(img),
                .height = pixman_image_get_height(img),
                .stride = pixman_image_get_stride(img),
                .dst_x = r->win_position.h_position,
                .dst_y = r->win_position.v_position,
                .dst_w = MIN((int)r->win_size.h_size, pixman_image_get_width(img)),
                .dst_h = MIN((int)r->win_size.v_size, pixman_image_get_height(img)),
                .swap_rb = (fmt == PIXMAN_a8b8g8r8 || fmt == PIXMAN_x8b8g8r8),
                .opaque_alpha = (fmt == PIXMAN_x8r8g8b8 || fmt == PIXMAN_x8b8g8r8),
                .blend_bypass = r->win_blend_layer_control.blend_bypass != 0,
                .k1 = r->win_blend_layer_control.k1,
                .k2 = r->win_blend_layer_control.k2,
                .src_color = sel.src_color,
                .dst_color = sel.dst_color,
                .src_alpha = sel.src_alpha,
                .dst_alpha = sel.dst_alpha,
            };
        }
        if (metal_ok) {
            if (!s->metal_comp) {
                s->metal_comp = tegra_dc_metal_new(s->console);
            }
            uint32_t bg_rgba = tegra_board >= TEGRAX1_BOARD ? s->shown_background : 0;
            if (s->metal_comp &&
                tegra_dc_metal_compose(s->metal_comp, width, height, con_width, con_height,
                                       rot, bg_rgba, cmu_lut, mwins, nmwins)) {
                bql_lock();
                dpy_gfx_update(s->console, 0, 0, con_width, con_height);
                return;
            }
        }
    }
    if (s->metal_comp) {
        tegra_dc_metal_set_active(s->metal_comp, false);
    }
#endif

    for (int i = 0; i < ARRAY_SIZE(order); i++) {
        tegra_dc_compose_window(s->canvas, order[i]);
    }

    if (cmu_enable) {
        tegra_dc_apply_cmu(s, s->canvas);
    }

    /* One rotation for the whole picture. */
    int x = 0, y = 0;
    if (rot) {
        tegra_dc_pixman_transform_rotate(s->canvas, rot, &x, &y, &width, &height);
    }
    pixman_image_composite(PIXMAN_OP_SRC, s->canvas, NULL,
                           qemu_console_surface(s->console)->image,
                           0, 0, 0, 0, 0, 0, con_width, con_height);
    pixman_image_set_transform(s->canvas, NULL);
    bql_lock();
    dpy_gfx_update(s->console, 0, 0, con_width, con_height);
}

static const GraphicHwOps tegra_dc_ops = {
    .gfx_update = tegra_dc_compose,
};

static void tegra_dc_priv_realize(DeviceState *dev, Error **errp)
{
    tegra_dc *s = TEGRA_DC(dev);

    sysbus_init_irq(SYS_BUS_DEVICE(dev), &s->irq);

    memory_region_init_io(&s->iomem, OBJECT(dev), &tegra_dc_mem_ops, s,
                          "tegra.dc", TEGRA_DISPLAY_SIZE);
    sysbus_init_mmio(SYS_BUS_DEVICE(dev), &s->iomem);

    init_window(&s->win_a, WIN_A_CAPS);
    init_window(&s->win_b, WIN_B_CAPS);
    init_window(&s->win_c, WIN_C_CAPS);
    init_window(&s->win_d, WIN_C_CAPS);
    init_window(&s->win_t, WIN_C_CAPS);

    /* Windows are fetched through this controller's SMMU client. */
    AddressSpace *dma_as = tegra_mc_get_iommu_address_space(
        s->module.class_id == 0x71 ? TegraIommuDeviceName_Dcb : TegraIommuDeviceName_Dc, NULL);
    s->win_a.dma_as = s->win_b.dma_as = s->win_c.dma_as = dma_as;
    s->win_d.dma_as = s->win_t.dma_as = dma_as;

    s->ptimer = ptimer_init(tegra_dc_vblank, s, PTIMER_POLICY_CONTINUOUS_TRIGGER);
    ptimer_transaction_begin(s->ptimer);
    ptimer_set_freq(s->ptimer, s->disp_refresh_rate);
    ptimer_transaction_commit(s->ptimer);

    s->module.reg_write = tegra_dc_module_write;
    s->module.reg_read = tegra_dc_module_read;
    register_host1x_bus_module(&s->module, s);

    s->console = graphic_console_init(DEVICE(dev), 0, &tegra_dc_ops, s);

    if (dc_num_instances < TEGRA_DC_MAX_INSTANCES) {
        dc_instances[dc_num_instances++] = s;
    }
    object_property_set_description(OBJECT(dev), "rotate",
                                    "-1 follows the guest (DC/VIC turns), "
                                    "else a fixed 0/90/180/270 view rotation");
}

static Property tegra_dc_properties[] = {
    DEFINE_PROP_UINT32("display_width",  tegra_dc, disp_width, 1366),
    DEFINE_PROP_UINT32("display_height", tegra_dc, disp_height, 768),
    DEFINE_PROP_INT32("rotate",  tegra_dc, rotate, TEGRA_ROTATE_AUTO),
    DEFINE_PROP_UINT8("refresh_rate", tegra_dc, disp_refresh_rate, 60),
    DEFINE_PROP_UINT8("class_id", tegra_dc, module.class_id, 0x70),
    DEFINE_PROP_END_OF_LIST(),
};

static void tegra_dc_class_init(ObjectClass *klass, void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);

    device_class_set_props(dc, tegra_dc_properties);
    dc->realize = tegra_dc_priv_realize;
    dc->reset = tegra_dc_priv_reset;
}

static const TypeInfo tegra_dc_info = {
    .name = TYPE_TEGRA_DC,
    .parent = TYPE_SYS_BUS_DEVICE,
    .instance_size = sizeof(tegra_dc),
    .class_init = tegra_dc_class_init,
};

static void tegra_dc_register_types(void)
{
    type_register_static(&tegra_dc_info);
}

type_init(tegra_dc_register_types)
