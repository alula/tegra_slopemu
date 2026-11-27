/*
 * ARM NVIDIA Tegra display auto-rotation.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or later.
 * See the COPYING file in the top-level directory.
 */
#ifndef TEGRA_DC_ROTATE_H
#define TEGRA_DC_ROTATE_H

#include <stdbool.h>
#include <stdint.h>

enum {
    TEGRA_XF_FLIP_X = 1u,
    TEGRA_XF_FLIP_Y = 2u,
    TEGRA_XF_TRANSPOSE = 4u,
};

#define TEGRA_ROTATE_AUTO (-1)

void tegra_dc_note_2d_compose(uint64_t dst_addr, uint32_t xform);

void tegra_dc_set_rotation_override(int rotate);
int tegra_dc_get_rotation_override(void);

int tegra_dc_get_effective_rotation(void);
bool tegra_dc_effective_is_auto(void);

bool tegra_dc_has_display(void);

#endif /* TEGRA_DC_ROTATE_H */
