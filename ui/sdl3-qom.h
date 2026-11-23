/*
 * QEMU SDL3 display: QOM explorer.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or later.
 * See the COPYING file in the top-level directory.
 */

#ifndef UI_SDL3_QOM_H
#define UI_SDL3_QOM_H

/* The QOM tree with its properties, editable; closed by clearing @open. */
void sdl3_qom_window(bool *open);

#endif
