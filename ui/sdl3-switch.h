/*
 * QEMU SDL3 display: Nintendo Switch (tegrax1) controls.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or later.
 * See the COPYING file in the top-level directory.
 */

#ifndef UI_SDL3_SWITCH_H
#define UI_SDL3_SWITCH_H

/* Items of the main menu bar; nothing unless the machine is a Switch. */
void sdl3_switch_menu(void);

/* Hardware menu (DRAM type today, battery and friends tomorrow). */
void sdl3_hardware_menu(void);

/* The windows opened from that menu. */
void sdl3_switch_windows(void);

#endif
