/*
 * QEMU SDL3 display: Nintendo Switch (tegrax1) controls.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or later.
 * See the COPYING file in the top-level directory.
 */

#ifndef UI_SDL3_SWITCH_H
#define UI_SDL3_SWITCH_H

#include <SDL3/SDL.h>

/* Items of the main menu bar; nothing unless the machine is a Switch. */
void sdl3_switch_menu(void);

/* Controllers coming and going, their buttons and motion. */
void sdl3_switch_event(const SDL_Event *ev);

/* The windows opened from that menu; also passes the controllers' state on, each frame. */
void sdl3_switch_windows(void);

#endif
