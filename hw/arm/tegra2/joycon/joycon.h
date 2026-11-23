/*
 * Nintendo Switch Joy-Con attached to the rail UART.
 *
 * This work is licensed under the GNU GPL license version 2 or later.
 */

#ifndef TEGRA_JOYCON_H
#define TEGRA_JOYCON_H

#include "chardev/char.h"
#include "hw/irq.h"

#define TYPE_CHARDEV_NX_JOYCON "chardev-nx-joycon"

/*
 * A Joy-Con as chardev @id (QOM path /chardevs/@id), for the left or right
 * rail. @spi_file is a dump of its SPI flash; without one a plausible image
 * is made up.
 */
Chardev *nx_joycon_new(const char *id, bool right, const char *spi_file,
                       Error **errp);

/* The rail's attach detect input, low while the Joy-Con is attached. */
void nx_joycon_connect_detect(Chardev *chr, qemu_irq detect_n);

#endif
