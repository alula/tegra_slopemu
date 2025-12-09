/*
 * Nintendo Switch UART Joy-Con controller
 *
 * Copyright (c) Alula
 *
 * This code is licensed under the GPL.
 */

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/module.h"
#include "qom/object.h"
#include "ui/console.h"
#include "sysemu/sysemu.h"

#define TYPE_NX_JOYCON_UART "nx_joycon_uart"
OBJECT_DECLARE_SIMPLE_TYPE(NXJoyConState, NXJoyCon)

static void nx_joycon_uart_class_init(ObjectClass *klass, void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);

    dc->realize = tegra_uart_priv_realize;
    dc->vmsd = &vmstate_tegra_uart;
    dc->reset = tegra_uart_priv_reset;
}

static const TypeInfo nx_joycon_uart_gamepad_info[] = {
    {
        .name = TYPE_NX_JOYCON_UART,
        .parent = TYPE_SYS_BUS_DEVICE,
        .instance_size = sizeof(NXJoyCon),
        .class_init = nx_joycon_uart_class_init,
    },
};

DEFINE_TYPES(nx_joycon_uart_gamepad_info);
