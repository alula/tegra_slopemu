/*
 * Nintendo Switch buttons on the console: volume up/down and power.
 *
 * Each is a bool QOM property, true while pressed, so that a frontend can
 * press and hold them with qom-set. The volume buttons are active-low
 * GPIOs; the power button drives the PMIC's EN0 input (high = pressed).
 *
 * This work is licensed under the GNU GPL license version 2 or later.
 */

#include "qemu/osdep.h"
#include "hw/irq.h"
#include "hw/qdev-core.h"
#include "qapi/error.h"
#include "qapi/visitor.h"
#include "qom/object.h"

#define TYPE_NX_BUTTONS "nx-buttons"
OBJECT_DECLARE_SIMPLE_TYPE(NxButtonsState, NX_BUTTONS)

enum {
    NX_BUTTON_VOL_UP,
    NX_BUTTON_VOL_DOWN,
    NX_BUTTON_POWER,
    NX_BUTTON_COUNT,
};

static const struct {
    const char *name;
    const char *gpio;
    bool active_low;
} nx_buttons[NX_BUTTON_COUNT] = {
    [NX_BUTTON_VOL_UP]   = { "vol-up",   "vol-up-n",   true },
    [NX_BUTTON_VOL_DOWN] = { "vol-down", "vol-down-n", true },
    [NX_BUTTON_POWER]    = { "power",    "power",      false },
};

struct NxButtonsState {
    DeviceState parent_obj;

    bool pressed[NX_BUTTON_COUNT];
    qemu_irq out[NX_BUTTON_COUNT];
};

static int nx_buttons_index(const char *name)
{
    for (int i = 0; i < NX_BUTTON_COUNT; i++) {
        if (!strcmp(nx_buttons[i].name, name)) {
            return i;
        }
    }
    g_assert_not_reached();
}

static void nx_buttons_update(NxButtonsState *s, int i)
{
    qemu_set_irq(s->out[i], s->pressed[i] != nx_buttons[i].active_low);
}

static void nx_buttons_get(Object *obj, Visitor *v, const char *name,
                           void *opaque, Error **errp)
{
    NxButtonsState *s = NX_BUTTONS(obj);

    visit_type_bool(v, name, &s->pressed[nx_buttons_index(name)], errp);
}

static void nx_buttons_set(Object *obj, Visitor *v, const char *name,
                           void *opaque, Error **errp)
{
    NxButtonsState *s = NX_BUTTONS(obj);
    int i = nx_buttons_index(name);
    bool value;

    if (!visit_type_bool(v, name, &value, errp)) {
        return;
    }
    s->pressed[i] = value;
    nx_buttons_update(s, i);
}

static void nx_buttons_init(Object *obj)
{
    NxButtonsState *s = NX_BUTTONS(obj);

    for (int i = 0; i < NX_BUTTON_COUNT; i++) {
        qdev_init_gpio_out_named(DEVICE(obj), &s->out[i], nx_buttons[i].gpio, 1);
        object_property_add(obj, nx_buttons[i].name, "bool",
                            nx_buttons_get, nx_buttons_set, NULL, NULL);
    }
}

static const TypeInfo nx_buttons_info = {
    .name          = TYPE_NX_BUTTONS,
    .parent        = TYPE_DEVICE,
    .instance_size = sizeof(NxButtonsState),
    .instance_init = nx_buttons_init,
};

static void nx_buttons_register_types(void)
{
    type_register_static(&nx_buttons_info);
}

type_init(nx_buttons_register_types)
