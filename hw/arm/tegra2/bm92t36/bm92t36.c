/*
 * ROHM BM92T36 USB Power Delivery controller (minimal).
 *
 * Registers are 16 bits wide and read as stored; nothing is plugged in.
 * The ALERT pin (active-low) is asserted at reset and released when the
 * host reads ALERT_STATUS, like the power-on alert of the real chip.
 *
 * This work is licensed under the GNU GPL license version 2 or later.
 */

#include "qemu/osdep.h"
#include "hw/i2c/i2c.h"
#include "hw/irq.h"
#include "hw/qdev-core.h"
#include "migration/vmstate.h"
#include "qom/object.h"

#define TYPE_BM92T36 "bm92t36"
OBJECT_DECLARE_SIMPLE_TYPE(BM92T36State, BM92T36)

#define BM92T36_NUM_REGS     0x100
#define BM92T36_ALERT_STATUS 0x02
#define BM92T36_FW_TYPE      0x4B
#define BM92T36_MAN_ID       0x4D
#define BM92T36_DEV_ID       0x4E

struct BM92T36State {
    I2CSlave parent_obj;

    qemu_irq alert_n;
    int32_t addr; /* byte address, -1 until the register is sent */
    bool alert;
    uint16_t regs[BM92T36_NUM_REGS];
};

static void bm92t36_set_alert(BM92T36State *s, bool alert)
{
    s->alert = alert;
    qemu_set_irq(s->alert_n, !alert);
}

static int bm92t36_send(I2CSlave *i2c, uint8_t data)
{
    BM92T36State *s = BM92T36(i2c);

    if (s->addr < 0) {
        s->addr = data * 2;
    } else {
        uint8_t *bytes = (uint8_t *)s->regs;

        bytes[s->addr] = data;
        s->addr = (s->addr + 1) % (BM92T36_NUM_REGS * 2);
    }
    return 0;
}

static uint8_t bm92t36_recv(I2CSlave *i2c)
{
    BM92T36State *s = BM92T36(i2c);
    uint8_t *bytes = (uint8_t *)s->regs;
    uint8_t value;

    if (s->addr < 0) {
        s->addr = 0;
    }
    if (s->addr / 2 == BM92T36_ALERT_STATUS && s->alert) {
        bm92t36_set_alert(s, false);
    }
    value = bytes[s->addr];
    s->addr = (s->addr + 1) % (BM92T36_NUM_REGS * 2);
    return value;
}

static int bm92t36_event(I2CSlave *i2c, enum i2c_event event)
{
    BM92T36State *s = BM92T36(i2c);

    if (event == I2C_START_SEND) {
        s->addr = -1;
    }
    return 0;
}

static void bm92t36_reset(DeviceState *dev)
{
    BM92T36State *s = BM92T36(dev);

    s->addr = -1;
    memset(s->regs, 0, sizeof(s->regs));
    /* FW_TYPE nibbles 0x3/0x6 (v0x36) MAN_ID 0x4B5 (ROHM) DEV_ID 0x3B0. */
    s->regs[BM92T36_FW_TYPE] = cpu_to_le16(0x0603);
    s->regs[BM92T36_MAN_ID] = cpu_to_le16(0x04B5);
    s->regs[BM92T36_DEV_ID] = cpu_to_le16(0x03B0);
    bm92t36_set_alert(s, true);
}

static void bm92t36_init(Object *obj)
{
    BM92T36State *s = BM92T36(obj);

    qdev_init_gpio_out_named(DEVICE(obj), &s->alert_n, "alert-n", 1);
}

/* Drive the alert line again: whatever it is wired to may have been reset. */
static int bm92t36_post_load(void *opaque, int version_id)
{
    BM92T36State *s = opaque;

    bm92t36_set_alert(s, s->alert);
    return 0;
}

static const VMStateDescription vmstate_bm92t36 = {
    .name = TYPE_BM92T36,
    .version_id = 1,
    .minimum_version_id = 1,
    .post_load = bm92t36_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_I2C_SLAVE(parent_obj, BM92T36State),
        VMSTATE_INT32(addr, BM92T36State),
        VMSTATE_BOOL(alert, BM92T36State),
        VMSTATE_UINT16_ARRAY(regs, BM92T36State, BM92T36_NUM_REGS),
        VMSTATE_END_OF_LIST()
    }
};

static void bm92t36_class_init(ObjectClass *klass, void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);
    I2CSlaveClass *sc = I2C_SLAVE_CLASS(klass);

    dc->reset = bm92t36_reset;
    dc->vmsd = &vmstate_bm92t36;
    sc->send = bm92t36_send;
    sc->recv = bm92t36_recv;
    sc->event = bm92t36_event;
}

static const TypeInfo bm92t36_info = {
    .name          = TYPE_BM92T36,
    .parent        = TYPE_I2C_SLAVE,
    .instance_size = sizeof(BM92T36State),
    .instance_init = bm92t36_init,
    .class_init    = bm92t36_class_init,
};

static void bm92t36_register_types(void)
{
    type_register_static(&bm92t36_info);
}

type_init(bm92t36_register_types)
