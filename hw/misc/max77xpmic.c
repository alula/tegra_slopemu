/*
 * MAX77XPMIC serial pmic emulation
 *
 * Copyright (c) 2018 BALATON Zoltan
 * Copyright (c) yellows8
 *
 * This work is licensed under the GNU GPL license version 2 or later.
 *
 */

// Based on m41t80.c.

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/module.h"
#include "qemu/timer.h"
#include "qemu/bcd.h"
#include "hw/i2c/i2c.h"
#include "hw/irq.h"
#include "qom/object.h"
#include "migration/vmstate.h"
#include "hw/qdev-properties.h"
#include "sysemu/runstate.h"

#define TYPE_MAX77XPMIC "max77xpmic"
OBJECT_DECLARE_SIMPLE_TYPE(MAX77XPMICState, MAX77XPMIC)

#define REG_IRQTOP      0x05
#define REG_ONOFFIRQ    0x0B
#define REG_IRQTOPM     0x0D
#define REG_ONOFFIRQM   0x12
#define REG_ONOFFSTAT   0x15

#define IRQTOP_ONOFF    BIT(1)
#define IRQTOPM_GLBLM   BIT(7)
#define ONOFFIRQ_EN0_1SEC BIT(1)
#define ONOFFIRQ_EN0_F  BIT(2)
#define ONOFFIRQ_EN0_R  BIT(3)
#define ONOFFSTAT_EN0   BIT(2)

struct MAX77XPMICState {
    I2CSlave parent_obj;
    int8_t addr;
    uint32_t version;

    qemu_irq irq;
    QEMUTimer *en0_timer;
    uint8_t regs[0x71];
};

static void max77xpmic_update_irq(MAX77XPMICState *s)
{
    uint8_t top = 0;

    if (s->regs[REG_ONOFFIRQ] & ~s->regs[REG_ONOFFIRQM]) {
        top |= IRQTOP_ONOFF;
    }
    s->regs[REG_IRQTOP] = top;
    qemu_set_irq(s->irq, !(s->regs[REG_IRQTOPM] & IRQTOPM_GLBLM) &&
                         (top & ~s->regs[REG_IRQTOPM]));
}

static void max77xpmic_onoff_event(MAX77XPMICState *s, uint8_t bits)
{
    s->regs[REG_ONOFFIRQ] |= bits;
    max77xpmic_update_irq(s);
}

static void max77xpmic_en0_held(void *opaque)
{
    max77xpmic_onoff_event(opaque, ONOFFIRQ_EN0_1SEC);
}

/* EN0 is the power button: high while pressed. */
static void max77xpmic_set_en0(void *opaque, int n, int level)
{
    MAX77XPMICState *s = opaque;
    bool pressed = level;

    if (pressed == !!(s->regs[REG_ONOFFSTAT] & ONOFFSTAT_EN0)) {
        return;
    }
    if (pressed) {
        s->regs[REG_ONOFFSTAT] |= ONOFFSTAT_EN0;
        timer_mod(s->en0_timer,
                  qemu_clock_get_ms(QEMU_CLOCK_VIRTUAL) + 1000);
        max77xpmic_onoff_event(s, ONOFFIRQ_EN0_R);
    } else {
        s->regs[REG_ONOFFSTAT] &= ~ONOFFSTAT_EN0;
        timer_del(s->en0_timer);
        max77xpmic_onoff_event(s, ONOFFIRQ_EN0_F);
    }
}

/* Drive the interrupt line again: whatever it is wired to may have been reset. */
static int max77xpmic_post_load(void *opaque, int version_id)
{
    max77xpmic_update_irq(opaque);
    return 0;
}

static const VMStateDescription vmstate_max77xpmic = {
    .name = "max77xpmic",
    .version_id = 2,
    .minimum_version_id = 1,
    .post_load = max77xpmic_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_I2C_SLAVE(parent_obj, MAX77XPMICState),
        VMSTATE_INT8(addr, MAX77XPMICState),
        VMSTATE_UINT8_ARRAY(regs, MAX77XPMICState, 0x71),
        VMSTATE_END_OF_LIST()
    }
};

static void max77xpmic_reset(DeviceState *dev)
{
    MAX77XPMICState *s = MAX77XPMIC(dev);
    uint8_t en0 = s->regs[REG_ONOFFSTAT] & ONOFFSTAT_EN0;

    s->addr = -1;

    // Configure reset values.
    memset(s->regs, 0, sizeof(s->regs));

    s->regs[0x00] = 0x12; // CNFGGLBL1
    s->regs[0x01] = 0x03; // CNFGGLBL2
    s->regs[0x03] = 0x4C; // CNFG1_32K
    s->regs[0x04] = 0x41; // CNFGBBC
    s->regs[0x0C] = 0x40; // NVERC
    s->regs[0x0D] = 0x75; // IRQTOPM
    s->regs[0x0F] = 0xFF; // IRQMASKSD
    s->regs[0x10] = s->regs[0x11] = 0xFF; // IRQ_MSK_Lx
    s->regs[0x13] = 0x10; // STATLBT
    //s->regs[0x14] = 0xFF; // STATSD
    s->regs[0x1B] = 0x20; // VDVSSD0
    s->regs[0x1C] = 0x10; // VDVSSD1
    s->regs[0x1D] = s->regs[0x1E] = s->regs[0x1F] = s->regs[0x20] = 0x40; // CNFG1SDx
    s->regs[0x22] = 0x07; // CNFG2SD
    s->regs[0x23] = s->regs[0x25] = s->regs[0x27] = s->regs[0x29] = s->regs[0x2B] = s->regs[0x2D] = s->regs[0x2F] = s->regs[0x31] = s->regs[0x33] = 0x40; // CNFG1_Lx
    s->regs[0x24] = s->regs[0x26] = s->regs[0x28] = s->regs[0x2A] = s->regs[0x2C] = s->regs[0x2E] = s->regs[0x30] = s->regs[0x32] = s->regs[0x34] = 0x40; // CNFG2_Lx
    // CNFG1_GPIOx reset value should be non-zero in some cases but whatever.
    s->regs[0x42] = 0x07; // ONOFFCNFG2

    s->regs[0x5C] = s->version; // REG_CID4
    s->regs[REG_ONOFFSTAT] |= en0; // The button may be held across the reset.

    switch (I2C_SLAVE(dev)->address) {
        case 0x1B: /* MAX77621 CPU */
        case 0x1C: /* MAX77621 GPU */
            s->regs[0x04] = 0x12; // CHIPID1. If its not V18 then it's incorrect
            break;
        case 0x3C:
            s->regs[0x5B] = 0x0B; // CID3
            s->regs[0x27] = 0x00; // CNFG1_L2: HOS expects the SD card rail to be off at boot
            break;
        default:
            break;
    }

    max77xpmic_update_irq(s);
}

static void max77xpmic_realize(DeviceState *dev, Error **errp)
{
    MAX77XPMICState *s = MAX77XPMIC(dev);

    s->en0_timer = timer_new_ms(QEMU_CLOCK_VIRTUAL, max77xpmic_en0_held, s);
    qdev_init_gpio_in_named(dev, max77xpmic_set_en0, "en0", 1);
    qdev_init_gpio_out_named(dev, &s->irq, "irq", 1);
}

static int max77xpmic_send(I2CSlave *i2c, uint8_t data)
{
    MAX77XPMICState *s = MAX77XPMIC(i2c);
    int pwr_action = -1;

    if (s->addr < 0) {
        s->addr = data;
    } else {
        int8_t addr = s->addr;
        s->addr = -1;
        qemu_log_mask(LOG_GUEST_ERROR, "%s: addr = 0x%X, data = 0x%X\n",
                      __func__, addr, data);

        if (addr < sizeof(s->regs)) {
            s->regs[addr] = data;
            if (addr == REG_IRQTOPM || addr == REG_ONOFFIRQM) {
                max77xpmic_update_irq(s);
            }

            if ((addr >= 0x23 && addr <= 0x33) && (addr & 0x1) == 0x1) { // CNFG1_L0..L8
                if ((data >> 6) == 0x3) { // PWR_MD_Lx = normal mode
                    s->regs[addr+1] |= BIT(3); // CNFG2_Lx POK_Lxx = voltage above POK threshold
                }
            }
            else if (addr == 0x41) { // ONOFFCNFG1
                if (data & BIT(7)) { // SFT_RST
                    if (s->regs[0x42] & BIT(7)) // ONOFFCNFG2 SFT_RST_WK
                        pwr_action = 0;
                    else
                        pwr_action = 1;
                }
                else if (data & BIT(1)) { // PWR_OFF
                    pwr_action = 1;
                }
            }
        }
        else {
            qemu_log_mask(LOG_GUEST_ERROR, "%s: invalid register: 0x%02X\n",
                          __func__, addr);
        }
    }

    if (pwr_action==0) {
        qemu_log_mask(LOG_GUEST_ERROR, "%s: Requesting a system reset.\n",
                      __func__);
        qemu_system_reset_request(SHUTDOWN_CAUSE_GUEST_RESET);
    }
    else if (pwr_action==1) {
        qemu_log_mask(LOG_GUEST_ERROR, "%s: Requesting a system shutdown.\n",
                      __func__);
        qemu_system_shutdown_request(SHUTDOWN_CAUSE_GUEST_SHUTDOWN);
    }

    return 0;
}

static uint8_t max77xpmic_recv(I2CSlave *i2c)
{
    MAX77XPMICState *s = MAX77XPMIC(i2c);

    if (s->addr < 0) {
        s->addr = 0;
    }
    int8_t addr = s->addr;
    s->addr = (s->addr + 1) % sizeof(s->regs);

    if (addr < sizeof(s->regs)) {
        uint8_t tmp = s->regs[addr];
        if (addr == REG_ONOFFIRQ || addr == 0x0C) { // NVERC
            s->regs[addr] = 0;
            max77xpmic_update_irq(s);
        }
        qemu_log_mask(LOG_GUEST_ERROR, "%s: addr = 0x%X, data = 0x%X\n",
                      __func__, addr, tmp);
        return tmp;
    }

    qemu_log_mask(LOG_GUEST_ERROR, "%s: invalid register: 0x%02X\n",
                  __func__, addr);
    return 0;
}

static int max77xpmic_event(I2CSlave *i2c, enum i2c_event event)
{
    MAX77XPMICState *s = MAX77XPMIC(i2c);

    if (event == I2C_START_SEND) {
        s->addr = -1;
    }
    return 0;
}

static Property max77xpmic_properties[] = {
    DEFINE_PROP_UINT32("version", MAX77XPMICState, version, 0x35),
    DEFINE_PROP_END_OF_LIST(),
};

static void max77xpmic_class_init(ObjectClass *klass, void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);
    I2CSlaveClass *sc = I2C_SLAVE_CLASS(klass);

    dc->realize = max77xpmic_realize;
    dc->reset = max77xpmic_reset;
    dc->vmsd = &vmstate_max77xpmic;
    sc->send = max77xpmic_send;
    sc->recv = max77xpmic_recv;
    sc->event = max77xpmic_event;
    device_class_set_props(dc, max77xpmic_properties);
}

static const TypeInfo max77xpmic_info = {
    .name          = TYPE_MAX77XPMIC,
    .parent        = TYPE_I2C_SLAVE,
    .instance_size = sizeof(MAX77XPMICState),
    .class_init    = max77xpmic_class_init,
};

static void max77xpmic_register_types(void)
{
    type_register_static(&max77xpmic_info);
}

type_init(max77xpmic_register_types)
