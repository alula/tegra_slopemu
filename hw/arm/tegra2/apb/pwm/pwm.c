/*
 * ARM NVIDIA Tegra PWM controller with fan tachometer output.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or later.
 * See the COPYING file in the top-level directory.
 */

#include "qemu/osdep.h"
#include "qemu/timer.h"
#include "hw/irq.h"
#include "hw/qdev-core.h"
#include "hw/sysbus.h"
#include "migration/vmstate.h"

#define TYPE_TEGRA_PWM "tegra.pwm"
OBJECT_DECLARE_SIMPLE_TYPE(TegraPwmState, TEGRA_PWM)

#define TEGRA_PWM_CHANNELS 4
#define TEGRA_PWM_FAN_CHANNEL 1
#define TEGRA_PWM_CSR_EN BIT(31)
#define TEGRA_PWM_MAX_DUTY 236

struct TegraPwmState {
    SysBusDevice parent_obj;

    MemoryRegion iomem;
    uint32_t csr[TEGRA_PWM_CHANNELS];
    uint8_t tach_level;
    QEMUTimer *tach_timer;
    qemu_irq tach_out;
};

static unsigned tegra_pwm_fan_duty(uint32_t csr)
{
    if (!(csr & TEGRA_PWM_CSR_EN) || (csr & BIT(24))) {
        return 0;
    }
    unsigned inv = (csr >> 16) & 0xFF;
    return inv >= TEGRA_PWM_MAX_DUTY ? 0 : TEGRA_PWM_MAX_DUTY - inv;
}

static uint64_t tegra_pwm_tach_half_period_ns(unsigned duty)
{
    unsigned rpm = 1500 + duty * 15;
    return 15000000000ULL / rpm;
}

static void tegra_pwm_tach_tick(void *opaque)
{
    TegraPwmState *s = TEGRA_PWM(opaque);
    unsigned duty = tegra_pwm_fan_duty(s->csr[TEGRA_PWM_FAN_CHANNEL]);

    if (!duty) {
        return;
    }
    s->tach_level ^= 1;
    qemu_set_irq(s->tach_out, s->tach_level);
    timer_mod(s->tach_timer,
              qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) +
              tegra_pwm_tach_half_period_ns(duty));
}

static void tegra_pwm_fan_update(TegraPwmState *s)
{
    unsigned duty = tegra_pwm_fan_duty(s->csr[TEGRA_PWM_FAN_CHANNEL]);

    if (!duty) {
        timer_del(s->tach_timer);
        if (!s->tach_level) {
            s->tach_level = 1;
            qemu_set_irq(s->tach_out, 1);
        }
        return;
    }
    if (!timer_pending(s->tach_timer)) {
        timer_mod(s->tach_timer,
                  qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) +
                  tegra_pwm_tach_half_period_ns(duty));
    }
}

static uint64_t tegra_pwm_read(void *opaque, hwaddr offset, unsigned size)
{
    TegraPwmState *s = TEGRA_PWM(opaque);
    unsigned ch = offset >> 4;

    if (ch < TEGRA_PWM_CHANNELS && !(offset & 0xF) && size == 4) {
        return s->csr[ch];
    }
    return 0;
}

static void tegra_pwm_write(void *opaque, hwaddr offset, uint64_t value,
                            unsigned size)
{
    TegraPwmState *s = TEGRA_PWM(opaque);
    unsigned ch = offset >> 4;

    if (ch >= TEGRA_PWM_CHANNELS || (offset & 0xF) || size != 4) {
        return;
    }
    s->csr[ch] = (uint32_t)value;
    if (ch == TEGRA_PWM_FAN_CHANNEL) {
        tegra_pwm_fan_update(s);
    }
}

static const MemoryRegionOps tegra_pwm_mem_ops = {
    .read = tegra_pwm_read,
    .write = tegra_pwm_write,
    .endianness = DEVICE_NATIVE_ENDIAN,
};

static const VMStateDescription vmstate_tegra_pwm = {
    .name = "tegra.pwm",
    .version_id = 1,
    .fields = (VMStateField[]) {
        VMSTATE_UINT32_ARRAY(csr, TegraPwmState, TEGRA_PWM_CHANNELS),
        VMSTATE_UINT8(tach_level, TegraPwmState),
        VMSTATE_TIMER_PTR(tach_timer, TegraPwmState),
        VMSTATE_END_OF_LIST()
    }
};

static void tegra_pwm_reset(DeviceState *dev)
{
    TegraPwmState *s = TEGRA_PWM(dev);
    int i;

    for (i = 0; i < TEGRA_PWM_CHANNELS; i++) {
        s->csr[i] = 0;
    }
    s->tach_level = 1;
    timer_del(s->tach_timer);
    qemu_set_irq(s->tach_out, 1);
}

static void tegra_pwm_realize(DeviceState *dev, Error **errp)
{
    TegraPwmState *s = TEGRA_PWM(dev);

    memory_region_init_io(&s->iomem, OBJECT(s), &tegra_pwm_mem_ops, s,
                          "tegra.pwm", 0x100);
    sysbus_init_mmio(SYS_BUS_DEVICE(dev), &s->iomem);
    s->tach_timer = timer_new_ns(QEMU_CLOCK_VIRTUAL, tegra_pwm_tach_tick, s);
}

static void tegra_pwm_init(Object *obj)
{
    TegraPwmState *s = TEGRA_PWM(obj);

    qdev_init_gpio_out_named(DEVICE(obj), &s->tach_out, "tach", 1);
}

static void tegra_pwm_class_init(ObjectClass *klass, void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);

    dc->realize = tegra_pwm_realize;
    dc->vmsd = &vmstate_tegra_pwm;
    dc->reset = tegra_pwm_reset;
}

static const TypeInfo tegra_pwm_info = {
    .name          = TYPE_TEGRA_PWM,
    .parent        = TYPE_SYS_BUS_DEVICE,
    .instance_size = sizeof(TegraPwmState),
    .instance_init = tegra_pwm_init,
    .class_init    = tegra_pwm_class_init,
};

static void tegra_pwm_register_types(void)
{
    type_register_static(&tegra_pwm_info);
}

type_init(tegra_pwm_register_types)
