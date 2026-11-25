/*
 * Tegra X1 PCIe controller (AFI, PADS and two root ports).
 *
 * The register window at 0x01000000 holds the root ports' configuration
 * space (RP0 at 0x0000, RP1 at 0x1000), the PADS at 0x3000 and the AFI
 * at 0x3800. The AFI's six AXI BARs map windows of the 40-bit FPCI space
 * into the CPU's address space: extended configuration space at
 * 0xfe10000000, I/O at 0xfdfc000000 and memory below 4 GiB.
 *
 * Endpoints sit on one bus behind root port 1, the x1 port the Switch's
 * Wi-Fi chip is on. Their DMA goes through the SMMU as the AFI client,
 * except for writes to the MSI window, which the AFI turns into vectors.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "tegra_common.h"

#include "hw/irq.h"
#include "hw/pci/msi.h"
#include "hw/pci/pci_bus.h"
#include "hw/pci/pci_device.h"
#include "hw/sysbus.h"
#include "migration/vmstate.h"
#include "qapi/error.h"
#include "qemu/log.h"

#include "../axi/mc/mc.h"
#include "pcie.h"

OBJECT_DECLARE_SIMPLE_TYPE(TegraPcieState, TEGRA_PCIE)

#define REGS_SIZE           0x4000
#define RP_SIZE             0x1000
#define PADS_BASE           0x3000
#define AFI_BASE            0x3800
#define AFI_SIZE            0x800

#define NUM_PORTS           2
#define NUM_BARS            6
#define NUM_MSI_VECS        8
/* The endpoints' port. */
#define EP_PORT             1

#define FPCI_SIZE           (1ULL << 40)
#define FPCI_IO_BASE        0xfdfc000000ULL
#define FPCI_IO_SIZE        0x10000
#define FPCI_CS_BASE        0xfe10000000ULL
#define FPCI_CS_SIZE        0x10000000
#define FPCI_MEM_SIZE       (1ULL << 32)

#define AFI_AXI_BAR_SZ(i)       (0x00 + 4 * (i))
#define AFI_AXI_BAR_START(i)    (0x18 + 4 * (i))
#define AFI_FPCI_BAR(i)         (0x30 + 4 * (i))
#define AFI_MSI_BAR_SZ          0x60
#define AFI_MSI_FPCI_BAR_ST     0x64
#define AFI_MSI_AXI_BAR_ST      0x68
#define AFI_MSI_VEC(i)          (0x6c + 4 * (i))
#define AFI_MSI_EN_VEC(i)       (0x8c + 4 * (i))
#define AFI_INTR_MASK           0xb4
#define  AFI_INTR_MASK_MSI      BIT(8)
#define AFI_PCIE_PME            0xf0
#define AFI_PCIE_CONFIG         0xf8
#define  AFI_PCIE_CONFIG_DISABLE(p) BIT(1 + (p))
#define AFI_PEX_CTRL(p)         ((p) ? 0x118 : 0x110)
#define  AFI_PEX_CTRL_RST_L     BIT(0)

#define RP_LINK_CONTROL_STATUS  0x90
#define  RP_LINK_STATUS_DL_LINK_ACTIVE  BIT(29)
/* Gen1, x1. */
#define  RP_LINK_STATUS_SPEED_WIDTH     0x00110000
#define RP_VEND_XP              0xf00
#define  RP_VEND_XP_DL_UP       BIT(30)

/* PME turn-off request and acknowledge bits of each port. */
static const uint32_t pme_turnoff[NUM_PORTS] = { BIT(0), BIT(8) };
static const uint32_t pme_ack[NUM_PORTS] = { BIT(5), BIT(10) };

struct TegraPcieState {
    PCIHostState parent_obj;

    MemoryRegion regs;
    MemoryRegion fpci;
    MemoryRegion cs;
    MemoryRegion pci_mem;
    MemoryRegion pci_io;
    MemoryRegion win[NUM_BARS];

    MemoryRegion dma_root;
    MemoryRegion dma_mem;
    MemoryRegion msi;
    AddressSpace dma_as;

    qemu_irq irq_intr;
    qemu_irq irq_msi;

    uint32_t rp[NUM_PORTS][RP_SIZE / 4];
    uint32_t pads[(AFI_BASE - PADS_BASE) / 4];
    uint32_t afi[AFI_SIZE / 4];
    uint32_t intx;
};

static bool tegra_pcie_link_up(TegraPcieState *s, int port)
{
    if (port != EP_PORT || !pci_find_device(s->parent_obj.bus, 0, PCI_DEVFN(0, 0))) {
        return false;
    }
    return (s->afi[AFI_PEX_CTRL(port) / 4] & AFI_PEX_CTRL_RST_L) &&
           !(s->afi[AFI_PCIE_CONFIG / 4] & AFI_PCIE_CONFIG_DISABLE(port));
}

static void tegra_pcie_update_irq(TegraPcieState *s)
{
    bool msi = false;

    if (s->afi[AFI_INTR_MASK / 4] & AFI_INTR_MASK_MSI) {
        for (int i = 0; i < NUM_MSI_VECS; i++) {
            msi |= (s->afi[AFI_MSI_VEC(i) / 4] & s->afi[AFI_MSI_EN_VEC(i) / 4]) != 0;
        }
    }
    qemu_set_irq(s->irq_msi, msi);
    qemu_set_irq(s->irq_intr, s->intx != 0);
}

static void tegra_pcie_update_windows(TegraPcieState *s)
{
    memory_region_transaction_begin();
    for (int i = 0; i < NUM_BARS; i++) {
        uint64_t size = (uint64_t)s->afi[AFI_AXI_BAR_SZ(i) / 4] << 12;
        uint64_t fpci = (uint64_t)(s->afi[AFI_FPCI_BAR(i) / 4] & ~0xfu) << 8;
        uint32_t start = s->afi[AFI_AXI_BAR_START(i) / 4];

        if (!size || fpci + size > FPCI_SIZE) {
            memory_region_set_enabled(&s->win[i], false);
            continue;
        }
        memory_region_set_alias_offset(&s->win[i], fpci);
        memory_region_set_size(&s->win[i], size);
        memory_region_set_address(&s->win[i], start);
        memory_region_set_enabled(&s->win[i], true);
    }

    uint64_t msi_size = (uint64_t)s->afi[AFI_MSI_BAR_SZ / 4] << 12;
    if (msi_size) {
        memory_region_set_size(&s->msi, msi_size);
        memory_region_set_address(&s->msi, (uint64_t)s->afi[AFI_MSI_FPCI_BAR_ST / 4] << 8);
    }
    memory_region_set_enabled(&s->msi, msi_size != 0);
    memory_region_transaction_commit();
}

static uint32_t tegra_pcie_rp_read32(TegraPcieState *s, int port, hwaddr off)
{
    uint32_t val = s->rp[port][off / 4];
    bool up = tegra_pcie_link_up(s, port);

    switch (off) {
    case PCI_VENDOR_ID:
        return PCI_VENDOR_ID_NVIDIA | ((0x0e1c + port) << 16);
    case PCI_COMMAND:
        return (val & 0xffff) | (PCI_STATUS_CAP_LIST << 16);
    case PCI_CLASS_REVISION:
        return (PCI_CLASS_BRIDGE_PCI << 16) | 0xa1;
    case PCI_CACHE_LINE_SIZE:
        return (val & 0xff00ffff) | (PCI_HEADER_TYPE_BRIDGE << 16);
    case PCI_BASE_ADDRESS_0:
    case PCI_BASE_ADDRESS_1:
    case PCI_ROM_ADDRESS1:
        return 0;
    case PCI_CAPABILITY_LIST:
        return 0x40;
    case 0x40: /* power management, next MSI */
        return 0x00036001;
    case 0x60: /* MSI, next PCI Express */
        return (val & 0xffff0000) | 0x8005;
    case 0x80: /* PCI Express v2, root port */
        return 0x00420010;
    case 0x84:
        return 0;
    case 0x8c: /* link capabilities: Gen2, x1 */
        return (port << 24) | 0x12;
    case RP_LINK_CONTROL_STATUS:
        return (val & 0xffff) |
               (up ? RP_LINK_STATUS_DL_LINK_ACTIVE | RP_LINK_STATUS_SPEED_WIDTH : 0);
    case RP_VEND_XP:
        return (val & ~RP_VEND_XP_DL_UP) | (up ? RP_VEND_XP_DL_UP : 0);
    }
    return val;
}

static bool tegra_pcie_rp_readonly(hwaddr off)
{
    switch (off) {
    case PCI_VENDOR_ID:
    case PCI_CLASS_REVISION:
    case PCI_BASE_ADDRESS_0:
    case PCI_BASE_ADDRESS_1:
    case PCI_CAPABILITY_LIST:
    case PCI_ROM_ADDRESS1:
    case 0x40:
    case 0x80:
    case 0x84:
    case 0x8c:
        return true;
    }
    return false;
}

static uint64_t tegra_pcie_rp_read(TegraPcieState *s, int port, hwaddr addr, unsigned size)
{
    unsigned shift = (addr & 3) * 8;
    return extract64(tegra_pcie_rp_read32(s, port, addr & ~3), shift, size * 8);
}

static void tegra_pcie_rp_write(TegraPcieState *s, int port, hwaddr addr, uint64_t val,
                                unsigned size)
{
    hwaddr off = addr & ~3;
    unsigned shift = (addr & 3) * 8;

    if (tegra_pcie_rp_readonly(off)) {
        return;
    }
    s->rp[port][off / 4] = deposit32(s->rp[port][off / 4], shift, size * 8, val);
}

static uint64_t tegra_pcie_afi_read(TegraPcieState *s, hwaddr off)
{
    return s->afi[off / 4];
}

static void tegra_pcie_afi_write(TegraPcieState *s, hwaddr off, uint32_t val)
{
    if (off >= AFI_MSI_VEC(0) && off < AFI_MSI_VEC(NUM_MSI_VECS)) {
        s->afi[off / 4] &= ~val;
        tegra_pcie_update_irq(s);
        return;
    }
    if (off == AFI_PCIE_PME) {
        for (int p = 0; p < NUM_PORTS; p++) {
            val &= ~pme_ack[p];
            if (val & pme_turnoff[p]) {
                val |= pme_ack[p];
            }
        }
    }
    s->afi[off / 4] = val;

    if (off <= AFI_MSI_AXI_BAR_ST) {
        tegra_pcie_update_windows(s);
    } else if (off >= AFI_MSI_EN_VEC(0) && off <= AFI_INTR_MASK) {
        tegra_pcie_update_irq(s);
    }
}

static uint64_t tegra_pcie_regs_read(void *opaque, hwaddr addr, unsigned size)
{
    TegraPcieState *s = opaque;

    if (addr < NUM_PORTS * RP_SIZE) {
        return tegra_pcie_rp_read(s, addr / RP_SIZE, addr % RP_SIZE, size);
    }
    if (addr >= AFI_BASE) {
        return tegra_pcie_afi_read(s, (addr - AFI_BASE) & ~3);
    }
    if (addr >= PADS_BASE) {
        return s->pads[(addr - PADS_BASE) / 4];
    }
    return 0;
}

static void tegra_pcie_regs_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    TegraPcieState *s = opaque;

    if (addr < NUM_PORTS * RP_SIZE) {
        tegra_pcie_rp_write(s, addr / RP_SIZE, addr % RP_SIZE, val, size);
    } else if (addr >= AFI_BASE) {
        tegra_pcie_afi_write(s, (addr - AFI_BASE) & ~3, val);
    } else if (addr >= PADS_BASE) {
        s->pads[(addr - PADS_BASE) / 4] = val;
    }
}

static const MemoryRegionOps tegra_pcie_regs_ops = {
    .read = tegra_pcie_regs_read,
    .write = tegra_pcie_regs_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid.min_access_size = 1,
    .valid.max_access_size = 4,
    .impl.min_access_size = 1,
    .impl.max_access_size = 4,
};

/*
 * Extended configuration space: register bits 11:8 at 27:24, then bus,
 * device, function and register bits 7:0.
 */
static PCIDevice *tegra_pcie_cs_decode(TegraPcieState *s, hwaddr addr, int *port,
                                       uint32_t *reg)
{
    uint8_t bus = extract32(addr, 16, 8);
    uint8_t devfn = extract32(addr, 8, 8);

    *reg = (extract32(addr, 24, 4) << 8) | (addr & 0xff);
    *port = -1;
    if (bus == 0) {
        int slot = PCI_SLOT(devfn);
        if (PCI_FUNC(devfn) == 0 && slot >= 1 && slot <= NUM_PORTS) {
            *port = slot - 1;
        }
        return NULL;
    }
    for (int p = 0; p < NUM_PORTS; p++) {
        uint8_t secondary = extract32(s->rp[p][PCI_PRIMARY_BUS / 4], 8, 8);
        if (secondary == bus && tegra_pcie_link_up(s, p) && PCI_SLOT(devfn) == 0) {
            return pci_find_device(s->parent_obj.bus, 0, devfn);
        }
    }
    return NULL;
}

static uint64_t tegra_pcie_cs_read(void *opaque, hwaddr addr, unsigned size)
{
    TegraPcieState *s = opaque;
    uint32_t reg;
    int port;
    PCIDevice *d = tegra_pcie_cs_decode(s, addr, &port, &reg);

    if (d) {
        return pci_host_config_read_common(d, reg, pci_config_size(d), size);
    }
    if (port >= 0 && reg < RP_SIZE) {
        return tegra_pcie_rp_read(s, port, reg, size);
    }
    return MAKE_64BIT_MASK(0, size * 8);
}

static void tegra_pcie_cs_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    TegraPcieState *s = opaque;
    uint32_t reg;
    int port;
    PCIDevice *d = tegra_pcie_cs_decode(s, addr, &port, &reg);

    if (d) {
        pci_host_config_write_common(d, reg, pci_config_size(d), val, size);
    } else if (port >= 0 && reg < RP_SIZE) {
        tegra_pcie_rp_write(s, port, reg, val, size);
    }
}

static const MemoryRegionOps tegra_pcie_cs_ops = {
    .read = tegra_pcie_cs_read,
    .write = tegra_pcie_cs_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid.min_access_size = 1,
    .valid.max_access_size = 4,
    .impl.min_access_size = 1,
    .impl.max_access_size = 4,
};

static uint64_t tegra_pcie_msi_read(void *opaque, hwaddr addr, unsigned size)
{
    return 0;
}

static void tegra_pcie_msi_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    TegraPcieState *s = opaque;
    unsigned vec = val & (NUM_MSI_VECS * 32 - 1);

    s->afi[AFI_MSI_VEC(vec / 32) / 4] |= BIT(vec % 32);
    tegra_pcie_update_irq(s);
}

static const MemoryRegionOps tegra_pcie_msi_ops = {
    .read = tegra_pcie_msi_read,
    .write = tegra_pcie_msi_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid.min_access_size = 1,
    .valid.max_access_size = 4,
};

static void tegra_pcie_set_intx(void *opaque, int pin, int level)
{
    TegraPcieState *s = opaque;

    s->intx = deposit32(s->intx, pin, 1, level != 0);
    tegra_pcie_update_irq(s);
}

static int tegra_pcie_map_intx(PCIDevice *d, int pin)
{
    return pin;
}

static AddressSpace *tegra_pcie_dma_as(PCIBus *bus, void *opaque, int devfn)
{
    TegraPcieState *s = opaque;
    return &s->dma_as;
}

static const PCIIOMMUOps tegra_pcie_iommu_ops = {
    .get_address_space = tegra_pcie_dma_as,
};

PCIBus *tegra_pcie_get_bus(DeviceState *dev)
{
    return PCI_HOST_BRIDGE(dev)->bus;
}

static void tegra_pcie_reset(DeviceState *dev)
{
    TegraPcieState *s = TEGRA_PCIE(dev);

    memset(s->rp, 0, sizeof(s->rp));
    memset(s->pads, 0, sizeof(s->pads));
    memset(s->afi, 0, sizeof(s->afi));
    tegra_pcie_update_windows(s);
    tegra_pcie_update_irq(s);
}

static int tegra_pcie_post_load(void *opaque, int version_id)
{
    TegraPcieState *s = opaque;

    tegra_pcie_update_windows(s);
    tegra_pcie_update_irq(s);
    return 0;
}

static const VMStateDescription vmstate_tegra_pcie = {
    .name = TYPE_TEGRA_PCIE,
    .version_id = 1,
    .minimum_version_id = 1,
    .post_load = tegra_pcie_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32_2DARRAY(rp, TegraPcieState, NUM_PORTS, RP_SIZE / 4),
        VMSTATE_UINT32_ARRAY(pads, TegraPcieState, (AFI_BASE - PADS_BASE) / 4),
        VMSTATE_UINT32_ARRAY(afi, TegraPcieState, AFI_SIZE / 4),
        VMSTATE_UINT32(intx, TegraPcieState),
        VMSTATE_END_OF_LIST()
    }
};

static void tegra_pcie_realize(DeviceState *dev, Error **errp)
{
    TegraPcieState *s = TEGRA_PCIE(dev);
    PCIHostState *phb = PCI_HOST_BRIDGE(dev);
    SysBusDevice *sbd = SYS_BUS_DEVICE(dev);
    Object *obj = OBJECT(dev);

    memory_region_init_io(&s->regs, obj, &tegra_pcie_regs_ops, s, "tegra.pcie", REGS_SIZE);
    sysbus_init_mmio(sbd, &s->regs);
    sysbus_init_irq(sbd, &s->irq_intr);
    sysbus_init_irq(sbd, &s->irq_msi);

    memory_region_init(&s->fpci, obj, "tegra.pcie.fpci", FPCI_SIZE);
    memory_region_init(&s->pci_mem, obj, "tegra.pcie.mem", FPCI_MEM_SIZE);
    memory_region_init(&s->pci_io, obj, "tegra.pcie.io", FPCI_IO_SIZE);
    memory_region_init_io(&s->cs, obj, &tegra_pcie_cs_ops, s, "tegra.pcie.cs", FPCI_CS_SIZE);
    memory_region_add_subregion(&s->fpci, 0, &s->pci_mem);
    memory_region_add_subregion(&s->fpci, FPCI_IO_BASE, &s->pci_io);
    memory_region_add_subregion(&s->fpci, FPCI_CS_BASE, &s->cs);

    for (int i = 0; i < NUM_BARS; i++) {
        g_autofree char *name = g_strdup_printf("tegra.pcie.bar%d", i);
        memory_region_init_alias(&s->win[i], obj, name, &s->fpci, 0, RP_SIZE);
        memory_region_set_enabled(&s->win[i], false);
        /*
         * HOS sets a window's size before its start, which maps it at 0
         * for a moment: it must not hide the registers it is written with.
         */
        memory_region_add_subregion_overlap(get_system_memory(), 0, &s->win[i], -1);
    }

    AddressSpace *afi_as = tegra_mc_get_iommu_address_space(TegraIommuDeviceName_Afi, NULL);
    memory_region_init(&s->dma_root, obj, "tegra.pcie.dma", UINT64_MAX);
    memory_region_init_alias(&s->dma_mem, obj, "tegra.pcie.dma-mem", afi_as->root, 0,
                             UINT64_MAX);
    memory_region_add_subregion(&s->dma_root, 0, &s->dma_mem);
    memory_region_init_io(&s->msi, obj, &tegra_pcie_msi_ops, s, "tegra.pcie.msi", RP_SIZE);
    memory_region_set_enabled(&s->msi, false);
    memory_region_add_subregion_overlap(&s->dma_root, 0, &s->msi, 1);
    address_space_init(&s->dma_as, &s->dma_root, "tegra.pcie.dma");

    phb->bus = pci_root_bus_new(dev, "pcie.0", &s->pci_mem, &s->pci_io, 0, TYPE_PCIE_BUS);
    pci_bus_irqs(phb->bus, tegra_pcie_set_intx, s, PCI_NUM_PINS);
    pci_bus_map_irqs(phb->bus, tegra_pcie_map_intx);
    pci_setup_iommu(phb->bus, &tegra_pcie_iommu_ops, s);
    /* The AFI turns writes to its MSI window into interrupts. */
    msi_nonbroken = true;
}

static void tegra_pcie_class_init(ObjectClass *klass, void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);

    dc->realize = tegra_pcie_realize;
    dc->vmsd = &vmstate_tegra_pcie;
    dc->reset = tegra_pcie_reset;
    set_bit(DEVICE_CATEGORY_BRIDGE, dc->categories);
}

static const TypeInfo tegra_pcie_info = {
    .name = TYPE_TEGRA_PCIE,
    .parent = TYPE_PCI_HOST_BRIDGE,
    .instance_size = sizeof(TegraPcieState),
    .class_init = tegra_pcie_class_init,
};

static void tegra_pcie_register_types(void)
{
    type_register_static(&tegra_pcie_info);
}

type_init(tegra_pcie_register_types)
