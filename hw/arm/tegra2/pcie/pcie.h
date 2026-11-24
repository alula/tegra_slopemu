/*
 * Tegra X1 PCIe controller (AFI, PADS and two root ports).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#ifndef TEGRA_PCIE_H
#define TEGRA_PCIE_H

#include "hw/pci/pci_host.h"

#define TYPE_TEGRA_PCIE "tegra.pcie"

/* Downstream of root port 1, the x1 port the Switch's Wi-Fi chip is on. */
PCIBus *tegra_pcie_get_bus(DeviceState *dev);

#endif
