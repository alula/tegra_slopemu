/*
 * Broadcom FullMAC firmware command processor: answers the host's ioctls
 * and iovars, scans and joins one emulated access point and reports
 * what happens as Broadcom events.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#ifndef BCM4356_WL_H
#define BCM4356_WL_H

#include "migration/vmstate.h"
#include "qemu/timer.h"

#define BCM_VENDOR_ID       0x14e4
#define BCM4356_DEVICE_ID   0x43ec
#define BCM4356_CHIP_ID     0x4356
#define BCM4356_CHIP_REV    2

/* Largest event frame, Ethernet header included. */
#define BCM_WL_EVENT_MAX_LEN 1024

#define WLC_EVENT_MASK_LEN  16

typedef struct BcmWlOps {
    /* An event frame for the host. */
    void (*event)(void *opaque, const uint8_t *frame, size_t len);
    /* The link to the access point came up or went down. */
    void (*link)(void *opaque, bool up);
    /* The host set the interface's MAC address. */
    void (*set_mac)(void *opaque, const uint8_t *mac);
} BcmWlOps;

typedef struct BcmWl {
    const BcmWlOps *ops;
    void *opaque;
    const char *ssid;
    uint8_t mac[6];

    QEMUTimer *scan_timer;
    QEMUTimer *join_timer;

    bool associated;
    bool scan_escan;
    uint16_t scan_sync_id;
    uint8_t join_ssid[32];
    uint8_t join_ssid_len;
    uint8_t country[4];
    uint8_t event_mask[WLC_EVENT_MASK_LEN];
} BcmWl;

void bcm_wl_init(BcmWl *wl, const BcmWlOps *ops, void *opaque, const char *ssid,
                 const uint8_t *mac);
void bcm_wl_cleanup(BcmWl *wl);
/* Firmware restart. */
void bcm_wl_reset(BcmWl *wl);

/*
 * Run one ioctl. Writes up to out_max bytes of reply to out and returns a
 * BCME_* status.
 */
int bcm_wl_ioctl(BcmWl *wl, uint32_t cmd, const uint8_t *in, uint32_t in_len,
                 uint8_t *out, uint32_t out_max, uint32_t *out_len);

extern const VMStateDescription vmstate_bcm_wl;

static inline bool bcm_wl_associated(BcmWl *wl)
{
    return wl->associated;
}

#endif
