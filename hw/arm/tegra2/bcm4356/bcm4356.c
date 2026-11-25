/*
 * Broadcom BCM4356 Wi-Fi on PCIe, emulated at the level of its firmware's
 * host interface.
 *
 * The host (a port of Broadcom's DHD driver) sees the chip's backplane
 * through BAR0 windows and its RAM through BAR1. It downloads firmware
 * into TCM, releases the ARM core and waits for the firmware to publish
 * the PCIe shared structure. This model publishes that structure itself
 * when the core is released, then speaks the "msgbuf" protocol: rings in
 * host memory carry ioctls, events, received and transmitted frames.
 *
 * Ioctls go to the firmware's command processor (wl.c). Once it has
 * associated, Ethernet frames go to and from a QEMU network backend.
 *
 * Protocol layouts follow Broadcom's bcmdhd (bcmpcie.h, bcmmsgbuf.h).
 * The firmware the host ships, 7.35.252.108, speaks revision 5 of the
 * shared structure.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "qemu/osdep.h"

#include "hw/pci/msi.h"
#include "hw/pci/pci_device.h"
#include "hw/pci/pcie.h"
#include "hw/qdev-properties.h"
#include "migration/vmstate.h"
#include "net/eth.h"
#include "net/net.h"
#include "qapi/error.h"
#include "qemu/bswap.h"
#include "qemu/log.h"
#include "qemu/main-loop.h"

#include "hw/arm/trace.h"
#include "wl.h"

#define TYPE_BCM4356 "bcm4356"
OBJECT_DECLARE_SIMPLE_TYPE(Bcm4356State, BCM4356)

#define BAR0_SIZE           0x8000
#define BAR1_SIZE           0x400000

/* PCI configuration registers. */
#define CFG_BAR0_WIN2       0x70
#define CFG_BAR0_WIN        0x80
#define CFG_BAR1_WIN        0x84
#define CFG_SPROM_CONTROL   0x88

/* Backplane. */
#define CC_BASE             0x18000000
#define CR4_BASE            0x18002000
#define PCIE2_BASE          0x18003000
#define WRAP_BASE           0x18100000
#define EROM_BASE           0x18109000
#define CORE_SIZE           0x1000
#define NUM_CORES           4
#define CORE_CR4            2

#define ROM_SIZE            0x1000
#define TCM_BASE            0x180000
#define TCM_SIZE            0xc0000
#define TCM_END             (TCM_BASE + TCM_SIZE)
#define SHARED_PTR_ADDR     (TCM_END - 4)

/* ChipCommon. */
#define CC_CHIPID           0x000
#define  CC_CHIPID_AI       0x10000000
#define  CC_CHIPID_4_CORES  0x04000000
#define CC_CAPABILITIES     0x004
#define  CC_CAP_PMU         0x10000000
#define CC_WATCHDOG         0x080
#define CC_EROMPTR          0x0fc
#define CC_CLK_CTL_ST       0x1e0
#define  CCS_ALP_HT_AVAIL   0x30000
#define CC_PMUCAPABILITIES  0x604
#define  PMU_REV            0x18

/* ARM CR4. */
#define CR4_CAP             0x04
#define CR4_BANKIDX         0x40
#define CR4_BANKINFO        0x44
/* Six banks of 128 KiB. */
#define CR4_CAP_BANKS       0x42
#define CR4_BANKINFO_128K   0x0f

/* PCIe Gen2 core. */
#define PCIE2_MAILBOXINT    0x048
#define PCIE2_MAILBOXMASK   0x04c
#define PCIE2_CONFIGADDR    0x120
#define PCIE2_CONFIGDATA    0x124
#define PCIE2_H2D_MAILBOX0  0x140
#define PCIE2_H2D_MAILBOX1  0x144
#define MB_INT_FN0_0        0x00000100
#define MB_INT_D2H_DB       0x00010000

/* Core wrappers. */
#define AI_IOCTRLSET        0x400
#define AI_IOCTRLCLEAR      0x404
#define AI_IOCTRL           0x408
#define AI_RESETCTRL        0x800
#define  SICF_CLOCK_EN      0x01
#define  SICF_FGC           0x02
#define  SICF_CPUHALT       0x20

/* pciedev_shared_t, revision 5. */
#define SHARED_VERSION      5
#define SHARED_DMA_INDEX    0x10000
#define SH_FLAGS            0
#define SH_MAX_HOST_RXBUFS  34
#define SH_H2D_MB_DATA_PTR  40
#define SH_D2H_MB_DATA_PTR  44
#define SH_RINGS_INFO_PTR   48

/* ring_info_t. */
#define RI_RINGMEM_PTR      0
#define RI_IDX_PTR(a)       (4 + 4 * (a))
#define RI_IDX_HOSTADDR(a)  (20 + 8 * (a))
#define RI_MAX_SUB_QUEUES   52

/* ring_mem_t. */
#define RM_MAX_ITEM         4
#define RM_LEN_ITEMS        6
#define RM_BASE_ADDR        8
#define RM_SIZE             16

/* Index arrays. */
enum { IDX_H2D_W, IDX_H2D_R, IDX_D2H_W, IDX_D2H_R };
#define IDX_SIZE            4

/* Common rings, by ring_mem_t entry. */
enum { RING_CTRL_SUBMIT, RING_RXPOST, RING_CTRL_CPL, RING_TX_CPL, RING_RX_CPL, NUM_COMMON_RINGS };
#define NUM_H2D_COMMON      2
#define D2H_SLOT(r)         ((r) - RING_CTRL_CPL)
#define MAX_FLOWRINGS       40
#define MAX_SUB_QUEUES      (NUM_H2D_COMMON + MAX_FLOWRINGS)
#define MAX_HOST_RXBUFS     256

/* Placement of the device's structures in TCM, below NVRAM. */
#define DEV_AREA            (TCM_END - 0x10000)
#define DEV_AREA_SIZE       0x800
#define DEV_SHARED          (DEV_AREA + 0x000)
#define DEV_RING_INFO       (DEV_AREA + 0x100)
#define DEV_RING_MEM        (DEV_AREA + 0x200)
#define DEV_IDX(a)          (DEV_AREA + 0x300 + 0x100 * (a))
#define DEV_H2D_MB          (DEV_AREA + 0x700)
#define DEV_D2H_MB          (DEV_AREA + 0x704)

/* H2D and D2H mailbox data. */
#define H2D_HOST_D3_INFORM  0x1
#define D2H_DEV_D3_ACK      0x1

/* msgbuf message types. */
#define MSG_FLOW_RING_CREATE        0x03
#define MSG_FLOW_RING_CREATE_CMPLT  0x04
#define MSG_FLOW_RING_DELETE        0x05
#define MSG_FLOW_RING_DELETE_CMPLT  0x06
#define MSG_FLOW_RING_FLUSH         0x07
#define MSG_FLOW_RING_FLUSH_CMPLT   0x08
#define MSG_IOCTLPTR_REQ            0x09
#define MSG_IOCTLPTR_REQ_ACK        0x0a
#define MSG_IOCTLRESP_BUF_POST      0x0b
#define MSG_IOCTL_CMPLT             0x0c
#define MSG_EVENT_BUF_POST          0x0d
#define MSG_WL_EVENT                0x0e
#define MSG_TX_POST                 0x0f
#define MSG_TX_STATUS               0x10
#define MSG_RX_CMPLT                0x12

#define BCMPCIE_RING_ID_INVALID     5
#define RX_FLAGS_802_3              1

#define D2H_ITEM_MAX        32
#define H2D_ITEM_MAX        64

#define MAX_IOCTL_BUFS      16
#define MAX_EVENT_BUFS      64
#define MAX_RX_BUFS         1024
#define MAX_EVENTS          32
#define IOCTL_MAX_LEN       8192
/* Room for the largest reply the command processor builds. */
#define IOCTL_MIN_ROOM      512

typedef struct BufPost {
    uint32_t pktid;
    uint16_t len;
    uint64_t addr;
} BufPost;

typedef struct BufFifo {
    BufPost *buf;
    uint32_t cap;
    uint32_t head;
    uint32_t count;
} BufFifo;

typedef struct FlowRing {
    bool active;
    uint16_t max_items;
    uint16_t len_item;
    uint64_t base;
} FlowRing;

typedef struct PendingEvent {
    uint16_t len;
    uint8_t data[BCM_WL_EVENT_MAX_LEN];
} PendingEvent;

struct Bcm4356State {
    PCIDevice parent_obj;

    MemoryRegion bar0;
    MemoryRegion bar1;
    MemoryRegion bar1_io;
    MemoryRegion tcm;
    uint8_t *tcm_ptr;
    uint8_t rom[ROM_SIZE];

    NICState *nic;
    NICConf conf;
    char *ssid;

    BcmWl wl;
    QEMUBH *bh;

    /* Backplane. */
    uint32_t cc[CORE_SIZE / 4];
    uint32_t pcie2[CORE_SIZE / 4];
    uint32_t cr4_bankidx;
    bool cr4_halted;
    uint32_t ioctrl[NUM_CORES];
    uint32_t resetctrl[NUM_CORES];
    uint32_t mbint;
    uint32_t mbmask;
    bool irq_level;

    /* msgbuf. */
    bool running;
    BufFifo ioctl_bufs;
    BufFifo event_bufs;
    BufFifo rx_bufs;
    FlowRing flow[MAX_SUB_QUEUES];

    bool ioctl_pending;
    uint8_t ioctl_ifidx;
    uint16_t ioctl_trans_id;
    uint32_t ioctl_cmd;
    int16_t ioctl_status;
    uint32_t ioctl_resp_len;
    uint8_t ioctl_resp[IOCTL_MAX_LEN];

    PendingEvent events[MAX_EVENTS];
    uint32_t event_head;
    uint32_t event_count;
};

static const uint32_t erom[] = {
    0x4bf80001, 0x2f080201, 0x18000005, 0x18100085, /* ChipCommon rev 47 */
    0x4bf81201, 0x2b080201, 0x18001005, 0x18101085, /* D11 rev 43 */
    0x4bf83e01, 0x02080201, 0x18002005, 0x18102085, /* ARM CR4 rev 2 */
    0x4bf83c01, 0x0b080201, 0x18003005, 0x18103085, /* PCIe Gen2 rev 11 */
    0x0000000f,
};

#define bcm_log(fmt, ...) \
    qemu_log_mask(LOG_UNIMP, "bcm4356: " fmt "\n", ## __VA_ARGS__)

/* Buffer FIFOs. */

static void fifo_init(BufFifo *f, uint32_t cap)
{
    f->buf = g_new0(BufPost, cap);
    f->cap = cap;
    f->head = f->count = 0;
}

static void fifo_clear(BufFifo *f)
{
    f->head = f->count = 0;
}

static bool fifo_push(BufFifo *f, const BufPost *b)
{
    if (f->count == f->cap) {
        return false;
    }
    f->buf[(f->head + f->count++) % f->cap] = *b;
    return true;
}

static bool fifo_pop(BufFifo *f, BufPost *b)
{
    if (!f->count) {
        return false;
    }
    *b = f->buf[f->head];
    f->head = (f->head + 1) % f->cap;
    f->count--;
    return true;
}

/* TCM. */

static uint32_t tcm_ld32(Bcm4356State *s, uint32_t addr)
{
    return ldl_le_p(s->tcm_ptr + addr - TCM_BASE);
}

static void tcm_st32(Bcm4356State *s, uint32_t addr, uint32_t val)
{
    stl_le_p(s->tcm_ptr + addr - TCM_BASE, val);
}

static uint16_t tcm_ld16(Bcm4356State *s, uint32_t addr)
{
    return lduw_le_p(s->tcm_ptr + addr - TCM_BASE);
}

static void tcm_st16(Bcm4356State *s, uint32_t addr, uint16_t val)
{
    stw_le_p(s->tcm_ptr + addr - TCM_BASE, val);
}

static uint64_t tcm_ld64(Bcm4356State *s, uint32_t addr)
{
    return ldq_le_p(s->tcm_ptr + addr - TCM_BASE);
}

/* Interrupts. */

static void bcm4356_update_irq(Bcm4356State *s)
{
    PCIDevice *pdev = PCI_DEVICE(s);
    bool level = (s->mbint & s->mbmask) != 0;

    trace_bcm4356_irq(s->mbint, s->mbmask, level, msi_enabled(pdev) && level && !s->irq_level);
    if (msi_enabled(pdev)) {
        if (level && !s->irq_level) {
            msi_notify(pdev, 0);
        }
    } else {
        pci_set_irq(pdev, level);
    }
    s->irq_level = level;
}

/* Ring indices, in host memory when the host gave addresses, else in TCM. */

static uint16_t idx_get(Bcm4356State *s, int array, unsigned slot)
{
    uint64_t host = tcm_ld64(s, DEV_RING_INFO + RI_IDX_HOSTADDR(array));
    uint16_t val = 0;

    if (host) {
        pci_dma_read(PCI_DEVICE(s), host + slot * IDX_SIZE, &val, sizeof(val));
        return le16_to_cpu(val);
    }
    return tcm_ld16(s, DEV_IDX(array) + slot * IDX_SIZE);
}

static void idx_set(Bcm4356State *s, int array, unsigned slot, uint16_t val)
{
    uint64_t host = tcm_ld64(s, DEV_RING_INFO + RI_IDX_HOSTADDR(array));

    if (host) {
        uint16_t le = cpu_to_le16(val);
        pci_dma_write(PCI_DEVICE(s), host + slot * IDX_SIZE, &le, sizeof(le));
    } else {
        tcm_st16(s, DEV_IDX(array) + slot * IDX_SIZE, val);
    }
}

/* Common rings, as the host configured them in TCM. */
static void common_ring(Bcm4356State *s, int ring, uint64_t *base, uint16_t *max,
                        uint16_t *len)
{
    uint32_t rm = DEV_RING_MEM + ring * RM_SIZE;

    *base = tcm_ld64(s, rm + RM_BASE_ADDR);
    *max = tcm_ld16(s, rm + RM_MAX_ITEM);
    *len = tcm_ld16(s, rm + RM_LEN_ITEMS);
}

static unsigned d2h_space(Bcm4356State *s, int ring)
{
    uint64_t base;
    uint16_t max, len;
    unsigned slot = D2H_SLOT(ring);

    common_ring(s, ring, &base, &max, &len);
    if (!base || !max || len > D2H_ITEM_MAX) {
        return 0;
    }
    uint16_t wr = idx_get(s, IDX_D2H_W, slot);
    uint16_t rd = idx_get(s, IDX_D2H_R, slot);
    return (rd + max - wr - 1) % max;
}

static bool d2h_push(Bcm4356State *s, int ring, const uint8_t *item, size_t size)
{
    uint64_t base;
    uint16_t max, len;
    unsigned slot = D2H_SLOT(ring);
    uint8_t buf[D2H_ITEM_MAX] = { 0 };

    if (!d2h_space(s, ring)) {
        return false;
    }
    common_ring(s, ring, &base, &max, &len);
    memcpy(buf, item, MIN(size, len));
    uint16_t wr = idx_get(s, IDX_D2H_W, slot);
    pci_dma_write(PCI_DEVICE(s), base + (uint64_t)wr * len, buf, len);
    idx_set(s, IDX_D2H_W, slot, (wr + 1) % max);
    s->mbint |= MB_INT_D2H_DB;
    bcm4356_update_irq(s);
    return true;
}

/* cmn_msg_hdr_t */
static void msg_hdr(uint8_t *item, uint8_t type, uint8_t ifidx, uint32_t request_id)
{
    item[0] = type;
    item[1] = ifidx;
    stl_le_p(item + 4, request_id);
}

/* Events, delivered in buffers the host posts. */

static void flush_events(Bcm4356State *s)
{
    while (s->event_count && s->event_bufs.count && d2h_space(s, RING_CTRL_CPL)) {
        PendingEvent *e = &s->events[s->event_head];
        uint8_t item[24] = { 0 };
        BufPost b;

        fifo_pop(&s->event_bufs, &b);
        pci_dma_write(PCI_DEVICE(s), b.addr, e->data, MIN(e->len, b.len));
        msg_hdr(item, MSG_WL_EVENT, 0, b.pktid);
        stw_le_p(item + 12, MIN(e->len, b.len));
        d2h_push(s, RING_CTRL_CPL, item, sizeof(item));
        trace_bcm4356_event_delivered(b.pktid, MIN(e->len, b.len), s->event_bufs.count);
        s->event_head = (s->event_head + 1) % MAX_EVENTS;
        s->event_count--;
    }
}

static void bcm4356_wl_event(void *opaque, const uint8_t *frame, size_t len)
{
    Bcm4356State *s = opaque;

    if (s->event_count == MAX_EVENTS) {
        bcm_log("event queue full");
        return;
    }
    PendingEvent *e = &s->events[(s->event_head + s->event_count++) % MAX_EVENTS];
    memcpy(e->data, frame, len);
    e->len = len;
    qemu_bh_schedule(s->bh);
}

static void bcm4356_wl_link(void *opaque, bool up)
{
    Bcm4356State *s = opaque;

    if (up) {
        qemu_bh_schedule(s->bh);
    }
}

static void bcm4356_wl_set_mac(void *opaque, const uint8_t *mac)
{
    Bcm4356State *s = opaque;

    memcpy(s->conf.macaddr.a, mac, 6);
    qemu_format_nic_info_str(qemu_get_queue(s->nic), s->conf.macaddr.a);
}

static const BcmWlOps bcm4356_wl_ops = {
    .event = bcm4356_wl_event,
    .link = bcm4356_wl_link,
    .set_mac = bcm4356_wl_set_mac,
};

/* Ioctls: an ACK right away, a completion once a response buffer is posted. */

static void flush_ioctl(Bcm4356State *s)
{
    uint8_t item[24] = { 0 };
    BufPost b;

    if (!s->ioctl_pending || !s->ioctl_bufs.count || !d2h_space(s, RING_CTRL_CPL)) {
        return;
    }
    fifo_pop(&s->ioctl_bufs, &b);
    uint32_t len = MIN(s->ioctl_resp_len, b.len);
    pci_dma_write(PCI_DEVICE(s), b.addr, s->ioctl_resp, len);
    msg_hdr(item, MSG_IOCTL_CMPLT, s->ioctl_ifidx, b.pktid);
    stw_le_p(item + 8, s->ioctl_status);
    stw_le_p(item + 12, len);
    stw_le_p(item + 14, s->ioctl_trans_id);
    stl_le_p(item + 16, s->ioctl_cmd);
    d2h_push(s, RING_CTRL_CPL, item, sizeof(item));
    s->ioctl_pending = false;
}

static void handle_ioctl(Bcm4356State *s, const uint8_t *req)
{
    uint8_t ack[24] = { 0 };
    uint32_t cmd = ldl_le_p(req + 8);
    uint16_t in_len = MIN(lduw_le_p(req + 14), IOCTL_MAX_LEN);
    uint16_t out_max = MIN(lduw_le_p(req + 16), IOCTL_MAX_LEN);
    g_autofree uint8_t *in = g_malloc0(IOCTL_MAX_LEN + 1);

    pci_dma_read(PCI_DEVICE(s), ldq_le_p(req + 24), in, in_len);

    msg_hdr(ack, MSG_IOCTLPTR_REQ_ACK, req[1], ldl_le_p(req + 4));
    stl_le_p(ack + 12, cmd);
    d2h_push(s, RING_CTRL_CPL, ack, sizeof(ack));

    s->ioctl_ifidx = req[1];
    s->ioctl_cmd = cmd;
    s->ioctl_trans_id = lduw_le_p(req + 12);
    memset(s->ioctl_resp, 0, sizeof(s->ioctl_resp));
    s->ioctl_status = bcm_wl_ioctl(&s->wl, cmd, in, in_len, s->ioctl_resp,
                                   MAX(out_max, IOCTL_MIN_ROOM), &s->ioctl_resp_len);
    s->ioctl_resp_len = MIN(s->ioctl_resp_len, out_max);
    trace_bcm4356_ioctl(cmd, cmd == 262 || cmd == 263 ? (const char *)in : "", s->ioctl_status,
                        in_len, s->ioctl_resp_len);
    s->ioctl_pending = true;
    flush_ioctl(s);
}

/* Flow rings: one H2D ring of transmit requests per destination and priority. */

static void handle_flow_create(Bcm4356State *s, const uint8_t *req)
{
    uint8_t rsp[24] = { 0 };
    uint16_t id = lduw_le_p(req + 22);
    int16_t status = 0;

    if (id < NUM_H2D_COMMON || id >= MAX_SUB_QUEUES) {
        status = BCMPCIE_RING_ID_INVALID;
    } else {
        FlowRing *f = &s->flow[id];
        f->active = true;
        f->max_items = lduw_le_p(req + 28);
        f->len_item = lduw_le_p(req + 30);
        f->base = ldq_le_p(req + 32);
        idx_set(s, IDX_H2D_R, id, 0);
    }
    msg_hdr(rsp, MSG_FLOW_RING_CREATE_CMPLT, req[1], ldl_le_p(req + 4));
    stw_le_p(rsp + 8, status);
    stw_le_p(rsp + 10, id);
    d2h_push(s, RING_CTRL_CPL, rsp, sizeof(rsp));
}

static void handle_flow_delete(Bcm4356State *s, const uint8_t *req, uint8_t reply)
{
    uint8_t rsp[24] = { 0 };
    uint16_t id = lduw_le_p(req + 8);

    msg_hdr(rsp, reply, req[1], ldl_le_p(req + 4));
    stw_le_p(rsp + 10, id);
    if (id < MAX_SUB_QUEUES) {
        if (reply == MSG_FLOW_RING_DELETE_CMPLT) {
            s->flow[id].active = false;
        }
        stw_le_p(rsp + 12, idx_get(s, IDX_H2D_R, id));
    }
    d2h_push(s, RING_CTRL_CPL, rsp, sizeof(rsp));
}

static void handle_ctrl(Bcm4356State *s, const uint8_t *item)
{
    /* ioctl_resp_evt_buf_post_msg_t */
    BufPost b = {
        .pktid = ldl_le_p(item + 4),
        .len = lduw_le_p(item + 8),
        .addr = ldq_le_p(item + 16),
    };

    trace_bcm4356_ctrl_msg(item[0], b.pktid);
    switch (item[0]) {
    case MSG_IOCTLPTR_REQ:
        handle_ioctl(s, item);
        break;
    case MSG_IOCTLRESP_BUF_POST:
        fifo_push(&s->ioctl_bufs, &b);
        break;
    case MSG_EVENT_BUF_POST:
        fifo_push(&s->event_bufs, &b);
        break;
    case MSG_FLOW_RING_CREATE:
        handle_flow_create(s, item);
        break;
    case MSG_FLOW_RING_DELETE:
        handle_flow_delete(s, item, MSG_FLOW_RING_DELETE_CMPLT);
        break;
    case MSG_FLOW_RING_FLUSH:
        handle_flow_delete(s, item, MSG_FLOW_RING_FLUSH_CMPLT);
        break;
    default:
        bcm_log("unhandled control message 0x%02x", item[0]);
        break;
    }
}

typedef bool (*H2DHandler)(Bcm4356State *s, unsigned slot, const uint8_t *item);

/* Consume one H2D ring; a handler returns false to leave its item for later. */
static void process_h2d(Bcm4356State *s, unsigned slot, uint64_t base, uint16_t max,
                        uint16_t len, H2DHandler handle)
{
    uint8_t item[H2D_ITEM_MAX];

    if (!base || !max || len > H2D_ITEM_MAX) {
        return;
    }
    uint16_t wr = idx_get(s, IDX_H2D_W, slot);
    uint16_t rd = idx_get(s, IDX_H2D_R, slot);
    bool moved = false;

    while (rd != wr && wr < max && rd < max) {
        pci_dma_read(PCI_DEVICE(s), base + (uint64_t)rd * len, item, len);
        if (!handle(s, slot, item)) {
            break;
        }
        rd = (rd + 1) % max;
        moved = true;
    }
    if (moved) {
        idx_set(s, IDX_H2D_R, slot, rd);
    }
}

static bool ctrl_item(Bcm4356State *s, unsigned slot, const uint8_t *item)
{
    if (d2h_space(s, RING_CTRL_CPL) < 2 ||
        (item[0] == MSG_IOCTLPTR_REQ && s->ioctl_pending)) {
        return false;
    }
    handle_ctrl(s, item);
    return true;
}

static bool rxpost_item(Bcm4356State *s, unsigned slot, const uint8_t *item)
{
    /* host_rxbuf_post_t */
    BufPost b = {
        .pktid = ldl_le_p(item + 4),
        .len = lduw_le_p(item + 10),
        .addr = ldq_le_p(item + 24),
    };
    return fifo_push(&s->rx_bufs, &b);
}

static bool tx_item(Bcm4356State *s, unsigned slot, const uint8_t *item)
{
    uint8_t cpl[16] = { 0 };
    /* host_txbuf_post_t: the Ethernet header inline, the payload by address. */
    uint16_t data_len = lduw_le_p(item + 42);

    if (!d2h_space(s, RING_TX_CPL)) {
        return false;
    }
    if (item[0] == MSG_TX_POST && bcm_wl_associated(&s->wl)) {
        g_autofree uint8_t *frame = g_malloc(ETH_HLEN + data_len);
        memcpy(frame, item + 8, ETH_HLEN);
        pci_dma_read(PCI_DEVICE(s), ldq_le_p(item + 32), frame + ETH_HLEN, data_len);
        qemu_send_packet(qemu_get_queue(s->nic), frame, ETH_HLEN + data_len);
        trace_bcm4356_tx(ETH_HLEN + data_len);
    }
    msg_hdr(cpl, MSG_TX_STATUS, item[1], ldl_le_p(item + 4));
    stw_le_p(cpl + 10, slot);
    d2h_push(s, RING_TX_CPL, cpl, sizeof(cpl));
    return true;
}

static void handle_h2d_mailbox(Bcm4356State *s)
{
    uint32_t val;

    if (!s->running) {
        return;
    }
    val = tcm_ld32(s, DEV_H2D_MB);
    tcm_st32(s, DEV_H2D_MB, 0);
    trace_bcm4356_h2d_mailbox(val);
    if (val & H2D_HOST_D3_INFORM) {
        tcm_st32(s, DEV_D2H_MB, D2H_DEV_D3_ACK);
        s->mbint |= MB_INT_FN0_0;
        bcm4356_update_irq(s);
    }
}

static void bcm4356_process(void *opaque)
{
    Bcm4356State *s = opaque;
    uint64_t base;
    uint16_t max, len;

    if (!s->running) {
        return;
    }
    common_ring(s, RING_CTRL_SUBMIT, &base, &max, &len);
    process_h2d(s, 0, base, max, len, ctrl_item);
    common_ring(s, RING_RXPOST, &base, &max, &len);
    process_h2d(s, 1, base, max, len, rxpost_item);
    for (unsigned f = NUM_H2D_COMMON; f < MAX_SUB_QUEUES; f++) {
        if (s->flow[f].active) {
            process_h2d(s, f, s->flow[f].base, s->flow[f].max_items, s->flow[f].len_item,
                        tx_item);
        }
    }
    flush_ioctl(s);
    flush_events(s);
    if (bcm_wl_associated(&s->wl) && s->rx_bufs.count) {
        qemu_flush_queued_packets(qemu_get_queue(s->nic));
    }
}

/* Network. */

static bool bcm4356_can_receive(NetClientState *nc)
{
    Bcm4356State *s = qemu_get_nic_opaque(nc);

    return s->running && bcm_wl_associated(&s->wl) && s->rx_bufs.count &&
           d2h_space(s, RING_RX_CPL);
}

static ssize_t bcm4356_receive(NetClientState *nc, const uint8_t *buf, size_t size)
{
    Bcm4356State *s = qemu_get_nic_opaque(nc);
    uint8_t cpl[32] = { 0 };
    BufPost b;

    /* Without a link, frames are lost in the air. */
    if (!s->running || !bcm_wl_associated(&s->wl)) {
        return size;
    }
    if (!bcm4356_can_receive(nc)) {
        trace_bcm4356_rx_full(s->rx_bufs.count, d2h_space(s, RING_RX_CPL));
        return 0;
    }
    fifo_pop(&s->rx_bufs, &b);
    size = MIN(size, b.len);
    pci_dma_write(PCI_DEVICE(s), b.addr, buf, size);
    /* host_rxbuf_cmpl_t */
    msg_hdr(cpl, MSG_RX_CMPLT, 0, b.pktid);
    stw_le_p(cpl + 14, size);
    stw_le_p(cpl + 18, RX_FLAGS_802_3);
    d2h_push(s, RING_RX_CPL, cpl, sizeof(cpl));
    trace_bcm4356_rx(size, s->rx_bufs.count);
    return size;
}

static NetClientInfo bcm4356_net_info = {
    .type = NET_CLIENT_DRIVER_NIC,
    .size = sizeof(NICState),
    .can_receive = bcm4356_can_receive,
    .receive = bcm4356_receive,
};

/* Firmware. */

static void bcm4356_stop(Bcm4356State *s)
{
    s->running = false;
    s->ioctl_pending = false;
    fifo_clear(&s->ioctl_bufs);
    fifo_clear(&s->event_bufs);
    fifo_clear(&s->rx_bufs);
    s->event_head = s->event_count = 0;
    memset(s->flow, 0, sizeof(s->flow));
    bcm_wl_reset(&s->wl);
}

/* What the firmware does on start: publish the shared structures. */
static void bcm4356_start(Bcm4356State *s)
{
    bcm4356_stop(s);
    memset(s->tcm_ptr + DEV_AREA - TCM_BASE, 0, DEV_AREA_SIZE);

    tcm_st32(s, DEV_SHARED + SH_FLAGS, SHARED_VERSION | SHARED_DMA_INDEX);
    tcm_st16(s, DEV_SHARED + SH_MAX_HOST_RXBUFS, MAX_HOST_RXBUFS);
    tcm_st32(s, DEV_SHARED + SH_H2D_MB_DATA_PTR, DEV_H2D_MB);
    tcm_st32(s, DEV_SHARED + SH_D2H_MB_DATA_PTR, DEV_D2H_MB);
    tcm_st32(s, DEV_SHARED + SH_RINGS_INFO_PTR, DEV_RING_INFO);

    tcm_st32(s, DEV_RING_INFO + RI_RINGMEM_PTR, DEV_RING_MEM);
    for (int a = IDX_H2D_W; a <= IDX_D2H_R; a++) {
        tcm_st32(s, DEV_RING_INFO + RI_IDX_PTR(a), DEV_IDX(a));
    }
    tcm_st16(s, DEV_RING_INFO + RI_MAX_SUB_QUEUES, MAX_SUB_QUEUES);
    for (int r = 0; r < NUM_COMMON_RINGS; r++) {
        tcm_st16(s, DEV_RING_MEM + r * RM_SIZE, r);
    }

    s->running = true;
    tcm_st32(s, SHARED_PTR_ADDR, DEV_SHARED);
    trace_bcm4356_firmware_start(DEV_SHARED);
}

/* Backplane. */

static void bcm4356_backplane_reset(Bcm4356State *s)
{
    bcm4356_stop(s);
    for (int i = 0; i < NUM_CORES; i++) {
        s->ioctrl[i] = SICF_CLOCK_EN;
        s->resetctrl[i] = 0;
    }
    s->ioctrl[CORE_CR4] = 0;
    s->resetctrl[CORE_CR4] = 1;
    s->cr4_halted = false;
    s->cr4_bankidx = 0;
    s->mbint = 0;
    s->mbmask = 0;
    memset(s->cc, 0, sizeof(s->cc));
    memset(s->pcie2, 0, sizeof(s->pcie2));
    bcm4356_update_irq(s);
}

static void wrapper_write(Bcm4356State *s, int core, hwaddr off, uint32_t val)
{
    switch (off) {
    case AI_IOCTRLSET:
        s->ioctrl[core] |= val;
        break;
    case AI_IOCTRLCLEAR:
        s->ioctrl[core] &= ~val;
        break;
    case AI_IOCTRL:
        s->ioctrl[core] = val;
        break;
    case AI_RESETCTRL:
        s->resetctrl[core] = val & 1;
        break;
    }
    if (core != CORE_CR4) {
        return;
    }
    /*
     * The host halts the CR4 to download firmware, then resets it without
     * the halt bit: that starts the firmware.
     */
    if (s->ioctrl[core] & SICF_CPUHALT) {
        s->cr4_halted = true;
    } else if (s->cr4_halted && !s->resetctrl[core] &&
               (s->ioctrl[core] & (SICF_FGC | SICF_CLOCK_EN)) == SICF_CLOCK_EN) {
        s->cr4_halted = false;
        bcm4356_start(s);
    }
}

static uint32_t cc_read(Bcm4356State *s, hwaddr off)
{
    switch (off) {
    case CC_CHIPID:
        return CC_CHIPID_AI | CC_CHIPID_4_CORES | (BCM4356_CHIP_REV << 16) | BCM4356_CHIP_ID;
    case CC_CAPABILITIES:
        return CC_CAP_PMU;
    case CC_EROMPTR:
        return EROM_BASE;
    case CC_CLK_CTL_ST:
        return s->cc[off / 4] | CCS_ALP_HT_AVAIL;
    case CC_PMUCAPABILITIES:
        return PMU_REV;
    }
    return s->cc[off / 4];
}

static uint32_t pcie2_read(Bcm4356State *s, hwaddr off)
{
    PCIDevice *pdev = PCI_DEVICE(s);

    switch (off) {
    case PCIE2_MAILBOXINT:
        return s->mbint;
    case PCIE2_MAILBOXMASK:
        return s->mbmask;
    case PCIE2_CONFIGDATA: {
        uint32_t addr = s->pcie2[PCIE2_CONFIGADDR / 4] & 0xffc;
        return addr < pci_config_size(pdev) ? pci_get_long(pdev->config + addr) : 0;
    }
    }
    return s->pcie2[off / 4];
}

static void pcie2_write(Bcm4356State *s, hwaddr off, uint32_t val)
{
    PCIDevice *pdev = PCI_DEVICE(s);

    switch (off) {
    case PCIE2_MAILBOXINT:
        s->mbint &= ~val;
        bcm4356_update_irq(s);
        return;
    case PCIE2_MAILBOXMASK:
        s->mbmask = val;
        bcm4356_update_irq(s);
        return;
    case PCIE2_CONFIGDATA: {
        uint32_t addr = s->pcie2[PCIE2_CONFIGADDR / 4] & 0xffc;
        if (addr < pci_config_size(pdev)) {
            pci_default_write_config(pdev, addr, val, 4);
        }
        return;
    }
    case PCIE2_H2D_MAILBOX0:
        trace_bcm4356_doorbell();
        qemu_bh_schedule(s->bh);
        return;
    case PCIE2_H2D_MAILBOX1:
        handle_h2d_mailbox(s);
        return;
    }
    s->pcie2[off / 4] = val;
}

static uint32_t backplane_read32(Bcm4356State *s, uint32_t addr)
{
    hwaddr off = addr & (CORE_SIZE - 1) & ~3;

    if (addr < ROM_SIZE) {
        return ldl_le_p(s->rom + (addr & ~3));
    }
    if (addr >= TCM_BASE && addr < TCM_END) {
        return tcm_ld32(s, addr & ~3);
    }
    if (addr >= EROM_BASE && addr < EROM_BASE + sizeof(erom)) {
        return erom[(addr - EROM_BASE) / 4];
    }
    switch (addr & ~(CORE_SIZE - 1)) {
    case CC_BASE:
        return cc_read(s, off);
    case PCIE2_BASE:
        return pcie2_read(s, off);
    case CR4_BASE:
        switch (off) {
        case CR4_CAP:
            return CR4_CAP_BANKS;
        case CR4_BANKIDX:
            return s->cr4_bankidx;
        case CR4_BANKINFO:
            return CR4_BANKINFO_128K;
        }
        return 0;
    }
    if (addr >= WRAP_BASE && addr < WRAP_BASE + NUM_CORES * CORE_SIZE) {
        int core = (addr - WRAP_BASE) / CORE_SIZE;
        switch (off) {
        case AI_IOCTRL:
            return s->ioctrl[core];
        case AI_RESETCTRL:
            return s->resetctrl[core];
        }
    }
    return 0;
}

static void backplane_write32(Bcm4356State *s, uint32_t addr, uint32_t val)
{
    hwaddr off = addr & (CORE_SIZE - 1) & ~3;

    if (addr < ROM_SIZE) {
        stl_le_p(s->rom + (addr & ~3), val);
        return;
    }
    if (addr >= TCM_BASE && addr < TCM_END) {
        tcm_st32(s, addr & ~3, val);
        return;
    }
    switch (addr & ~(CORE_SIZE - 1)) {
    case CC_BASE:
        if (off == CC_WATCHDOG && val) {
            bcm4356_backplane_reset(s);
            return;
        }
        s->cc[off / 4] = val;
        return;
    case PCIE2_BASE:
        pcie2_write(s, off, val);
        return;
    case CR4_BASE:
        if (off == CR4_BANKIDX) {
            s->cr4_bankidx = val;
        }
        return;
    }
    if (addr >= WRAP_BASE && addr < WRAP_BASE + NUM_CORES * CORE_SIZE) {
        wrapper_write(s, (addr - WRAP_BASE) / CORE_SIZE, off, val);
    }
}

/*
 * BAR0: a window onto any backplane page (config 0x80), a second one for
 * core wrappers (config 0x70), then the PCIe and ChipCommon registers.
 */
static uint32_t bar0_target(Bcm4356State *s, hwaddr addr)
{
    PCIDevice *pdev = PCI_DEVICE(s);
    hwaddr off = addr & (CORE_SIZE - 1);

    switch (addr / CORE_SIZE) {
    case 0:
        return (pci_get_long(pdev->config + CFG_BAR0_WIN) & ~(CORE_SIZE - 1)) + off;
    case 1:
        return (pci_get_long(pdev->config + CFG_BAR0_WIN2) & ~(CORE_SIZE - 1)) + off;
    case 2:
        return PCIE2_BASE + off;
    case 3:
        return CC_BASE + off;
    }
    return UINT32_MAX;
}

static uint64_t bcm4356_bar0_read(void *opaque, hwaddr addr, unsigned size)
{
    Bcm4356State *s = opaque;
    uint32_t target = bar0_target(s, addr);

    if (target == UINT32_MAX) {
        return 0;
    }
    return extract64(backplane_read32(s, target), (target & 3) * 8, size * 8);
}

static void bcm4356_bar0_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    Bcm4356State *s = opaque;
    uint32_t target = bar0_target(s, addr);

    if (target == UINT32_MAX) {
        return;
    }
    if (size < 4) {
        val = deposit32(backplane_read32(s, target), (target & 3) * 8, size * 8, val);
    }
    backplane_write32(s, target & ~3, val);
}

static const MemoryRegionOps bcm4356_bar0_ops = {
    .read = bcm4356_bar0_read,
    .write = bcm4356_bar0_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid.min_access_size = 1,
    .valid.max_access_size = 4,
    .impl.min_access_size = 1,
    .impl.max_access_size = 4,
};

/* BAR1 below the TCM: the ROM page at address 0, the rest reads as zero. */
static uint64_t bcm4356_bar1_read(void *opaque, hwaddr addr, unsigned size)
{
    Bcm4356State *s = opaque;

    if (addr + size <= ROM_SIZE) {
        return ldn_le_p(s->rom + addr, size);
    }
    return 0;
}

static void bcm4356_bar1_write(void *opaque, hwaddr addr, uint64_t val, unsigned size)
{
    Bcm4356State *s = opaque;

    if (addr + size <= ROM_SIZE) {
        stn_le_p(s->rom + addr, size, val);
    }
}

static const MemoryRegionOps bcm4356_bar1_ops = {
    .read = bcm4356_bar1_read,
    .write = bcm4356_bar1_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid.min_access_size = 1,
    .valid.max_access_size = 8,
    .impl.min_access_size = 1,
    .impl.max_access_size = 8,
};

static void bcm4356_reset(DeviceState *dev)
{
    Bcm4356State *s = BCM4356(dev);

    bcm4356_backplane_reset(s);
    memset(s->rom, 0, sizeof(s->rom));
}

static void bcm4356_realize(PCIDevice *pdev, Error **errp)
{
    Bcm4356State *s = BCM4356(pdev);
    Object *obj = OBJECT(s);

    pdev->config[PCI_INTERRUPT_PIN] = 1;
    pci_set_long(pdev->wmask + CFG_BAR0_WIN2, 0xfffff000);
    pci_set_long(pdev->wmask + CFG_BAR0_WIN, 0xfffff000);
    pci_set_long(pdev->wmask + CFG_BAR1_WIN, 0xfffff000);
    pci_set_long(pdev->wmask + CFG_SPROM_CONTROL, 0xffffffff);

    memory_region_init_io(&s->bar0, obj, &bcm4356_bar0_ops, s, "bcm4356.bar0", BAR0_SIZE);
    memory_region_init(&s->bar1, obj, "bcm4356.bar1", BAR1_SIZE);
    memory_region_init_io(&s->bar1_io, obj, &bcm4356_bar1_ops, s, "bcm4356.bar1-io",
                          BAR1_SIZE);
    if (!memory_region_init_ram(&s->tcm, obj, "bcm4356.tcm", TCM_SIZE, errp)) {
        return;
    }
    s->tcm_ptr = memory_region_get_ram_ptr(&s->tcm);
    memory_region_add_subregion(&s->bar1, 0, &s->bar1_io);
    memory_region_add_subregion_overlap(&s->bar1, TCM_BASE, &s->tcm, 1);
    pci_register_bar(pdev, 0, PCI_BASE_ADDRESS_MEM_TYPE_64, &s->bar0);
    pci_register_bar(pdev, 2, PCI_BASE_ADDRESS_MEM_TYPE_64, &s->bar1);

    /* The host expects MSI and PCI Express at these offsets. */
    if (pci_add_capability(pdev, PCI_CAP_ID_PM, 0x48, PCI_PM_SIZEOF, errp) < 0 ||
        msi_init(pdev, 0x58, 1, true, false, errp) < 0 ||
        pcie_endpoint_cap_init(pdev, 0xac) < 0) {
        return;
    }
    /* HOS puts the chip in D3hot before sleeping and reads the state back. */
    pci_set_word(pdev->config + 0x48 + PCI_PM_PMC, 3);
    pci_set_word(pdev->wmask + 0x48 + PCI_PM_CTRL, PCI_PM_CTRL_STATE_MASK);

    fifo_init(&s->ioctl_bufs, MAX_IOCTL_BUFS);
    fifo_init(&s->event_bufs, MAX_EVENT_BUFS);
    fifo_init(&s->rx_bufs, MAX_RX_BUFS);
    s->bh = qemu_bh_new_guarded(bcm4356_process, s, &DEVICE(s)->mem_reentrancy_guard);

    qemu_macaddr_default_if_unset(&s->conf.macaddr);
    s->nic = qemu_new_nic(&bcm4356_net_info, &s->conf, object_get_typename(obj),
                          DEVICE(s)->id, &DEVICE(s)->mem_reentrancy_guard, s);
    qemu_format_nic_info_str(qemu_get_queue(s->nic), s->conf.macaddr.a);
    bcm_wl_init(&s->wl, &bcm4356_wl_ops, s, s->ssid, s->conf.macaddr.a);
}

static void bcm4356_exit(PCIDevice *pdev)
{
    Bcm4356State *s = BCM4356(pdev);

    bcm_wl_cleanup(&s->wl);
    qemu_del_nic(s->nic);
    qemu_bh_delete(s->bh);
    g_free(s->ioctl_bufs.buf);
    g_free(s->event_bufs.buf);
    g_free(s->rx_bufs.buf);
    msi_uninit(pdev);
}

static const VMStateDescription vmstate_buf_post = {
    .name = "bcm4356/buf-post",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32(pktid, BufPost),
        VMSTATE_UINT16(len, BufPost),
        VMSTATE_UINT64(addr, BufPost),
        VMSTATE_END_OF_LIST()
    }
};

static int buf_fifo_post_load(void *opaque, int version_id)
{
    BufFifo *f = opaque;

    return f->head < f->cap && f->count <= f->cap ? 0 : -EINVAL;
}

static const VMStateDescription vmstate_buf_fifo = {
    .name = "bcm4356/buf-fifo",
    .version_id = 1,
    .minimum_version_id = 1,
    .post_load = buf_fifo_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32_EQUAL(cap, BufFifo, NULL),
        VMSTATE_UINT32(head, BufFifo),
        VMSTATE_UINT32(count, BufFifo),
        VMSTATE_STRUCT_VARRAY_POINTER_UINT32(buf, BufFifo, cap, vmstate_buf_post, BufPost),
        VMSTATE_END_OF_LIST()
    }
};

static const VMStateDescription vmstate_flow_ring = {
    .name = "bcm4356/flow-ring",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_BOOL(active, FlowRing),
        VMSTATE_UINT16(max_items, FlowRing),
        VMSTATE_UINT16(len_item, FlowRing),
        VMSTATE_UINT64(base, FlowRing),
        VMSTATE_END_OF_LIST()
    }
};

static int pending_event_post_load(void *opaque, int version_id)
{
    PendingEvent *e = opaque;

    return e->len <= sizeof(e->data) ? 0 : -EINVAL;
}

static const VMStateDescription vmstate_pending_event = {
    .name = "bcm4356/event",
    .version_id = 1,
    .minimum_version_id = 1,
    .post_load = pending_event_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT16(len, PendingEvent),
        VMSTATE_UINT8_ARRAY(data, PendingEvent, BCM_WL_EVENT_MAX_LEN),
        VMSTATE_END_OF_LIST()
    }
};

static int bcm4356_post_load(void *opaque, int version_id)
{
    Bcm4356State *s = opaque;

    if (s->event_head >= MAX_EVENTS || s->event_count > MAX_EVENTS ||
        s->ioctl_resp_len > IOCTL_MAX_LEN) {
        return -EINVAL;
    }
    if (s->running) {
        qemu_bh_schedule(s->bh);
    }
    return 0;
}

/*
 * Besides migration, this keeps the chip's state through LP0: it stays
 * powered with its firmware running, and HOS resumes it where it left it.
 */
static const VMStateDescription vmstate_bcm4356 = {
    .name = TYPE_BCM4356,
    .version_id = 1,
    .minimum_version_id = 1,
    .post_load = bcm4356_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_PCI_DEVICE(parent_obj, Bcm4356State),
        VMSTATE_UINT8_ARRAY(rom, Bcm4356State, ROM_SIZE),
        VMSTATE_STRUCT(wl, Bcm4356State, 1, vmstate_bcm_wl, BcmWl),
        VMSTATE_UINT32_ARRAY(cc, Bcm4356State, CORE_SIZE / 4),
        VMSTATE_UINT32_ARRAY(pcie2, Bcm4356State, CORE_SIZE / 4),
        VMSTATE_UINT32(cr4_bankidx, Bcm4356State),
        VMSTATE_BOOL(cr4_halted, Bcm4356State),
        VMSTATE_UINT32_ARRAY(ioctrl, Bcm4356State, NUM_CORES),
        VMSTATE_UINT32_ARRAY(resetctrl, Bcm4356State, NUM_CORES),
        VMSTATE_UINT32(mbint, Bcm4356State),
        VMSTATE_UINT32(mbmask, Bcm4356State),
        VMSTATE_BOOL(irq_level, Bcm4356State),
        VMSTATE_BOOL(running, Bcm4356State),
        VMSTATE_STRUCT(ioctl_bufs, Bcm4356State, 1, vmstate_buf_fifo, BufFifo),
        VMSTATE_STRUCT(event_bufs, Bcm4356State, 1, vmstate_buf_fifo, BufFifo),
        VMSTATE_STRUCT(rx_bufs, Bcm4356State, 1, vmstate_buf_fifo, BufFifo),
        VMSTATE_STRUCT_ARRAY(flow, Bcm4356State, MAX_SUB_QUEUES, 1, vmstate_flow_ring,
                             FlowRing),
        VMSTATE_BOOL(ioctl_pending, Bcm4356State),
        VMSTATE_UINT8(ioctl_ifidx, Bcm4356State),
        VMSTATE_UINT16(ioctl_trans_id, Bcm4356State),
        VMSTATE_UINT32(ioctl_cmd, Bcm4356State),
        VMSTATE_INT16(ioctl_status, Bcm4356State),
        VMSTATE_UINT32(ioctl_resp_len, Bcm4356State),
        VMSTATE_UINT8_ARRAY(ioctl_resp, Bcm4356State, IOCTL_MAX_LEN),
        VMSTATE_STRUCT_ARRAY(events, Bcm4356State, MAX_EVENTS, 1, vmstate_pending_event,
                             PendingEvent),
        VMSTATE_UINT32(event_head, Bcm4356State),
        VMSTATE_UINT32(event_count, Bcm4356State),
        VMSTATE_END_OF_LIST()
    }
};

static Property bcm4356_properties[] = {
    DEFINE_NIC_PROPERTIES(Bcm4356State, conf),
    DEFINE_PROP_STRING("ssid", Bcm4356State, ssid),
    DEFINE_PROP_END_OF_LIST(),
};

static void bcm4356_instance_init(Object *obj)
{
    Bcm4356State *s = BCM4356(obj);

    s->ssid = g_strdup("QEMU");
}

static void bcm4356_class_init(ObjectClass *klass, void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);
    PCIDeviceClass *k = PCI_DEVICE_CLASS(klass);

    k->realize = bcm4356_realize;
    k->exit = bcm4356_exit;
    k->vendor_id = BCM_VENDOR_ID;
    k->device_id = BCM4356_DEVICE_ID;
    k->revision = BCM4356_CHIP_REV;
    k->class_id = PCI_CLASS_NETWORK_OTHER;
    dc->reset = bcm4356_reset;
    dc->vmsd = &vmstate_bcm4356;
    dc->desc = "Broadcom BCM4356 Wi-Fi";
    device_class_set_props(dc, bcm4356_properties);
    set_bit(DEVICE_CATEGORY_NETWORK, dc->categories);
}

static const TypeInfo bcm4356_info = {
    .name = TYPE_BCM4356,
    .parent = TYPE_PCI_DEVICE,
    .instance_size = sizeof(Bcm4356State),
    .instance_init = bcm4356_instance_init,
    .class_init = bcm4356_class_init,
    .interfaces = (InterfaceInfo[]) {
        { INTERFACE_PCIE_DEVICE },
        { }
    },
};

static void bcm4356_register_types(void)
{
    type_register_static(&bcm4356_info);
}

type_init(bcm4356_register_types)
