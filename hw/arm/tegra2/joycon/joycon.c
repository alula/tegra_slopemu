/*
 * Nintendo Switch Joy-Con attached to the rail UART.
 *
 * The console talks to the Joy-Con in frames of
 *   19 01 03 size_lo size_hi cmd data[5] crc payload...
 * (19 81 03 in the other direction), where size counts cmd up to the end
 * of the payload and crc is a CRC-8 (polynomial 0x8D) of bytes 5..10.
 * 0xA5 is the handshake, 0x91 commands (data[0] is the command, answered
 * with 0x94) set up the link, and 0x92 frames carry the same HID reports
 * as Bluetooth: output reports with rumble and subcommands from the
 * console, input reports (0x30, 0x21 for subcommand replies) back.
 *
 * Buttons, stick, motion and battery are QOM properties, for frontends to set
 * with qom-set; "attached" plugs the Joy-Con into the rail and out of it, and
 * "rumble" is what the console plays on the actuator.
 *
 * This work is licensed under the GNU GPL license version 2 or later.
 */

#include "qemu/osdep.h"
#include "qemu/log.h"
#include "qemu/cutils.h"
#include "qemu/timer.h"
#include "qapi/error.h"
#include "qapi/qapi-builtin-visit.h"
#include "qapi/visitor.h"
#include "chardev/char.h"
#include "sysemu/reset.h"
#include "joycon.h"

OBJECT_DECLARE_SIMPLE_TYPE(NxJoyconState, CHARDEV_NX_JOYCON)

#define JC_SPI_SIZE      0x80000
#define JC_HDR_SIZE      12
#define JC_MAX_FRAME     0x200
#define JC_REPORT_SIZE   49

#define JC_CMD_HANDSHAKE 0xA5
#define JC_CMD_WIRED     0x91
#define JC_CMD_HID       0x92
#define JC_CMD_WIRED_ACK 0x94

#define JC_WIRED_GET_INFO 0x01

/* SPI flash layout. */
#define SPI_FACTORY_DATA 0x6000
#define SPI_USER_DATA    0x8000
#define SPI_DATA_SIZE    0x100
#define SPI_PAIRING      0x2000
#define SPI_SERIAL       0x6000
#define SPI_DEVICE_TYPE  0x6012
#define SPI_BOARD_REV    0x6013
#define SPI_COLOR_INFO   0x601B
#define SPI_IMU_CAL      0x6020
#define SPI_STICK_CAL    0x603D
#define SPI_COLORS       0x6050
#define SPI_IMU_PARAMS   0x6080
#define SPI_STICK_PARAMS 0x6086
#define SPI_USER_STICK_CAL 0x8010
#define SPI_USER_IMU_CAL 0x8026
#define SPI_USER_CAL_MAGIC 0xA1B2

/* The stick's center and travel in the synthesized calibration. */
#define STICK_CENTER     0x800
#define STICK_TRAVEL     0x600

/* Sensitivities of the synthesized calibration: 4 g and 936 degrees/s. */
#define IMU_ACCEL_SENS   0x4000
#define IMU_GYRO_SENS    0x3BE7
#define IMU_1G           (IMU_ACCEL_SENS / 4)

/* The actuator's bands, in 1/32 octaves: from a gain of 1, from 160 and 320 Hz. */
#define RUMBLE_AMP_MIN   (-8 * 32)
#define RUMBLE_FREQ_MIN  (-2 * 32)
#define RUMBLE_FREQ_MAX  (2 * 32 - 1)
#define RUMBLE_SAMPLES   32

typedef struct RumbleBand {
    int amp, freq;
} RumbleBand;

struct NxJoyconState {
    Chardev parent;

    bool right;
    bool attached;
    bool trace;
    uint32_t buttons; /* right | shared << 8 | left << 16 */
    uint16_t stick_x, stick_y; /* as of the synthesized calibration */
    /*
     * Acceleration and angular rate, X, Y and Z each, in the axes of this
     * Joy-Con's IMU and the units of the synthesized calibration.
     */
    int16_t motion[6];
    RumbleBand rumble_low, rumble_high;
    uint32_t rumble[RUMBLE_SAMPLES]; /* the last ones, as jc_rumble_pack() */
    uint32_t rumble_count;           /* of all samples so far */
    uint8_t battery; /* 0 (empty) .. 4 (full) */
    uint8_t mac[6];
    uint8_t host_mac[6]; /* from Bluetooth pairing, least significant first */
    uint8_t ltk[16];
    uint8_t *spi;
    bool spi_from_file;
    uint8_t timer;
    qemu_irq detect_n;

    uint8_t rx[JC_MAX_FRAME];
    size_t rx_len;
    GByteArray *tx;
    /*
     * Replies wait this long after the request, as from a real Joy-Con:
     * the console only expects them once it has finished transmitting.
     */
    uint32_t reply_delay_us;
    QEMUTimer *reply_timer;
    bool reply_due;
};

static uint8_t crc8(uint8_t poly, const uint8_t *buf, size_t len)
{
    uint8_t crc = 0;

    for (size_t i = 0; i < len; i++) {
        crc ^= buf[i];
        for (int b = 0; b < 8; b++) {
            crc = crc & 0x80 ? (crc << 1) ^ poly : crc << 1;
        }
    }
    return crc;
}

/* The rail frames' CRC. */
static uint8_t jc_crc8(const uint8_t *buf, size_t len)
{
    return crc8(0x8D, buf, len);
}

static void jc_dump(NxJoyconState *s, const char *dir, const uint8_t *buf,
                    size_t len)
{
    g_autoptr(GString) line = g_string_new(NULL);

    if (!s->trace) {
        return;
    }
    for (size_t i = 0; i < len; i++) {
        g_string_append_printf(line, " %02x", buf[i]);
    }
    qemu_log("%" PRId64 " joycon-%s %s%s\n", qemu_clock_get_us(QEMU_CLOCK_VIRTUAL),
             s->right ? "right" : "left", dir, line->str);
}

static void jc_flush(NxJoyconState *s)
{
    Chardev *chr = CHARDEV(s);

    if (!s->reply_due) {
        return;
    }
    while (s->tx->len) {
        int n = qemu_chr_be_can_write(chr);

        if (n <= 0) {
            return;
        }
        n = MIN(n, s->tx->len);
        qemu_chr_be_write(chr, s->tx->data, n);
        g_byte_array_remove_range(s->tx, 0, n);
    }
}

static void jc_send_frame(NxJoyconState *s, uint8_t cmd, const uint8_t data[5],
                          const uint8_t *payload, size_t len)
{
    uint8_t hdr[JC_HDR_SIZE] = { 0x19, 0x81, 0x03 };

    hdr[3] = (len + 7) & 0xFF;
    hdr[4] = (len + 7) >> 8;
    hdr[5] = cmd;
    memcpy(&hdr[6], data, 5);
    hdr[10] = jc_crc8(payload, len);
    hdr[11] = jc_crc8(&hdr[5], 6);

    jc_dump(s, "<-", hdr, sizeof(hdr));
    jc_dump(s, "  ", payload, len);
    g_byte_array_append(s->tx, hdr, sizeof(hdr));
    g_byte_array_append(s->tx, payload, len);
    s->reply_due = false;
    timer_mod(s->reply_timer,
              qemu_clock_get_us(QEMU_CLOCK_VIRTUAL) + s->reply_delay_us);
}

static void jc_reply_due(void *opaque)
{
    NxJoyconState *s = opaque;

    s->reply_due = true;
    jc_flush(s);
}

/* @status: 0 for success; 0x0F answers HID disconnect (no HID link). */
static void jc_send_wired_ack(NxJoyconState *s, uint8_t command, uint8_t status,
                              const uint8_t *payload, size_t len)
{
    uint8_t data[5] = { command, len & 0xFF, len >> 8, status };

    jc_send_frame(s, JC_CMD_WIRED_ACK, data, payload, len);
}

static void jc_send_report(NxJoyconState *s, const uint8_t *report, size_t len)
{
    uint8_t data[5] = { 0, len & 0xFF, len >> 8 };

    jc_send_frame(s, JC_CMD_HID, data, report, len);
}

static void jc_pack_stick(uint8_t *out, uint16_t x, uint16_t y)
{
    out[0] = x & 0xFF;
    out[1] = (x >> 8) | (y & 0xF) << 4;
    out[2] = y >> 4;
}

static void jc_unpack_stick(const uint8_t *in, int xy[2])
{
    xy[0] = in[0] | (in[1] & 0xF) << 8;
    xy[1] = in[1] >> 4 | in[2] << 4;
}

/* The stick as this Joy-Con would measure it, given its calibration. */
static void jc_raw_stick(NxJoyconState *s, uint8_t *out)
{
    const uint8_t *cal = &s->spi[SPI_STICK_CAL + (s->right ? 9 : 0)];
    const uint8_t *user = &s->spi[SPI_USER_STICK_CAL + (s->right ? 11 : 0)];
    const int offset[2] = { s->stick_x - STICK_CENTER, s->stick_y - STICK_CENTER };
    int center[2], below[2], above[2], raw[2];

    if (lduw_le_p(user) == SPI_USER_CAL_MAGIC) {
        cal = user + 2;
    }
    /* The left stick stores max, center, min, the right center, min, max. */
    jc_unpack_stick(cal + (s->right ? 6 : 0), above);
    jc_unpack_stick(cal + (s->right ? 0 : 3), center);
    jc_unpack_stick(cal + (s->right ? 3 : 6), below);
    for (int i = 0; i < 2; i++) {
        raw[i] = center[i] + offset[i] * (offset[i] < 0 ? below : above)[i] / STICK_TRAVEL;
        raw[i] = MAX(0, MIN(0xFFF, raw[i]));
    }
    jc_pack_stick(out, raw[0], raw[1]);
}

/* The input report header shared by all report ids. */
static void jc_report_header(NxJoyconState *s, uint8_t *r, uint8_t id)
{
    /* Only the buttons on this side. */
    uint32_t mask = s->right ? 0x0056FF : 0xFF2900;
    uint32_t buttons = s->buttons & mask;

    r[0] = id;
    r[1] = s->timer++;
    /* Battery level * 2, charging from the rail; Joy-Con, powered. */
    r[2] = (MIN(s->battery, 4) * 2 + 1) << 4 | 0x0F;
    r[3] = buttons;
    r[4] = buttons >> 8;
    r[5] = buttons >> 16;
    jc_raw_stick(s, &r[s->right ? 9 : 6]);
    r[12] = 0x80; /* vibrator input report */
}

/* The motion as this Joy-Con's IMU would measure it, given its calibration. */
static void jc_raw_motion(NxJoyconState *s, int16_t raw[6])
{
    /* Accelerometer origin and sensitivity, then the gyroscope's. */
    const uint8_t *cal = &s->spi[SPI_IMU_CAL];

    if (lduw_le_p(&s->spi[SPI_USER_IMU_CAL]) == SPI_USER_CAL_MAGIC) {
        cal = &s->spi[SPI_USER_IMU_CAL + 2];
    }
    for (int i = 0; i < 6; i++) {
        bool gyro = i >= 3;
        const uint8_t *origin = &cal[(gyro ? 12 : 0) + i % 3 * 2];
        int zero = ldsw_le_p(origin);
        int value = s->motion[i] * (ldsw_le_p(origin + 6) - zero) /
                    (gyro ? IMU_GYRO_SENS : IMU_ACCEL_SENS);

        /* The console does not subtract the accelerometer's origin. */
        raw[i] = MAX(INT16_MIN, MIN(INT16_MAX, value + (gyro ? zero : 0)));
    }
}

static void jc_send_input(NxJoyconState *s)
{
    uint8_t r[JC_REPORT_SIZE] = {};
    int16_t raw[6];

    jc_report_header(s, r, 0x30);
    jc_raw_motion(s, raw);
    /* Three IMU samples. */
    for (int i = 0; i < 3 * 6; i++) {
        stw_le_p(&r[13 + i * 2], raw[i % 6]);
    }
    jc_send_report(s, r, sizeof(r));
}

static void jc_send_subcmd_reply(NxJoyconState *s, uint8_t subcmd, uint8_t ack,
                                 const uint8_t *data, size_t len)
{
    uint8_t r[JC_REPORT_SIZE] = {};

    jc_report_header(s, r, 0x21);
    r[13] = ack;
    r[14] = subcmd;
    memcpy(&r[15], data, MIN(len, sizeof(r) - 15));
    jc_send_report(s, r, sizeof(r));
}

/*
 * Bluetooth pairing over the rail: the console sends its address, class
 * and name (step 1, or 4 to pair again a Joy-Con it already knows, which
 * is answered the same way), asks for the link key (2), and has the
 * pairing saved (3), which goes to the first pairing slot of the SPI flash.
 * Replies use ack 0x81 throughout: HOS aborts on an 0x80 ack here.
 */
static void jc_pairing(NxJoyconState *s, const uint8_t *d, size_t len)
{
    uint8_t out[34] = {};
    uint8_t *slot = &s->spi[SPI_PAIRING];
    uint16_t sum = 0;

    out[0] = len ? d[0] : 0;
    switch (out[0]) {
    case 0x01:
    case 0x04:
        out[0] = 0x01;
        if (len >= 7) {
            memcpy(s->host_mac, &d[1], 6);
        }
        for (int i = 0; i < 6; i++) {
            out[1 + i] = s->mac[5 - i];
        }
        memcpy(&out[7], "\x08\x25\x00", 3); /* class: gamepad */
        pstrcpy((char *)&out[10], 20, s->right ? "Joy-Con (R)" : "Joy-Con (L)");
        jc_send_subcmd_reply(s, 0x01, 0x81, out, 30);
        return;
    case 0x02:
        for (int i = 0; i < 16; i++) {
            out[1 + i] = s->ltk[i] ^ 0xAA;
        }
        jc_send_subcmd_reply(s, 0x01, 0x81, out, 17);
        return;
    case 0x03:
        /* magic, size, checksum, host address, link key (as hekate reads) */
        memset(slot, 0, 0x26);
        slot[0] = 0x95;
        slot[1] = 0x22;
        memcpy(&slot[4], s->host_mac, 6);
        for (int i = 0; i < 16; i++) {
            slot[10 + i] = s->ltk[15 - i];
        }
        for (int i = 4; i < 0x26; i++) {
            sum += slot[i];
        }
        slot[2] = (sum + 0x68) ^ 0x55;
        jc_send_subcmd_reply(s, 0x01, 0x81, out, 1);
        return;
    default:
        qemu_log_mask(LOG_UNIMP, "joycon: unhandled pairing step 0x%02x\n", out[0]);
        jc_send_subcmd_reply(s, 0x01, 0x81, out, 1);
        return;
    }
}

static void jc_subcmd(NxJoyconState *s, uint8_t subcmd, const uint8_t *d,
                      size_t len)
{
    uint8_t out[34] = {};
    uint32_t addr;
    uint8_t size;

    switch (subcmd) {
    case 0x01: /* Bluetooth pairing */
        jc_pairing(s, d, len);
        return;
    case 0x02: /* device info */
        /* Firmware 4.20, what HOS 21's ControllerFirmware ships. */
        out[0] = 0x04;
        out[1] = 0x20;
        out[2] = s->right ? 0x02 : 0x01;
        out[3] = 0x02;
        memcpy(&out[4], s->mac, 6);
        out[10] = 0x01;
        out[11] = s->spi[SPI_COLOR_INFO] == 0x01 ? 0x01 : 0x02;
        jc_send_subcmd_reply(s, subcmd, 0x82, out, 12);
        return;
    case 0x04: /* trigger buttons elapsed time */
        jc_send_subcmd_reply(s, subcmd, 0x83, out, 14);
        return;
    case 0x10: /* SPI flash read */
        if (len < 5) {
            break;
        }
        addr = ldl_le_p(d);
        size = MIN(d[4], 0x1D);
        memcpy(out, d, 5);
        out[4] = size;
        if (addr < JC_SPI_SIZE && size <= JC_SPI_SIZE - addr) {
            memcpy(&out[5], &s->spi[addr], size);
        }
        jc_send_subcmd_reply(s, subcmd, 0x90, out, 5 + size);
        return;
    case 0x11: /* SPI flash write, kept in memory */
        if (len >= 5) {
            addr = ldl_le_p(d);
            size = MIN(d[4], len - 5);
            if (addr < JC_SPI_SIZE && size <= JC_SPI_SIZE - addr) {
                memcpy(&s->spi[addr], &d[5], size);
            }
        }
        jc_send_subcmd_reply(s, subcmd, 0x80, out, 1);
        return;
    case 0x12: /* SPI sector erase */
        if (len >= 4) {
            addr = ldl_le_p(d) & ~0xFFFu;
            if (addr < JC_SPI_SIZE) {
                memset(&s->spi[addr], 0xFF, 0x1000);
            }
        }
        jc_send_subcmd_reply(s, subcmd, 0x80, out, 1);
        return;
    case 0x21: /* MCU (NFC/IR) configuration */
        /*
         * Answered with the MCU's status: report 1, firmware 9.32 (HOS 21
         * wants at least 6.26 and updates older ones), state 1 (standby),
         * and a CRC-8 (polynomial 0x07) of the block.
         */
        out[0] = 0x01;
        out[4] = 0x09;
        out[6] = 0x20;
        out[7] = 0x01;
        out[33] = crc8(0x07, out, 33);
        jc_send_subcmd_reply(s, subcmd, 0xA0, out, 34);
        return;
    case 0x43: /* read IMU registers */
        out[0] = len > 0 ? d[0] : 0;
        out[1] = len > 1 ? d[1] : 0;
        jc_send_subcmd_reply(s, subcmd, 0xC0, out, 2 + MIN(out[1], 32));
        return;
    case 0x03: /* set input report mode */
    case 0x08: /* shipment low power state */
    case 0x22: /* MCU resume */
    case 0x30: /* player lights */
    case 0x38: /* HOME light */
    case 0x40: /* enable IMU */
    case 0x41: /* IMU sensitivity */
    case 0x42: /* write IMU register */
    case 0x48: /* enable vibration */
        break;
    default:
        qemu_log_mask(LOG_UNIMP, "joycon: unhandled subcommand 0x%02x\n", subcmd);
        break;
    }
    jc_send_subcmd_reply(s, subcmd, 0x80, out, 0);
}

static int jc_rumble_amp(unsigned code)
{
    if (code == 0) {
        return RUMBLE_AMP_MIN;
    } else if (code < 16) {
        return 8 * (int)code - 248;
    } else if (code < 32) {
        return 2 * (int)code - 158;
    }
    return (int)code - 127;
}

static unsigned jc_rumble_amp_code(int amp)
{
    if (amp >= -95) {
        return amp + 127;
    } else if (amp >= -126) {
        return (amp + 158) / 2;
    }
    return MAX(amp + 248, 0) / 8;
}

/* A band's 5-bit command: sets the amplitude or the frequency, or steps them. */
static void jc_rumble_command(RumbleBand *b, unsigned cmd)
{
    static const int8_t amp_steps[5] = { 4, 1, 0, -1, -4 };
    int step;

    if (cmd == 0) {
        b->amp = RUMBLE_AMP_MIN;
        b->freq = 0;
    } else if (cmd < 12) {
        b->amp = -16 * ((int)cmd - 1);
    } else if (cmd < 17) {
        b->freq = 6 * ((int)cmd - 14);
    } else {
        /* Rows of frequency up, same, down. */
        step = amp_steps[(cmd - 17) / 3];
        b->amp = MAX(RUMBLE_AMP_MIN, MIN(0, b->amp + step));
        step = 1 - (int)(cmd - 17) % 3;
        b->freq = MAX(RUMBLE_FREQ_MIN, MIN(RUMBLE_FREQ_MAX, b->freq + step));
    }
}

/* The form of rumble data that holds one sample and does not depend on others. */
static uint32_t jc_rumble_pack(const RumbleBand *low, const RumbleBand *high)
{
    return 1u << 30 | jc_rumble_amp_code(low->amp) << 23 |
           (low->freq - RUMBLE_FREQ_MIN) << 16 |
           jc_rumble_amp_code(high->amp) << 9 | (high->freq - RUMBLE_FREQ_MIN) << 2;
}

static void jc_rumble_sample(NxJoyconState *s)
{
    s->rumble[s->rumble_count++ % RUMBLE_SAMPLES] =
        jc_rumble_pack(&s->rumble_low, &s->rumble_high);
}

/* Commands for the low (upper bits) and the high band, and the resulting sample. */
static void jc_rumble_commands(NxJoyconState *s, uint32_t cmds)
{
    jc_rumble_command(&s->rumble_low, extract32(cmds, 5, 5));
    jc_rumble_command(&s->rumble_high, extract32(cmds, 0, 5));
    jc_rumble_sample(s);
}

static void jc_rumble_stop(NxJoyconState *s)
{
    s->rumble_low = s->rumble_high = (RumbleBand) { .amp = RUMBLE_AMP_MIN };
    jc_rumble_sample(s);
}

/*
 * This side's rumble data: up to three samples of 5 ms, oldest in the upper
 * bits. Bits 31:30 are their number, but forms with 7-bit absolute values
 * share it with those made of commands only, which leave the low bits 0.
 */
static void jc_rumble(NxJoyconState *s, uint32_t d)
{
    RumbleBand *band = d & 1 ? &s->rumble_high : &s->rumble_low;
    RumbleBand *other = d & 1 ? &s->rumble_low : &s->rumble_high;

    switch (d >> 30) {
    case 0:
        break;
    case 1:
        if (!extract32(d, 0, 20)) {
            jc_rumble_commands(s, extract32(d, 20, 10));
        } else if (!extract32(d, 0, 2)) {
            s->rumble_low.amp = jc_rumble_amp(extract32(d, 23, 7));
            s->rumble_low.freq = (int)extract32(d, 16, 7) + RUMBLE_FREQ_MIN;
            s->rumble_high.amp = jc_rumble_amp(extract32(d, 9, 7));
            s->rumble_high.freq = (int)extract32(d, 2, 7) + RUMBLE_FREQ_MIN;
            jc_rumble_sample(s);
        } else {
            /* Three samples after all, the first of one absolute value. */
            if (d & 4) {
                band->freq = (int)extract32(d, 23, 7) + RUMBLE_FREQ_MIN;
            } else {
                band->amp = jc_rumble_amp(extract32(d, 23, 7));
            }
            jc_rumble_sample(s);
            jc_rumble_commands(s, extract32(d, 13, 10));
            jc_rumble_commands(s, extract32(d, 3, 10));
        }
        break;
    case 2:
        if (!extract32(d, 0, 10)) {
            jc_rumble_commands(s, extract32(d, 20, 10));
            jc_rumble_commands(s, extract32(d, 10, 10));
        } else {
            band->amp = jc_rumble_amp(extract32(d, 23, 7));
            band->freq = (int)extract32(d, 1, 7) + RUMBLE_FREQ_MIN;
            jc_rumble_command(other, extract32(d, 18, 5));
            jc_rumble_sample(s);
            jc_rumble_commands(s, extract32(d, 8, 10));
        }
        break;
    case 3:
        jc_rumble_commands(s, extract32(d, 20, 10));
        jc_rumble_commands(s, extract32(d, 10, 10));
        jc_rumble_commands(s, extract32(d, 0, 10));
        break;
    }
}

/* An output report from the console. */
static void jc_hid(NxJoyconState *s, const uint8_t *r, size_t len)
{
    if (!len) {
        return;
    }
    if ((r[0] == 0x01 || r[0] == 0x10) && len >= 10) {
        jc_rumble(s, ldl_le_p(&r[s->right ? 6 : 2]));
    }
    switch (r[0]) {
    case 0x01: /* rumble and subcommand */
        if (len >= 11) {
            jc_subcmd(s, r[10], &r[11], len - 11);
            return;
        }
        break;
    case 0x10: /* rumble only */
    case 0x1F: /* input report request */
        break;
    default:
        qemu_log_mask(LOG_UNIMP, "joycon: unhandled output report 0x%02x\n", r[0]);
        break;
    }
    jc_send_input(s);
}

static void jc_wired(NxJoyconState *s, uint8_t command, const uint8_t *p,
                     size_t len)
{
    uint8_t info[8] = {};

    switch (command) {
    case JC_WIRED_GET_INFO:
        /* Device type and the MAC, least significant byte first. */
        info[0] = s->right ? 0x02 : 0x01;
        for (int i = 0; i < 6; i++) {
            info[1 + i] = s->mac[5 - i];
        }
        jc_send_wired_ack(s, command, 0, info, sizeof(info));
        return;
    case 0x11: /* HID disconnect */
        jc_send_wired_ack(s, command, 0x0F, NULL, 0);
        return;
    case 0x10: /* HID connect */
    case 0x12: /* HID report rate */
    case 0x20: /* baud rate */
        break;
    default:
        qemu_log_mask(LOG_UNIMP, "joycon: unhandled wired command 0x%02x\n", command);
        break;
    }
    jc_send_wired_ack(s, command, 0, NULL, 0);
}

static void jc_frame(NxJoyconState *s, const uint8_t *f, size_t len)
{
    static const uint8_t handshake[5] = { 0x02, 0x02, 0x7D, 0x00, 0x00 };
    const uint8_t *payload = f + JC_HDR_SIZE;
    size_t plen = len - JC_HDR_SIZE;

    jc_dump(s, "->", f, len);
    switch (f[5]) {
    case JC_CMD_HANDSHAKE:
        jc_send_frame(s, JC_CMD_HANDSHAKE, handshake, NULL, 0);
        break;
    case JC_CMD_WIRED:
        jc_wired(s, f[6], payload, plen);
        break;
    case JC_CMD_HID:
        jc_hid(s, payload, MIN(plen, (size_t)(f[7] | f[8] << 8)));
        break;
    default:
        qemu_log_mask(LOG_UNIMP, "joycon: unhandled frame 0x%02x\n", f[5]);
        break;
    }
}

static int jc_chr_write(Chardev *chr, const uint8_t *buf, int len)
{
    NxJoyconState *s = CHARDEV_NX_JOYCON(chr);

    if (!s->attached) {
        return len;
    }
    for (int i = 0; i < len; i++) {
        size_t size;

        if (s->rx_len == sizeof(s->rx)) {
            s->rx_len = 0;
        }
        s->rx[s->rx_len++] = buf[i];

        /* Skip to a frame header (past the A1 A2 A3 A4 wake-up). */
        if ((s->rx_len == 1 && s->rx[0] != 0x19) ||
            (s->rx_len == 2 && s->rx[1] != 0x01) ||
            (s->rx_len == 3 && s->rx[2] != 0x03)) {
            jc_dump(s, "-> junk", s->rx, s->rx_len);
            s->rx_len = 0;
            continue;
        }
        if (s->rx_len < 5) {
            continue;
        }
        size = 5 + (s->rx[3] | s->rx[4] << 8);
        if (size < JC_HDR_SIZE || size > sizeof(s->rx)) {
            s->rx_len = 0;
            continue;
        }
        if (s->rx_len == size) {
            jc_frame(s, s->rx, size);
            s->rx_len = 0;
        }
    }
    return len;
}

static void jc_chr_accept_input(Chardev *chr)
{
    jc_flush(CHARDEV_NX_JOYCON(chr));
}

static void jc_update_detect(NxJoyconState *s)
{
    qemu_set_irq(s->detect_n, !s->attached);
}

static void jc_reset(void *opaque)
{
    NxJoyconState *s = opaque;

    s->rx_len = 0;
    g_byte_array_set_size(s->tx, 0);
    timer_del(s->reply_timer);
    jc_rumble_stop(s);
    jc_update_detect(s);
}

void nx_joycon_connect_detect(Chardev *chr, qemu_irq detect_n)
{
    NxJoyconState *s = CHARDEV_NX_JOYCON(chr);

    s->detect_n = detect_n;
    jc_update_detect(s);
}

/* An SPI image like a factory one, for when there is no dump. */
/*
 * A serial number as Switchbrew's Product Information describes: "X", the
 * model (B: Joy-Con L, C: Joy-Con R), a region letter, ten digits and a
 * check digit, stored after two NUL bytes.
 */
static void jc_make_serial(NxJoyconState *s, uint8_t *out)
{
    char serial[15];
    int odd = 0, even = 0, check;

    snprintf(serial, sizeof(serial), "X%cL%010u", s->right ? 'C' : 'B',
             (unsigned)s->mac[5]);
    for (int i = 0; i < 10; i++) {
        if (i % 2 == 0) {
            odd += serial[3 + i] - '0';
        } else {
            even += serial[3 + i] - '0';
        }
    }
    check = (3 * even + odd) % 10;
    serial[13] = '0' + (check ? 10 - check : 0);
    memset(out, 0, 16);
    memcpy(out + 2, serial, 14);
}

static void jc_make_spi(NxJoyconState *s)
{
    static const uint8_t stick_params[18] = {
        0x0F, 0x30, 0x61, 0x96, 0x30, 0xF3, 0xD4, 0x14, 0x54,
        0x41, 0x15, 0x54, 0xC7, 0x79, 0x9C, 0x33, 0x36, 0x63,
    };
    uint8_t *spi = s->spi;
    uint8_t *cal = &spi[SPI_STICK_CAL + (s->right ? 9 : 0)];

    memset(spi, 0xFF, JC_SPI_SIZE);
    jc_make_serial(s, &spi[SPI_SERIAL]);
    spi[SPI_DEVICE_TYPE] = s->right ? 0x02 : 0x01;
    spi[SPI_BOARD_REV] = 0xA0;
    spi[SPI_COLOR_INFO] = 0x01;
    memset(&spi[SPI_IMU_CAL], 0, 24);
    for (int i = 0; i < 3; i++) {
        stw_le_p(&spi[SPI_IMU_CAL + 6 + i * 2], IMU_ACCEL_SENS);
        stw_le_p(&spi[SPI_IMU_CAL + 18 + i * 2], IMU_GYRO_SENS);
    }
    /* The center is the first of three on the right, the second on the left. */
    for (int i = 0; i < 3; i++) {
        uint16_t value = i == (s->right ? 0 : 1) ? STICK_CENTER : STICK_TRAVEL;

        jc_pack_stick(cal + i * 3, value, value);
    }
    /* Neon blue left, neon red right; dark buttons. */
    if (s->right) {
        memcpy(&spi[SPI_COLORS], "\xFF\x3C\x28\x1E\x0A\x0A", 6);
    } else {
        memcpy(&spi[SPI_COLORS], "\x0A\xB9\xE6\x00\x1E\x1E", 6);
    }
    /* 6-axis horizontal offsets, as on retail units. */
    memcpy(&spi[SPI_IMU_PARAMS], s->right ? "\x5E\x01\x00\x00\x0F\xF0" :
                                            "\x50\xFD\x00\x00\xC6\x0F", 6);
    /* Both copies of the stick parameters hold the same data. */
    memcpy(&spi[SPI_STICK_PARAMS], stick_params, sizeof(stick_params));
    memcpy(&spi[SPI_STICK_PARAMS + 18], stick_params, sizeof(stick_params));
}

Chardev *nx_joycon_new(const char *id, bool right, const char *spi_file,
                       Error **errp)
{
    Chardev *chr = qemu_chardev_new(id, TYPE_CHARDEV_NX_JOYCON, NULL, NULL, errp);
    NxJoyconState *s;

    if (!chr) {
        return NULL;
    }
    s = CHARDEV_NX_JOYCON(chr);
    s->right = right;
    /* At rest. The right one's IMU is mounted upside down. */
    s->motion[2] = right ? -IMU_1G : IMU_1G;
    /* Nintendo's OUI. */
    memcpy(s->mac, "\x98\xB6\xE9\x00\x00\x00", 6);
    s->mac[5] = right ? 0x02 : 0x01;
    for (int i = 0; i < 16; i++) {
        s->ltk[i] = 0x10 * right + i;
    }

    if (spi_file) {
        g_autofree gchar *data = NULL;
        gsize size;
        GError *gerr = NULL;

        if (!g_file_get_contents(spi_file, &data, &size, &gerr)) {
            error_setg(errp, "joycon: %s", gerr->message);
            g_error_free(gerr);
            object_unparent(OBJECT(chr));
            return NULL;
        }
        if (size != JC_SPI_SIZE) {
            error_setg(errp, "joycon: %s is not a %u byte SPI flash dump",
                       spi_file, JC_SPI_SIZE);
            object_unparent(OBJECT(chr));
            return NULL;
        }
        memcpy(s->spi, data, JC_SPI_SIZE);
        s->spi_from_file = true;
    } else {
        jc_make_spi(s);
    }
    qemu_register_reset(jc_reset, s);
    return chr;
}

static void jc_get_u16(Object *obj, Visitor *v, const char *name,
                       void *opaque, Error **errp)
{
    visit_type_uint16(v, name, opaque, errp);
}

static void jc_set_stick(Object *obj, Visitor *v, const char *name,
                         void *opaque, Error **errp)
{
    uint16_t value;

    if (!visit_type_uint16(v, name, &value, errp)) {
        return;
    }
    if (value > 0xFFF) {
        error_setg(errp, "%s must be at most 4095", name);
        return;
    }
    *(uint16_t *)opaque = value;
}

static void jc_get_motion(Object *obj, Visitor *v, const char *name,
                          void *opaque, Error **errp)
{
    NxJoyconState *s = CHARDEV_NX_JOYCON(obj);
    g_autoptr(int16List) list = NULL;

    for (int i = ARRAY_SIZE(s->motion) - 1; i >= 0; i--) {
        QAPI_LIST_PREPEND(list, s->motion[i]);
    }
    visit_type_int16List(v, name, &list, errp);
}

static void jc_set_motion(Object *obj, Visitor *v, const char *name,
                          void *opaque, Error **errp)
{
    NxJoyconState *s = CHARDEV_NX_JOYCON(obj);
    g_autoptr(int16List) list = NULL;
    int16_t motion[ARRAY_SIZE(s->motion)];
    size_t n = 0;

    if (!visit_type_int16List(v, name, &list, errp)) {
        return;
    }
    for (int16List *e = list; e; e = e->next, n++) {
        if (n < ARRAY_SIZE(motion)) {
            motion[n] = e->value;
        }
    }
    if (n != ARRAY_SIZE(motion)) {
        error_setg(errp, "%s must have %zu values", name, ARRAY_SIZE(motion));
        return;
    }
    memcpy(s->motion, motion, sizeof(motion));
}

static void jc_get_rumble(Object *obj, Visitor *v, const char *name,
                          void *opaque, Error **errp)
{
    NxJoyconState *s = CHARDEV_NX_JOYCON(obj);
    g_autoptr(uint32List) list = NULL;

    for (uint32_t i = 1; i <= MIN(s->rumble_count, RUMBLE_SAMPLES); i++) {
        QAPI_LIST_PREPEND(list, s->rumble[(s->rumble_count - i) % RUMBLE_SAMPLES]);
    }
    QAPI_LIST_PREPEND(list, s->rumble_count);
    visit_type_uint32List(v, name, &list, errp);
}

/* A part of the SPI flash, @opaque being its address. */
static void jc_get_spi_data(Object *obj, Visitor *v, const char *name,
                            void *opaque, Error **errp)
{
    const uint8_t *data = &CHARDEV_NX_JOYCON(obj)->spi[(uintptr_t)opaque];
    g_autoptr(uint8List) list = NULL;

    for (int i = SPI_DATA_SIZE - 1; i >= 0; i--) {
        QAPI_LIST_PREPEND(list, data[i]);
    }
    visit_type_uint8List(v, name, &list, errp);
}

static void jc_set_spi_data(Object *obj, Visitor *v, const char *name,
                            void *opaque, Error **errp)
{
    g_autoptr(uint8List) list = NULL;
    uint8_t data[SPI_DATA_SIZE];
    size_t n = 0;

    if (!visit_type_uint8List(v, name, &list, errp)) {
        return;
    }
    for (uint8List *e = list; e; e = e->next, n++) {
        if (n < sizeof(data)) {
            data[n] = e->value;
        }
    }
    if (n != sizeof(data)) {
        error_setg(errp, "%s must have %zu values", name, sizeof(data));
        return;
    }
    memcpy(&CHARDEV_NX_JOYCON(obj)->spi[(uintptr_t)opaque], data, sizeof(data));
}

static bool jc_get_spi_from_file(Object *obj, Error **errp)
{
    return CHARDEV_NX_JOYCON(obj)->spi_from_file;
}

static bool jc_get_attached(Object *obj, Error **errp)
{
    return CHARDEV_NX_JOYCON(obj)->attached;
}

static void jc_set_attached(Object *obj, bool value, Error **errp)
{
    NxJoyconState *s = CHARDEV_NX_JOYCON(obj);

    s->attached = value;
    s->rx_len = 0;
    if (!value) {
        g_byte_array_set_size(s->tx, 0);
        timer_del(s->reply_timer);
        jc_rumble_stop(s);
    }
    jc_update_detect(s);
}

static bool jc_get_trace(Object *obj, Error **errp)
{
    return CHARDEV_NX_JOYCON(obj)->trace;
}

static void jc_set_trace(Object *obj, bool value, Error **errp)
{
    CHARDEV_NX_JOYCON(obj)->trace = value;
}

static char *jc_get_side(Object *obj, Error **errp)
{
    return g_strdup(CHARDEV_NX_JOYCON(obj)->right ? "right" : "left");
}

static void jc_init(Object *obj)
{
    NxJoyconState *s = CHARDEV_NX_JOYCON(obj);

    s->attached = true;
    s->battery = 4;
    s->stick_x = s->stick_y = STICK_CENTER;
    s->spi = g_malloc(JC_SPI_SIZE);
    s->tx = g_byte_array_new();
    s->reply_delay_us = 1000;
    s->reply_timer = timer_new_us(QEMU_CLOCK_VIRTUAL, jc_reply_due, s);

    object_property_add_bool(obj, "attached", jc_get_attached, jc_set_attached);
    object_property_add_bool(obj, "trace", jc_get_trace, jc_set_trace);
    object_property_add_str(obj, "side", jc_get_side, NULL);
    object_property_add_uint32_ptr(obj, "buttons", &s->buttons,
                                   OBJ_PROP_FLAG_READWRITE);
    object_property_add_uint8_ptr(obj, "battery", &s->battery,
                                  OBJ_PROP_FLAG_READWRITE);
    object_property_add_uint32_ptr(obj, "reply-delay-us", &s->reply_delay_us,
                                   OBJ_PROP_FLAG_READWRITE);
    object_property_add(obj, "stick-x", "uint16", jc_get_u16, jc_set_stick,
                        NULL, &s->stick_x);
    object_property_add(obj, "stick-y", "uint16", jc_get_u16, jc_set_stick,
                        NULL, &s->stick_y);
    object_property_add_bool(obj, "spi-from-file", jc_get_spi_from_file, NULL);
    object_property_add(obj, "factory-data", "uint8List", jc_get_spi_data,
                        jc_set_spi_data, NULL, (void *)(uintptr_t)SPI_FACTORY_DATA);
    object_property_set_description(obj, "factory-data",
        "serial number, colors and calibration; the console reads them when attached");
    object_property_add(obj, "user-data", "uint8List", jc_get_spi_data,
                        jc_set_spi_data, NULL, (void *)(uintptr_t)SPI_USER_DATA);
    object_property_set_description(obj, "user-data", "the user's calibration");
    object_property_add(obj, "motion", "int16List", jc_get_motion, jc_set_motion,
                        NULL, NULL);
    object_property_add(obj, "rumble", "uint32List", jc_get_rumble, NULL, NULL, NULL);
    object_property_set_description(obj, "rumble",
        "the number of rumble samples so far, then the last of them");
}

static void jc_finalize(Object *obj)
{
    NxJoyconState *s = CHARDEV_NX_JOYCON(obj);

    qemu_unregister_reset(jc_reset, s);
    timer_free(s->reply_timer);
    g_free(s->spi);
    g_byte_array_free(s->tx, true);
}

static void jc_class_init(ObjectClass *oc, void *data)
{
    ChardevClass *cc = CHARDEV_CLASS(oc);

    cc->chr_write = jc_chr_write;
    cc->chr_accept_input = jc_chr_accept_input;
}

static const TypeInfo jc_info = {
    .name = TYPE_CHARDEV_NX_JOYCON,
    .parent = TYPE_CHARDEV,
    .instance_size = sizeof(NxJoyconState),
    .instance_init = jc_init,
    .instance_finalize = jc_finalize,
    .class_init = jc_class_init,
};

static void jc_register_types(void)
{
    type_register_static(&jc_info);
}

type_init(jc_register_types)
