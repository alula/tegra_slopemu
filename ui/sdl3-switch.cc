/*
 * QEMU SDL3 display: Nintendo Switch (tegrax1) controls.
 *
 * Everything goes through QMP (qom-get/qom-set on the machine's devices),
 * so this only depends on their QOM paths and properties.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or later.
 * See the COPYING file in the top-level directory.
 */

#include "sdl3-switch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#define IMGUI_DEFINE_MATH_OPERATORS
#include "imgui.h"
#include "imgui_internal.h"
#include "sdl3-qmp.h"

namespace {

const char *const kButtonsPath = "/machine/buttons";

bool show_buttons;
bool show_joycons;
int machine_is_switch = -1; /* unknown */

bool is_switch()
{
    if (machine_is_switch < 0) {
        machine_is_switch = sdl3::qom_get(kButtonsPath, "power", nullptr);
    }
    return machine_is_switch;
}

/*
 * A console button: pressed while the mouse holds it; a shift-click latches
 * it down until the next click.
 */
struct Button {
    const char *label;
    const char *property;
    bool latched;
    bool sent;

    void draw(const ImVec2 &size)
    {
        bool was_latched = latched;
        if (was_latched) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
        }
        if (ImGui::Button(label, size)) {
            latched = ImGui::GetIO().KeyShift ? !latched : false;
        }
        bool pressed = latched || ImGui::IsItemActive();
        if (was_latched) {
            ImGui::PopStyleColor();
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Shift-click to hold");
        }
        if (pressed != sent) {
            sdl3::qom_set(kButtonsPath, property, pressed ? "true" : "false");
            sent = pressed;
        }
    }
};

Button buttons[] = {
    { "Power", "power", false, false },
    { "Vol +", "vol-up", false, false },
    { "Vol -", "vol-down", false, false },
};

void buttons_window()
{
    if (!show_buttons) {
        return;
    }
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetWorkCenter(), ImGuiCond_FirstUseEver,
                            ImVec2(0.5f, 0.5f));
    if (ImGui::Begin("Console buttons", &show_buttons,
                     ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoCollapse)) {
        ImVec2 size(ImGui::GetFontSize() * 5, 0);
        for (size_t i = 0; i < sizeof(buttons) / sizeof(buttons[0]); i++) {
            if (i) {
                ImGui::SameLine();
            }
            buttons[i].draw(size);
        }
    }
    ImGui::End();
}

/* Joy-Con buttons: bits of the "buttons" property (right | shared << 8 | left << 16). */
struct JoyconButton {
    const char *label;
    int bit;
    /* Of a host controller, by position: its lower face button is B, whatever it says. */
    SDL_GamepadButton pad;
};

const JoyconButton kLeftButtons[] = {
    { "ZL", 23, SDL_GAMEPAD_BUTTON_INVALID }, /* an axis */
    { "L", 22, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER },
    { "-", 8, SDL_GAMEPAD_BUTTON_BACK },
    { "Up", 17, SDL_GAMEPAD_BUTTON_DPAD_UP },
    { "Left", 19, SDL_GAMEPAD_BUTTON_DPAD_LEFT },
    { "Right", 18, SDL_GAMEPAD_BUTTON_DPAD_RIGHT },
    { "Down", 16, SDL_GAMEPAD_BUTTON_DPAD_DOWN },
    { "L3", 11, SDL_GAMEPAD_BUTTON_LEFT_STICK },
    { "Capture", 13, SDL_GAMEPAD_BUTTON_MISC1 },
    { "SL", 21, SDL_GAMEPAD_BUTTON_LEFT_PADDLE1 },
    { "SR", 20, SDL_GAMEPAD_BUTTON_LEFT_PADDLE2 },
};

const JoyconButton kRightButtons[] = {
    { "ZR", 7, SDL_GAMEPAD_BUTTON_INVALID },
    { "R", 6, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER },
    { "+", 9, SDL_GAMEPAD_BUTTON_START },
    { "X", 1, SDL_GAMEPAD_BUTTON_NORTH },
    { "Y", 0, SDL_GAMEPAD_BUTTON_WEST },
    { "A", 3, SDL_GAMEPAD_BUTTON_EAST },
    { "B", 2, SDL_GAMEPAD_BUTTON_SOUTH },
    { "R3", 10, SDL_GAMEPAD_BUTTON_RIGHT_STICK },
    { "Home", 12, SDL_GAMEPAD_BUTTON_GUIDE },
    { "SL", 5, SDL_GAMEPAD_BUTTON_RIGHT_PADDLE2 },
    { "SR", 4, SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1 },
};

struct Joycon {
    const char *title;
    const char *path;
    const JoyconButton *buttons;
    size_t num_buttons;
    int trigger; /* the bit of ZL or ZR */
    SDL_GamepadAxis trigger_axis, x_axis, y_axis;

    /* From the window: */
    uint32_t held, latched;
    ImVec2 stick; /* -1..1, up and right positive */
    /* From the host's controllers: */
    uint32_t pad_buttons;
    uint32_t pad_tapped; /* pressed since the last frame, maybe released again */
    ImVec2 pad_stick;

    uint32_t sent;
    int sent_x, sent_y;
    std::string sent_motion;
    uint32_t rumble_count; /* of the samples already taken */
    bool rumble_known;
};

/* The stick's 12-bit range, as of the synthesized calibration. */
const int kStickCenter = 0x800;
const int kStickTravel = 0x600;

Joycon joycons[] = {
    { "Left Joy-Con", "/chardevs/joycon-left", kLeftButtons,
      sizeof(kLeftButtons) / sizeof(kLeftButtons[0]), 23, SDL_GAMEPAD_AXIS_LEFT_TRIGGER,
      SDL_GAMEPAD_AXIS_LEFTX, SDL_GAMEPAD_AXIS_LEFTY, 0, 0, ImVec2(0, 0), 0, 0, ImVec2(0, 0),
      0, kStickCenter, kStickCenter, "", 0, false },
    { "Right Joy-Con", "/chardevs/joycon-right", kRightButtons,
      sizeof(kRightButtons) / sizeof(kRightButtons[0]), 7, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER,
      SDL_GAMEPAD_AXIS_RIGHTX, SDL_GAMEPAD_AXIS_RIGHTY, 0, 0, ImVec2(0, 0), 0, 0, ImVec2(0, 0),
      0, kStickCenter, kStickCenter, "", 0, false },
};

/*
 * One sample for the actuators of a Joy-Con, as they take it: a 7-bit
 * amplitude and frequency for the low and the high band.
 */
const uint32_t kRumbleNone = 0x40400100;

/* A band's amplitude, 0..1. */
float rumble_amplitude(uint32_t sample, bool high)
{
    int code = (sample >> (high ? 9 : 23)) & 0x7F;
    if (!code) {
        return 0;
    }
    float octaves = code < 16 ? code / 4.0f - 7.75f :
                    code < 32 ? code / 16.0f - 4.9375f :
                                (code - 127) / 32.0f;
    return std::exp2(octaves);
}

float rumble_strength(uint32_t sample)
{
    return std::max(rumble_amplitude(sample, false), rumble_amplitude(sample, true));
}

struct SensorSum {
    float sum[3];
    int n;
};

/* Parts of a real Joy-Con's SPI flash, for the guest to see its colors and calibration. */
struct SpiPart {
    const char *property;
    Uint32 address;
};

const SpiPart kSpiParts[] = { { "factory-data", 0x6000 }, { "user-data", 0x8000 } };
const Uint32 kSpiPartSize = 0x100;
const Uint32 kSpiSize = kSpiPartSize * 2;
const Uint8 kSpiReadCommand = 0x10; /* never a write or an erase */
const Uint32 kSpiReadSize = 0x10;

struct SpiReader {
    SDL_hid_device *dev; /* SDL does not pass on the replies, so listen in; NULL if idle */
    Uint8 data[kSpiSize];
    Uint32 done;
    int tries;
    Uint64 time;
};

/* A controller of the host. */
struct Pad {
    SDL_Gamepad *gamepad;
    bool side[2];              /* the Joy-Cons it stands for */
    bool hd_rumble;            /* takes the Joy-Con's own rumble data */
    bool has_motion;
    bool present;              /* false while it is out of its charging grip */
    SensorSum accel, gyro;     /* since the last frame */
    float motion[6];           /* m/s^2, rad/s, in SDL's axes */
    uint32_t rumble[2];        /* the strongest since the last one sent */
    uint32_t rumble_last[2];
    bool rumble_new[2];
    SpiReader spi;
    Uint64 reattach_time;      /* of the guest's Joy-Con, 0 if none is due */
    bool rumbling;
    Uint64 rumble_time;
};

std::vector<Pad> pads;

std::vector<Pad>::iterator pad_find(SDL_JoystickID id)
{
    return std::find_if(pads.begin(), pads.end(), [id](const Pad &pad) {
        return SDL_GetGamepadID(pad.gamepad) == id;
    });
}

void pads_init()
{
    static bool done;

    if (done) {
        return;
    }
    done = true;
    /*
     * A single Joy-Con is its side of the console, not a small controller
     * held sideways, and SDL has no HD rumble for a pair it combined.
     */
    SDL_SetHint(SDL_HINT_JOYSTICK_HIDAPI_VERTICAL_JOY_CONS, "1");
    SDL_SetHint(SDL_HINT_JOYSTICK_HIDAPI_COMBINE_JOY_CONS, "0");
    if (!SDL_InitSubSystem(SDL_INIT_GAMEPAD)) {
        SDL_Log("sdl3: no controllers: %s", SDL_GetError());
    }
}

Joycon &pad_joycon(const Pad &pad)
{
    return joycons[pad.side[0] ? 0 : 1];
}

bool qom_bool(const char *path, const char *property)
{
    sdl3::Json v;
    return sdl3::qom_get(path, property, &v) && v.type == sdl3::Json::Bool && v.boolean;
}

void spi_start(Pad &pad)
{
    const char *path = SDL_GetGamepadPath(pad.gamepad);
    if (pad.side[0] == pad.side[1] || pad.spi.dev || !path ||
        qom_bool(pad_joycon(pad).path, "spi-from-file")) {
        return;
    }
    pad.spi = {};
    pad.spi.dev = SDL_hid_open_path(path);
    if (pad.spi.dev) {
        SDL_hid_set_nonblocking(pad.spi.dev, 1);
    }
}

void spi_stop(Pad &pad)
{
    if (pad.spi.dev) {
        SDL_hid_close(pad.spi.dev);
        pad.spi.dev = nullptr;
    }
}

/* Hand the data to the guest's Joy-Con; true if it is not what that had. */
bool spi_apply(const Pad &pad)
{
    bool changed = false;
    for (int part = 0; part < 2; part++) {
        std::string json;
        for (Uint32 i = 0; i < kSpiPartSize; i++) {
            json += (i ? ", " : "[") + std::to_string(pad.spi.data[part * kSpiPartSize + i]);
        }
        json += "]";
        const char *path = pad_joycon(pad).path;
        sdl3::Json old;
        if (!sdl3::qom_get(path, kSpiParts[part].property, &old) || old.dump() != json) {
            sdl3::qom_set(path, kSpiParts[part].property, json);
            changed = true;
        }
    }
    return changed;
}

void spi_poll(Pad &pad, bool attached)
{
    SpiReader &spi = pad.spi;
    if (pad.reattach_time && SDL_GetTicks() >= pad.reattach_time) {
        pad.reattach_time = 0;
        sdl3::qom_set(pad_joycon(pad).path, "attached", "true");
    }
    if (!spi.dev) {
        return;
    }

    bool next = spi.time == 0;
    Uint8 r[64];
    int n;
    Uint32 address = kSpiParts[spi.done / kSpiPartSize].address + spi.done % kSpiPartSize;
    while ((n = SDL_hid_read(spi.dev, r, sizeof(r))) > 0) {
        /* An acknowledged read, with its address and size before the data. */
        if (n < 20 + (int)kSpiReadSize || r[0] != 0x21 || r[13] != 0x90 ||
            r[14] != kSpiReadCommand || r[19] != kSpiReadSize ||
            (r[15] | r[16] << 8 | r[17] << 16 | (Uint32)r[18] << 24) != address) {
            continue;
        }
        std::copy(r + 20, r + 20 + kSpiReadSize, spi.data + spi.done);
        spi.done += kSpiReadSize;
        spi.tries = 0;
        if (spi.done == kSpiSize) {
            spi_stop(pad);
            /* The console only looks when a Joy-Con is slid in, so do that again. */
            if (spi_apply(pad) && attached && qom_bool(pad_joycon(pad).path, "attached")) {
                sdl3::qom_set(pad_joycon(pad).path, "attached", "false");
                pad.reattach_time = SDL_GetTicks() + 500;
            }
            return;
        }
        address = kSpiParts[spi.done / kSpiPartSize].address + spi.done % kSpiPartSize;
        next = true;
    }
    if (!next && SDL_GetTicks() - spi.time < 150) {
        return;
    }
    if (n < 0 || ++spi.tries > 20) {
        SDL_Log("sdl3: cannot read the SPI flash of a Joy-Con");
        spi_stop(pad);
        return;
    }
    const Uint8 command[] = { kSpiReadCommand, (Uint8)address, (Uint8)(address >> 8),
                              (Uint8)(address >> 16), (Uint8)(address >> 24), kSpiReadSize };
    SDL_SendGamepadEffect(pad.gamepad, command, sizeof(command));
    spi.time = SDL_GetTicks();
}

void pad_open(SDL_JoystickID id, bool in_grip)
{
    Pad pad = {};
    pad.gamepad = SDL_OpenGamepad(id);
    if (!pad.gamepad) {
        SDL_Log("sdl3: cannot open a controller: %s", SDL_GetError());
        return;
    }
    SDL_GamepadType type = SDL_GetGamepadType(pad.gamepad);
    pad.side[0] = type != SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_RIGHT;
    pad.side[1] = type != SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_LEFT;
    pad.hd_rumble = type == SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_PRO || !pad.side[0] || !pad.side[1];
    pad.has_motion = SDL_SetGamepadSensorEnabled(pad.gamepad, SDL_SENSOR_ACCEL, true) &&
                     SDL_SetGamepadSensorEnabled(pad.gamepad, SDL_SENSOR_GYRO, true);
    pad.present = !in_grip; /* or else grip_poll() tells */
    pad.motion[1] = SDL_STANDARD_GRAVITY;
    for (int side = 0; side < 2; side++) {
        pad.rumble[side] = pad.rumble_last[side] = kRumbleNone;
    }
    spi_start(pad);
    pads.push_back(pad);
}

void pad_sensor(const SDL_GamepadSensorEvent &ev)
{
    auto pad = pad_find(ev.which);
    if (pad == pads.end() || (ev.sensor != SDL_SENSOR_ACCEL && ev.sensor != SDL_SENSOR_GYRO)) {
        return;
    }
    SensorSum &sensor = ev.sensor == SDL_SENSOR_ACCEL ? pad->accel : pad->gyro;
    for (int i = 0; i < 3; i++) {
        sensor.sum[i] += ev.data[i];
    }
    sensor.n++;
}

/*
 * A slot of a Joy-Con charging grip. The grip is there, as two controllers,
 * whatever is in it, and only says so when asked. SDL does not ask again once
 * it has opened a controller (and takes seconds to give up on an empty slot):
 * it keeps one that is taken out, with the last buttons held, and one put back
 * needs its USB link set up again.
 */
struct GripSlot {
    SDL_JoystickID id;
    SDL_hid_device *dev;
    int step; /* the commands of kGripSetup sent, 0 while asking */
    Uint64 time;
    Uint64 input_time; /* of the last input report */
    bool taken_out; /* and so is the guest's */
    bool put_back;  /* but not the guest's before the SPI flash is read */
};

std::vector<GripSlot> grip_slots;

const Uint16 kVendorNintendo = 0x057E;
const Uint16 kProductChargingGrip = 0x200E;

const Uint8 kGripStatus = 0x01;
/* Handshake, 3 Mbaud, handshake, and stay on USB; all but the last are answered. */
const Uint8 kGripSetup[] = { 0x02, 0x03, 0x02, 0x04 };
const int kGripSetupSteps = sizeof(kGripSetup);

void grip_command(GripSlot &slot, Uint8 command)
{
    Uint8 report[64] = { 0x80, command };
    SDL_hid_write(slot.dev, report, sizeof(report));
    slot.time = SDL_GetTicks();
}

void grip_setup_next(GripSlot &slot, Pad &pad)
{
    grip_command(slot, kGripSetup[slot.step++]);
    if (slot.step == kGripSetupSteps) {
        /* It may have been reset: turn on motion, rumble and its player light again. */
        const Uint8 enable_rumble[] = { 0x48, 0x01 };
        for (bool enabled : { false, true }) {
            SDL_SetGamepadSensorEnabled(pad.gamepad, SDL_SENSOR_ACCEL, enabled);
            SDL_SetGamepadSensorEnabled(pad.gamepad, SDL_SENSOR_GYRO, enabled);
        }
        SDL_SendGamepadEffect(pad.gamepad, enable_rumble, sizeof(enable_rumble));
        SDL_SetGamepadPlayerIndex(pad.gamepad, SDL_GetGamepadPlayerIndex(pad.gamepad));
    }
}

/* The guest's Joy-Con slides out of its rail, or into it, with the real one. */
void grip_slide(GripSlot &slot, Pad &pad, bool out)
{
    slot.put_back = false;
    if (slot.taken_out != out) {
        slot.taken_out = out;
        pad.reattach_time = 0;
        sdl3::qom_set(pad_joycon(pad).path, "attached", out ? "false" : "true");
    }
}

/* The answer to what is in the slot: status 0 and its type, or 3 for nothing. */
void grip_status(GripSlot &slot, bool occupied)
{
    auto pad = pad_find(slot.id);
    if (pad == pads.end()) {
        if (occupied) {
            pad_open(slot.id, true);
            slot.input_time = SDL_GetTicks();
        }
    } else if (!occupied) {
        spi_stop(*pad);
        grip_slide(slot, *pad, true);
    } else if (slot.taken_out || SDL_GetTicks() - slot.input_time > 2000) {
        /* Setting up one slot also silences the other for a while, so be patient. */
        grip_setup_next(slot, *pad);
    }
}

void grip_poll(GripSlot &slot)
{
    /* The reports themselves, as SDL drops its events while the window has no focus. */
    Uint8 r[64];
    while (SDL_hid_read(slot.dev, r, sizeof(r)) > 0) {
        if (r[0] != 0x81) {
            slot.input_time = SDL_GetTicks();
        } else if (slot.step == 0) {
            if (r[1] == kGripStatus) {
                grip_status(slot, r[2] == 0 && r[3] != 0);
            }
        } else if (slot.step < kGripSetupSteps && r[1] == kGripSetup[slot.step - 1]) {
            auto pad = pad_find(slot.id);
            if (pad != pads.end()) {
                grip_setup_next(slot, *pad);
            }
        }
    }

    auto pad = pad_find(slot.id);
    bool setting_up = slot.step > 0 && slot.step < kGripSetupSteps;
    if (pad != pads.end()) {
        bool sending = SDL_GetTicks() - slot.input_time < 300 && !setting_up;
        if (sending) {
            slot.step = 0;
            if (slot.taken_out && !slot.put_back) {
                slot.put_back = true;
                spi_start(*pad); /* it may be another one */
            }
            if (!pad->spi.dev) {
                grip_slide(slot, *pad, false);
            }
        }
        pad->present = sending && !slot.taken_out;
        if (sending) {
            return;
        }
    }

    if (SDL_GetTicks() - slot.time < (slot.step ? 1000 : 250)) {
        return;
    }
    if (slot.step == 3 && pad != pads.end()) {
        grip_setup_next(slot, *pad); /* right Joy-Cons may not answer this one */
    } else {
        slot.step = 0;
        grip_command(slot, kGripStatus);
    }
}

void pad_added(SDL_JoystickID id)
{
    if (pad_find(id) != pads.end()) {
        return;
    }
    if (SDL_GetGamepadVendorForID(id) == kVendorNintendo) {
        /* SDL gives the product of the Joy-Con in it, so ask the device. */
        const char *path = SDL_GetGamepadPathForID(id);
        SDL_hid_device *dev = path ? SDL_hid_open_path(path) : nullptr;
        SDL_hid_device_info *info = dev ? SDL_hid_get_device_info(dev) : nullptr;
        if (info && info->product_id == kProductChargingGrip) {
            SDL_hid_set_nonblocking(dev, 1);
            grip_slots.push_back({ id, dev, 0, 0, 0, false, false });
            return;
        }
        if (dev) {
            SDL_hid_close(dev);
        }
    }
    pad_open(id, false);
}

void pad_removed(SDL_JoystickID id)
{
    auto pad = pad_find(id);
    for (auto slot = grip_slots.begin(); slot != grip_slots.end(); ++slot) {
        if (slot->id == id) {
            /* Nothing is left to slide it back in with. */
            if (pad != pads.end()) {
                grip_slide(*slot, *pad, false);
            }
            SDL_hid_close(slot->dev);
            grip_slots.erase(slot);
            break;
        }
    }
    if (pad != pads.end()) {
        spi_stop(*pad);
        if (pad->reattach_time) {
            sdl3::qom_set(pad_joycon(*pad).path, "attached", "true");
        }
        SDL_CloseGamepad(pad->gamepad);
        pads.erase(pad);
    }
}

/* The mean over the frame, so that what the guest integrates adds up. */
void sensor_mean(SensorSum &sensor, float *mean)
{
    if (sensor.n) {
        for (int i = 0; i < 3; i++) {
            mean[i] = sensor.sum[i] / sensor.n;
        }
    }
    sensor = {};
}

/* All controllers together act as the pair of Joy-Cons. */
void pads_poll()
{
    for (GripSlot &slot : grip_slots) {
        grip_poll(slot);
    }
    for (Pad &pad : pads) {
        bool taken_out = std::any_of(grip_slots.begin(), grip_slots.end(), [&](const GripSlot &s) {
            return s.id == SDL_GetGamepadID(pad.gamepad) && s.taken_out;
        });
        spi_poll(pad, !taken_out);
    }
    for (Pad &pad : pads) {
        sensor_mean(pad.accel, pad.motion);
        sensor_mean(pad.gyro, pad.motion + 3);
    }
    for (Joycon &jc : joycons) {
        jc.pad_buttons = jc.pad_tapped;
        jc.pad_tapped = 0;
        jc.pad_stick = ImVec2(0, 0);
        for (const Pad &pad : pads) {
            if (!pad.present) {
                continue;
            }
            for (size_t i = 0; i < jc.num_buttons; i++) {
                if (SDL_GetGamepadButton(pad.gamepad, jc.buttons[i].pad)) {
                    jc.pad_buttons |= 1u << jc.buttons[i].bit;
                }
            }
            if (SDL_GetGamepadAxis(pad.gamepad, jc.trigger_axis) > SDL_JOYSTICK_AXIS_MAX / 4) {
                jc.pad_buttons |= 1u << jc.trigger;
            }
            /* The one pushed furthest; the guest has a dead zone. */
            ImVec2 stick(
                (float)SDL_GetGamepadAxis(pad.gamepad, jc.x_axis) / SDL_JOYSTICK_AXIS_MAX,
                (float)-SDL_GetGamepadAxis(pad.gamepad, jc.y_axis) / SDL_JOYSTICK_AXIS_MAX);
            if (ImLengthSqr(stick) > ImLengthSqr(jc.pad_stick)) {
                jc.pad_stick = stick;
            }
        }
    }
}

/* The motion of the controller connected last, or that of a Joy-Con at rest. */
void joycon_send_motion(Joycon &jc)
{
    int side = &jc - joycons;
    float motion[6] = { 0, SDL_STANDARD_GRAVITY, 0, 0, 0, 0 };
    for (const Pad &pad : pads) {
        if (pad.has_motion && pad.side[side] && pad.present) {
            std::copy(pad.motion, pad.motion + 6, motion);
        }
    }

    /*
     * SDL has X to the right, Y up and Z towards the player. A Joy-Con's X
     * is where the stick points up to and, on the left one, Y is to the left
     * and Z up; the right one's IMU is turned around X.
     */
    float flip = side ? -1 : 1;
    std::string json;
    for (int i = 0; i < 6; i += 3) {
        const float *v = motion + i;
        float unit = i ? 180 / SDL_PI_F * 0x3BE7 / 936 : 4096 / SDL_STANDARD_GRAVITY;
        for (float axis : { -v[2], -v[0] * flip, v[1] * flip }) {
            json += json.empty() ? "[" : ",";
            json += std::to_string((int)std::lround(ImClamp(axis * unit, -32768.0f, 32767.0f)));
        }
    }
    json += "]";
    if (json != jc.sent_motion) {
        sdl3::qom_set(jc.path, "motion", json);
        jc.sent_motion = json;
    }
}

/* Take what the guest played since the last frame. */
void joycon_take_rumble(Joycon &jc)
{
    int side = &jc - joycons;
    sdl3::Json v;
    if (!sdl3::qom_get(jc.path, "rumble", &v) || v.items.empty()) {
        return;
    }
    uint32_t count = std::strtoul(v.items[0].text.c_str(), nullptr, 10);
    uint32_t fresh = std::min<uint32_t>(count - jc.rumble_count, v.items.size() - 1);
    if (jc.rumble_known) {
        for (size_t i = v.items.size() - fresh; i < v.items.size(); i++) {
            uint32_t sample = std::strtoul(v.items[i].text.c_str(), nullptr, 10);
            for (Pad &pad : pads) {
                if (!pad.side[side]) {
                    continue;
                }
                if (!pad.rumble_new[side] ||
                    rumble_strength(sample) >= rumble_strength(pad.rumble[side])) {
                    pad.rumble[side] = sample;
                }
                pad.rumble_last[side] = sample;
                pad.rumble_new[side] = true;
            }
        }
    }
    jc.rumble_count = count;
    jc.rumble_known = true;
}

void pad_send_rumble(Pad &pad)
{
    /* As often as the console does, but more would drop a Bluetooth link (says SDL). */
    bool wired = SDL_GetGamepadConnectionState(pad.gamepad) == SDL_JOYSTICK_CONNECTION_WIRED;
    Uint64 now = SDL_GetTicks();
    if ((!pad.rumble_new[0] && !pad.rumble_new[1]) || now - pad.rumble_time < (wired ? 15 : 30)) {
        return;
    }

    uint32_t rumble[2];
    for (int side = 0; side < 2; side++) {
        rumble[side] = pad.rumble[side];
        /* After a peak, what it has come down to since is still to be sent. */
        pad.rumble_new[side] = pad.rumble_last[side] != rumble[side];
        pad.rumble[side] = pad.rumble_last[side];
    }

    bool rumbling = rumble_strength(rumble[0]) > 0 || rumble_strength(rumble[1]) > 0;
    if (!rumbling && !pad.rumbling) {
        return;
    }
    pad.rumbling = rumbling;
    pad.rumble_time = now;

    if (pad.hd_rumble) {
        Uint8 report[10] = { 0x10 };
        for (int i = 0; i < 8; i++) {
            report[2 + i] = rumble[i / 4] >> i % 4 * 8;
        }
        if (SDL_SendGamepadEffect(pad.gamepad, report, sizeof(report))) {
            return;
        }
        pad.hd_rumble = false; /* not with this driver */
    }
    float low = std::max(rumble_amplitude(rumble[0], false), rumble_amplitude(rumble[1], false));
    float high = std::max(rumble_amplitude(rumble[0], true), rumble_amplitude(rumble[1], true));
    /* The guest repeats what it plays; stop if it does not. */
    SDL_RumbleGamepad(pad.gamepad, low * 0xFFFF, high * 0xFFFF, 250);
}

int stick_value(float v)
{
    return kStickCenter + (int)(ImClamp(v, -1.0f, 1.0f) * kStickTravel);
}

void joycon_send(Joycon &jc)
{
    uint32_t pressed = jc.held | jc.latched | jc.pad_buttons;
    if (pressed != jc.sent) {
        sdl3::qom_set(jc.path, "buttons", std::to_string(pressed));
        jc.sent = pressed;
    }

    const ImVec2 &stick = ImLengthSqr(jc.stick) > 0 ? jc.stick : jc.pad_stick;
    int x = stick_value(stick.x), y = stick_value(stick.y);
    if (x != jc.sent_x) {
        sdl3::qom_set(jc.path, "stick-x", std::to_string(x));
        jc.sent_x = x;
    }
    if (y != jc.sent_y) {
        sdl3::qom_set(jc.path, "stick-y", std::to_string(y));
        jc.sent_y = y;
    }
}

/* A square the stick can be dragged in; springs back when released. */
void stick_pad(Joycon &jc)
{
    float size = ImGui::GetFontSize() * 6;
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("stick", ImVec2(size, size));
    bool held = ImGui::IsItemActive();
    if (held) {
        ImVec2 m = ImGui::GetIO().MousePos;
        jc.stick.x = ImClamp((m.x - p0.x) / size * 2 - 1, -1.0f, 1.0f);
        jc.stick.y = ImClamp(1 - (m.y - p0.y) / size * 2, -1.0f, 1.0f);
    } else {
        jc.stick = ImVec2(0, 0);
    }

    ImDrawList *dl = ImGui::GetWindowDrawList();
    ImVec2 c(p0.x + size / 2, p0.y + size / 2);
    dl->AddRect(p0, ImVec2(p0.x + size, p0.y + size), ImGui::GetColorU32(ImGuiCol_Border));
    dl->AddCircleFilled(ImVec2(c.x + jc.stick.x * size / 2, c.y - jc.stick.y * size / 2),
                        size / 10, ImGui::GetColorU32(ImGuiCol_ButtonActive));
}

void joycon_panel(Joycon &jc)
{
    ImGui::PushID(jc.path);
    ImGui::BeginGroup();
    ImGui::TextUnformatted(jc.title);

    bool attached = qom_bool(jc.path, "attached");
    if (ImGui::Checkbox("Attached", &attached)) {
        sdl3::qom_set(jc.path, "attached", attached ? "true" : "false");
    }

    ImVec2 size(ImGui::GetFontSize() * 3.5f, 0);
    for (size_t i = 0; i < jc.num_buttons; i++) {
        const JoyconButton &b = jc.buttons[i];
        uint32_t bit = 1u << b.bit;
        bool latched = jc.latched & bit;
        if (i % 3) {
            ImGui::SameLine();
        }
        if (latched) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
        }
        if (ImGui::Button(b.label, size)) {
            jc.latched = ImGui::GetIO().KeyShift ? jc.latched ^ bit : jc.latched & ~bit;
        }
        if (ImGui::IsItemActive()) {
            jc.held |= bit;
        }
        if (latched) {
            ImGui::PopStyleColor();
        }
    }

    stick_pad(jc);
    ImGui::EndGroup();
    ImGui::PopID();
}

void joycons_window()
{
    for (Joycon &jc : joycons) {
        jc.held = 0;
        jc.stick = ImVec2(0, 0);
    }
    if (!show_joycons) {
        return;
    }
    if (ImGui::Begin("Joy-Con", &show_joycons,
                     ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoCollapse)) {
        joycon_panel(joycons[0]);
        ImGui::SameLine(0, ImGui::GetFontSize() * 2);
        joycon_panel(joycons[1]);
        ImGui::TextDisabled("Shift-click a button to hold it");
        for (const Pad &pad : pads) {
            const char *name = SDL_GetGamepadName(pad.gamepad);
            ImGui::Text("Controller: %s%s%s%s", name ? name : "unknown",
                        pad.has_motion ? ", motion" : "", pad.hd_rumble ? ", HD rumble" : "",
                        pad.present ? "" : " (not in the grip)");
        }
        if (pads.empty()) {
            ImGui::TextDisabled("No controller connected");
        }
    }
    ImGui::End();
}

} // namespace

void sdl3_switch_menu(void)
{
    if (!is_switch()) {
        return;
    }
    if (ImGui::BeginMenu("Switch")) {
        ImGui::MenuItem("Console buttons", nullptr, &show_buttons);
        ImGui::MenuItem("Joy-Con", nullptr, &show_joycons);
        ImGui::EndMenu();
    }
}

void sdl3_switch_windows(void)
{
    if (!is_switch()) {
        return;
    }
    buttons_window();
    joycons_window();

    pads_init();
    pads_poll();
    for (Joycon &jc : joycons) {
        joycon_send(jc);
        joycon_send_motion(jc);
        if (!pads.empty()) {
            joycon_take_rumble(jc);
        }
    }
    for (Pad &pad : pads) {
        pad_send_rumble(pad);
    }
}

void sdl3_switch_event(const SDL_Event *ev)
{
    switch (ev->type) {
    case SDL_EVENT_GAMEPAD_ADDED:
        pad_added(ev->gdevice.which);
        break;
    case SDL_EVENT_GAMEPAD_REMOVED:
        pad_removed(ev->gdevice.which);
        break;
    case SDL_EVENT_GAMEPAD_SENSOR_UPDATE:
        pad_sensor(ev->gsensor);
        break;
    case SDL_EVENT_GAMEPAD_BUTTON_DOWN: {
        auto pad = pad_find(ev->gbutton.which);
        if (pad == pads.end() || !pad->present) {
            break;
        }
        for (Joycon &jc : joycons) {
            for (size_t i = 0; i < jc.num_buttons; i++) {
                if (jc.buttons[i].pad == ev->gbutton.button) {
                    jc.pad_tapped |= 1u << jc.buttons[i].bit;
                }
            }
        }
        break;
    }
    default:
        break;
    }
}
