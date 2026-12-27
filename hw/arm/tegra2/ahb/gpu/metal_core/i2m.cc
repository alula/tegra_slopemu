/*
 * Tegra X1 GM20B GPU core: inline to memory transfers.
 *
 * Behaviour as in Ryujinx's Engine/InlineToMemory/InlineToMemoryClass.cs
 * (Copyright Ryujinx Team and Contributors, MIT).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "i2m.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "channel.h"
#include "engine.h"
#include "settings.h"
#include "surface.h"

namespace tegra_gpu {

namespace {

enum : uint32_t {
    kLineCount = 0x61,
    kOffsetOutUpper = 0x62,
    kOffsetOut = 0x63,
    kPitchOut = 0x64,
    kDstBlockSize = 0x65,
    kDstWidth = 0x66,
    kDstHeight = 0x67,
    kDstDepth = 0x68,
    kDstLayer = 0x69,
    kDstOriginX = 0x6a,
    kDstOriginY = 0x6b,
};

} // namespace

bool InlineToMemory::write(const Engine &engine, uint32_t method, uint32_t value)
{
    switch (method) {
    case kLaunchDma:
        launch(engine, value);
        return true;
    case kLoadInlineData:
        if (active_) {
            data_.push_back(value);
            if (data_.size() >= expected_words_) {
                finish();
            }
        }
        return true;
    default:
        return false;
    }
}

void InlineToMemory::launch(const Engine &engine, uint32_t value)
{
    linear_ = value & 1;
    line_length_ = engine.reg(kLineLengthIn);
    line_count_ = engine.reg(kLineCount);
    address_ = (uint64_t(engine.reg(kOffsetOutUpper) & 0xff) << 32) | engine.reg(kOffsetOut);
    pitch_ = engine.reg(kPitchOut);
    width_ = engine.reg(kDstWidth);
    height_ = engine.reg(kDstHeight);
    block_height_log2_ = (engine.reg(kDstBlockSize) >> 4) & 0xf;
    x_ = engine.reg(kDstOriginX) & 0xfffff;
    y_ = engine.reg(kDstOriginY) & 0xffff;
    if (!linear_ && (engine.reg(kDstLayer) || engine.reg(kDstBlockSize) & 0xf0f)) {
        channel_.log_unimp("i2m: block linear layer %u, block size 0x%x", engine.reg(kDstLayer),
                           engine.reg(kDstBlockSize));
    }

    /* Each line is pushed as whole words. */
    expected_words_ = size_t((line_length_ + 3) / 4) * line_count_;
    data_.clear();
    if (expected_words_ > kMaxSurfaceSize / 4) {
        channel_.log_unimp("i2m: %u lines of %u bytes", line_count_, line_length_);
        expected_words_ = 0;
    }
    data_.reserve(expected_words_);
    active_ = expected_words_ != 0;
    if (setting_on(SET_TARGET_LOG)) {
        std::fprintf(stderr, "target copy -> 0x%llx: inline data\n", (unsigned long long)address_);
    }
    channel_.trace("i2m: %s to 0x%llx, %u lines of %u bytes", linear_ ? "linear" : "block linear",
                   (unsigned long long)address_, line_count_, line_length_);
}

void InlineToMemory::finish()
{
    active_ = false;
    const uint8_t *src = reinterpret_cast<const uint8_t *>(data_.data());
    const uint32_t src_pitch = (line_length_ + 3) & ~3u;

    if (linear_ && line_count_ == 1) {
        channel_.mem_write(address_, src, line_length_);
        return;
    }

    Surface s;
    s.address = address_;
    s.bytes_per_pixel = 1;
    s.height = height_;
    if (linear_) {
        s.pitch_linear = true;
        s.pitch = pitch_;
        s.width = pitch_;
    } else {
        s.width = width_;
        s.block_height_log2 = block_height_log2_;
        if (x_ + line_length_ > width_) {
            channel_.log_unimp("i2m: block linear write past the surface width");
            return;
        }
    }

    SurfaceWindow window;
    if (!window.load(channel_.memory(), s, x_ + line_length_, y_, y_ + line_count_, false)) {
        channel_.log_unimp("i2m: cannot access destination at 0x%llx",
                           (unsigned long long)address_);
        return;
    }
    for (uint32_t line = 0; line < line_count_; line++) {
        const uint8_t *row = src + size_t(line) * src_pitch;
        for (uint32_t xb = 0; xb < line_length_;) {
            const uint32_t n = std::min(s.run_bytes(x_ + xb), line_length_ - xb);
            uint8_t *dst = window.at(x_ + xb, y_ + line);
            if (!dst) {
                break;
            }
            std::memcpy(dst, row + xb, n);
            xb += n;
        }
    }
    if (!window.store_rect(channel_.memory(), x_, x_ + line_length_, y_, y_ + line_count_)) {
        channel_.log_unimp("i2m: cannot write to 0x%llx", (unsigned long long)address_);
    }
}

} // namespace tegra_gpu
