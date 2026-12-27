/*
 * Tegra X1 GM20B GPU core: MME (macro method expander) interpreter.
 *
 * Based on yuzu's video_core/macro/macro_interpreter.cpp
 * (Copyright 2020 yuzu Emulator Project, GPL-2.0-or-later).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <vector>

namespace tegra_gpu {

class Mme {
public:
    /* Instruction RAM, in words. */
    static constexpr uint32_t kCodeSize = 0x10000;
    /* Entries of the start address table, selected by the macro method. */
    static constexpr uint32_t kMacroCount = 0x80;

    using SendFn = std::function<void(uint32_t method, uint32_t value)>;
    using ReadFn = std::function<uint32_t(uint32_t method)>;
    using LogFn = std::function<void(const char *msg)>;

    Mme() : code_(kCodeSize) {}

    /* Upload, through the LOAD_MME_* methods. */
    void set_code_pointer(uint32_t ptr) { code_ptr_ = ptr; }
    void load_code(uint32_t word)
    {
        code_[code_ptr_++ % kCodeSize] = word;
        known_valid_ = 0;
    }
    void set_start_pointer(uint32_t ptr) { start_ptr_ = ptr; }
    void load_start(uint32_t addr)
    {
        starts_[start_ptr_++ % kMacroCount] = addr;
        known_valid_ = 0;
    }

    /*
     * Macros of the system's graphics driver, known by their code: those Ryujinx runs natively
     * (MacroHLETable, by an XXH3-128 hash of the same bytes), which the channel then runs without interpreting them.
     */
    enum class Known : uint8_t {
        none,
        update_cbuf,        /* UpdateUniformBufferState */
        update_cbuf_cbu,    /* UpdateUniformBufferStateCbu */
        update_cbuf_cbu_v2, /* UpdateUniformBufferStateCbuV2 */
        bind_program,       /* BindShaderProgram */
        blend_enables,      /* UpdateBlendState */
        color_masks,        /* UpdateColorMasks */
        draw_elements,      /* DrawElements */
        draw_arrays_inst,   /* DrawArraysInstanced */
        draw_elements_inst, /* DrawElementsInstanced */
        draw_elements_ind,  /* DrawElementsIndirect */
        draw_arrays_ind,    /* (not one of Ryujinx's) DrawArraysIndirect */
    };
    Known known(uint32_t index);

    /* (traces) Its code and start addresses. */
    void save(std::vector<uint8_t> &out) const;
    bool load(const uint8_t *&p, const uint8_t *end);

    /* Run macro @index with @params. Returns false on a malformed macro. */
    bool execute(uint32_t index, const std::vector<uint32_t> &params, const SendFn &send,
                 const ReadFn &read, const LogFn &log);

private:
    std::vector<uint32_t> code_;
    uint32_t code_ptr_ = 0;
    uint32_t start_ptr_ = 0;
    uint32_t starts_[kMacroCount] = {};
    /* known's answer for each macro, while its bit is set (cleared by any upload). */
    Known known_[kMacroCount] = {};
    __uint128_t known_valid_ = 0;
};

} // namespace tegra_gpu
