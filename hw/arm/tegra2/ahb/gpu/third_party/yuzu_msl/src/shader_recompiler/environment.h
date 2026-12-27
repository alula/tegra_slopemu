// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <optional>

#include "common/common_types.h"
#include "shader_recompiler/program_header.h"
#include "shader_recompiler/shader_info.h"
#include "shader_recompiler/stage.h"

namespace Shader {

class Environment {
public:
    virtual ~Environment() = default;

    [[nodiscard]] virtual u64 ReadInstruction(u32 address) = 0;

    [[nodiscard]] virtual u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) = 0;

    /// (swvm) A texture handle: TakePart(cbuf[index][offset], part) |
    /// TakePart(cbuf[secondary_index][secondary_offset], secondary_part), so that an
    /// environment can tell handles, which the translation does not keep, from other values.
    [[nodiscard]] virtual u32 ReadTextureHandle(u32 index, u32 offset, u32 part,
                                                u32 secondary_index, u32 secondary_offset,
                                                u32 secondary_part) {
        return TakePart(ReadCbufValue(index, offset), part) |
               TakePart(ReadCbufValue(secondary_index, secondary_offset), secondary_part);
    }

    [[nodiscard]] virtual TextureType ReadTextureType(u32 raw_handle) = 0;

    [[nodiscard]] virtual bool IsTexturePixelFormatInteger(u32 raw_handle) = 0;

    /* (swvm) Whether its texels have no alpha; the samples of a pixel of it. */
    [[nodiscard]] virtual bool IsTextureWithoutAlpha(u32 raw_handle) {
        return false;
    }
    [[nodiscard]] virtual u32 ReadTextureSamples(u32 raw_handle) {
        return 1;
    }

    /* (swvm) Whether the texture's components are signed integers (SINT). */
    [[nodiscard]] virtual bool IsTexturePixelFormatSigned(u32 raw_handle) {
        return false;
    }

    /*
     * (swvm) The colour of the border of the texture's sampler, if it clamps to one the host's samplers have not:
     * the shader then adds it.
     */
    [[nodiscard]] virtual std::optional<std::array<f32, 4>> ReadTextureBorder(u32 raw_handle) {
        return std::nullopt;
    }

    /*
     * (swvm) Of a texture's sampler, if it clamps to a border (@depth: compares depth): the border (SamplerBorder).
     */
    [[nodiscard]] virtual std::optional<SamplerBorder> ReadSamplerBorder(u32 raw_handle, bool depth) {
        return std::nullopt;
    }

    /*
     * (swvm) Of a sampled texture the host decodes as sRGB: the components (bits 0-3) that come from its red, green
     * and blue; 0 if none (the shader then maps the host's decoding onto the console's). Of D24 depth the host keeps
     * as floats: 0x10, its fetches and gathers quantized to the console's 24 bits; 0x30, its samples too (texels).
     */
    [[nodiscard]] virtual u32 ReadTextureSrgb(u32 raw_handle) {
        return 0;
    }

    /*
     * (swvm) ReadTextureSrgb's bits that say what its components are (TextureComponent), as far as its header goes:
     * integers (0x80, signed with 0x100), stencil (STENCIL_TEXTURE, unsigned integers, with the float ones), or no texture the host can
     * have (NO_TEXTURE: what is bound then is of any); floats, if none.
     */
    static constexpr u32 STENCIL_TEXTURE = 0x800;
    static constexpr u32 NO_TEXTURE = 0x80000000;
    [[nodiscard]] virtual u32 ReadTextureHeaderBits(u32 raw_handle) {
        return 0;
    }

    /* (swvm) The lowest and highest level of a texture's sampler (4.8 fixed point, the highest from bit 12 on). */
    [[nodiscard]] virtual u32 ReadSamplerLevels(u32 raw_handle) {
        return 0xfff000;
    }

    /* (swvm) Of a depth-comparing texture: its unorm depth's bits and its sampler's compare function. */
    [[nodiscard]] virtual DepthCompare ReadDepthCompare(u32 raw_handle) {
        return {};
    }

    [[nodiscard]] virtual u32 ReadViewportTransformState() = 0;

    [[nodiscard]] virtual u32 TextureBoundBuffer() const = 0;

    [[nodiscard]] virtual u32 LocalMemorySize() const = 0;

    [[nodiscard]] virtual u32 SharedMemorySize() const = 0;

    [[nodiscard]] virtual std::array<u32, 3> WorkgroupSize() const = 0;

    [[nodiscard]] virtual bool HasHLEMacroState() const = 0;

    [[nodiscard]] virtual std::optional<ReplaceConstant> GetReplaceConstBuffer(u32 bank,
                                                                               u32 offset) = 0;

    virtual void Dump(u64 pipeline_hash, u64 shader_hash) = 0;

    [[nodiscard]] const ProgramHeader& SPH() const noexcept {
        return sph;
    }

    [[nodiscard]] const std::array<u32, 8>& GpPassthroughMask() const noexcept {
        return gp_passthrough_mask;
    }

    [[nodiscard]] Stage ShaderStage() const noexcept {
        return stage;
    }

    [[nodiscard]] u32 StartAddress() const noexcept {
        return start_address;
    }

    [[nodiscard]] bool IsProprietaryDriver() const noexcept {
        return is_proprietary_driver;
    }

protected:
    ProgramHeader sph{};
    std::array<u32, 8> gp_passthrough_mask{};
    Stage stage{};
    u32 start_address{};
    bool is_proprietary_driver{};
};

} // namespace Shader
