/*
 * Tegra X1 GM20B GPU core: Metal compute detiler for Tegra block-linear
 * and pitch-linear surfaces.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <cstddef>
#include <cstdint>

#import <Metal/Metal.h>

#include "../surface.h"

namespace tegra_gpu {
class Core;
}

namespace tegra_gpu::metal {

/*
 * The compute and copy passes a command buffer gets between its render passes, each going on for the next work of
 * its kind: on this GPU a pass of its own leaves it idle for longer (15-40 us, measured) than a small copy takes. In a
 * pass the work runs in order (a serial compute pass, a blit pass), as it did in passes of its own.
 */
class PassEncoders {
public:
    id<MTLComputeCommandEncoder> compute();
    bool computing() const { return compute_ != nil; } /* whether compute() goes on with one */
    id<MTLBlitCommandEncoder> blit();

protected:
    /* The command buffer, what @compute_ and @blit_ hold back done (EncCtx: deferred clears too). */
    virtual id<MTLCommandBuffer> begin() = 0;
    ~PassEncoders() = default;
    void end_encoders();

private:
    id<MTLComputeCommandEncoder> compute_ = nil;
    id<MTLBlitCommandEncoder> blit_ = nil;
};

class Detiler {
public:
    Detiler(Core &core, id<MTLDevice> device);
    ~Detiler();

    Detiler(const Detiler &) = delete;
    Detiler &operator=(const Detiler &) = delete;

    bool valid() const { return pipeline_ != nil; }

    /*
     * The bytes of an upload's linear buffer (Upload::lin): memory's layout (Tegra GOB / pitch) is detiled into
     * it, tightly packed, then copied to the texture. A temporary the caller provides and recycles once the
     * command buffer has run: encoding may be on another thread than the pool's.
     */
    static size_t upload_bytes(uint32_t layers, uint32_t bytes_per_image)
    {
        return size_t(bytes_per_image) * layers;
    }

    /*
     * Encode detile of @s (one image, rows of its width) from @raw_buf into @lin_buf at @lin_offset (4-byte
     * aligned: words are written), @bytes of it.
     */
    void detile(PassEncoders &x, const Surface &s, id<MTLBuffer> raw_buf, size_t raw_offset,
                size_t raw_size, id<MTLBuffer> lin_buf, size_t lin_offset, size_t bytes)
    {
        encode(x.compute(), s, 0, bytes, raw_size, bytes, raw_buf, raw_offset, lin_buf, lin_offset);
    }

    /* Likewise of a read's (Read::lin): the texture copied into it, then retiled into memory's layout. */
    static size_t read_bytes(id<MTLTexture> src_texture, const Surface &s, uint32_t bytes_per_row)
    {
        return size_t(bytes_per_row) * read_rows(src_texture, s);
    }
    /* The texture's rows @s is of: all, or without those beside it. */
    static size_t read_rows(id<MTLTexture> src_texture, const Surface &s)
    {
        return [src_texture height] - s.beside.above - s.beside.below;
    }

    /*
     * Uploads and reads, several encoded together (upload_to_textures, read_from_textures): all the detiles
     * (tiles) in one compute pass, all the copies in one blit pass (PassEncoders). In order, but each kind before
     * (uploads) or after (reads) the other's.
     */
    struct Upload {
        Surface s;
        uint32_t layers;
        id<MTLBuffer> raw;
        size_t raw_offset, raw_size, layer_bytes;
        id<MTLTexture> texture;
        uint32_t bytes_per_row, bytes_per_image;
        id<MTLBuffer> lin;
        uint32_t level;
        /* TextureFormat::bc: @lin's blocks decoded into @texture, not copied (bc_fixed kinds: fixed, then copied). */
        uint8_t bc = 0;
        id<MTLTexture> view = nil; /* @texture's as words, if kept with it (kept_view); else made for this */
    };
    struct Read {
        id<MTLTexture> texture;
        Surface s;
        id<MTLBuffer> raw;
        size_t raw_offset, raw_size;
        uint32_t bytes_per_row;
        id<MTLBuffer> lin;
        id<MTLTexture> view = nil; /* as Upload's */
    };
    void upload_to_textures(PassEncoders &x, const Upload *ups, size_t n);
    void read_from_textures(PassEncoders &x, const Read *reads, size_t n);

    /*
     * Copies between buffers, one after another: by the shader, in the compute pass their detile goes in too, if
     * they are few and of whole words, else in a blit pass.
     */
    struct Copy {
        id<MTLBuffer> src;
        uint64_t from, to, size;
    };
    void copy(PassEncoders &x, const Copy *copies, size_t n, id<MTLBuffer> dst);

    /*
     * @tex's view as @words (or in another format a shader reads it in: word_format), @kept (nil at first) by @tex's
     * owner, for as long as @tex: making one costs more than the dispatch it is for. Nil if none is needed (@tex of
     * that format), or @kept is of another.
     */
    static id<MTLTexture> kept_view(id<MTLTexture> tex, MTLPixelFormat words, id<MTLTexture> &kept);

    /*
     * A texture's (2D) pixels from (0, 0) to (@w, @h) into @layer of @level of another of its format, by the shader,
     * if both can be viewed as their words (image_words); @dst made with kImageUsage. @view: @src's (kept_view) or nil.
     */
    static constexpr MTLTextureUsage kImageUsage = MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
    MTLPixelFormat image_words(id<MTLTexture> src) const;
    void copy_image(PassEncoders &x, id<MTLTexture> src, id<MTLTexture> view, id<MTLTexture> dst, MTLPixelFormat words,
                    uint32_t level, uint32_t layer, uint32_t w, uint32_t h);

    /*
     * The format a shader views @tex in to read (or @write: write) it as @s's one image directly (encode_texture), else
     * MTLPixelFormatInvalid: that of its texels as words of their bytes, or, read, if it is not made to be viewed as
     * them, its own (own_texels).
     * Then an Upload's or Read's @lin is nil: none is needed.
     */
    MTLPixelFormat word_format(id<MTLTexture> tex, const Surface &s, uint32_t bytes_per_row, uint32_t layers,
                               uint32_t level, bool write) const;

private:
    /* @bytes of @s detiled (@mode 0) or tiled (1), on @enc. */
    void encode(id<MTLComputeCommandEncoder> enc, const Surface &s, uint32_t mode, size_t bytes, size_t raw_size,
                size_t layer_bytes, id<MTLBuffer> raw_buf, size_t raw_offset, id<MTLBuffer> lin_buf,
                size_t lin_offset);
    static void copy_to_texture(id<MTLBlitCommandEncoder> blit, const Upload &u);
    void encode_texture(id<MTLComputeCommandEncoder> enc, id<MTLTexture> tex, id<MTLTexture> kept, MTLPixelFormat words,
                        const Surface &s, bool write, size_t raw_size, id<MTLBuffer> raw_buf, size_t raw_offset);
    static void copy_from_texture(id<MTLBlitCommandEncoder> blit, const Read &r);
    /* An Upload's blocks decoded into its level of its texture (tegra_decode_bc), on @enc. */
    void encode_decode_bc(id<MTLComputeCommandEncoder> enc, const Upload &u);

    id<MTLDevice> device_ = nil;
    id<MTLComputePipelineState> pipeline_ = nil;
    id<MTLComputePipelineState> tile_texture_ = nil, detile_texture_ = nil, decode_bc_ = nil, fix_blocks_ = nil;
    id<MTLComputePipelineState> copy_words_ = nil, copy_image_ = nil;
    id<MTLComputePipelineState> tile_own_[4] = {}; /* of a texture in its own format, by OwnTexels::Kind */
};

} // namespace tegra_gpu::metal
