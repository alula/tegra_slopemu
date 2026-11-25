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

class UmaBufferPool;

class Detiler {
public:
    Detiler(Core &core, id<MTLDevice> device, UmaBufferPool &pool);
    ~Detiler();

    Detiler(const Detiler &) = delete;
    Detiler &operator=(const Detiler &) = delete;

    bool valid() const { return pipeline_ != nil; }

    /*
     * Encode detile (raw Tegra GOB / pitch -> tightly packed linear) and blit
     * into @dst_texture inside @cmd_buf. Returns temporary linear buffer to
     * recycle after @cmd_buf completes.
     */
    id<MTLBuffer> upload_to_texture(id<MTLCommandBuffer> cmd_buf, const Surface &s, uint32_t layers,
                                    id<MTLBuffer> raw_buf, size_t raw_offset, size_t raw_size,
                                    size_t layer_bytes, id<MTLTexture> dst_texture,
                                    uint32_t bytes_per_row, uint32_t bytes_per_image);

    /*
     * Encode blit from @src_texture -> linear buffer -> retile compute into
     * @dst_raw_buf inside @cmd_buf. Returns temporary linear buffer to recycle
     * after @cmd_buf completes.
     */
    id<MTLBuffer> read_from_texture(id<MTLCommandBuffer> cmd_buf, id<MTLTexture> src_texture,
                                    const Surface &s, id<MTLBuffer> dst_raw_buf,
                                    size_t dst_raw_offset, size_t raw_size,
                                    uint32_t bytes_per_row);

private:
    void dispatch(id<MTLCommandBuffer> cmd_buf, const Surface &s, uint32_t mode, size_t bytes,
                  size_t raw_size, size_t layer_bytes, id<MTLBuffer> raw_buf, size_t raw_offset,
                  id<MTLBuffer> lin_buf, size_t lin_offset);

    id<MTLDevice> device_ = nil;
    UmaBufferPool &pool_;
    id<MTLComputePipelineState> pipeline_ = nil;
};

} // namespace tegra_gpu::metal
