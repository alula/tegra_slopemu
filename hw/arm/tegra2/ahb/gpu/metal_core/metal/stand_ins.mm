/*
 * Tegra X1 GM20B GPU core: what the Metal renderer binds where a draw or dispatch has nothing (stand_ins.h).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "renderer_impl.h"

namespace tegra_gpu::metal::impl {

StandIns::StandIns(id<MTLDevice> device, id<MTLCommandQueue> queue) : device_([device retain])
{
    @autoreleasepool {
        const uint32_t zeros[4] = {};
        zero_vbuf_ = [device_ newBufferWithBytes:zeros
                                          length:sizeof(zeros)
                                         options:MTLResourceStorageModeShared];
        zero_buf_ = [device_ newBufferWithLength:kZeroBufSize options:MTLResourceStorageModeShared];
        std::memset([zero_buf_ contents], 0, kZeroBufSize);
        /* What a handle past its pool's limit reads, or one of a header of zeros (console, gaps_probe texture). */
        const uint8_t dummy_px[4] = {};
        static constexpr MTLPixelFormat kFormats[kComponents] = { MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Uint,
                                                                  MTLPixelFormatRGBA8Sint };
        static_assert(size_t(Shader::TextureComponent::Uint) == 1 && size_t(Shader::TextureComponent::Int) == 2);
        for (size_t c = 0; c < kComponents; c++) {
            const MTLPixelFormat format = kFormats[c];
            MTLTextureDescriptor *td2d =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                   width:1
                                                                  height:1
                                                               mipmapped:NO];
            td2d.storageMode = MTLStorageModeShared;
            td2d.usage = MTLTextureUsageShaderRead;
            dummy_tex_2d_[c] = [device_ newTextureWithDescriptor:td2d];
            [dummy_tex_2d_[c] replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                                mipmapLevel:0
                                  withBytes:dummy_px
                                bytesPerRow:4];
            td2d.textureType = MTLTextureType2DArray;
            td2d.arrayLength = 1;
            dummy_tex_2d_array_[c] = [device_ newTextureWithDescriptor:td2d];
            [dummy_tex_2d_array_[c] replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                                      mipmapLevel:0
                                            slice:0
                                        withBytes:dummy_px
                                      bytesPerRow:4
                                    bytesPerImage:4];
            td2d.textureType = MTLTextureType3D;
            dummy_tex_3d_[c] = [device_ newTextureWithDescriptor:td2d];
            [dummy_tex_3d_[c] replaceRegion:MTLRegionMake3D(0, 0, 0, 1, 1, 1)
                                mipmapLevel:0
                                      slice:0
                                  withBytes:dummy_px
                                bytesPerRow:4
                              bytesPerImage:4];
            /* A buffer texture's, of one texel. */
            MTLTextureDescriptor *tdb = [MTLTextureDescriptor
                textureBufferDescriptorWithPixelFormat:format
                                                 width:1
                                       resourceOptions:MTLResourceStorageModeShared
                                                 usage:MTLTextureUsageShaderRead];
            dummy_tex_buffer_[c] = [device_ newTextureWithDescriptor:tdb];
            td2d.textureType = MTLTextureTypeCube;
            dummy_tex_cube_[c] = [device_ newTextureWithDescriptor:td2d];
            td2d.textureType = MTLTextureTypeCubeArray;
            dummy_tex_cube_array_[c] = [device_ newTextureWithDescriptor:td2d];
            for (uint32_t face = 0; face < 6; face++) {
                for (id<MTLTexture> cube : { dummy_tex_cube_[c], dummy_tex_cube_array_[c] }) {
                    [cube replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                            mipmapLevel:0
                                  slice:face
                              withBytes:dummy_px
                            bytesPerRow:4
                          bytesPerImage:4];
                }
            }
        }
        /* Depth 1.0, for depth comparisons (which the stand-in sampler makes 0, as the console's of no texture). */
        static constexpr MTLTextureType kDepths[kDepthKinds] = { MTLTextureType2D, MTLTextureType2DArray,
                                                                 MTLTextureTypeCube, MTLTextureTypeCubeArray };
        id<MTLCommandBuffer> init_cmd = [queue commandBuffer];
        for (size_t k = 0; k < kDepthKinds; k++) {
            MTLTextureDescriptor *dd =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                   width:1
                                                                  height:1
                                                               mipmapped:NO];
            dd.textureType = kDepths[k];
            dd.storageMode = MTLStorageModePrivate;
            dd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            dummy_depth_[k] = [device_ newTextureWithDescriptor:dd];
            for (uint32_t slice = 0; slice < (k & 2 ? 6 : 1); slice++) {
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                rpd.depthAttachment.texture = dummy_depth_[k];
                rpd.depthAttachment.slice = slice;
                rpd.depthAttachment.loadAction = MTLLoadActionClear;
                rpd.depthAttachment.storeAction = MTLStoreActionStore;
                rpd.depthAttachment.clearDepth = 1.0;
                [[init_cmd renderCommandEncoderWithDescriptor:rpd] endEncoding];
            }
        }
        [init_cmd commit];
        MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
        sd.supportArgumentBuffers = YES; /* in sampler tables (sampler_table) */
        dummy_sampler_ = [device_ newSamplerStateWithDescriptor:sd];
        [sd release];
    }
}

StandIns::~StandIns()
{
    [dummy_sampler_ release];
    for (id<MTLTexture> t : dummy_depth_) {
        [t release];
    }
    for (size_t c = 0; c < kComponents; c++) {
        for (id<MTLTexture> t : { dummy_tex_2d_[c], dummy_tex_2d_array_[c], dummy_tex_cube_[c],
                                  dummy_tex_cube_array_[c], dummy_tex_3d_[c], dummy_tex_buffer_[c] }) {
            [t release];
        }
    }
    for (id<MTLTexture> t : image_stand_ins_) {
        [t release];
    }
    [zero_vbuf_ release];
    [zero_buf_ release];
    [device_ release];
}

id<MTLTexture> StandIns::image(const ImageData &img)
{
    id<MTLTexture> &t = image_stand_ins_[img.kind * 3 + img.component];
    if (t) {
        return t;
    }
    const MTLPixelFormat pf = img.component == ImageData::kFloat ? MTLPixelFormatR32Float
                              : img.component == ImageData::kInt ? MTLPixelFormatR32Sint
                                                                 : MTLPixelFormatR32Uint;
    const MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                                  (img.component != ImageData::kFloat ? MTLTextureUsageShaderAtomic : 0);
    MTLTextureDescriptor *d;
    if (img.kind == ImageData::kBuffer) {
        d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:pf
                                                                   width:1
                                                         resourceOptions:MTLResourceStorageModeShared
                                                                   usage:usage];
    } else {
        d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:1 height:1 mipmapped:NO];
        d.textureType = img.kind == ImageData::k3D        ? MTLTextureType3D
                        : img.kind == ImageData::k2DArray ? MTLTextureType2DArray
                                                          : MTLTextureType2D;
        d.storageMode = MTLStorageModePrivate;
        d.usage = usage;
    }
    t = [device_ newTextureWithDescriptor:d];
    return t;
}

id<MTLTexture> StandIns::texture(const TextureData &t)
{
    const size_t c = size_t(t.component);
    if (t.buffer) {
        return dummy_tex_buffer_[c];
    }
    if (t.compare) {
        return dummy_depth_[(t.array ? 1 : 0) | (t.cube ? 2 : 0)];
    }
    if (t.cube) {
        return t.array ? dummy_tex_cube_array_[c] : dummy_tex_cube_[c];
    }
    if (t.volume) {
        return dummy_tex_3d_[c];
    }
    return t.array ? dummy_tex_2d_array_[c] : dummy_tex_2d_[c];
}

} // namespace tegra_gpu::metal::impl
