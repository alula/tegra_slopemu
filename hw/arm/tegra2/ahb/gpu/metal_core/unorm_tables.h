/*
 * Tegra X1 GM20B GPU core: how unorm render targets store a colour (clears and draws alike), measured on the console
 * (tools/gputest). Shared by surface.cc (clear colours) and the MSL backend (fragment output).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <cmath>
#include <cstdint>

namespace tegra_gpu {

/*
 * The thresholds (in 1/65536) at which clears to sRGB unorm8 targets step to the next value: of its colour
 * components (on a finite-precision curve, within 0.1 of a step of the exact one's halfway points) and of its alpha
 * (stored linear, yet not as other unorm8 components). Measured on the console (tools/gputest), as is all of
 * clear_unorm.
 */
inline constexpr uint16_t kSrgbThresholds[255] = {
    8, 28, 48, 68, 88, 108, 128, 148, 168, 188, 208, 232, 252, 276,
    300, 328, 352, 384, 412, 440, 472, 508, 544, 580, 616, 656, 696, 736,
    784, 832, 872, 920, 976, 1024, 1072, 1128, 1184, 1240, 1296, 1360, 1424, 1488,
    1552, 1616, 1680, 1760, 1824, 1904, 1968, 2048, 2128, 2208, 2288, 2368, 2464, 2544,
    2640, 2720, 2816, 2912, 3008, 3104, 3200, 3312, 3408, 3520, 3616, 3744, 3840, 3968,
    4064, 4192, 4304, 4416, 4544, 4672, 4800, 4928, 5056, 5184, 5312, 5472, 5600, 5728,
    5888, 6016, 6176, 6320, 6464, 6624, 6784, 6944, 7104, 7264, 7424, 7584, 7744, 7936,
    8096, 8256, 8448, 8608, 8800, 8992, 9152, 9344, 9536, 9728, 9920, 10112, 10304, 10528,
    10720, 10944, 11136, 11328, 11552, 11776, 11968, 12192, 12416, 12640, 12864, 13088, 13312, 13568,
    13792, 14016, 14272, 14528, 14752, 14976, 15232, 15488, 15744, 16000, 16256, 16512, 16768, 17056,
    17344, 17600, 17856, 18112, 18432, 18688, 18976, 19264, 19552, 19840, 20160, 20416, 20736, 21056,
    21312, 21632, 21952, 22272, 22592, 22848, 23168, 23488, 23808, 24192, 24512, 24832, 25152, 25472,
    25856, 26176, 26496, 26880, 27200, 27584, 27904, 28288, 28608, 28992, 29376, 29696, 30080, 30464,
    30848, 31232, 31616, 32000, 32384, 32768, 33136, 33520, 33968, 34352, 34736, 35184, 35568, 35952,
    36400, 36784, 37232, 37616, 38064, 38512, 38896, 39344, 39792, 40240, 40688, 41072, 41584, 41968,
    42480, 42928, 43376, 43824, 44272, 44784, 45232, 45680, 46192, 46704, 47152, 47600, 48112, 48624,
    49136, 49584, 50096, 50544, 51056, 51568, 52080, 52592, 53104, 53616, 54192, 54704, 55280, 55792,
    56304, 56816, 57328, 57968, 58480, 58992, 59568, 60144, 60656, 61232, 61808, 62320, 62960, 63472,
    64112, 64624, 65264,
};
inline constexpr uint16_t kSrgbAlphaThresholds[255] = {
    129, 386, 643, 900, 1157, 1414, 1671, 1928, 2186, 2442, 2700, 2956, 3214, 3470,
    3728, 3984, 4244, 4500, 4756, 5012, 5272, 5528, 5784, 6040, 6300, 6556, 6812, 7068,
    7328, 7584, 7840, 8096, 8360, 8616, 8872, 9128, 9384, 9640, 9896, 10152, 10416, 10672,
    10928, 11184, 11440, 11696, 11952, 12208, 12472, 12728, 12984, 13240, 13496, 13752, 14008, 14264,
    14528, 14784, 15040, 15296, 15552, 15808, 16064, 16320, 16592, 16848, 17104, 17360, 17616, 17872,
    18128, 18384, 18640, 18896, 19152, 19408, 19664, 19920, 20176, 20432, 20704, 20960, 21216, 21472,
    21728, 21984, 22240, 22496, 22752, 23008, 23264, 23520, 23776, 24032, 24288, 24544, 24816, 25072,
    25328, 25584, 25840, 26096, 26352, 26608, 26864, 27120, 27376, 27632, 27888, 28144, 28400, 28656,
    28928, 29184, 29440, 29696, 29952, 30208, 30464, 30720, 30976, 31232, 31488, 31744, 32000, 32256,
    32512, 32784, 33040, 33296, 33552, 33808, 34064, 34320, 34576, 34832, 35088, 35344, 35600, 35856,
    36112, 36368, 36624, 36880, 37136, 37392, 37648, 37904, 38160, 38416, 38672, 38928, 39184, 39440,
    39696, 39952, 40208, 40464, 40720, 41008, 41264, 41520, 41776, 42032, 42288, 42544, 42800, 43056,
    43312, 43568, 43824, 44080, 44336, 44592, 44848, 45104, 45360, 45616, 45872, 46128, 46384, 46640,
    46896, 47152, 47408, 47664, 47920, 48176, 48432, 48688, 48944, 49232, 49488, 49744, 50000, 50256,
    50512, 50768, 51024, 51280, 51536, 51792, 52048, 52304, 52560, 52816, 53072, 53328, 53584, 53840,
    54096, 54352, 54608, 54864, 55120, 55376, 55632, 55888, 56144, 56400, 56656, 56912, 57168, 57456,
    57712, 57968, 58224, 58480, 58736, 58992, 59248, 59504, 59760, 60016, 60272, 60528, 60784, 61040,
    61296, 61552, 61808, 62064, 62320, 62576, 62832, 63088, 63344, 63600, 63856, 64112, 64368, 64624,
    64880, 65136, 65392,
};

/*
 * Sampled sRGB textures: the console's texture unit decodes the colour components' top byte through its own table
 * (in 1/16384, up to 0.96 / 255 from the exact curve; alpha is linear), one table for every format (RGBA8 and ASTC
 * measured, 256/256: tools/gputest astc_probe, srgb_tables.json). Metal's sRGB formats decode by their own (Apple
 * GPU, measured the same way: the float bits of what a byte reads as; ASTC's the same). The MSL backend maps Metal's
 * values onto the console's (swvm_srgb_read).
 */
inline constexpr uint16_t kSrgbReadConsole[256] = {
    0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 66, 72, 78,
    85, 92, 99, 107, 115, 123, 131, 140, 150, 159, 169, 180, 190, 201, 213, 224,
    236, 250, 262, 276, 290, 304, 318, 332, 348, 364, 380, 396, 412, 430, 448, 466,
    484, 504, 524, 544, 564, 584, 604, 624, 648, 672, 692, 716, 740, 764, 788, 816,
    840, 864, 896, 920, 944, 976, 1000, 1032, 1064, 1088, 1120, 1152, 1184, 1216, 1248, 1280,
    1312, 1352, 1384, 1416, 1456, 1488, 1528, 1560, 1600, 1640, 1672, 1712, 1752, 1792, 1832, 1872,
    1920, 1952, 2000, 2048, 2080, 2128, 2176, 2224, 2272, 2320, 2368, 2416, 2464, 2512, 2560, 2608,
    2656, 2704, 2752, 2816, 2864, 2912, 2976, 3024, 3072, 3136, 3184, 3248, 3296, 3360, 3424, 3472,
    3536, 3600, 3664, 3712, 3776, 3840, 3904, 3968, 4032, 4096, 4160, 4224, 4288, 4352, 4416, 4512,
    4576, 4640, 4704, 4768, 4864, 4928, 4992, 5056, 5152, 5216, 5280, 5376, 5440, 5536, 5600, 5696,
    5760, 5824, 5920, 6016, 6080, 6176, 6240, 6336, 6400, 6496, 6592, 6688, 6752, 6848, 6944, 7008,
    7104, 7200, 7296, 7392, 7488, 7584, 7680, 7744, 7872, 7936, 8064, 8128, 8256, 8320, 8448, 8512,
    8640, 8768, 8832, 8960, 9024, 9152, 9280, 9344, 9472, 9600, 9664, 9792, 9920, 9984, 10112, 10240,
    10304, 10432, 10560, 10688, 10816, 10880, 11008, 11136, 11264, 11392, 11456, 11584, 11712, 11840, 11968, 12096,
    12224, 12352, 12480, 12608, 12736, 12864, 12992, 13120, 13248, 13376, 13504, 13632, 13760, 13888, 14016, 14144,
    14272, 14400, 14528, 14656, 14848, 14976, 15104, 15232, 15360, 15488, 15616, 15744, 16000, 16128, 16256, 16384,
};
inline constexpr uint32_t kSrgbReadMetal[256] = {
    0x00000000, 0x39800801, 0x3a000801, 0x3a800801, 0x3aa00a01, 0x3ac00c01, 0x3ae00e01, 0x3b100901,
    0x3b200a01, 0x3b300b01, 0x3b400c01, 0x3b600e01, 0x3b700f01, 0x3b800801, 0x3b900901, 0x3ba00a01,
    0x3ba80a81, 0x3bb80b81, 0x3bc80c81, 0x3bd80d81, 0x3be80e81, 0x3bf80f81, 0x3c040841, 0x3c0c08c1,
    0x3c140941, 0x3c200a01, 0x3c280a81, 0x3c340b41, 0x3c400c01, 0x3c480c81, 0x3c540d41, 0x3c600e01,
    0x3c6c0ec1, 0x3c780f81, 0x3c840841, 0x3c8a08a1, 0x3c900901, 0x3c980981, 0x3c9e09e1, 0x3ca60a61,
    0x3cae0ae1, 0x3cb60b61, 0x3cbe0be1, 0x3cc60c61, 0x3cce0ce1, 0x3cd60d61, 0x3ce00e01, 0x3ce80e81,
    0x3cf20f21, 0x3cfc0fc1, 0x3d030831, 0x3d080881, 0x3d0d08d1, 0x3d120921, 0x3d170971, 0x3d1c09c1,
    0x3d220a21, 0x3d280a81, 0x3d2d0ad1, 0x3d330b31, 0x3d390b91, 0x3d3f0bf1, 0x3d450c51, 0x3d4c0cc1,
    0x3d520d21, 0x3d580d81, 0x3d5f0df1, 0x3d660e61, 0x3d6d0ed1, 0x3d740f41, 0x3d7b0fb1, 0x3d810811,
    0x3d848849, 0x3d888889, 0x3d8c08c1, 0x3d900901, 0x3d940941, 0x3d980981, 0x3d9c09c1, 0x3da00a01,
    0x3da48a49, 0x3da88a89, 0x3dad0ad1, 0x3db10b11, 0x3db58b59, 0x3dba0ba1, 0x3dbe8be9, 0x3dc30c31,
    0x3dc80c81, 0x3dcc8cc9, 0x3dd18d19, 0x3dd60d61, 0x3ddb0db1, 0x3de00e01, 0x3de50e51, 0x3dea8ea9,
    0x3def8ef9, 0x3df50f51, 0x3dfa0fa1, 0x3dff8ff9, 0x3e028829, 0x3e054855, 0x3e080881, 0x3e0ac8ad,
    0x3e0dc8dd, 0x3e108909, 0x3e138939, 0x3e168969, 0x3e198999, 0x3e1c89c9, 0x3e1fc9fd, 0x3e22ca2d,
    0x3e260a61, 0x3e290a91, 0x3e2c4ac5, 0x3e2f8af9, 0x3e32cb2d, 0x3e360b61, 0x3e398b99, 0x3e3ccbcd,
    0x3e404c05, 0x3e43cc3d, 0x3e474c75, 0x3e4accad, 0x3e4e4ce5, 0x3e520d21, 0x3e558d59, 0x3e594d95,
    0x3e5d0dd1, 0x3e60ce0d, 0x3e648e49, 0x3e684e85, 0x3e6c4ec5, 0x3e700f01, 0x3e740f41, 0x3e780f81,
    0x3e7c0fc1, 0x3e800801, 0x3e822823, 0x3e842843, 0x3e864865, 0x3e886887, 0x3e8a88a9, 0x3e8ca8cb,
    0x3e8ec8ed, 0x3e90e90f, 0x3e932933, 0x3e956957, 0x3e97a97b, 0x3e99e99f, 0x3e9c29c3, 0x3e9e69e7,
    0x3ea0ca0d, 0x3ea30a31, 0x3ea56a57, 0x3ea7ca7d, 0x3eaa2aa3, 0x3eacaacb, 0x3eaf0af1, 0x3eb18b19,
    0x3eb40b41, 0x3eb66b67, 0x3eb90b91, 0x3ebb8bb9, 0x3ebe0be1, 0x3ec0ac0b, 0x3ec34c35, 0x3ec5cc5d,
    0x3ec86c87, 0x3ecb2cb3, 0x3ecdccdd, 0x3ed08d09, 0x3ed32d33, 0x3ed5ed5f, 0x3ed8ad8b, 0x3edb6db7,
    0x3ede4de5, 0x3ee10e11, 0x3ee3ee3f, 0x3ee6ce6d, 0x3ee9ae9b, 0x3eec8ec9, 0x3eef8ef9, 0x3ef26f27,
    0x3ef56f57, 0x3ef86f87, 0x3efb6fb7, 0x3efe6fe7, 0x3f00b80c, 0x3f024825, 0x3f03d83e, 0x3f055856,
    0x3f06f870, 0x3f088889, 0x3f0a18a2, 0x3f0bb8bc, 0x3f0d48d5, 0x3f0ee8ef, 0x3f108909, 0x3f123924,
    0x3f13d93e, 0x3f158959, 0x3f173974, 0x3f18e98f, 0x3f1a99aa, 0x3f1c49c5, 0x3f1df9e0, 0x3f1fb9fc,
    0x3f217a18, 0x3f233a34, 0x3f24fa50, 0x3f26ca6d, 0x3f288a89, 0x3f2a5aa6, 0x3f2c2ac3, 0x3f2dfae0,
    0x3f2fcafd, 0x3f319b1a, 0x3f337b38, 0x3f355b56, 0x3f373b74, 0x3f391b92, 0x3f3afbb0, 0x3f3cebcf,
    0x3f3ecbed, 0x3f40bc0c, 0x3f42ac2b, 0x3f44ac4b, 0x3f469c6a, 0x3f489c8a, 0x3f4a8ca9, 0x3f4c8cc9,
    0x3f4e8ce9, 0x3f509d0a, 0x3f529d2a, 0x3f54ad4b, 0x3f56bd6c, 0x3f58cd8d, 0x3f5addae, 0x3f5cfdd0,
    0x3f5f0df1, 0x3f612e13, 0x3f634e35, 0x3f656e57, 0x3f679e7a, 0x3f69be9c, 0x3f6beebf, 0x3f6e1ee2,
    0x3f704f05, 0x3f727f28, 0x3f74bf4c, 0x3f76ef6f, 0x3f792f93, 0x3f7b6fb7, 0x3f7dbfdc, 0x3f800000,
};

/* RGB10A2's 2-bit alpha's thresholds (in 1/16384): not halfway between its values (1/6, 1/2, 5/6). */
inline constexpr uint16_t kAlpha2Thresholds[3] = { 3067, 8193, 13318 };

/*
 * The kinds of unorm target, by how they store a colour (clear_color_stored, the fragment program's). kBlend: only for
 * blending's inputs (blend_kind): RGB10A2's with alpha at 10 bits, fp16 targets' (truncated), and unorm8's, which are
 * the stored values themselves where the fragment program's kUnorm8 is only one that is stored so.
 */
enum UnormKind : uint32_t {
    kUnormNone, kUnorm8, kUnorm16, kUnormSrgb, kUnormRgb10a2, kUnormR5g6b5, kUnormA1r5g5b5, kBlendRgb10, kBlendHalf,
    kSnorm8, kSnorm16, kBlendUnorm8,
};

inline UnormKind unorm_kind(uint32_t rt_format)
{
    switch (rt_format) {
    case 0xcf: case 0xe6: case 0xfd: case 0xfe: case 0xd5: case 0xf9: case 0xea: case 0xf3: return kUnorm8;
    case 0xc6: case 0xda: case 0xee: return kUnorm16;
    case 0xd0: case 0xe7: case 0xd6: case 0xfa: return kUnormSrgb;
    case 0xd1: case 0xdf: return kUnormRgb10a2;
    case 0xe8: return kUnormR5g6b5;
    case 0xe9: case 0xf8: case 0xfb: case 0xfc: return kUnormA1r5g5b5;
    case 0xd7: case 0xeb: case 0xf4: return kSnorm8;
    case 0xc7: case 0xdb: case 0xef: return kSnorm16;
    default: return kUnormNone;
    }
}

/*
 * How a blended target's inputs are converted before blending (measured, tools/gputest blend_probe): the
 * source colour, the blend constant and each factor at the precision of the channel it multiplies, as unblended
 * output (unorm8, unorm16, snorm8, snorm16, RGB10A2 with the source alpha at 10 bits as R, G and B's factor), fp16
 * truncated. sRGB: none (measured, not modelled: DIFFERENCES). (The 5- and 6-bit formats': as unorm8's, shader_blend_kind.)
 */
inline UnormKind blend_kind(uint32_t rt_format)
{
    switch (rt_format) {
    case 0xca: case 0xce: case 0xde: case 0xf2: return kBlendHalf;
    default: break;
    }
    const UnormKind k = unorm_kind(rt_format);
    return k == kUnorm16 || k == kSnorm8 || k == kSnorm16 ? k
           : k == kUnorm8                                 ? kBlendUnorm8
           : k == kUnormRgb10a2                           ? kBlendRgb10
                                                          : kUnormNone;
}

/*
 * Formats blended only with SET_BLEND_PER_FORMAT_ENABLE's SNORM8_UNORM16_SNORM16 (0x1140 bit 4), otherwise the
 * output stored as unblended (measured of unorm16, snorm8 and snorm16).
 */
inline bool blend_per_format(uint32_t rt_format)
{
    switch (rt_format) {
    case 0xc6: case 0xda: case 0xee:                             /* unorm16 */
    case 0xd7: case 0xeb: case 0xf4:                             /* snorm8 */
    case 0xc7: case 0xdb: case 0xef:                             /* snorm16 */
        return true;
    default:
        return false;
    }
}

/*
 * The targets the fragment program blends itself (shader_blend_targets), by how the console blends them (measured,
 * tools/gputest blend_probe; Metal blends in fp32 and rounds differently): 1 fp16 (inputs truncated, ONE_MINUS
 * factors rounded to the nearest, the exact result rounded to the nearest), 2 unorm16 and 3 RGB10A2 (inputs as
 * blend_kind's, the exact result rounded to the nearest, halves up; RGB10A2's alpha at 10 bits, then stored as
 * unblended), 4 R5G6B5 and 5 A1R5G5B5 (blended as unorm8, the destination's bits repeated to 8, the result's high
 * bits stored), 6 snorm8 and 7 snorm16 (inputs as blend_kind's, the exact result rounded to the nearest), else 0.
 */
inline uint32_t shader_blend_kind(uint32_t rt_format)
{
    switch (rt_format) {
    case 0xca: case 0xce: case 0xde: case 0xf2: return 1;
    case 0xc6: case 0xda: case 0xee: return 2;
    case 0xd1: case 0xdf: return 3;
    case 0xe8: return 4;
    case 0xe9: case 0xf8: case 0xfb: case 0xfc: return 5;
    case 0xd7: case 0xeb: case 0xf4: return 6;
    case 0xc7: case 0xdb: case 0xef: return 7;
    default: return 0;
    }
}

/*
 * A blend factor for a target of guest format @format, as Ryujinx's FilterBlendFactor: targets without alpha are held
 * in formats with it, whose alpha is not the target's, so the destination's alpha is what the hardware reads: 1 (X
 * and O formats) or 0 (Z formats).
 */
inline uint32_t filter_blend_factor(uint32_t factor, uint32_t format)
{
    int dst_alpha = -1;
    switch (format) {
    case 0xc3: case 0xc4: case 0xc5: case 0xce: case 0xe6: case 0xe7: case 0xf8: case 0xf9: case 0xfa:
    case 0xfc: case 0xfe:
        dst_alpha = 1;
        break;
    case 0xfb: case 0xfd:
        dst_alpha = 0;
        break;
    }
    if (dst_alpha < 0) {
        return factor;
    }
    switch (factor) {
    case 0x7: case 0x4304: return dst_alpha ? 0x4001 : 0x4000; /* DstAlpha: One, Zero */
    case 0x8: case 0x4305: return dst_alpha ? 0x4000 : 0x4001; /* OneMinusDstAlpha: Zero, One */
    default: return factor;
    }
}

inline float srgb_to_linear(float f)
{
    return f <= 0.04045f ? f / 12.92f : std::pow((f + 0.055f) / 1.055f, 2.4f);
}

} // namespace tegra_gpu
