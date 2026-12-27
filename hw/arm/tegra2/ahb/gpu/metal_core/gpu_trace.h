/*
 * Tegra X1 GM20B GPU core: trace file format.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 *
 * A trace is what the core needs to redo some GPU work without its host:
 * the channels' state when it starts, then, in order, every page of memory
 * the core read (when its contents differ from the last recorded), the
 * address translations it asked for, the submissions, and the buffers the
 * host presented. tools/gpu_replay.c plays one back.
 *
 * The file is TEGRA_GPU_TRACE_MAGIC, then records: a TegraGpuTraceRecord
 * header and @size bytes of payload, little endian.
 */

#ifndef TEGRA_GPU_TRACE_H
#define TEGRA_GPU_TRACE_H

#include <stdint.h>

#define TEGRA_GPU_TRACE_MAGIC "TGPUTRC2"
/* Traces from before the 3D render enable had its default (always): replayed with it where it held 0. */
#define TEGRA_GPU_TRACE_MAGIC_V1 "TGPUTRC1"
#define TEGRA_GPU_TRACE_PAGE 0x1000u

enum {
    /* uint64_t {pa, size}[]: the host's memory, where pages can be (first record). */
    TEGRA_GPU_TRACE_REGIONS = 1,
    /* The channels' state (tegra_gpu_core_load_state). */
    TEGRA_GPU_TRACE_STATE = 2,
    /* uint64_t pa (page aligned), then the page's TEGRA_GPU_TRACE_PAGE bytes. */
    TEGRA_GPU_TRACE_MEMORY = 3,
    /* TegraGpuTraceTranslate. */
    TEGRA_GPU_TRACE_TRANSLATE = 4,
    /* TegraGpuTraceSubmit, then its uint64_t entries. */
    TEGRA_GPU_TRACE_SUBMIT = 5,
    /* TegraGpuTracePresent, then the buffer's uint64_t page addresses. */
    TEGRA_GPU_TRACE_PRESENT = 6,
    /* TegraGpuTraceKind: a page's kind, as asked (page_kind); pages without one are pitch. */
    TEGRA_GPU_TRACE_KIND = 7,
    /* TegraGpuTraceClose: a channel closed. */
    TEGRA_GPU_TRACE_CLOSE = 8,
};

typedef struct TegraGpuTraceRecord {
    uint32_t type;
    uint32_t size;
} TegraGpuTraceRecord;

typedef struct TegraGpuTraceTranslate {
    uint64_t pdb, va, pa;
    uint32_t valid, writable;
} TegraGpuTraceTranslate;

typedef struct TegraGpuTraceKind {
    uint64_t pdb, va;
    uint32_t kind, reserved;
} TegraGpuTraceKind;

typedef struct TegraGpuTraceSubmit {
    uint32_t channel;
    uint32_t big_page_64k;
    uint64_t pdb;
    uint32_t count;
    uint32_t reserved;
} TegraGpuTraceSubmit;

typedef struct TegraGpuTraceClose {
    uint32_t channel, reserved;
} TegraGpuTraceClose;

/* A presented buffer: @size bytes from @offset into its pages. */
typedef struct TegraGpuTracePresent {
    uint64_t frame;             /* the host's number for it */
    uint64_t offset, size;
    uint32_t width, height, pitch, bytes_per_pixel;
    uint32_t block_linear, block_height_log2;
    uint32_t transform;         /* 1 flip horizontally, 2 vertically */
    uint32_t pages;
    int32_t crop[4];            /* left, top, right, bottom; empty: all of it */
} TegraGpuTracePresent;

#endif
