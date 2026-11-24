/*
 * Tegra X1 GM20B GPU core: channels (PFIFO/PBDMA front end).
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "engine.h"
#include "memory.h"
#include "mme.h"

namespace tegra_gpu {

class Core;

class Channel {
public:
    Channel(Core &core, uint32_t id, uint64_t pdb, bool big_page_64k);

    uint32_t id() const { return id_; }
    Core &core() { return core_; }
    GpuMemory &memory() { return memory_; }

    /* Process GPFIFO entries [get, put). */
    void submit(uint64_t gpfifo_base, uint32_t entries, uint32_t get, uint32_t put);

    /* Services for engines. */
    void syncpt_incr(uint32_t id);
    /* Execute draws the engines held back. */
    void flush_pending();
    bool mem_write(uint64_t va, const void *buf, size_t len);
    /* A semaphore release: whatever was rendered becomes visible in memory first. */
    bool release_write(uint64_t va, const void *buf, size_t len);
    uint64_t timestamp() const;
    void log_unimp(const char *fmt, ...) __attribute__((format(printf, 2, 3)));
    /* Log each distinct message once. */
    void log_once(const char *fmt, ...) __attribute__((format(printf, 2, 3)));
    /* Log only when method tracing is on. */
    void trace(const char *fmt, ...) __attribute__((format(printf, 2, 3)));

private:
    struct DmaState {
        uint32_t method = 0;
        uint32_t subchannel = 0;
        uint32_t count = 0;
        bool non_incrementing = false;
        bool increment_once = false;
    };

    void process_segment(uint64_t va, uint32_t words);
    void call_method(uint32_t subchannel, uint32_t method, uint32_t value, bool last_call);
    void host_method(uint32_t method, uint32_t value);
    void macro_call(Engine &engine, uint32_t method, uint32_t value, bool last_call);
    void macro_send(Engine &engine, uint32_t method, uint32_t value);
    uint32_t macro_read(Engine &engine, uint32_t method);
    void semaphore(uint32_t control);

    Core &core_;
    uint32_t id_;
    GpuMemory memory_;
    DmaState dma_;
    std::array<uint32_t, 0x60> host_regs_{};
    std::array<Engine *, 8> subchannels_{};
    std::unordered_map<uint32_t, std::unique_ptr<Engine>> engines_;

    Mme mme_;
    uint32_t macro_method_ = 0; /* Macro being collected, 0 if none. */
    std::vector<uint32_t> macro_params_;
};

} // namespace tegra_gpu
