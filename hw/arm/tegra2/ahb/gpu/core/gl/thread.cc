/*
 * Tegra X1 GM20B GPU core: the thread that owns the OpenGL context.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or
 * later.  See the COPYING file in the top-level directory.
 */

#include "thread.h"

namespace tegra_gpu::gl {

std::unique_ptr<Thread> Thread::create(const std::string &drm_device, std::string &error)
{
    std::unique_ptr<Thread> t(new Thread());
    t->thread_ = std::thread(&Thread::main, t.get(), drm_device);

    std::unique_lock lock(t->mutex_);
    t->cond_.wait(lock, [&] { return t->started_; });
    if (!t->context_) {
        error = t->error_;
        lock.unlock();
        t->thread_.join();
        return nullptr;
    }
    return t;
}

Thread::~Thread()
{
    if (thread_.joinable()) {
        {
            std::lock_guard lock(mutex_);
            quit_ = true;
        }
        cond_.notify_all();
        thread_.join();
    }
}

void Thread::main(const std::string &drm_device)
{
    std::string error;
    std::unique_ptr<Context> context = Context::create(drm_device, error);
    bool ok = context && context->make_current();
    {
        std::lock_guard lock(mutex_);
        started_ = true;
        if (ok) {
            description_ = context->description();
            context_ = std::move(context);
        } else {
            error_ = context ? "eglMakeCurrent failed" : error;
        }
    }
    cond_.notify_all();
    if (!ok) {
        return;
    }

    for (;;) {
        std::function<void()> job;
        {
            std::unique_lock lock(mutex_);
            cond_.wait(lock, [&] { return quit_ || !jobs_.empty(); });
            if (jobs_.empty()) {
                break;
            }
            job = std::move(jobs_.front());
            jobs_.pop_front();
        }
        job();
    }
    /* The context must be destroyed while it is still current here. */
    context_.reset();
}

void Thread::run(std::function<void()> job)
{
    std::mutex done_mutex;
    std::condition_variable done_cond;
    bool done = false;
    {
        std::lock_guard lock(mutex_);
        jobs_.push_back([&] {
            job();
            std::lock_guard done_lock(done_mutex);
            done = true;
            done_cond.notify_one();
        });
    }
    cond_.notify_all();
    std::unique_lock lock(done_mutex);
    done_cond.wait(lock, [&] { return done; });
}

} // namespace tegra_gpu::gl
