#include "cpu/thread_pool.h"

#include <arm_acle.h>

#include <algorithm>
#include <stdexcept>

namespace tinyinfer::cpu {
namespace {

// A decode step runs hundreds of short loops back to back. Sleeping and waking between them would
// cost more than the loops, so threads first spin for a few tens of microseconds.
constexpr int kSpins = 20000;

template <typename Done>
bool spin_until(const Done& done) {
    for (int i = 0; i < kSpins; ++i) {
        if (done()) return true;
        __yield();
    }
    return done();
}

}  // namespace

ThreadPool::ThreadPool(int threads) {
    if (threads < 1) throw std::invalid_argument("need at least one thread");
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
    {
        const std::lock_guard lock(mutex_);
        stop_ = true;
        ++job_;
    }
    wake_.notify_all();
    for (std::thread& t : workers_) t.join();
}

void ThreadPool::take_chunks() {
    for (;;) {
        const int64_t begin = next_.fetch_add(chunk_, std::memory_order_relaxed);
        if (begin >= n_) return;
        (*body_)(begin, std::min(begin + chunk_, n_));
    }
}

void ThreadPool::worker_loop() {
    uint64_t seen = 0;
    for (;;) {
        if (!spin_until([&] { return job_.load(std::memory_order_acquire) != seen; })) {
            std::unique_lock lock(mutex_);
            wake_.wait(lock, [&] { return job_.load(std::memory_order_acquire) != seen; });
        }
        ++seen;  // parallel_for waits for every worker, so no job can be missed
        if (stop_) return;
        take_chunks();
        running_.fetch_sub(1, std::memory_order_release);
    }
}

void ThreadPool::parallel_for(int64_t n, int64_t chunk,
                              const std::function<void(int64_t, int64_t)>& body) {
    if (workers_.empty() || n <= chunk) {
        if (n > 0) body(0, n);
        return;
    }
    body_ = &body;
    n_ = n;
    chunk_ = chunk;
    next_.store(0, std::memory_order_relaxed);
    running_.store(static_cast<int>(workers_.size()), std::memory_order_relaxed);
    {
        const std::lock_guard lock(mutex_);  // pairs with the check inside wake_.wait
        job_.fetch_add(1, std::memory_order_release);
    }
    wake_.notify_all();
    take_chunks();
    while (running_.load(std::memory_order_acquire) != 0) __yield();
}

int default_threads() {
    // Leaving two cores to the rest of the system was the fastest setting for decode on the M4
    // (results/cpu_threads.json); with every core busy, any interruption stalls the whole loop.
    return static_cast<int>(std::max(1u, std::thread::hardware_concurrency() - 2));
}

}  // namespace tinyinfer::cpu
