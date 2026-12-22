#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace tinyinfer::cpu {

// Runs loops on a fixed set of threads. The calling thread takes part, so a pool of 1 has no
// workers.
class ThreadPool {
  public:
    explicit ThreadPool(int threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return static_cast<int>(workers_.size()) + 1; }

    // Calls body(begin, end) on pieces of at most `chunk` items covering [0, n), and returns when
    // all are done. Threads take the next piece when they finish one, so that slower efficiency
    // cores simply end up doing fewer.
    void parallel_for(int64_t n, int64_t chunk, const std::function<void(int64_t, int64_t)>& body);

  private:
    void worker_loop();
    void take_chunks();

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::atomic<uint64_t> job_{0};  // increases with every parallel_for
    std::atomic<int> running_{0};   // workers that have not finished the current job
    std::atomic<bool> stop_{false};

    // The current job. Written before job_ is incremented, read after seeing the new value.
    const std::function<void(int64_t, int64_t)>* body_ = nullptr;
    int64_t n_ = 0, chunk_ = 1;
    std::atomic<int64_t> next_{0};
};

int default_threads();

}  // namespace tinyinfer::cpu
