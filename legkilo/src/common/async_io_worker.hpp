#ifndef LEG_KILO_COMMON_ASYNC_IO_WORKER_HPP
#define LEG_KILO_COMMON_ASYNC_IO_WORKER_HPP

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

#include <glog/logging.h>

namespace legkilo {

/// @brief 异步 I/O 工作线程
/// 使用生产者-消费者模式，将文件保存等 I/O 操作从主线程卸载到独立后台线程
class AsyncIOWorker {
   public:
    /// @param max_queue_size 最大任务队列长度，超出时丢弃最旧任务（0 表示无限制）
    explicit AsyncIOWorker(size_t max_queue_size = 10)
        : max_queue_size_(max_queue_size), running_(true) {
        worker_thread_ = std::thread(&AsyncIOWorker::workerLoop, this);
        LOG(INFO) << "[AsyncIOWorker] 异步 I/O 工作线程已启动，最大队列长度: " << max_queue_size_;
    }

    ~AsyncIOWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            running_ = false;
        }
        cv_.notify_one();
        if (worker_thread_.joinable()) {
            worker_thread_.join();
        }
        LOG(INFO) << "[AsyncIOWorker] 异步 I/O 工作线程已停止，已处理 " << processed_count_ << " 个任务";
    }

    /// @brief 提交一个异步任务（非阻塞）
    /// @param task 要异步执行的任务函数
    void submit(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!running_) return;

            // 队列满时丢弃最旧任务
            if (max_queue_size_ > 0 && task_queue_.size() >= max_queue_size_) {
                task_queue_.pop_front();
                LOG(WARNING) << "[AsyncIOWorker] 队列已满，丢弃最旧的 I/O 任务";
            }
            task_queue_.push_back(std::move(task));
        }
        cv_.notify_one();
    }

    /// @brief 获取当前队列中待处理的任务数
    size_t pendingCount() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return task_queue_.size();
    }

   private:
    void workerLoop() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this]() { return !task_queue_.empty() || !running_; });

                if (!running_ && task_queue_.empty()) {
                    break;  // 停止且队列已清空，退出线程
                }

                if (task_queue_.empty()) continue;

                task = std::move(task_queue_.front());
                task_queue_.pop_front();
            }

            // 在锁外执行任务
            if (task) {
                task();
                processed_count_++;
            }
        }
    }

    size_t max_queue_size_;
    std::atomic<bool> running_;
    std::deque<std::function<void()>> task_queue_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::thread worker_thread_;
    size_t processed_count_ = 0;
};

}  // namespace legkilo

#endif  // LEG_KILO_COMMON_ASYNC_IO_WORKER_HPP
