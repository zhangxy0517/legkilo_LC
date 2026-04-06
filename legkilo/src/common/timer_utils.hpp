#ifndef LEG_KILO_TIMER_UTILS_H
#define LEG_KILO_TIMER_UTILS_H

#include <glog/logging.h>
#include <chrono>
#include <functional>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace legkilo {

class Timer {
   public:
    template <typename Func, typename... Args>
    static void measure(const std::string& func_name, Func&& func, Args&&... args) {
        getInstance().internalMeasure(func_name, std::forward<Func>(func), std::forward<Args>(args)...);
    }

    static void logAllAverTime() { getInstance().internalLogAllAverTime(); }

    /// @brief 设置是否启用每帧耗时明细日志
    static void setLogTimingEnable(bool enable) { getInstance().log_timing_enable_ = enable; }

    /// @brief 获取指定组件的最近一次测量耗时 (ms)
    static double getLastMeasureTime(const std::string& name) {
        auto& inst = getInstance();
        auto it = inst.last_time_map_.find(name);
        if (it != inst.last_time_map_.end()) return it->second;
        return 0.0;
    }

   private:
    Timer() = default;
    ~Timer() = default;

    static Timer& getInstance() {
        static Timer instance;
        return instance;
    }

    template <typename Func, typename... Args>
    void internalMeasure(const std::string& func_name, Func&& func, Args&&... args) {
        auto start = std::chrono::high_resolution_clock::now();
        std::forward<Func>(func)(std::forward<Args>(args)...);
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> duration = end - start;

        // 记录最近一次耗时
        last_time_map_[func_name] = duration.count();

        if (average_time_map_.find(func_name) != average_time_map_.end()) {
            auto& num = average_time_map_[func_name].first;
            auto& aver_time = average_time_map_[func_name].second;
            num++;
            aver_time = (aver_time * (num - 1) + duration.count()) / num;
        } else {
            keys_.push_back(func_name);
            average_time_map_[func_name] = {1, duration.count()};
        }

        // 每帧耗时明细日志
        if (log_timing_enable_) {
            LOG(INFO) << "[Timer] " << func_name << ": " << duration.count() << " ms";
        }
    }

    void internalLogAllAverTime() {
        LOG(INFO) << "===== Every Component Average Time =====";
        for (const auto& key : keys_) {
            LOG(INFO) << key << " average time : " << average_time_map_[key].second << " ms";
        }
        LOG(INFO) << "======================================";
    }

    std::unordered_map<std::string, std::pair<int, double>> average_time_map_;
    std::unordered_map<std::string, double> last_time_map_;  // 最近一次耗时
    std::vector<std::string> keys_;  // for order
    bool log_timing_enable_ = false;  // 每帧耗时明细日志开关
};

}  // namespace legkilo

#endif
