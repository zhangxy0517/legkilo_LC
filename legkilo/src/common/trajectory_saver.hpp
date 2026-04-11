#ifndef LEG_KILO_TRAJECTORY_SAVER_HPP
#define LEG_KILO_TRAJECTORY_SAVER_HPP

#include <chrono>
#include <ctime>
#include <fstream>
#include <functional>
#include <iomanip>
#include <memory>
#include <mutex>
#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

#include <glog/logging.h>
#include <boost/filesystem.hpp>
#include <Eigen/Geometry>

#include "common/eigen_types.hpp"
#include "common/keyframe_outlier_filter.hpp"
#include "core/loop_closure/keyframe_manager.h"

namespace legkilo {

namespace fs = boost::filesystem;

// Save trajectory in TUM format:
// timestamp tx ty tz qx qy qz qw
class TrajectorySaver {
   public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    TrajectorySaver() {
        const std::string dir = std::string(ROOT_DIR) + "result/traj/";
        if (!ensureDir(dir)) { throw std::runtime_error("Create Trajectory Directory Failed"); }
        filepath_ = makeFilepathWithNow(dir);
        ofs_.open(filepath_, std::ios::out | std::ios::trunc);
        if (!ofs_.is_open()) { throw std::runtime_error("Open Trajectory File Failed: " + filepath_); }
        LOG(INFO) << "Trajectory file: " << filepath_;
    }

    ~TrajectorySaver() {
        // 当回调有效时，使用关键帧最终位姿重写轨迹文件；否则使用现有逻辑
        if (get_all_keyframes_cb_) {
            rewriteFromKeyframes();
        }
        flush();
        if (ofs_.is_open()) { ofs_.close(); }
    }

    /**
     * @brief 设置关键帧回调函数，用于析构时获取全量关键帧数据进行精确轨迹重写
     * @param cb 回调函数，返回所有关键帧的深拷贝
     */
    void setKeyframeCallback(std::function<std::vector<Keyframe>()> cb) {
        std::lock_guard<std::mutex> lk(mutex_);
        get_all_keyframes_cb_ = std::move(cb);
    }

    /**
     * @brief 设置异常帧过滤参数
     * @param enable 是否启用异常帧过滤
     * @param dist_thresh 异常检测距离阈值 (m)
     */
    void setOutlierFilterParams(bool enable, double dist_thresh) {
        std::lock_guard<std::mutex> lk(mutex_);
        outlier_filter_enable_ = enable;
        outlier_dist_thresh_ = dist_thresh;
    }

    // Write one TUM line. Rotation is body->world.
    void write(double timestamp, const Mat3D& rot, const Vec3D& pos) {
        if (!ofs_.is_open()) return;
        std::lock_guard<std::mutex> lk(mutex_);
        Eigen::Quaterniond q(rot);
        // TUM: timestamp tx ty tz qx qy qz qw
        ofs_ << std::fixed << std::setprecision(9) << timestamp << " " << pos.x() << " " << pos.y() << " " << pos.z()
             << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
        // 同时缓存到内存，用于回环修正后重写
        entries_.push_back({timestamp, pos, q});
    }

    /**
     * @brief 回环修正接口：对所有已保存的轨迹点执行左乘 delta 变换，并重写轨迹文件
     *
     * 变换公式：
     *   new_pos = delta_rot * old_pos + delta_pos
     *   new_rot = delta_rot * old_rot
     *
     * @param delta_rot 旋转修正量（3x3 旋转矩阵）
     * @param delta_pos 平移修正量（3x1 向量）
     */
    void applyCorrection(const Eigen::Matrix3d& delta_rot, const Eigen::Vector3d& delta_pos) {
        std::lock_guard<std::mutex> lk(mutex_);
        if (entries_.empty()) return;

        const Eigen::Quaterniond delta_q(delta_rot);

        // 1. 修正所有缓存的轨迹点
        for (auto& entry : entries_) {
            entry.pos = delta_rot * entry.pos + delta_pos;
            entry.quat = (delta_q * entry.quat).normalized();
        }

        // 2. 重写轨迹文件
        if (ofs_.is_open()) {
            ofs_.close();
        }
        ofs_.open(filepath_, std::ios::out | std::ios::trunc);
        if (!ofs_.is_open()) {
            LOG(WARNING) << "[TrajectorySaver] 回环修正后无法重新打开轨迹文件: " << filepath_;
            return;
        }
        for (const auto& entry : entries_) {
            ofs_ << std::fixed << std::setprecision(9)
                 << entry.timestamp << " "
                 << entry.pos.x() << " " << entry.pos.y() << " " << entry.pos.z() << " "
                 << entry.quat.x() << " " << entry.quat.y() << " " << entry.quat.z() << " "
                 << entry.quat.w() << "\n";
        }
        ofs_.flush();

        LOG(INFO) << "\033[36m[TrajectorySaver] 回环修正已应用并重写轨迹文件: "
                  << entries_.size() << " 个轨迹点\033[0m";
    }

    void flush() {
        std::lock_guard<std::mutex> lk(mutex_);
        ofs_.flush();
    }

   private:
    bool ensureDir(const std::string& dir) {
        try {
            if (!fs::exists(dir)) { return fs::create_directories(dir); }
            return true;
        } catch (const fs::filesystem_error& e) {
            std::cerr << "Error: " << e.what() << std::endl;
            return false;
        }
    }

    std::string makeFilepathWithNow(const std::string& dir) const {
        const auto now = std::chrono::system_clock::now();
        std::time_t t = std::chrono::system_clock::to_time_t(now);
        const std::tm* tm_ptr = std::localtime(&t);
        std::ostringstream oss;
        oss << std::put_time(tm_ptr, "%Y%m%d_%H%M%S");
        return (fs::path(dir) / (std::string("traj_") + oss.str() + ".tum")).string();
    }

   private:
    std::mutex mutex_;
    std::ofstream ofs_;
    std::string filepath_;

    // 关键帧回调函数（回环检测启用时设置）
    std::function<std::vector<Keyframe>()> get_all_keyframes_cb_;

    // 异常帧过滤参数
    bool outlier_filter_enable_ = false;
    double outlier_dist_thresh_ = 2.5;  ///< 默认阈值 (m)

    // 轨迹缓存：用于回环修正后重写文件
    struct TrajEntry {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        double timestamp;
        Eigen::Vector3d pos;
        Eigen::Quaterniond quat;
    };
    std::vector<TrajEntry> entries_;

    /**
     * @brief 基于关键帧最终优化位姿重写轨迹文件
     *
     * 获取所有关键帧，按时间戳排序，使用每个关键帧的最终位姿重写 TUM 格式轨迹文件。
     */
    void rewriteFromKeyframes() {
        auto keyframes = get_all_keyframes_cb_();
        if (keyframes.empty()) {
            LOG(WARNING) << "\033[33m[TrajectorySaver] 关键帧回调返回空列表，回退到现有轨迹保存逻辑\033[0m";
            return;
        }

        // 按时间戳排序
        std::sort(keyframes.begin(), keyframes.end(),
                  [](const Keyframe& a, const Keyframe& b) {
                      return a.timestamp < b.timestamp;
                  });

        // 异常帧检测
        std::unordered_set<size_t> outlier_ids;
        if (outlier_filter_enable_) {
            outlier_ids = detectOutlierKeyframes(keyframes, outlier_dist_thresh_);
        }

        // 统计 is_invalid 标记的帧
        size_t invalid_count = 0;
        for (const auto& kf : keyframes) {
            if (kf.is_invalid) {
                ++invalid_count;
            }
        }

        // 重写轨迹文件
        if (ofs_.is_open()) {
            ofs_.close();
        }
        ofs_.open(filepath_, std::ios::out | std::ios::trunc);
        if (!ofs_.is_open()) {
            LOG(WARNING) << "[TrajectorySaver] 无法重新打开轨迹文件进行关键帧重写: " << filepath_;
            return;
        }

        size_t written_count = 0;
        for (const auto& kf : keyframes) {
            // 跳过无效帧（边界帧补偿失败）
            if (kf.is_invalid) {
                continue;
            }
            // 跳过异常帧（outlier_filter 检测）
            if (!outlier_ids.empty() && outlier_ids.count(kf.id)) {
                continue;
            }
            Eigen::Quaterniond q(kf.pose.rotation());
            Eigen::Vector3d pos = kf.pose.translation();
            ofs_ << std::fixed << std::setprecision(9)
                 << kf.timestamp << " "
                 << pos.x() << " " << pos.y() << " " << pos.z() << " "
                 << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
            ++written_count;
        }
        ofs_.flush();

        LOG(INFO) << "\033[32m[TrajectorySaver] 基于关键帧最终位姿重写轨迹完成:\033[0m"
                  << "\n  关键帧总数: " << keyframes.size()
                  << "\n  无效帧(is_invalid): " << invalid_count
                  << "\n  异常帧(outlier_filter): " << outlier_ids.size()
                  << "\n  实际写入帧: " << written_count
                  << "\n  保存路径: " << filepath_;
    }
};

}  // namespace legkilo

#endif  // LEG_KILO_TRAJECTORY_SAVER_HPP
