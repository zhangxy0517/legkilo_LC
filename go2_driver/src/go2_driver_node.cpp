/**
 * @file go2_driver_node.cpp
 * @brief ROS2 驱动节点：将 Unitree GO2 的 LowState 转换为带标准时间戳的 LegSensor 消息
 *
 * 功能：
 *   1. 订阅 unitree_go/msg/LowState（CycloneDDS BEST_EFFORT）
 *   2. 提取腿部关节数据、足端力、IMU 数据
 *   3. 添加标准 ROS2 时间戳后发布 go2_driver/msg/LegSensor
 *   4. 运行状态监控与异常检测
 */

#include <chrono>
#include <cmath>
#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include "unitree_go/msg/low_state.hpp"
#include "go2_driver/msg/leg_sensor.hpp"

using namespace std::chrono_literals;

// ============================================================================
// ANSI 颜色编码（终端诊断日志）
// ============================================================================
#define ANSI_GREEN  "\033[32m"
#define ANSI_YELLOW "\033[33m"
#define ANSI_RED    "\033[31m"
#define ANSI_CYAN   "\033[36m"
#define ANSI_RESET  "\033[0m"

class Go2DriverNode : public rclcpp::Node {
public:
    Go2DriverNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
        : Node("go2_driver_node", options)
    {
        // ====================================================================
        // 参数声明与读取
        // ====================================================================
        this->declare_parameter<std::string>("input_topic", "/lowstate");
        this->declare_parameter<std::string>("output_topic", "/leg_sensor");
        this->declare_parameter<double>("publish_rate_hz", 0.0);

        input_topic_ = this->get_parameter("input_topic").as_string();
        output_topic_ = this->get_parameter("output_topic").as_string();
        publish_rate_hz_ = this->get_parameter("publish_rate_hz").as_double();

        // ====================================================================
        // QoS 配置
        // ====================================================================
        // 订阅端 QoS：BEST_EFFORT + VOLATILE（兼容 Unitree CycloneDDS 发布端）
        rclcpp::QoS sub_qos(10);
        sub_qos.best_effort();
        sub_qos.durability_volatile();

        // 发布端 QoS：RELIABLE + VOLATILE + KEEP_LAST(100)（匹配 legkilo 订阅端）
        rclcpp::QoS pub_qos(100);
        pub_qos.reliable();
        pub_qos.durability_volatile();

        // ====================================================================
        // 创建订阅者和发布者
        // ====================================================================
        sub_low_state_ = this->create_subscription<unitree_go::msg::LowState>(
            input_topic_, sub_qos,
            std::bind(&Go2DriverNode::lowStateCallback, this, std::placeholders::_1));

        pub_leg_sensor_ = this->create_publisher<go2_driver::msg::LegSensor>(
            output_topic_, pub_qos);

        // ====================================================================
        // 频率限制定时器（当 publish_rate_hz > 0 时启用）
        // ====================================================================
        if (publish_rate_hz_ > 0.0) {
            auto period = std::chrono::duration<double>(1.0 / publish_rate_hz_);
            rate_timer_ = this->create_wall_timer(
                std::chrono::duration_cast<std::chrono::nanoseconds>(period),
                std::bind(&Go2DriverNode::rateTimerCallback, this));
        }

        // ====================================================================
        // 数据中断检测定时器（每 500ms 检查一次）
        // ====================================================================
        watchdog_timer_ = this->create_wall_timer(
            500ms, std::bind(&Go2DriverNode::watchdogCallback, this));

        // ====================================================================
        // 统计信息定时器（每 10 秒输出一次）
        // ====================================================================
        stats_timer_ = this->create_wall_timer(
            10s, std::bind(&Go2DriverNode::statsCallback, this));

        // ====================================================================
        // 启动日志
        // ====================================================================
        RCLCPP_INFO(this->get_logger(),
            ANSI_CYAN "========================================" ANSI_RESET);
        RCLCPP_INFO(this->get_logger(),
            ANSI_CYAN "  go2_driver_node 启动" ANSI_RESET);
        RCLCPP_INFO(this->get_logger(),
            ANSI_CYAN "========================================" ANSI_RESET);
        RCLCPP_INFO(this->get_logger(),
            "  输入话题: %s (QoS: BestEffort + Volatile)", input_topic_.c_str());
        RCLCPP_INFO(this->get_logger(),
            "  输出话题: %s (QoS: Reliable + Volatile, depth=100)", output_topic_.c_str());
        if (publish_rate_hz_ > 0.0) {
            RCLCPP_INFO(this->get_logger(),
                "  发布频率限制: %.1f Hz", publish_rate_hz_);
        } else {
            RCLCPP_INFO(this->get_logger(),
                "  发布频率限制: 无（收到即转发）");
        }
        RCLCPP_INFO(this->get_logger(),
            ANSI_CYAN "========================================" ANSI_RESET);
    }

private:
    // ========================================================================
    // LowState 回调：数据转换核心逻辑
    // ========================================================================
    void lowStateCallback(const unitree_go::msg::LowState::SharedPtr msg)
    {
        // 首次收到消息，输出连通确认日志
        if (!first_msg_received_) {
            first_msg_received_ = true;
            RCLCPP_INFO(this->get_logger(),
                ANSI_GREEN "[go2_driver] 数据链路连通！首次收到 LowState 消息" ANSI_RESET);
        }

        // 更新接收时间戳（用于中断检测）
        last_recv_time_ = this->now();
        recv_count_++;

        // 时间戳跳变检测
        if (prev_stamp_valid_) {
            double dt = (last_recv_time_ - prev_recv_stamp_).seconds();
            if (dt < 0.0) {
                RCLCPP_WARN(this->get_logger(),
                    ANSI_YELLOW "[go2_driver] 检测到时间戳跳变 (dt=%.3fs)，继续工作" ANSI_RESET, dt);
            }
        }
        prev_recv_stamp_ = last_recv_time_;
        prev_stamp_valid_ = true;

        // ================================================================
        // 构建 LegSensor 消息
        // ================================================================
        auto leg_msg = std::make_shared<go2_driver::msg::LegSensor>();

        // 添加标准 ROS2 时间戳
        leg_msg->header.stamp = this->now();
        leg_msg->header.frame_id = "base_link";

        // 从 motor_state[0..11] 提取关节数据
        for (int i = 0; i < 12; i++) {
            leg_msg->q[i] = msg->motor_state[i].q;
            leg_msg->dq[i] = msg->motor_state[i].dq;
            leg_msg->tau[i] = msg->motor_state[i].tau_est;

            // 电机数据异常检测：q 值超出 ±π 范围
            if (std::fabs(msg->motor_state[i].q) > M_PI) {
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                    ANSI_YELLOW "[go2_driver] 电机 %d 关节角度超出 ±π 范围: q=%.4f rad" ANSI_RESET,
                    i, msg->motor_state[i].q);
            }
        }

        // 从 foot_force[0..3] 提取足端接触力（int16 → float32）
        for (int i = 0; i < 4; i++) {
            leg_msg->foot_force[i] = static_cast<float>(msg->foot_force[i]);
        }

        // 直接透传 IMU 数据
        leg_msg->imu_state = msg->imu_state;

        // ================================================================
        // 发布逻辑
        // ================================================================
        if (publish_rate_hz_ > 0.0) {
            // 频率限制模式：缓存最新消息，由定时器发布
            std::lock_guard<std::mutex> lock(msg_mutex_);
            latest_msg_ = leg_msg;
        } else {
            // 即时转发模式：收到即发布
            pub_leg_sensor_->publish(*leg_msg);
            pub_count_++;
        }
    }

    // ========================================================================
    // 频率限制定时器回调：按固定频率发布最新数据
    // ========================================================================
    void rateTimerCallback()
    {
        std::lock_guard<std::mutex> lock(msg_mutex_);
        if (latest_msg_) {
            // 更新时间戳为当前发布时刻
            latest_msg_->header.stamp = this->now();
            pub_leg_sensor_->publish(*latest_msg_);
            pub_count_++;
            latest_msg_.reset();
        }
    }

    // ========================================================================
    // 数据中断检测（看门狗）
    // ========================================================================
    void watchdogCallback()
    {
        if (!first_msg_received_) {
            return;  // 尚未收到任何消息，不报警
        }

        double elapsed = (this->now() - last_recv_time_).seconds();
        if (elapsed > 2.0) {
            if (!data_gap_warned_) {
                RCLCPP_WARN(this->get_logger(),
                    ANSI_RED "[go2_driver] 数据中断！超过 %.1fs 未收到 LowState 消息" ANSI_RESET,
                    elapsed);
                data_gap_warned_ = true;
            }
        } else {
            if (data_gap_warned_) {
                RCLCPP_INFO(this->get_logger(),
                    ANSI_GREEN "[go2_driver] 数据恢复，LowState 消息重新连通" ANSI_RESET);
                data_gap_warned_ = false;
            }
        }
    }

    // ========================================================================
    // 统计信息输出（每 10 秒）
    // ========================================================================
    void statsCallback()
    {
        if (!first_msg_received_) {
            RCLCPP_INFO(this->get_logger(),
                ANSI_YELLOW "[go2_driver] 等待 LowState 消息中..." ANSI_RESET);
            return;
        }

        auto now = this->now();
        double dt = (now - stats_start_time_).seconds();
        if (dt < 0.001) return;

        uint64_t recv_delta = recv_count_ - stats_last_recv_;
        uint64_t pub_delta = pub_count_ - stats_last_pub_;
        double recv_hz = static_cast<double>(recv_delta) / dt;
        double pub_hz = static_cast<double>(pub_delta) / dt;

        RCLCPP_INFO(this->get_logger(),
            ANSI_CYAN "[go2_driver] 统计 | 接收: %lu 帧 (%.1f Hz) | 发布: %lu 帧 (%.1f Hz) | 总计接收: %lu, 总计发布: %lu" ANSI_RESET,
            recv_delta, recv_hz, pub_delta, pub_hz, recv_count_, pub_count_);

        stats_start_time_ = now;
        stats_last_recv_ = recv_count_;
        stats_last_pub_ = pub_count_;
    }

    // ========================================================================
    // 成员变量
    // ========================================================================

    // 参数
    std::string input_topic_;
    std::string output_topic_;
    double publish_rate_hz_ = 0.0;

    // ROS2 通信
    rclcpp::Subscription<unitree_go::msg::LowState>::SharedPtr sub_low_state_;
    rclcpp::Publisher<go2_driver::msg::LegSensor>::SharedPtr pub_leg_sensor_;

    // 定时器
    rclcpp::TimerBase::SharedPtr rate_timer_;      // 频率限制
    rclcpp::TimerBase::SharedPtr watchdog_timer_;   // 数据中断检测
    rclcpp::TimerBase::SharedPtr stats_timer_;      // 统计信息

    // 频率限制模式下的消息缓存
    std::mutex msg_mutex_;
    go2_driver::msg::LegSensor::SharedPtr latest_msg_;

    // 状态监控
    bool first_msg_received_ = false;
    rclcpp::Time last_recv_time_{0, 0, RCL_ROS_TIME};
    bool data_gap_warned_ = false;

    // 时间戳跳变检测
    rclcpp::Time prev_recv_stamp_{0, 0, RCL_ROS_TIME};
    bool prev_stamp_valid_ = false;

    // 统计计数
    uint64_t recv_count_ = 0;
    uint64_t pub_count_ = 0;
    rclcpp::Time stats_start_time_{0, 0, RCL_ROS_TIME};
    uint64_t stats_last_recv_ = 0;
    uint64_t stats_last_pub_ = 0;
};

// ============================================================================
// main 入口
// ============================================================================
int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<Go2DriverNode>();

    // 初始化统计起始时间
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
