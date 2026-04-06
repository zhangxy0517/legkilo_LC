#include <memory>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "livox_ros_driver2/msg/custom_msg.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"

class LivoxCustomMsgToPointCloud2Node : public rclcpp::Node
{
public:
  LivoxCustomMsgToPointCloud2Node()
  : Node("livox_custommsg_to_pointcloud2")
  {
    input_topic_ = this->declare_parameter<std::string>("input_topic", "/livox/lidar");
    output_topic_ = this->declare_parameter<std::string>("output_topic", "/livox/points");
    frame_id_ = this->declare_parameter<std::string>("frame_id", "");
    qos_depth_ = this->declare_parameter<int>("qos_depth", 10);

    // 订阅端 QoS：使用 RELIABLE + VOLATILE 以兼容 rosbag2 回放
    // （bag 录制时 livox_ros_driver2 使用 RELIABLE + VOLATILE）
    rclcpp::QoS sub_qos(qos_depth_);
    sub_qos.reliability(rclcpp::ReliabilityPolicy::Reliable);
    sub_qos.durability(rclcpp::DurabilityPolicy::Volatile);

    // 发布端 QoS：使用默认 RELIABLE + VOLATILE，与下游节点兼容
    rclcpp::QoS pub_qos(qos_depth_);
    pub_qos.reliability(rclcpp::ReliabilityPolicy::Reliable);
    pub_qos.durability(rclcpp::DurabilityPolicy::Volatile);

    pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(output_topic_, pub_qos);

    sub_ = this->create_subscription<livox_ros_driver2::msg::CustomMsg>(
      input_topic_,
      sub_qos,
      std::bind(&LivoxCustomMsgToPointCloud2Node::callback, this, std::placeholders::_1));

    RCLCPP_INFO(this->get_logger(), "Subscribed to: %s", input_topic_.c_str());
    RCLCPP_INFO(this->get_logger(), "Publishing PointCloud2 to: %s", output_topic_.c_str());
  }

private:
  void callback(const livox_ros_driver2::msg::CustomMsg::SharedPtr msg)
  {
    sensor_msgs::msg::PointCloud2 cloud;

    cloud.header = msg->header;
    if (!frame_id_.empty()) {
      cloud.header.frame_id = frame_id_;
    }

    cloud.height = 1;
    cloud.width = static_cast<uint32_t>(msg->point_num);
    cloud.is_bigendian = false;
    cloud.is_dense = true;

    sensor_msgs::PointCloud2Modifier modifier(cloud);
    modifier.setPointCloud2Fields(
      6,
      "x", 1, sensor_msgs::msg::PointField::FLOAT32,
      "y", 1, sensor_msgs::msg::PointField::FLOAT32,
      "z", 1, sensor_msgs::msg::PointField::FLOAT32,
      "intensity", 1, sensor_msgs::msg::PointField::FLOAT32,
      "ring", 1, sensor_msgs::msg::PointField::UINT16,
      "time", 1, sensor_msgs::msg::PointField::FLOAT32
    );
    modifier.resize(msg->points.size());

    sensor_msgs::PointCloud2Iterator<float> iter_x(cloud, "x");
    sensor_msgs::PointCloud2Iterator<float> iter_y(cloud, "y");
    sensor_msgs::PointCloud2Iterator<float> iter_z(cloud, "z");
    sensor_msgs::PointCloud2Iterator<float> iter_intensity(cloud, "intensity");
    sensor_msgs::PointCloud2Iterator<uint16_t> iter_ring(cloud, "ring");
    sensor_msgs::PointCloud2Iterator<float> iter_time(cloud, "time");

    for (const auto & pt : msg->points) {
      *iter_x = pt.x;
      *iter_y = pt.y;
      *iter_z = pt.z;
      *iter_intensity = static_cast<float>(pt.reflectivity);
      *iter_ring = static_cast<uint16_t>(pt.line);
      *iter_time = static_cast<float>(pt.offset_time) * 1e-9f;  // ns -> s

      ++iter_x;
      ++iter_y;
      ++iter_z;
      ++iter_intensity;
      ++iter_ring;
      ++iter_time;
    }

    pub_->publish(cloud);
  }

private:
  std::string input_topic_;
  std::string output_topic_;
  std::string frame_id_;
  int qos_depth_;

  rclcpp::Subscription<livox_ros_driver2::msg::CustomMsg>::SharedPtr sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<LivoxCustomMsgToPointCloud2Node>());
  rclcpp::shutdown();
  return 0;
}