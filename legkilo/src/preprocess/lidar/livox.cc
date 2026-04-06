#include "preprocess/lidar_processing.h"

namespace legkilo {

void LidarProcessing::livoxHandler(const sensor_msgs::msg::PointCloud2::SharedPtr& msg, common::LidarScan& lidar_scan) {
    lidar_scan.cloud_.reset(new PointCloudType());

    pcl::PointCloud<livox_ros::Point> cloud_pcl_raw;
    pcl::fromROSMsg(*msg, cloud_pcl_raw);

    if (cloud_pcl_raw.points.empty()) {
        LOG(WARNING) << "Livox: 收到空点云帧，跳过处理";
        return;
    }

    float first_point_time = config_.time_scale_ * cloud_pcl_raw.points.front().time;
    float last_point_time = config_.time_scale_ * cloud_pcl_raw.points.back().time;

    // 计算帧起始和结束的绝对时间
    lidar_scan.lidar_begin_time_ = rclcpp::Time(msg->header.stamp).seconds() + first_point_time;
    lidar_scan.lidar_end_time_ = rclcpp::Time(msg->header.stamp).seconds() + last_point_time;

    int cloud_size = cloud_pcl_raw.points.size();
    lidar_scan.cloud_->points.reserve(cloud_size);

    for (int i = 0; i < cloud_size; ++i) {
        // 降采样：每 filter_num_ 个点取一个
        if ((i % config_.filter_num_) || blindCheck(cloud_pcl_raw.points[i])) continue;

        PointType added_point;
        added_point.x = cloud_pcl_raw.points[i].x;
        added_point.y = cloud_pcl_raw.points[i].y;
        added_point.z = cloud_pcl_raw.points[i].z;
        added_point.intensity = cloud_pcl_raw.points[i].intensity;

        // curvature 字段存储该点相对于帧起始时间的偏移量（秒）
        float cur_point_time = config_.time_scale_ * cloud_pcl_raw.points[i].time;
        added_point.curvature = std::round((cur_point_time - first_point_time) * 500.0f) / 500.0f;

        lidar_scan.cloud_->points.push_back(added_point);
    }
}

}  // namespace legkilo
