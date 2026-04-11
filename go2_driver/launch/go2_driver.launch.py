"""
go2_driver launch 文件
将 Unitree GO2 的 LowState 转换为带标准时间戳的 LegSensor 消息

用法:
  ros2 launch go2_driver go2_driver.launch.py
  ros2 launch go2_driver go2_driver.launch.py input_topic:=/lowstate output_topic:=/leg_sensor publish_rate_hz:=500.0
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # 声明 launch 参数
    input_topic_arg = DeclareLaunchArgument(
        'input_topic',
        default_value='/lowstate',
        description='LowState 输入话题名'
    )

    output_topic_arg = DeclareLaunchArgument(
        'output_topic',
        default_value='/leg_sensor',
        description='LegSensor 输出话题名'
    )

    publish_rate_hz_arg = DeclareLaunchArgument(
        'publish_rate_hz',
        default_value='0.0',
        description='发布频率限制 (Hz)，0.0 表示不限制（收到即转发）'
    )

    # 创建节点
    go2_driver_node = Node(
        package='go2_driver',
        executable='go2_driver_node',
        name='go2_driver_node',
        output='screen',
        parameters=[{
            'input_topic': LaunchConfiguration('input_topic'),
            'output_topic': LaunchConfiguration('output_topic'),
            'publish_rate_hz': LaunchConfiguration('publish_rate_hz'),
        }],
    )

    return LaunchDescription([
        input_topic_arg,
        output_topic_arg,
        publish_rate_hz_arg,
        go2_driver_node,
    ])
