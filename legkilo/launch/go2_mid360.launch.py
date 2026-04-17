import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    # 获取包目录
    pkg_share = get_package_share_directory('legkilo')

    # 声明 launch 参数
    config_file_arg = DeclareLaunchArgument(
        'config_file',
        default_value=os.path.join(pkg_share, 'config', 'go2_mid360.yaml'),
        description='Path to the YAML config file'
    )

    # 文件路径
    rviz_config_file = os.path.join(pkg_share, 'rviz', 'legkilo_ros2.rviz')

    # Livox CustomMsg -> PointCloud2 转换节点
    livox_converter_node = Node(
        package='livox_ros_driver2',
        executable='livox_custommsg_to_pointcloud2_node',
        name='livox_custommsg_to_pointcloud2',
        output='screen',
        parameters=[{
            'input_topic': '/livox/lidar',
            'output_topic': '/livox/points',
            'qos_depth': 10,
        }],
    )

    # Legkilo SLAM 节点
    # sigterm_timeout / sigkill_timeout：给离线地形提取等析构操作留足时间
    legkilo_node = Node(
        package='legkilo',
        executable='legkilo_node',
        name='legkilo_node',
        output='screen',
        arguments=['--config_file', LaunchConfiguration('config_file')],
        sigterm_timeout='60',
        sigkill_timeout='120',
    )

    # RViz 可视化节点
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz',
        arguments=['-d', rviz_config_file],
        output='screen',
    )

    return LaunchDescription([
        config_file_arg,
        livox_converter_node,
        legkilo_node,
        rviz_node,
    ])
