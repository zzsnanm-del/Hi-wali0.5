#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "tf2/exceptions.h"
#include "tf2_sensor_msgs/tf2_sensor_msgs.h"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"

class CloudAccumulation final : public rclcpp::Node
{
public:
  CloudAccumulation()
  : Node("cloud_accumulation")
  {
    const int requested_frames = this->declare_parameter<int>("accumulation_frames", 15);
    accumulation_frames_ = static_cast<std::size_t>(requested_frames > 0 ? requested_frames : 1);
    output_frame_ = this->declare_parameter<std::string>("output_frame", "map");

    rclcpp::QoS reliable_sensor_qos = rclcpp::SensorDataQoS();
    reliable_sensor_qos.reliable();

    current_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
      "cloud_current", reliable_sensor_qos);
    map_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
      "cloud_map", reliable_sensor_qos);

    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);

    cloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
      "cloud_in", rclcpp::SensorDataQoS(),
      std::bind(&CloudAccumulation::cloud_callback, this, std::placeholders::_1));
  }

private:
  void cloud_callback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg)
  {
    if (msg->data.empty() || msg->width == 0 || msg->point_step == 0) {
      return;
    }

    // The Unitree device clock is offset from the Jetson clock.  Use receipt
    // time consistently for TF and for the messages consumed by Nav2.
    const auto now = this->get_clock()->now();

    auto current = *msg;
    current.header.stamp = now;
    current_pub_->publish(current);

    geometry_msgs::msg::TransformStamped transform;
    try {
      // Use the latest available map pose.  The input cloud is cloud_base,
      // so this resolves map -> odom -> base_link through AMCL and go2_base.
      transform = tf_buffer_->lookupTransform(
        output_frame_, current.header.frame_id, tf2::TimePointZero,
        tf2::durationFromSec(0.05));
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Waiting for %s -> %s; map cloud is not accumulated yet: %s",
        output_frame_.c_str(), current.header.frame_id.c_str(), ex.what());
      return;
    }

    sensor_msgs::msg::PointCloud2 transformed;
    try {
      tf2::doTransform(current, transformed, transform);
    } catch (const std::exception & ex) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Could not transform cloud to %s: %s", output_frame_.c_str(), ex.what());
      return;
    }

    transformed.header.stamp = now;
    transformed.header.frame_id = output_frame_;
    map_clouds_.push_back(std::move(transformed));
    if (map_clouds_.size() > accumulation_frames_) {
      map_clouds_.erase(map_clouds_.begin());
    }

    sensor_msgs::msg::PointCloud2 merged = map_clouds_.front();
    merged.header.stamp = now;
    merged.header.frame_id = output_frame_;
    merged.height = 1;
    merged.width = 0;
    merged.row_step = 0;
    merged.data.clear();

    for (const auto & cloud : map_clouds_) {
      // All clouds come from the same lidar and therefore have identical
      // fields/point_step.  Skip an unexpected layout rather than corrupting
      // the PointCloud2 byte stream.
      if (cloud.point_step != merged.point_step || cloud.fields.size() != merged.fields.size()) {
        continue;
      }
      merged.width += cloud.width * cloud.height;
      merged.data.insert(merged.data.end(), cloud.data.begin(), cloud.data.end());
    }
    merged.row_step = static_cast<uint32_t>(merged.data.size());
    map_pub_->publish(merged);
  }

  std::size_t accumulation_frames_;
  std::string output_frame_;
  std::vector<sensor_msgs::msg::PointCloud2> map_clouds_;

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr current_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr map_pub_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<CloudAccumulation>());
  rclcpp::shutdown();
  return 0;
}
