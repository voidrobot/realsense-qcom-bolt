// Copyright 2026 voidrobot
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#ifdef BUILD_WITH_QIRP
#include <lib_mem_dmabuf/dmabuf.hpp>
#include <rclcpp/type_adapter.hpp>
#endif

namespace realsense_qcom_bolt
{

inline uint32_t bytes_per_pixel_for_encoding(const std::string& encoding)
{
    try
    {
        const int bits = sensor_msgs::image_encodings::bitDepth(encoding);
        const int ch = sensor_msgs::image_encodings::numChannels(encoding);
        if (bits > 0 && (bits % 8) == 0 && ch > 0)
        {
            return static_cast<uint32_t>((bits / 8) * ch);
        }
    }
    catch (const std::runtime_error&)
    {
    }
    return 0u;
}

inline uint32_t align_dma_stride(uint32_t row_bytes, uint32_t alignment = 64u)
{
    if (alignment <= 1u)
        return row_bytes;
    return ((row_bytes + alignment - 1u) / alignment) * alignment;
}

#ifdef BUILD_WITH_QIRP

// Custom DMA-BUF Zero-Copy image type for encodings not supported by
// qrb_ros_transport_image_type (e.g., mono8, mono16, 16UC1).
// Interoperable with standard sensor_msgs/msg/Image subscribers via rclcpp::TypeAdapter.
struct DmaImage
{
    std_msgs::msg::Header header;
    uint32_t width{0};
    uint32_t height{0};
    uint32_t step{0};
    std::string encoding;
    std::shared_ptr<lib_mem_dmabuf::DmaBuffer> dmabuf;
};

#endif

}  // namespace realsense_qcom_bolt

#ifdef BUILD_WITH_QIRP

template <>
struct rclcpp::TypeAdapter<realsense_qcom_bolt::DmaImage, sensor_msgs::msg::Image>
{
    using is_specialized = std::true_type;
    using custom_type = realsense_qcom_bolt::DmaImage;
    using ros_message_type = sensor_msgs::msg::Image;

    static void convert_to_ros_message(const custom_type& source, ros_message_type& destination);
    static void convert_to_custom(const ros_message_type& source, custom_type& destination);
};

RCLCPP_USING_CUSTOM_TYPE_AS_ROS_MESSAGE_TYPE(realsense_qcom_bolt::DmaImage,
                                             sensor_msgs::msg::Image);

#endif
