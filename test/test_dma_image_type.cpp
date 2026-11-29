// Copyright 2026 voidrobot
// SPDX-License-Identifier: Apache-2.0

#include "realsense_qcom_bolt/config.hpp"
#include "realsense_qcom_bolt/dma_image_type.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace realsense_qcom_bolt;

static void verify_roundtrip(uint32_t width, uint32_t height, const std::string& encoding)
{
    const uint32_t bpp = bytes_per_pixel_for_encoding(encoding);
    assert(bpp > 0u);

    sensor_msgs::msg::Image src;
    src.header.frame_id = "camera_infra1_optical_frame";
    src.header.stamp.sec = 123;
    src.header.stamp.nanosec = 456789;
    src.width = width;
    src.height = height;
    src.encoding = encoding;
    src.is_bigendian = 0;
    src.step = width * bpp;
    src.data.resize(static_cast<std::size_t>(src.step) * height);

    for (std::size_t i = 0; i < src.data.size(); ++i)
    {
        src.data[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    }

    DmaImage custom;
    rclcpp::TypeAdapter<DmaImage, sensor_msgs::msg::Image>::convert_to_custom(src, custom);
    assert(custom.dmabuf != nullptr);
    assert(custom.dmabuf->fd() > 0);
    assert(custom.width == width);
    assert(custom.height == height);
    assert(custom.encoding == encoding);
    assert(custom.step >= src.step);
    assert((custom.step % 64u) == 0u);

    sensor_msgs::msg::Image dst;
    rclcpp::TypeAdapter<DmaImage, sensor_msgs::msg::Image>::convert_to_ros_message(custom, dst);
    assert(dst.header.frame_id == src.header.frame_id);
    assert(dst.header.stamp.sec == src.header.stamp.sec);
    assert(dst.header.stamp.nanosec == src.header.stamp.nanosec);
    assert(dst.width == src.width);
    assert(dst.height == src.height);
    assert(dst.encoding == src.encoding);
    assert(dst.step == src.step);
    assert(dst.data == src.data);
}

int main()
{
    assert(align_dma_stride(848, 64) == 896);
    assert(align_dma_stride(640, 64) == 640);
    assert(bytes_per_pixel_for_encoding("mono8") == 1u);
    assert(bytes_per_pixel_for_encoding("mono16") == 2u);
    assert(bytes_per_pixel_for_encoding("16UC1") == 2u);

    // Non-64B-aligned width (848) and 64B-aligned width (640)
    verify_roundtrip(848, 480, sensor_msgs::image_encodings::MONO8);
    verify_roundtrip(640, 360, sensor_msgs::image_encodings::MONO16);
    verify_roundtrip(424, 240, sensor_msgs::image_encodings::TYPE_16UC1);

    // Error-path invariants: null or undersized DMA-BUF must yield empty consistent Image (width=height=step=0)
    {
        DmaImage bad;
        bad.width = 848;
        bad.height = 480;
        bad.step = 896;
        bad.encoding = sensor_msgs::image_encodings::MONO8;
        bad.dmabuf = nullptr;

        sensor_msgs::msg::Image dst;
        dst.width = 999;
        dst.height = 999;
        dst.step = 999;
        rclcpp::TypeAdapter<DmaImage, sensor_msgs::msg::Image>::convert_to_ros_message(bad, dst);
        assert(dst.width == 0u && dst.height == 0u && dst.step == 0u && dst.data.empty());

        // Undersized DMA-BUF (16 bytes for 848x480 mono8)
        bad.dmabuf = lib_mem_dmabuf::DmaBuffer::alloc(16, defaults::kDefaultDmaHeapPath);
        assert(bad.dmabuf != nullptr && bad.dmabuf->map());
        rclcpp::TypeAdapter<DmaImage, sensor_msgs::msg::Image>::convert_to_ros_message(bad, dst);
        assert(dst.width == 0u && dst.height == 0u && dst.step == 0u && dst.data.empty());
    }

    assert(bytes_per_pixel_for_encoding("unsupported_fmt") == 0u);

    std::cout << "ALL_DMA_IMAGE_TYPE_TESTS_PASSED" << std::endl;
    return 0;
}
