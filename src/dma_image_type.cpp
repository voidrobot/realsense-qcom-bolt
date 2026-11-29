// Copyright 2026 voidrobot
// SPDX-License-Identifier: Apache-2.0

#include "realsense_qcom_bolt/dma_image_type.hpp"

#ifdef BUILD_WITH_QIRP

#include "realsense_qcom_bolt/config.hpp"
#include "realsense_qcom_bolt/math_utils.hpp"

#include <cstring>
#include <stdexcept>

namespace
{
void reset_empty_ros_image(sensor_msgs::msg::Image& dst)
{
    dst.width = 0u;
    dst.height = 0u;
    dst.step = 0u;
    dst.data.clear();
}
}  // namespace

void rclcpp::TypeAdapter<realsense_qcom_bolt::DmaImage, sensor_msgs::msg::Image>::convert_to_ros_message(
    const custom_type& source,
    ros_message_type& destination)
{
    destination.header = source.header;
    destination.encoding = source.encoding;
    destination.is_bigendian = 0;

    const uint32_t bpp = realsense_qcom_bolt::bytes_per_pixel_for_encoding(source.encoding);
    if (bpp == 0u || source.width == 0u || source.height == 0u || !source.dmabuf)
    {
        reset_empty_ros_image(destination);
        return;
    }

    const std::size_t row_bytes = static_cast<std::size_t>(source.width) * bpp;
    const std::size_t src_stride =
        (source.step >= row_bytes) ? static_cast<std::size_t>(source.step) : row_bytes;
    const std::size_t required_src = src_stride * static_cast<std::size_t>(source.height);

    if (!source.dmabuf->addr() && !source.dmabuf->map())
    {
        reset_empty_ros_image(destination);
        return;
    }
    if (source.dmabuf->size() < 0 || static_cast<std::size_t>(source.dmabuf->size()) < required_src)
    {
        reset_empty_ros_image(destination);
        return;
    }

    destination.width = source.width;
    destination.height = source.height;
    destination.step = static_cast<uint32_t>(row_bytes);
    destination.data.resize(row_bytes * static_cast<std::size_t>(source.height));

    source.dmabuf->sync_start();
    realsense_qcom_bolt::copy_image_2d(
        destination.data.data(), row_bytes,
        source.dmabuf->addr(), src_stride,
        row_bytes, static_cast<int>(source.height));
    source.dmabuf->sync_end();
}

void rclcpp::TypeAdapter<realsense_qcom_bolt::DmaImage, sensor_msgs::msg::Image>::convert_to_custom(
    const ros_message_type& source,
    custom_type& destination)
{
    destination.header = source.header;
    destination.width = source.width;
    destination.height = source.height;
    destination.encoding = source.encoding;

    const uint32_t bpp = realsense_qcom_bolt::bytes_per_pixel_for_encoding(source.encoding);
    if (bpp == 0u || source.width == 0u || source.height == 0u || source.data.empty())
    {
        destination.step = 0u;
        destination.dmabuf.reset();
        return;
    }

    const std::size_t row_bytes = static_cast<std::size_t>(source.width) * bpp;
    const std::size_t src_stride =
        (source.step >= row_bytes) ? static_cast<std::size_t>(source.step) : row_bytes;
    if (source.data.size() < src_stride * static_cast<std::size_t>(source.height))
    {
        destination.step = 0u;
        destination.dmabuf.reset();
        return;
    }

    const uint32_t dst_stride = realsense_qcom_bolt::align_dma_stride(static_cast<uint32_t>(row_bytes), 64u);
    const std::size_t total_bytes = static_cast<std::size_t>(dst_stride) * static_cast<std::size_t>(source.height);
    auto buf = lib_mem_dmabuf::DmaBuffer::alloc(
        total_bytes, realsense_qcom_bolt::defaults::kDefaultDmaHeapPath);
    if (!buf || !buf->map())
    {
        throw std::runtime_error("DmaImage::convert_to_custom: failed to allocate/map DMA-BUF");
    }

    buf->sync_start();
    realsense_qcom_bolt::copy_image_2d(
        buf->addr(), static_cast<std::size_t>(dst_stride),
        source.data.data(), src_stride,
        row_bytes, static_cast<int>(source.height));
    buf->sync_end();

    destination.step = dst_stride;
    destination.dmabuf = std::move(buf);
}

#endif
