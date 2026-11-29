// Copyright 2026 voidrobot
// SPDX-License-Identifier: Apache-2.0

#include "realsense_qcom_bolt/config.hpp"

#include <cassert>
#include <iostream>
#include <stdexcept>

using namespace realsense_qcom_bolt;

static void expect_throws(const NodeConfig& cfg, const char* label)
{
    bool threw = false;
    try
    {
        (void)resolve_pipeline_preset(cfg);
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }
    if (!threw)
    {
        std::cerr << "FAIL: expected invalid_argument for " << label << std::endl;
        std::abort();
    }
}

int main()
{
    // Profile parser
    {
        auto p = parse_stream_profile("848x480x60");
        assert(p.width == 848 && p.height == 480 && p.fps == 60);
        auto p2 = parse_stream_profile("1280,720,30");
        assert(p2.width == 1280 && p2.height == 720 && p2.fps == 30);
    }

    // bypass_only (RGB only, IR only, raw Depth only, RGB+Depth no GPU filters)
    {
        NodeConfig c;
        c.enable_color = true;
        c.enable_depth = false;
        c.align_depth_enable = false;
        c.pointcloud_enable = false;
        assert(resolve_pipeline_preset(c) == PipelinePreset::BYPASS_ONLY);
        assert(!preset_uses_vulkan(PipelinePreset::BYPASS_ONLY));

        c.enable_color = false;
        c.enable_infra1 = true;
        assert(resolve_pipeline_preset(c) == PipelinePreset::BYPASS_ONLY);
    }

    // rgb_depth (with GPU filter or clipping)
    {
        NodeConfig c;
        c.enable_color = true;
        c.enable_depth = true;
        c.align_depth_enable = false;
        c.pointcloud_enable = false;
        c.gpu_bilateral_enable = true;
        assert(resolve_pipeline_preset(c) == PipelinePreset::RGB_DEPTH);
    }

    // rgb_aligned_depth
    {
        NodeConfig c;
        c.enable_color = true;
        c.enable_depth = true;
        c.align_depth_enable = true;
        c.pointcloud_enable = false;
        assert(resolve_pipeline_preset(c) == PipelinePreset::RGB_ALIGNED_DEPTH);
    }

    // rgb_pc_depth_frame
    {
        NodeConfig c;
        c.enable_color = true;
        c.enable_depth = true;
        c.align_depth_enable = false;
        c.pointcloud_enable = true;
        assert(resolve_pipeline_preset(c) == PipelinePreset::RGB_PC_DEPTH_FRAME);
    }

    // rgb_aligned_pc_depth_frame
    {
        NodeConfig c;
        c.enable_color = true;
        c.enable_depth = true;
        c.align_depth_enable = true;
        c.pointcloud_enable = true;
        c.pointcloud_coord_frame = PointCloudCoordFrame::DEPTH;
        assert(resolve_pipeline_preset(c) == PipelinePreset::RGB_ALIGNED_PC_DEPTH_FRAME);
    }

    // rgb_aligned_pc_color_frame
    {
        NodeConfig c;
        c.enable_color = true;
        c.enable_depth = true;
        c.align_depth_enable = true;
        c.pointcloud_enable = true;
        c.pointcloud_coord_frame = PointCloudCoordFrame::COLOR;
        assert(resolve_pipeline_preset(c) == PipelinePreset::RGB_ALIGNED_PC_COLOR_FRAME);
    }

    // depth_pc_xyz
    {
        NodeConfig c;
        c.enable_color = false;
        c.enable_depth = true;
        c.align_depth_enable = false;
        c.pointcloud_enable = true;
        assert(resolve_pipeline_preset(c) == PipelinePreset::DEPTH_PC_XYZ);
    }

    // Fail-Fast checks
    {
        NodeConfig c;
        c.enable_color = false;
        c.enable_depth = false;
        c.align_depth_enable = false;
        c.pointcloud_enable = false;
        expect_throws(c, "no streams enabled");

        c.enable_color = true;
        c.pointcloud_enable = true;
        expect_throws(c, "pointcloud without depth");

        c.pointcloud_enable = false;
        c.align_depth_enable = true;
        expect_throws(c, "align without depth");

        c.enable_depth = true;
        c.align_depth_enable = false;
        c.color_format = "bgr8";
        expect_throws(c, "unsupported color format bgr8");

        c.color_format = "rgb8";
        c.enable_infra1 = true;
        c.infra_format = "uyvy";
        expect_throws(c, "unsupported infra format uyvy");

        c.enable_infra1 = false;
        c.pointcloud_enable = true;
        c.pointcloud_coord_frame = PointCloudCoordFrame::COLOR;
        expect_throws(c, "color coord_frame without align_depth");

        c.pointcloud_enable = false;
        c.pointcloud_coord_frame = PointCloudCoordFrame::DEPTH;
        c.initial_filter_params.rotation_deg = 90;
        expect_throws(c, "unsupported rotation_deg=90 Fail-Fast");

        c.initial_filter_params.rotation_deg = 180;
        expect_throws(c, "unsupported rotation_deg=180 Fail-Fast");

        c.initial_filter_params.rotation_deg = 0;
        c.enable_depth = false;
        c.gpu_bilateral_enable = true;
        expect_throws(c, "gpu filter without depth");
    }

    assert(parse_coord_frame("depth") == PointCloudCoordFrame::DEPTH);
    assert(parse_coord_frame("COLOR") == PointCloudCoordFrame::COLOR);
    assert(parse_unite_imu_method("copy") == UniteImuMethod::COPY);
    assert(parse_unite_imu_method("linear_interpolation") == UniteImuMethod::LINEAR_INTERPOLATION);
    assert(parse_unite_imu_method("none") == UniteImuMethod::NONE);

    // Sensor module & librealsense option name normalization (realsense-ros parity)
    assert(normalize_sensor_module_name("Stereo Module") == "depth_module");
    assert(normalize_sensor_module_name("L500 Depth Sensor") == "depth_module");
    assert(normalize_sensor_module_name("RGB Camera") == "rgb_camera");
    assert(normalize_sensor_module_name("Motion Module") == "motion_module");
    assert(normalize_rs2_option_name("Emitter Enabled") == "emitter_enabled");
    assert(normalize_rs2_option_name("Laser Power") == "laser_power");
    assert(normalize_rs2_option_name("Enable Auto Exposure") == "enable_auto_exposure");
    assert(normalize_rs2_option_name("Auto-Exposure Priority") == "auto_exposure_priority");
    assert(normalize_rs2_option_name("Exposure") == "exposure");
    assert(normalize_rs2_option_name("Gain") == "gain");

    std::cout << "ALL_CONFIG_ROUTER_TESTS_PASSED" << std::endl;
    return 0;
}
