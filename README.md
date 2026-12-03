# realsense_qcom_bolt

**Low-latency Intel RealSense RGB-D node for Qualcomm Dragonwing platforms built on Vulkan 1.3 Compute and Qualcomm QIRP DMA-BUF Zero-Copy.**

[![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?style=flat-square)](https://docs.ros.org/en/jazzy/)
[![Vulkan 1.3](https://img.shields.io/badge/Vulkan-1.3%20Compute-AC162C?style=flat-square)](https://www.vulkan.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square)](LICENSE)

Most modern robotics SoCs integrate a capable GPU, yet robots typically run headless, leaving that GPU largely idle. Meanwhile, RGB-D processing such as depth-to-color alignment, pointcloud generation, and depth filtering places a heavy load on the CPU.

While the official `realsense-ros` package provides full-featured RealSense support on the CPU, `realsense_qcom_bolt` offloads that core RGB-D workload to the idle GPU via a fused Vulkan 1.3 Compute pipeline and Qualcomm QIRP DMA-BUF Zero-Copy, reducing CPU utilization and end-to-end latency without sacrificing RGB-D throughput.

> [!NOTE]
> This package is part of the [**realsense-ros2-qcom**](https://github.com/voidrobot/realsense-ros2-qcom) stack, which bundles `realsense_qcom_bolt`, a QIRP DMA-BUF fork of `realsense-ros`, local `rsusb` builds, one-shot setup scripts, and the full benchmark suite.

---

## Key Features

- **Fused GPU Compute Pipeline**: Executes color conversion (`YUYV → RGB8`), optional depth filtering (bilateral, temporal, range clipping), depth-to-color alignment, and pointcloud deprojection in a single `VkCommandBuffer` submission per frameset.
- **QIRP DMA-BUF Zero-Copy**: Imports pre-allocated DMA-BUF buffer pool slots into Vulkan (`VK_KHR_external_memory_fd`) so the GPU writes `rgb8` images and `xyzrgb`/`xyz` pointclouds directly into transport memory (`qrb_ros::transport`), avoiding CPU staging copies. Stereo IR (`mono8`/`mono16`) streams use a custom `realsense_qcom_bolt::DmaImage` `TypeAdapter` over `lib_mem_dmabuf` for the same zero-copy `fd` path.
- **Static Pipeline Presets**: Validates startup parameters (fail-fast) and binds a static compute graph with no runtime buffer reallocation. Bypass mode skips Vulkan initialization entirely (`0 VRAM`).
- **Standard ROS 2 Fallback**: Compiles and runs on non-Qualcomm Vulkan hosts with standard `sensor_msgs` when `-DBUILD_WITH_QIRP=OFF`.

---

## Architecture

<p align="center">
  <img src="asset/architecture.png" alt="realsense_qcom_bolt Architecture" width="900" />
</p>

`realsense_qcom_bolt` uses `librealsense` strictly for raw stream capture and offloads RGB-D processing to a static Vulkan 1.3 Compute pipeline running in a single `VkCommandBuffer` with device-local intermediates. Outputs are written directly to pre-mapped QIRP DMA-BUF slots for zero-copy handoff to downstream GPU/NPU nodes within the same ROS 2 component container.

---

## Performance (Intel RealSense D455)

Measured on **Arduino VENTUNO Q** (`QCS8275`, Ubuntu 24.04.5 LTS, kernel `6.8.0-1090-qcom`, ROS 2 Jazzy, USB 3.2 `5 Gbps`).
Workload: simultaneous **RGB (`rgb8`) + Aligned Depth (`16UC1`) + Colorized PointCloud (`xyzrgb`)** (`rgb_aligned_pc_depth_frame`), 3-run mean (`8 s` warmup, `30 s` measurement).

| Profile (`Backend`) | Stack | RGB (Hz / ms) | Aligned Depth (Hz / ms) | PointCloud (Hz / ms) | DMA-BUF (RGB/PC) | Total CPU (%) | CPU/Frame (ms) | RSS (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `640x360@90` (`v4l2`) | Official `realsense-ros` (Inter-Process) | 89.58 / 29.6 | 85.78 / 19.0 | 85.80 / 28.1 | 0% | 228.9 | 26.67 | 543.5 |
| | Official `realsense-ros` (Intra-Process) | 89.84 / 17.3 | 87.28 / 14.5 | 87.28 / 17.2 | 0% | 108.5 | 12.43 | 273.2 |
| | **`realsense_qcom_bolt` (Vulkan + QIRP)** | **89.84 / 15.8** | **89.84 / 16.0** | **89.84 / 16.0** | **100%** | **44.8** | **4.98** | **267.8** |
| `848x480@60` (`v4l2`) | Official `realsense-ros` (Inter-Process) | 56.93 / 75.8 | 56.82 / 59.0 | 56.83 / 73.9 | 0% | 227.1 | 39.96 | 664.4 |
| | Official `realsense-ros` (Intra-Process) | 59.66 / 27.6 | 59.24 / 23.1 | 59.26 / 27.6 | 0% | 105.3 | 17.77 | 296.2 |
| | **`realsense_qcom_bolt` (Vulkan + QIRP)** | **57.76 / 24.9** | **57.76 / 25.2** | **57.76 / 25.2** | **100%** | **35.1** | **6.08** | **271.9** |
| `1280x720@30` (`rsusb`) | Official `realsense-ros` (Inter-Process) | 29.21 / 190.8 | 25.03 / 161.0 | 25.04 / 191.1 | 0% | 219.3 | 87.66 | 876.9 |
| | Official `realsense-ros` (Intra-Process) | 30.07 / 56.0 | 29.20 / 45.0 | 29.20 / 55.3 | 0% | 109.8 | 37.60 | 412.1 |
| | **`realsense_qcom_bolt` (Vulkan + QIRP)** | **29.63 / 49.5** | **29.63 / 50.8** | **29.63 / 50.8** | **100%** | **41.8** | **14.10** | **322.4** |

- **`Hz / ms`**: Received frame rate and mean end-to-end latency from hardware capture timestamp (`header.stamp`) to subscriber callback.
- **`DMA-BUF (RGB/PC)`**: Percentage of RGB and PointCloud frames received via a valid kernel DMA-BUF file descriptor (`fd > 0`).
- **`Total CPU (%)`**: Combined CPU utilization of publisher and subscriber processes (`100%` = 1 full core).
- **`CPU/Frame (ms)`**: CPU time spent per PointCloud frame (`Total CPU (%) × 10 / PointCloud Hz`).
- **`RSS (MB)`**: Mean combined resident memory (`VmRSS`) of publisher and subscriber processes.

### Live Demo

<p align="center">
  <a href="https://youtu.be/ywqa3eeCz9U">
    <img src="https://img.youtube.com/vi/ywqa3eeCz9U/maxresdefault.jpg" alt="realsense_qcom_bolt vs Official realsense-ros Live Benchmark Demo" width="800" />
  </a>
</p>

Live comparison of official `realsense-ros` vs. `realsense_qcom_bolt` at `848x480@60` and `1280x720@30` on Arduino VENTUNO Q ([Watch on YouTube](https://youtu.be/ywqa3eeCz9U)).

> [!NOTE]
> The table above reports local-only benchmark runs. CPU readings shown in the video (`90.8%` at `848x480@60`, `117.4%` at `1280x720@30`) additionally include live 30 Hz downsampled RGB + PointCloud2 preview publishing (`--preview`) over 1 Gbps Ethernet for remote RViz2 visualization.

---

## Pipeline Presets

The node deterministically selects one preset at startup from stream and processing parameters:

| Preset | Active Outputs | PointCloud Frame | Vulkan |
| :---: | :--- | :---: | :---: |
| `bypass_only` | Raw streams only (Color / Depth / IR / IMU) | — | Off (`0 VRAM`) |
| `rgb_depth` | RGB + filtered Depth | — | On |
| `rgb_aligned_depth` | RGB + Aligned Depth | — | On |
| `rgb_pc_depth_frame` | RGB + Colorized PointCloud | `depth` | On |
| `rgb_aligned_pc_depth_frame` | RGB + Aligned Depth + Colorized PointCloud | `depth` | On |
| `rgb_aligned_pc_color_frame` | RGB + Aligned Depth + Colorized PointCloud | `color` | On |
| `depth_pc_xyz` | Depth + XYZ PointCloud (no Color) | `depth` | On |

---

## Build & Quick Start

> For a full turnkey setup (udev rules, local `rsusb` backend for `1280x720@30`, `realsense-ros` QIRP, and benchmark suite), clone [**realsense-ros2-qcom**](https://github.com/voidrobot/realsense-ros2-qcom) and run `./scripts/build_all.sh`.

### Build

```bash
source /opt/ros/jazzy/setup.bash

# Qualcomm QIRP (VENTUNO Q)
colcon build --packages-select realsense_qcom_bolt \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_QIRP=ON

# Standard ROS 2 + Vulkan host (without QIRP)
colcon build --packages-select realsense_qcom_bolt \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_QIRP=OFF
```

### Launch

```bash
source install/setup.bash

# Default: 848x480@60, RGB + Aligned Depth + PointCloud, QIRP DMA-BUF enabled
ros2 launch realsense_qcom_bolt bolt.launch.py

# Color-frame pointcloud at 640x360@90
ros2 launch realsense_qcom_bolt bolt.launch.py \
  color_profile:=640x360x90 depth_profile:=640x360x90 coord_frame:=color

# Runtime hardware option control (e.g., disable IR projector for stereo VIO)
ros2 param set /camera/camera depth_module.emitter_enabled 0
```

---

## Topics & Parameters

### Published Topics

| Topic | Type (`QIRP ON` / `OFF`) | Condition |
| :--- | :--- | :--- |
| `~/color/image_raw` | `qrb_ros::transport::type::Image` / `sensor_msgs/Image` (`rgb8`) | `enable_color:=true` |
| `~/depth/image_rect_raw` | `sensor_msgs/Image` (`16UC1`) | `enable_depth:=true` |
| `~/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` (`16UC1`) | `align_depth.enable:=true` |
| `~/depth/color/points` | `qrb_ros::transport::type::PointCloud2` / `sensor_msgs/PointCloud2` | `coord_frame:=depth` (`enable_color:=true`) |
| `~/aligned_depth_to_color/points` | `qrb_ros::transport::type::PointCloud2` / `sensor_msgs/PointCloud2` | `coord_frame:=color` |
| `~/depth/points` | `qrb_ros::transport::type::PointCloud2` / `sensor_msgs/PointCloud2` | `enable_color:=false` |
| `~/infra1/image_rect_raw`, `~/infra2/image_rect_raw` | `realsense_qcom_bolt::DmaImage` / `sensor_msgs/Image` (`mono8` / `mono16`) | `enable_infra1/2:=true` |
| `~/gyro/sample`, `~/accel/sample`, `~/imu` | `sensor_msgs/Imu` | `enable_gyro/accel:=true` |

- **CameraInfo & Static TF**: Each enabled image stream publishes its matching `*/camera_info` (including stereo `infra2` projection `P[3]`/`P[7]` and `plumb_bob`/`equidistant` distortion models). When `publish_tf:=true`, static optical transforms are broadcast for all active streams (`color`, `depth`, `infra1`, `infra2`, `gyro`, `accel`, `imu`) following `realsense-ros` conventions.

### Key Parameters

| Parameter | Default | Mutability | Description |
| :--- | :--- | :---: | :--- |
| `rgb_camera.color_profile` / `depth_module.depth_profile` | `848x480x60` | Startup | Stream resolution and FPS (`WxHxFPS`) |
| `align_depth.enable` / `pointcloud.enable` | `true` / `true` | Startup | Enables alignment and pointcloud stages |
| `pointcloud.coord_frame` | `depth` | Startup | PointCloud coordinate frame: `depth` or `color` |
| `use_qirp_transport` | `false` (`true` in launch) | Startup | Enables QIRP DMA-BUF Zero-Copy transport |
| `qirp_dmabuf_pool_size` | `8` (`0`–`32`) | Startup | Pre-mapped DMA-BUF buffer pool size (slots) |
| `gpu_filter.bilateral_enable` / `gpu_filter.temporal_enable` | `false` / `false` | Startup | Enables GPU depth filter passes |
| `min_depth_m` / `clipping_distance` | `0.10` / `-1.0` | Runtime | Depth range bounds in meters (`<= 0` disables max clip) |
| `gpu_filter.bilateral_sigma_spatial` / `bilateral_sigma_range` | `2.0` / `0.05` | Runtime | Bilateral filter spatial and range sigma |
| `gpu_filter.temporal_alpha` / `temporal_delta` | `0.4` / `0.05` | Runtime | Temporal filter alpha and delta threshold (m) |
| `depth_module.*` / `rgb_camera.*` / `motion_module.*` | Device default | Runtime | Dynamic `librealsense` hardware options (e.g., `depth_module.emitter_enabled`, `depth_module.laser_power`, `depth_module.exposure`, `rgb_camera.enable_auto_exposure`) |

---

## Zero-Copy IR Image Type (`DmaImage`)

Qualcomm's `qrb_ros::transport::type::Image` supports `rgb8` and `nv12` only. For IR stereo (`mono8` / `mono16`), `realsense_qcom_bolt` provides a REP-2007 `rclcpp::TypeAdapter` mapping `realsense_qcom_bolt::DmaImage` ↔ `sensor_msgs::msg::Image` (`realsense_qcom_bolt/dma_image_type.hpp`).

- **Standard ROS 2 subscribers** (`sensor_msgs/msg/Image`, RViz2, inter-process DDS) interoperate transparently via `TypeAdapter`.
- **Intra-process GPU/NPU subscribers** (`use_intra_process_comms(true)` in the same component container) can subscribe directly to `realsense_qcom_bolt::DmaImage` for zero-copy DMA-BUF `fd` access.

### Data Layout

| Field | Type | Notes |
| :--- | :--- | :--- |
| `header` | `std_msgs::msg::Header` | Capture timestamp and optical `frame_id` |
| `width`, `height` | `uint32_t` | Image dimensions in pixels |
| `step` | `uint32_t` | 64-byte aligned row stride (`align_dma_stride(width * bpp, 64)`); always index rows by `step`, not `width * bpp` (e.g., `848×480` `mono8` uses `step = 896`) |
| `encoding` | `std::string` | `mono8` or `mono16` |
| `dmabuf` | `std::shared_ptr<lib_mem_dmabuf::DmaBuffer>` | Backing buffer (`step * height` bytes, zero-padded row tails) |

### Consumer Integration

`package.xml`:
```xml
<depend>realsense_qcom_bolt</depend>
```

`CMakeLists.txt` (lightweight target — propagates `BUILD_WITH_QIRP` with no `Vulkan` or `librealsense2` dependency):
```cmake
find_package(realsense_qcom_bolt REQUIRED)
target_link_libraries(my_consumer realsense_qcom_bolt::realsense_qcom_bolt_dma_image)
```

C++ intra-process subscriber:
```cpp
#include <realsense_qcom_bolt/dma_image_type.hpp>

sub_ = this->create_subscription<realsense_qcom_bolt::DmaImage>(
    "/camera/camera/infra1/image_rect_raw", rclcpp::SensorDataQoS(),
    [](std::unique_ptr<realsense_qcom_bolt::DmaImage> msg) {
        if (!msg->dmabuf || msg->dmabuf->fd() < 0) return;
        const int fd = msg->dmabuf->fd();  // msg->height rows, msg->step bytes/row
        // Import fd into Vulkan / OpenCL / NPU using msg->step as row pitch
    });
```

---

## Example Application

- [**ventunoq-fast-teleop**](https://github.com/voidrobot/ventunoq-fast-teleop) — End-to-end vision-based robot hand teleoperation on Arduino VENTUNO Q (`QCS8275`). Consumes 3 synchronized RealSense D455 streams (`RGB` + `IR stereo` at `848×480@60`) from `realsense_qcom_bolt` via QIRP DMA-BUF zero-copy inside a single ROS 2 component container, feeding Adreno 623 Vulkan preprocessing and Hexagon HTP inference with `24.3 ms` mean (`27.5 ms` P95) end-to-end latency.

---

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
