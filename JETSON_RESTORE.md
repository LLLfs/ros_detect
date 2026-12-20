# Jetson YOLO11 TensorRT FP16 回档

归档标签为 `jetson-tomato-trt-fp16-20261221`，接续上一版 `9786942`。在 Ubuntu 20.04 ARM64、JetPack 5.1.6、ROS Noetic 上通过了相机编译、动态链接和 launch 解析检查。本次同时保留 CPU 和 TensorRT 8.5.2 GPU 节点，已用 Gemini 335 完成实机取流与检测测试。CUDA 11.4，模型为番茄病叶及虫体五类 YOLO11n，输入 640×640。

## 恢复范围

保留工程源码、实际使用的构建脚本、头文件优先级配置和 SDK 相对软链接。下表固定三个外部仓库的版本。开发包按 SHA256SUMS 核验后重新提取。需要原机已有的系统依赖和 OpenCV 4.2.0 ARM64 运行库。归档不含编译产物、模型、开发包二进制、系统环境或其他工作空间。

| 位置 | 提交 |
|---|---|
| /home/nvidia/OrbbecSDK_ROS1 | 3be4b7f0c2eed8c2537d8980442e47f70e2a9931 |
| src/vision_msgs | 0c916da414830456bd7d011af08ba150d1dc5627 |
| src/backward_ros | 36f68aa00e17b20d26da955ce0feb5536cb7cf6b |

## 需要回档时

先将旧工程另行保留。构建脚本固定使用 `/home/nvidia/yolo_ws`。下列步骤只用于该路径空缺、同级 SDK 仍为上表版本的情况。缺失 SDK 时可从 https://github.com/orbbec/OrbbecSDK_ROS1.git 的 v2.10.6 单独恢复。请勿在其他工作空间运行编译脚本。

```bash
(
set -eo pipefail
cd /home/nvidia
test ! -e yolo_ws && test ! -L yolo_ws || exit 1
test "$(git -C OrbbecSDK_ROS1 rev-parse HEAD)" = 3be4b7f0c2eed8c2537d8980442e47f70e2a9931
git clone --branch jetson-tomato-trt-fp16-20261221 https://github.com/LLLfs/ros_detect.git yolo_ws
cd yolo_ws
git clone --depth 1 -b 0.0.2 https://github.com/ros-perception/vision_msgs.git src/vision_msgs
git clone --depth 1 -b 0.1.7 https://github.com/pal-robotics/backward_ros.git src/backward_ros
test "$(git -C src/vision_msgs rev-parse HEAD)" = 0c916da414830456bd7d011af08ba150d1dc5627
test "$(git -C src/backward_ros rev-parse HEAD)" = 36f68aa00e17b20d26da955ce0feb5536cb7cf6b
root="$PWD/.yolo-deps/opencv-4.2"
mkdir -p "$root"/{archives,tmp,home,ros-home/log,prefix}
cd "$root/archives"
while read -r hash deb; do
  curl -fsSL --retry 3 "https://ports.ubuntu.com/ubuntu-ports/pool/universe/o/opencv/$deb" -o "$deb"
done < ../SHA256SUMS
sha256sum -c ../SHA256SUMS
for f in *.deb; do
  dpkg-deb --fsys-tarfile "$f" | tar -C "$root/prefix" --no-same-owner --no-same-permissions --exclude='./usr/share' --exclude='*.so' --exclude='*.a' --exclude='./usr/bin' -xf -
done
for lib in /usr/lib/aarch64-linux-gnu/libopencv_*.so.4.2.0; do
  test -f "$lib"
  ln -s "$lib" "$root/prefix/usr/lib/aarch64-linux-gnu/"
done
cd /home/nvidia/yolo_ws
python3 src/Gemini335/scripts/setup_yolo_deps.py --prefix .yolo-deps --archives .yolo-deps/archives
bash .yolo-deps/build-gpu.sh
)
```

如果 Ubuntu 镜像不可用，可以从保留的原机 archives 目录复制同名文件，再从校验步骤继续。编译成功后在新终端执行 `source /home/nvidia/yolo_ws/devel/setup.bash`，再运行 `roslaunch --nodes gemini335_camera camera.launch` 检查节点列表。

## 恢复权重与引擎

模型与设备专用引擎在原机 /home/nvidia/yolo_ws/weights/ 下的独立压缩包 `jetson-tomato-trt-fp16-20261221-weights.zip`，不在 Git 仓库中。将压缩包传入新恢复的工作空间根目录。只在同一台 Jetson、相同 TensorRT 环境下使用原引擎。先确认没有别的程序占用相机。

```bash
cd /home/nvidia/yolo_ws
unzip -n jetson-tomato-trt-fp16-20261221-weights.zip
sha256sum -c JETSON_MODEL_SHA256SUMS && bash .yolo-deps/run-gpu.sh
```

更换设备或 TensorRT 环境后，请先确认该环境与本项目兼容。仅恢复可信的原始 ONNX 和 best.names 类别文件，再在目标设备上生成引擎。

```bash
cd /home/nvidia/yolo_ws
grep -E '(onnx|names)$' JETSON_MODEL_SHA256SUMS | sha256sum -c - && bash .yolo-deps/build-engine.sh
```

重建脚本会更新本机 weights/tomato-uav/model.sha256。原引擎的摘要仅用于核对原始文件。默认执行 ./run-tomato.sh，已启动相机时追加 start_camera:=false。两个旧的运行脚本都调用新入口。只有显式传入 tensorrt:=false 才使用 ONNX Runtime CPU 节点。请保留独立模型包，避免只备份 Git 源码而丢失运行文件。

## 验收

在原机 1280×720 彩色流上实测，检测话题约 30.06 FPS，带框图约 29.94 FPS。624 张图 ROS 回放的精确率 86.10%，召回率 61.39%。详见 JETSON_TEST_RESULTS.json。该回放是开发集复测，不能代替实飞验证。

在独立终端中验证实时相机。脚本使用本地隔离 ROS master，并在结束时退出。

```bash
cd /home/nvidia/yolo_ws
source .yolo-deps/trt/tomato-runtime/env.sh
export ROS_MASTER_URI=http://127.0.0.1:11487 ROS_IP=127.0.0.1
unset ROS_HOSTNAME
python3 -B "$r/verify.py" --live
```

去掉 --live 可回放原机 /home/nvidia/tomato_uav/v5_trt85/Jetson_Test 中的测试图，需要保留 quick/images、full/images 和 full/gpu/boxes.json。运行模型本身不依赖外部测试目录。上一个 29 类模型的还原步骤见标签 jetson-yolo-trt-fp16-20261220。
