# Jetson 相机驱动编译回档

归档标签为 `jetson-camera-opencv42-20261220`，应用源码基于 `7fc89d0`。在 Ubuntu 20.04 ARM64、JetPack 5.1.6、ROS Noetic 上通过了相机编译、动态链接和 launch 解析检查。YOLO 编译关闭。本次未验证 ROS 实机取流。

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
git clone --branch jetson-camera-opencv42-20261220 https://github.com/LLLfs/ros_detect.git yolo_ws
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
bash "$root/build-camera.sh"
)
```

如果 Ubuntu 镜像不可用，可以从保留的原机 archives 目录复制同名文件，再从校验步骤继续。编译成功后在新终端执行 `source /home/nvidia/yolo_ws/devel/setup.bash`，再运行 `roslaunch --nodes gemini335_camera camera.launch` 检查节点列表。
