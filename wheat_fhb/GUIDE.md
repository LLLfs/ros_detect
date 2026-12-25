# Wheat FHB · Jetson Orin

项目基于 The Zhou Lab 的 Wheat_FHB_analytic_platform v1.15。原始代码、模型和许可证保存在 Wheat_FHB_analytic_platform-1.15。运行入口位于 /home/nvidia/yolo_ws/wheat_fhb。仅在本目录加载依赖，不需要更改 ROS 工程或系统 Python。

## 离线分析

    cd ~/yolo_ws/wheat_fhb
    ./run.sh

默认分析 Testing_data 中的 8 张图，两种模式各输出一份 Excel 和 CSV。默认结果在 results 下独立子目录中，末尾打印路径。板载时间可能为 1970，建议用 --out 指定一个不存在的新目录。传入其他照片时推荐使用绝对路径。

    ./run.sh /home/nvidia/yolo_ws/wheat_fhb/Wheat_FHB_analytic_platform-1.15/Testing_data/2.jpg --mode plot

--mode plot 适用于无红标签图。--mode tags 按红标签附近的麦穗计算。默认 both 两种都运行。没有检测到麦穗，或标签模式缺少红标签、麦穗数量不足时，结果标记 N/A。输出 Folder 列对应编号目录，包含 tags.jpg、detections.jpg、objects.json。红色为病穗，绿色为健康穗。HR、MR、MS、HS 依次表示高抗、中抗、中感、高感。

## ROS1

    cd ~/yolo_ws/wheat_fhb
    ./run.sh node
    ./run.sh camera

以上两个入口按需选一个。已有 /camera/color/image_raw 时使用 node。camera 会尝试启动或复用 Gemini 335。可追加 _masks:=true 启用分割覆盖图。另开终端查看。

    rqt_image_view /ofhb/image_annotated
    rostopic echo /ofhb/detections

实时节点只做麦穗检测和可选的分割预览，抗性分级需运行离线分析。默认置信度 0.50。不同于原番茄模型，类别 0 对应 scab，类别 1 对应 spike。图像里的目标框数不能直接当作不同麦穗的跨帧累计数。

## 验证边界

模型使用原版 YOLOv8-WFD 权重的 640×640 静态导出，推理由 TensorRT FP16 执行。traits.py 从原笔记本提取计算函数，analyze.py 负责 TensorRT 输出适配、异常输入处理、分类器加载和表格导出。无需在板端运行原始笔记本。comparison.csv 提供参考分级和重新计算的结果。样例复现只验证运行和输出的一致性，不能替代实飞验证。原始分辨率、拍摄方式、标签、掩膜边界及数值精度都可能影响结果。
