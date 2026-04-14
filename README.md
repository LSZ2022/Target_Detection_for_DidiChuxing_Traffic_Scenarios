# 深度学习训练营【案例5】：滴滴出行-交通场景目标检测

相关知识点：目标检测、开源框架的配置和使用

## 任务和数据简介

本次案例将使用深度学习技术来完成城市交通场景下的目标检测任务，案例所使用的数据集由滴滴出行提供，基于 D2-City 大规模行车记录视频数据集[1]，经过视频抽帧等预处理步骤得到。数据集共包含 12,000 张图像，每张图像的大小为 1920×1080 或 1280×720，已划分为训练集 (10,000 张)、验证集 (1,000 张)、测试集 (1,000 张)，其中训练集和验证集提供了检测标签，测试集仅提供图像。本数据集共包含 12 个待检测的物体类别，包括小汽车、公交车、自行车、行人等，具体定义及示例如图 1 所示。本任务的目标是在给定的交通场景图像中，尽可能完整、准确地检测出所有要求的物体，检测结果示例如图 2 所示。关于数据的更多细节可参考 D2-City 文献[1].
为了方便使用，数据集的标注信息已被预处理成 MS-COCO 格式，MS-COCO 是通用物体检测领域最常用的数据集，请自行学习：MS-COCO 数据集官网[2]、MS-COCO 数据集文献[3]、MS-COCO 标注格式[4]。模型的评估指标也使用 MS-COCO 常用指标 mAP (mean average precision)，请自行学习其定义及计算方式 (无需自己实现) [5]。图 3 为目标检测的 Precision-Recall Curve 以及 mAP 指标的示例。

![图1: D2-City 数据集物体类别和示例](assets/d2city_classes.png)
图1: D2-City 数据集物体类别和示例

![图2: 目标检测任务的检测结果示例](assets/example_prediction.jpg)
图2: 目标检测任务的检测结果示例

![图3: 目标检测模型的 Precision-Recall Curve 示例](assets/example_BoxPR_curve.png)
图3: 目标检测模型的 Precision-Recall Curve 示例

## 参考程序及使用说明

本次案例给出了用 Ultralytics 框架[6]、YOLO26 目标检测器[7]实现目标检测的参考程序，具体使用说明如下：

- `convert_dataset_coco2yolo.ipynb` 提供了将 MS-COCO 格式的数据标注转换为 Ultralytics 框架所需 YOLO 格式的脚本。同学需要了解两种格式的差异，完成标注转换核心代码的 TODO，并运行该脚本完成标注转换。
- `d2-city.yaml` 为数据集配置文件。
- `mllm_detection.ipynb` 包括了使用多模态大模型 (MLLM) 在测试集部分图片上进行目标检测的实验指导。同学需要根据这个 notebook 中的引导，完成 MLLM 进行目标检测的任务部分。
- `predict.ipynb` 包括了使用训练好的 YOLO 模型在测试集部分图片上进行检测和可视化的脚本。此文件中需要配置路径。
- `train.py` 为训练脚本。可以在这一文件中修改训练的模型和参数，如学习率、批量大小、训练轮数等。

## 任务要求

1. 完成代码中的 TODO，运行代码完成 YOLO26 在 D2-City 数据集上的训练，计算验证集上的 mAP 值。
2. 使用 `predict.ipynb` 可视化模型在测试集部分图片上的检测结果。
3. 参考程序的超参数沿用了 YOLO26 的默认配置，可能在本案例数据集上表现不够好。请在参考程序的基础上，综合使用深度学习各项技术，尝试提升该模型在城市交通场景目标检测任务上的效果。可从物体检测领域的各个方面着手对模型进行提升，如尝试其它的检测算法，如 YOLOv11 [8], RF-DETR [9] 等；或者尝试改进 YOLO26 算法本身的部件，如尝试修改网络结构、找到更适合本案例数据集的超参数（训练图像分辨率、训练策略等）。 **至少做出 3 项改进，其中至少 1 项不是超参数修改。**
4. 尝试使用多模态大模型在测试集部分图片上进行目标检测。要求让多模态大模型输出 json 格式的检测结果。将结果粘贴到 `mllm_detection.ipynb` 中，进行可视化展示。
5. 完成一份案例报告，内容至少包含以下部分：
   - 基础YOLO26模型的训练结果（包括验证集 mAP 值、Precision-Recall Curve、检测结果示例图等）。
   - 所有改进尝试及对应的结果和分析。
   - 多模态大模型的检测结果（输出的 bbox 内容、检测结果示例图等），以及适当分析。

## 注意事项

1. 提交 **所有代码** (\*.py, \*.ipynb, \*.yaml, requirements.txt) 和一份 **pdf / docx / pptx / md / ipynb** 格式的 **案例报告**。
2. **不要提交数据集和模型权重。**
3. 案例报告应详细介绍所有改进尝试及对应的结果，无论是否成功提升模型效果，并对结果作出分析。
4. Notebook 文件注意保存结果。
5. **禁止任何形式的抄袭，借鉴开源程序务必加以说明。**

## 提示

本次作业 **基础部分** 的具体完成步骤为：

1. 根据 `requirements.txt` 安装必要的依赖库，配置环境。
2. 下载 D2-City 数据集。
3. 完成 `convert_dataset_coco2yolo.ipynb` 中的 TODO，并运行完成标注转换。
4. 将转换完成的标注移动到 D2-City 数据集的对应路径下，并将数据集组织成这样的格式：

```plaintext
D2-City/
    images/
        train/
            *.jpg
        val/
            *.jpg
        test/
            *.jpg
    labels/
        train/
            *.txt
        val/
            *.txt
```

注：`classes.txt` 不会用到。
5. 完成数据集配置文件 `d2-city.yaml` 中的 TODO。
6. 在 `train.py` 中设置合理的训练参数并运行。

提示：

- 如果在训练时开启 AMP，则需要下载 `yolo26n.pt` 到 `data/` 目录下。然后在命令行运行 `yolo settings weights_dir=<当前目录>/data/`，将模型权重目录设置为 `data/`。

## 参考资料

[1] Che et al. D2-City: A Large-Scale Dashcam Video Dataset of Diverse Traffic Scenarios. arXiv 2019.

[2] MS-COCO数据集: <https://cocodataset.org>.

[3] Lin et al. Microsoft COCO: Common Objects in Context. ECCV 2014.

[4] MS-COCO标注格式: <https://www.immersivelimit.com/tutorials/create-coco-annotations-from-scratch>.

[5] MS-COCO mAP定义: <https://cocodataset.org/#detection-eval>.

[6] Ultralytics 框架：<https://github.com/ultralytics/ultralytics>.

[7] Sapkota et al. YOLO26: Key Architectural Enhancements and Performance Benchmarking for Real-Time Object Detection. arXiv:2509.25164, 2025.

[8] Khanam and Hussain. YOLOv11: An Overview of the Key Architectural Enhancements. arXiv:2410.17725, 2024.

[9] Robinson et al. RF-DETR: Neural Architecture Search for Real-Time Detection Transformers. ICLR 2026.
