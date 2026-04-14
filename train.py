"""
Part I: YOLO26 Training Script
"""

import os
from ultralytics import YOLO

def main():

    # 加载模型
    model = YOLO("yolo26n.yaml")

    # 训练
    results = model.train(
        data="/root/hw5/d2-city.yaml",
        save_dir="/root/hw5/runs/improve3_aug_lr",
        pretrained=False,
        device=0,
        amp=True,
        epochs=50,
        imgsz=640,
        mosaic=1.0,         # 数据增强
        mixup=0.1,          # 数据增强
        lr0=0.01,           # 学习率
        warmup_epochs=3,    # 热身
    )

    print("Training complete.")
    if results and hasattr(results, 'save_dir'):
        save_dir = results.save_dir
        print(f"\n训练结果保存在: {save_dir}")
        print("生成的文件:")
        for file in os.listdir(save_dir):
            print(f"  - {file}")

    # 在验证集上评估模型
    metrics = model.val()

if __name__ == "__main__":
    main()
