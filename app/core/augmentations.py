import cv2
import numpy as np
from pathlib import Path
import shutil
from typing import List

from app.utils.logger import logger

try:
    import albumentations as A
    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False


def get_training_augmentation():
    """获取训练数据增强管道"""
    if not ALBUMENTATIONS_AVAILABLE:
        logger.warning("albumentations 未安装，数据增强功能受限")
        return None

    return A.Compose([
        # 旋转
        A.Rotate(limit=15, p=0.5),
        # 亮度对比度
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        # 高斯噪声
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        # 模糊
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        # 水平翻转
        A.HorizontalFlip(p=0.3),
        # 随机裁剪后缩放回原尺寸
        A.RandomResizedCrop(
            height=224,
            width=224,
            scale=(0.8, 1.0),
            p=0.3
        ),
        # CoarseDropout (模拟遮挡)
        A.CoarseDropout(
            max_holes=8,
            max_height=16,
            max_width=16,
            p=0.2
        ),
    ])


def get_validation_augmentation():
    """获取验证数据增强管道（仅预处理）"""
    if not ALBUMENTATIONS_AVAILABLE:
        return None

    return A.Compose([
        A.Resize(224, 224),
    ])


def balance_dataset(
    source_dir: Path,
    target_dir: Path,
    target_ratio: float = 0.2,  # NG:OK 目标比例
):
    """
    平衡数据集 - 对NG样本进行过采样增强

    Args:
        source_dir: 源目录 (包含 OK/ 和 NG/ 子目录)
        target_dir: 目标目录
        target_ratio: NG:OK 目标比例
    """
    if not ALBUMENTATIONS_AVAILABLE:
        logger.warning("albumentations 未安装，跳过数据平衡")
        shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)
        return

    ok_dir = source_dir / "OK"
    ng_dir = source_dir / "NG"

    target_ok_dir = target_dir / "OK"
    target_ng_dir = target_dir / "NG"

    target_ok_dir.mkdir(parents=True, exist_ok=True)
    target_ng_dir.mkdir(parents=True, exist_ok=True)

    # 统计数量
    ok_images = list(ok_dir.glob("*.jpg")) + list(ok_dir.glob("*.png"))
    ng_images = list(ng_dir.glob("*.jpg")) + list(ng_dir.glob("*.png"))

    ok_count = len(ok_images)
    ng_count = len(ng_images)

    logger.info(f"原始数量: OK={ok_count}, NG={ng_count}")

    # 复制OK图片
    for img_path in ok_images:
        shutil.copy(img_path, target_ok_dir / img_path.name)

    # 计算需要的NG数量
    target_ng_count = int(ok_count * target_ratio)

    # 获取增强管道
    augmentation = get_training_augmentation()

    # 对NG图片进行增强
    current_ng_count = 0
    round_num = 0

    while current_ng_count < target_ng_count:
        for img_path in ng_images:
            if current_ng_count >= target_ng_count:
                break

            # 读取图片
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # 应用增强
            augmented = augmentation(image=img)["image"]

            # 保存
            aug_name = f"{img_path.stem}_aug_{round_num}_{current_ng_count}.jpg"
            aug_path = target_ng_dir / aug_name
            cv2.imwrite(str(aug_path), cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))

            current_ng_count += 1

        round_num += 1

    # 也复制原始NG图片
    for img_path in ng_images:
        shutil.copy(img_path, target_ng_dir / img_path.name)

    logger.info(f"平衡后数量: OK={ok_count}, NG={target_ng_count + ng_count}")
    logger.info(f"实际比例: 1:{(target_ng_count + ng_count) / ok_count:.2f}")
