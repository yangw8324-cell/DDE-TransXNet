import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm


# ============================================================
# 原始 UCF101 抽帧数据路径
# 你的原始结构应为：
# /root/autodl-tmp/ucf101_frames/train/Class/video/xxxx.jpg
# /root/autodl-tmp/ucf101_frames/test/Class/video/xxxx.jpg
# ============================================================
SRC_ROOT = Path("/root/autodl-tmp/ucf101_frames")

# ============================================================
# 新的 29 类背景干扰型复杂场景子集路径
# ============================================================
DST_ROOT = Path("/root/autodl-tmp/ucf101_bg_complex_29_frames")

# 是否使用软链接
# True：节省空间，推荐
# False：真实复制图片，占空间
USE_SYMLINK = False

# 如果原始数据没有 val，则是否从 train 中自动划分 val
MAKE_VAL_IF_MISSING = True
VAL_RATIO = 0.10
SEED = 42


# ============================================================
# 29 类背景干扰型复杂场景类别
# 筛选标准：
# 1. 背景纹理复杂
# 2. 运动场地明显
# 3. 器材、观众、其他人物等干扰较多
# 4. 人-物 / 人-人交互区域容易受到背景干扰
# ============================================================
BG_COMPLEX_CLASSES = [
    # 1. 运动场地背景干扰
    "Basketball",
    "BasketballDunk",
    "SoccerJuggling",
    "SoccerPenalty",
    "VolleyballSpiking",
    "TennisSwing",
    "TableTennisShot",

    # 2. 人-人交互与多人干扰
    "BoxingPunchingBag",
    "BoxingSpeedBag",
    "Punch",
    "Fencing",

    # 3. 人-物交互背景干扰
    "HorseRiding",
    "Biking",
    "PlayingGuitar",
    "PlayingPiano",
    "PlayingViolin",
    "Archery",
    "Bowling",
    "GolfSwing",

    # 4. 户外环境与场景纹理干扰
    "SkateBoarding",
    "Skiing",
    "Surfing",
    "Rafting",
    "Rowing",
    "Kayaking",
    "PoleVault",
    "JavelinThrow",
    "HammerThrow",
    "ThrowDiscus",
]


def safe_link_or_copy(src: Path, dst: Path, use_symlink: bool = True):
    """
    将 src 复制或软链接到 dst
    """
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists() or dst.is_symlink():
        return

    if use_symlink:
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def collect_files(src_class_dir: Path):
    """
    收集该类别下所有图片文件。
    兼容 jpg/jpeg/png。
    """
    exts = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]
    files = []
    for p in src_class_dir.rglob("*"):
        if p.is_file() and p.suffix in exts:
            files.append(p)
    return files


def copy_class(split: str, class_name: str):
    src_class_dir = SRC_ROOT / split / class_name
    dst_class_dir = DST_ROOT / split / class_name

    if not src_class_dir.exists():
        return 0, False

    files = collect_files(src_class_dir)
    count = 0

    for src_file in tqdm(files, desc=f"{split}/{class_name}", leave=False):
        rel_path = src_file.relative_to(src_class_dir)
        dst_file = dst_class_dir / rel_path
        safe_link_or_copy(src_file, dst_file, USE_SYMLINK)
        count += 1

    return count, True


def split_val_from_train():
    """
    如果原始 UCF101 没有 val，则从新子集 train 中按视频文件夹划分 val。
    注意：这里按 video 文件夹移动，避免同一个视频的帧同时出现在 train 和 val。
    """
    train_dir = DST_ROOT / "train"
    val_dir = DST_ROOT / "val"

    if not train_dir.exists():
        print("[警告] 没有 train 目录，无法划分 val")
        return

    if val_dir.exists() and any(val_dir.iterdir()):
        print("[提示] val 已存在且非空，跳过自动划分")
        return

    random.seed(SEED)
    val_dir.mkdir(parents=True, exist_ok=True)

    class_dirs = [p for p in train_dir.iterdir() if p.is_dir()]

    print("\n原始数据中未发现 val，开始从 train 中划分 val...")
    print(f"VAL_RATIO = {VAL_RATIO}")

    for cls_dir in class_dirs:
        class_name = cls_dir.name

        # 每个类别下通常是 video 文件夹
        video_dirs = [p for p in cls_dir.iterdir() if p.is_dir()]

        if len(video_dirs) <= 1:
            print(f"{class_name}: 视频数过少，跳过")
            continue

        random.shuffle(video_dirs)

        num_val = max(1, int(len(video_dirs) * VAL_RATIO))
        val_videos = video_dirs[:num_val]

        dst_class_dir = val_dir / class_name
        dst_class_dir.mkdir(parents=True, exist_ok=True)

        for video_dir in val_videos:
            dst = dst_class_dir / video_dir.name

            if dst.exists() or dst.is_symlink():
                continue

            shutil.move(str(video_dir), str(dst))

        print(f"{class_name}: move {len(val_videos)} videos to val")


def count_images_follow_symlink(path: Path):
    """
    统计图片数量，跟随软链接。
    """
    if not path.exists():
        return 0

    count = 0
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

    for p in path.rglob("*"):
        try:
            if p.is_file() and p.suffix in exts:
                count += 1
        except OSError:
            pass

    return count


def count_classes(path: Path):
    if not path.exists():
        return 0
    return len([p for p in path.iterdir() if p.is_dir()])


def main():
    print("=" * 80)
    print("构建 UCF101-BG-Complex-29 背景干扰型复杂场景子集")
    print("=" * 80)
    print(f"源数据集: {SRC_ROOT}")
    print(f"目标数据集: {DST_ROOT}")
    print(f"使用软链接: {USE_SYMLINK}")
    print(f"目标类别数: {len(BG_COMPLEX_CLASSES)}")
    print("=" * 80)

    if not SRC_ROOT.exists():
        raise FileNotFoundError(f"源数据集不存在: {SRC_ROOT}")

    # 清空旧目录，避免和之前 44 类混在一起
    if DST_ROOT.exists():
        print(f"\n检测到旧目录，正在删除: {DST_ROOT}")
        shutil.rmtree(DST_ROOT)

    DST_ROOT.mkdir(parents=True, exist_ok=True)

    # 根据原始数据实际存在的 split 处理
    possible_splits = ["train", "val", "test"]
    existing_splits = [s for s in possible_splits if (SRC_ROOT / s).exists()]

    print(f"\n检测到原始 split: {existing_splits}")

    used_classes = set()
    missing_classes = []
    total_files = 0

    for split in existing_splits:
        print(f"\n处理 {split} 集...")

        for class_name in BG_COMPLEX_CLASSES:
            count, exists = copy_class(split, class_name)

            if exists:
                used_classes.add(class_name)
                total_files += count
            else:
                if split == "train":
                    missing_classes.append(class_name)

    # 如果没有 val，自动从 train 划分
    if "val" not in existing_splits and MAKE_VAL_IF_MISSING:
        split_val_from_train()

    print("\n" + "=" * 80)
    print("构建完成")
    print("=" * 80)
    print(f"目标类别数: {len(BG_COMPLEX_CLASSES)}")
    print(f"实际使用类别数: {len(used_classes)}")
    print(f"初始链接/复制图片数: {total_files}")
    print(f"新数据集路径: {DST_ROOT}")

    if missing_classes:
        print("\n以下类别在原始 train 中未找到，请检查类别名或数据完整性：")
        for cls in missing_classes:
            print(f"  - {cls}")

    print("\n实际类别列表:")
    for cls in sorted(used_classes):
        print(f"  {cls}")

    print("\n统计结果:")
    for split in ["train", "val", "test"]:
        split_path = DST_ROOT / split
        print(
            f"{split}: "
            f"类别数={count_classes(split_path)}, "
            f"图片数={count_images_follow_symlink(split_path)}"
        )

    print("\n命令行复查建议：")
    print(f"find -L {DST_ROOT}/train -type f -name \"*.jpg\" | wc -l")
    print(f"find -L {DST_ROOT}/val -type f -name \"*.jpg\" | wc -l")
    print(f"find -L {DST_ROOT}/test -type f -name \"*.jpg\" | wc -l")


if __name__ == "__main__":
    main()