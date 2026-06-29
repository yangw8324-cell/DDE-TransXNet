import os
import random
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# 1. 固定随机种子
# =========================
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# 2. 早停类
# =========================
class EarlyStopping:
    """当验证指标连续若干轮不再提升时，提前停止训练。"""
    def __init__(self, patience=15, min_delta=0.001, mode="max", verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.best_score = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return

        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping: {self.counter}/{self.patience}")

            if self.counter >= self.patience:
                self.early_stop = True

# =========================
# 3. 数据集
# =========================
class ImageActionDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        class_names = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}
        extensions = ('.jpg', '.jpeg', '.png', '.bmp')

        for class_name in class_names:
            class_dir = os.path.join(root_dir, class_name)
            for img_path in Path(class_dir).rglob("*"):
                if img_path.suffix.lower() in extensions:
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))

        if len(self.samples) == 0:
            raise RuntimeError(f"在目录 {root_dir} 及其子目录中没有找到图片文件。")

        print(f"成功加载数据: {root_dir}")
        print(f"发现类别: {class_names}")
        print(f"加载样本数: {len(self.samples)}")
        self.class_names = class_names

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"警告: 无法读取图片 {img_path}, 错误: {e}")
            img_path, label = self.samples[0]
            image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)
        return image, label


# =========================
# 4. 构建模型（支持8种消融配置）
# =========================
def build_model(model_name, num_classes):
    """
    模型配置映射（基于TransXNet）：
    - origin:        基线 TransXNet（无增强）
    - mca:           基线 + MCA（多尺度坐标注意力）
    - mudd:          基线 + MUDD（多路动态密集连接）
    - diff:          基线 + Differential Attention（差分注意力）
    - mca_mudd:      基线 + MCA + MUDD
    - mca_diff:      基线 + MCA + Differential Attention
    - mudd_diff:     基线 + MUDD + Differential Attention
    - full:          基线 + MCA + MUDD + Differential Attention
    """
    from models.transxnetggg import TransXNet, _cfg

    base_kwargs = {
        'num_classes': num_classes,
        'image_size': 256,
    }

    # 根据配置设置三个模块开关
    config_map = {
        "origin":      {"use_mca": False, "use_mudd": False, "use_differential_attn": False},
        "mca":         {"use_mca": True,  "use_mudd": False, "use_differential_attn": False},
        "mudd":        {"use_mca": False, "use_mudd": True,  "use_differential_attn": False},
        "diff":        {"use_mca": False, "use_mudd": False, "use_differential_attn": True},
        "mca_mudd":    {"use_mca": True,  "use_mudd": True,  "use_differential_attn": False},
        "mca_diff":    {"use_mca": True,  "use_mudd": False, "use_differential_attn": True},
        "mudd_diff":   {"use_mca": False, "use_mudd": True,  "use_differential_attn": True},
        "full":        {"use_mca": True,  "use_mudd": True,  "use_differential_attn": True},
    }

    if model_name not in config_map:
        raise ValueError(
            f"model_name 必须是: {', '.join(config_map.keys())}"
        )

    cfg = config_map[model_name]
    model = TransXNet(arch='t', **base_kwargs, **cfg)
    model.default_cfg = _cfg(crop_pct=0.9)

    # 打印模块配置信息
    print(f"\n{'='*60}")
    print(f"模型配置: {model_name}")
    print(f"{'='*60}")
    print(f"MCA (多尺度坐标注意力):     {'✓ 开启' if cfg['use_mca'] else '✗ 关闭'}")
    print(f"MUDD (多路动态密集连接):     {'✓ 开启' if cfg['use_mudd'] else '✗ 关闭'}")
    print(f"Differential Attention:      {'✓ 开启' if cfg['use_differential_attn'] else '✗ 关闭'}")
    print(f"{'='*60}\n")

    return model


# =========================
# 5. 训练一个 epoch
# =========================
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for images, labels in tqdm(dataloader, desc="Train"):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    return total_loss / len(dataloader), acc, f1


# =========================
# 6. 验证
# =========================
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Val"):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    return total_loss / len(dataloader), acc, f1, all_preds, all_labels


# =========================
# 7. 主函数
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="dataset_action_split")
    parser.add_argument("--model_name", type=str, default="full",
                        choices=["origin", "mca", "mudd", "diff",
                                 "mca_mudd", "mca_diff", "mudd_diff", "full"],
                        help="""消融实验配置:
                        origin=基线, mca=仅MCA, mudd=仅MUDD, diff=仅差分注意力,
                        mca_mudd=MCA+MUDD, mca_diff=MCA+差分注意力,
                        mudd_diff=MUDD+差分注意力, full=完整模型""")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--early_stop_patience", type=int, default=15,
                        help="早停容忍轮数：验证准确率连续多少轮不提升就停止")
    parser.add_argument("--early_stop_min_delta", type=float, default=0.001,
                        help="最小提升阈值，例如 0.001 表示提升小于 0.1% 不算提升")
    args = parser.parse_args()

    # 自动生成保存路径
    dataset_name = os.path.basename(os.path.normpath(args.data_dir))
    args.save_dir = os.path.join(
        "./runs_transxnet",
        dataset_name,
        args.model_name
    )
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"结果保存路径: {args.save_dir}")

    best_model_path = os.path.join(args.save_dir, "best_model.pth")
    final_model_path = os.path.join(args.save_dir, "final_model.pth")
    metrics_path = os.path.join(args.save_dir, "metrics.csv")
    predictions_path = os.path.join(args.save_dir, "all_predictions.csv")
    config_path = os.path.join(args.save_dir, "config.txt")

    seed_everything(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    train_dir = os.path.join(args.data_dir, "train")
    test_dir = os.path.join(args.data_dir, "test")

    train_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = ImageActionDataset(train_dir, transform=train_transform)
    test_dataset = ImageActionDataset(test_dir, transform=test_transform)
    num_classes = len(train_dataset.class_names)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.model_name, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 初始化早停：监控验证准确率，越大越好
    early_stopper = EarlyStopping(
        patience=args.early_stop_patience,
        min_delta=args.early_stop_min_delta,
        mode="max",
        verbose=True
    )

    # 保存配置
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(f"dataset_name: {dataset_name}\n")
        f.write(f"model_name: {args.model_name}\n")
        f.write(f"epochs: {args.epochs}\n")
        f.write(f"batch_size: {args.batch_size}\n")
        f.write(f"img_size: {args.img_size}\n")
        f.write(f"lr: {args.lr}\n")
        f.write(f"num_classes: {num_classes}\n")
        f.write(f"early_stop_patience: {args.early_stop_patience}\n")
        f.write(f"early_stop_min_delta: {args.early_stop_min_delta}\n")
        f.write(f"class_names: {train_dataset.class_names}\n")

    best_acc = 0.0
    history = []

    print("=" * 60)
    print(f"开始训练模型: {args.model_name}")
    print(f"类别数: {num_classes}")
    print(f"早停设置: patience={args.early_stop_patience}, min_delta={args.early_stop_min_delta}")
    print("=" * 60)

    for epoch in range(args.epochs):
        print(f"\nEpoch [{epoch + 1}/{args.epochs}]")

        train_loss, train_acc, train_f1 = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1, val_preds, val_labels = evaluate(model, test_loader, criterion, device)

        scheduler.step()

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_f1": train_f1,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_f1": val_f1
        })
        pd.DataFrame(history).to_csv(metrics_path, index=False)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train F1: {train_f1:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": train_dataset.class_names,
                "num_classes": num_classes,
                "model_name": args.model_name,
                "best_acc": best_acc
            }, best_model_path)
            print(f"保存最佳模型: {best_model_path}, Acc={best_acc:.4f}")

        # 早停检查
        early_stopper(val_acc)
        if early_stopper.early_stop:
            print(f"早停触发，训练在第 {epoch + 1} 轮停止")
            break

    # 保存最终模型
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": train_dataset.class_names,
        "num_classes": num_classes,
        "model_name": args.model_name
    }, final_model_path)

    print("\n训练完成")
    print(f"最佳验证准确率: {best_acc:.4f}")

    # 加载最佳模型进行最终评估与可视化
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        best_acc = checkpoint.get("best_acc", best_acc)
        print(f"已加载最佳模型进行最终评估: {best_model_path}, Acc={best_acc:.4f}")
    else:
        print("未找到最佳模型，使用最后一轮模型进行最终评估。")

    # 最终评估
    _, final_acc, final_f1, val_preds, val_labels = evaluate(model, test_loader, criterion, device)
    print(f"最终测试集准确率: {final_acc:.4f} | 最终测试集 F1: {final_f1:.4f}")

    print("\n分类报告:")
    print(classification_report(val_labels, val_preds, target_names=train_dataset.class_names, digits=4))

    # 保存预测结果
    pd.DataFrame({
        "label": val_labels,
        "prediction": val_preds,
        "label_name": [train_dataset.class_names[i] for i in val_labels],
        "prediction_name": [train_dataset.class_names[i] for i in val_preds]
    }).to_csv(predictions_path, index=False)

    # ---- 绘图部分 ----
    # 混淆矩阵
    cm = confusion_matrix(val_labels, val_preds)
    plt.figure(figsize=(12, 10))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.colorbar()
    plt.xticks(range(num_classes), train_dataset.class_names, rotation=90)
    plt.yticks(range(num_classes), train_dataset.class_names)
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, "confusion_matrix_raw.png"), dpi=300)
    plt.close()

    # 归一化混淆矩阵
    cm_norm = cm.astype("float") / (cm.sum(axis=1, keepdims=True) + 1e-8)
    plt.figure(figsize=(12, 10))
    plt.imshow(cm_norm)
    plt.title("Normalized Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.colorbar()
    plt.xticks(range(num_classes), train_dataset.class_names, rotation=90)
    plt.yticks(range(num_classes), train_dataset.class_names)
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

    # 各类别准确率
    class_acc = cm.diagonal() / (cm.sum(axis=1) + 1e-8)
    plt.figure(figsize=(14, 6))
    plt.bar(train_dataset.class_names, class_acc)
    plt.title("Accuracy by Class")
    plt.xlabel("Class")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, "accuracy_by_class.png"), dpi=300)
    plt.close()

    # 分类性能 CSV 和 F1 图
    report_dict = classification_report(val_labels, val_preds, target_names=train_dataset.class_names, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(os.path.join(args.save_dir, "class_performance.csv"))

    class_f1 = report_df.loc[train_dataset.class_names, "f1-score"]
    plt.figure(figsize=(14, 6))
    plt.bar(train_dataset.class_names, class_f1)
    plt.title("Class Performance (F1-score)")
    plt.xlabel("Class")
    plt.ylabel("F1-score")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, "class_performance.png"), dpi=300)
    plt.close()

    # 训练曲线
    history_df = pd.DataFrame(history)
    # Loss
    plt.figure(figsize=(10, 6))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
    plt.plot(history_df["epoch"], history_df["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, "loss_curve.png"), dpi=300)
    plt.close()

    # Accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(history_df["epoch"], history_df["train_acc"], label="Train Accuracy")
    plt.plot(history_df["epoch"], history_df["val_acc"], label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, "accuracy_curve.png"), dpi=300)
    plt.close()

    # F1
    plt.figure(figsize=(10, 6))
    plt.plot(history_df["epoch"], history_df["train_f1"], label="Train F1")
    plt.plot(history_df["epoch"], history_df["val_f1"], label="Val F1")
    plt.xlabel("Epoch")
    plt.ylabel("F1-score")
    plt.title("Training and Validation F1-score")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, "f1_curve.png"), dpi=300)
    plt.close()

    print(f"\n所有结果已保存到: {args.save_dir}")


if __name__ == "__main__":
    main()