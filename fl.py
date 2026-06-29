import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # 强制使用非交互式后端
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
from collections import defaultdict
from tqdm import tqdm
import numpy as np
import time
from thop import profile
from fvcore.nn import FlopCountAnalysis
import cv2
import random
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.edgenext import edgenext_xx_small
from models.repvit import repvit_m0_9
from models.transxnet import transxnet_t
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed


# 配置参数
class Config:
    video_data_dir = "dataset_action_split"  # 视频数据集根目录
    extracted_data_dir = "tpdata"  # 提取的图片保存目录
    batch_size = 32
    num_workers = 4
    num_epochs = 50
    learning_rate = 1e-4
    input_size = 256
    # 类别名称将从数据集中自动获取
    class_names = []  # 初始为空，将从数据集中获取
    num_classes = 0
    min_frame_blur_threshold = 100  # 拉普拉斯方差阈值，用于过滤模糊帧
    extract_all_frames = True  # 是否提取所有帧
    max_workers = 4  # 并行提取视频的线程数


def set_seed(seed=42):
    """固定随机种子确保结果可复现"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 视频处理相关函数
def calculate_blur_score(image):
    """计算图像的清晰度分数（拉普拉斯方差）"""
    if isinstance(image, Image.Image):
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    elif isinstance(image, np.ndarray):
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    return cv2.Laplacian(image, cv2.CV_64F).var()


def extract_frames_from_video(video_path, output_dir, min_blur_threshold=100, extract_all=True):
    """
    从视频中提取帧并保存为图片
    Args:
        video_path: 视频文件路径
        output_dir: 输出目录
        min_blur_threshold: 最小清晰度阈值
        extract_all: 是否提取所有帧
    Returns:
        提取的图片数量
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 获取视频文件名（不带扩展名）
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频文件: {video_path}")
        return 0

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # 转换为RGB格式
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 计算清晰度分数
        blur_score = calculate_blur_score(frame_rgb)

        # 如果清晰度低于阈值，跳过此帧
        if blur_score < min_blur_threshold:
            continue

        # 保存图片
        img = Image.fromarray(frame_rgb)

        if extract_all:
            # 保存所有符合条件的帧
            output_path = os.path.join(output_dir, f"{video_name}_frame_{saved_count + 1:04d}.jpg")
            img.save(output_path, quality=95)
            saved_count += 1
        else:
            # 只保存关键帧（这里简化处理，实际可以更复杂）
            if frame_count % 10 == 0:  # 每10帧保存一帧
                output_path = os.path.join(output_dir, f"{video_name}_frame_{saved_count + 1:04d}.jpg")
                img.save(output_path, quality=95)
                saved_count += 1

    cap.release()
    return saved_count


def extract_videos_to_images(video_data_dir, output_data_dir, class_names, min_blur_threshold=100, max_workers=4):
    """
    提取所有视频的帧为图片
    """
    print("开始提取视频帧为图片...")

    total_extracted = 0
    total_videos = 0

    # 统计总视频数
    for split in ['train', 'test']:
        split_dir = os.path.join(video_data_dir, split)
        if os.path.exists(split_dir):
            for class_name in class_names:
                class_dir = os.path.join(split_dir, class_name)
                if os.path.isdir(class_dir):
                    total_videos += len([f for f in os.listdir(class_dir)
                                         if f.lower().endswith(('.avi', '.mp4', '.mov', '.mkv'))])

    print(f"发现 {total_videos} 个视频文件")

    # 并行处理视频
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []

        for split in ['train', 'test']:
            split_dir = os.path.join(video_data_dir, split)
            if not os.path.exists(split_dir):
                continue

            for class_name in class_names:
                class_dir = os.path.join(split_dir, class_name)
                if not os.path.isdir(class_dir):
                    continue

                # 创建输出目录
                output_class_dir = os.path.join(output_data_dir, split, class_name)
                os.makedirs(output_class_dir, exist_ok=True)

                # 处理每个视频文件
                video_files = [f for f in os.listdir(class_dir)
                               if f.lower().endswith(('.avi', '.mp4', '.mov', '.mkv'))]

                for video_file in video_files:
                    video_path = os.path.join(class_dir, video_file)

                    # 提交提取任务
                    future = executor.submit(
                        extract_frames_from_video,
                        video_path,
                        output_class_dir,
                        min_blur_threshold,
                        Config.extract_all_frames
                    )
                    futures.append(future)

        # 等待所有任务完成
        for future in tqdm(as_completed(futures), total=len(futures), desc="提取视频帧"):
            try:
                extracted = future.result()
                total_extracted += extracted
            except Exception as e:
                print(f"提取视频时出错: {e}")

    print(f"完成！共提取 {total_extracted} 张图片")
    return total_extracted


def check_and_extract_images():
    """检查并提取图片，如果已存在则跳过"""
    # 获取类别名称
    train_dir = os.path.join(Config.video_data_dir, 'train')
    if os.path.exists(train_dir):
        Config.class_names = [d for d in os.listdir(train_dir)
                              if os.path.isdir(os.path.join(train_dir, d))]
        Config.num_classes = len(Config.class_names)
    else:
        raise ValueError(f"训练目录不存在: {train_dir}")

    print(f"发现 {Config.num_classes} 个类别: {Config.class_names}")

    # 检查tpdata目录是否存在
    if os.path.exists(Config.extracted_data_dir):
        print(f"检测到已提取的图片目录: {Config.extracted_data_dir}")

        # 检查是否有足够的图片
        total_images = 0
        for split in ['train', 'test']:
            split_dir = os.path.join(Config.extracted_data_dir, split)
            if os.path.exists(split_dir):
                for class_name in Config.class_names:
                    class_dir = os.path.join(split_dir, class_name)
                    if os.path.isdir(class_dir):
                        images = [f for f in os.listdir(class_dir)
                                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                        total_images += len(images)
                        print(f"  {split}/{class_name}: {len(images)} 张图片")

        if total_images > 0:
            print(f"共找到 {total_images} 张图片，跳过提取过程")
            return True
        else:
            print("提取目录为空，开始提取...")

    # 提取视频帧
    total_extracted = extract_videos_to_images(
        Config.video_data_dir,
        Config.extracted_data_dir,
        Config.class_names,
        Config.min_frame_blur_threshold,
        Config.max_workers
    )

    return total_extracted > 0


# 自定义数据集
class VideoFrameDataset(Dataset):
    def __init__(self, data_dict, transform=None):
        self.image_paths = []
        self.labels = []
        self.transform = transform

        # 构建分类数据
        for class_idx, (class_name, paths) in enumerate(data_dict.items()):
            self.image_paths.extend(paths)
            self.labels.extend([class_idx] * len(paths))

        print(f"数据集加载完成: {len(self.image_paths)} 张图片")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 加载图片
        try:
            image = Image.open(self.image_paths[idx]).convert('RGB')

            # 应用增强
            if self.transform:
                image = self.transform(image)

            return image, self.labels[idx]
        except Exception as e:
            print(f"加载图片失败: {self.image_paths[idx]}, 错误: {e}")
            # 返回一个替代样本
            return self.__getitem__((idx + 1) % len(self.image_paths))


class VideoClassificationModel(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()

        # 可以选择不同的backbone
        # self.backbone = edgenext_xx_small(classifier_dropout=0.0)
        self.backbone = repvit_m0_9()
        # self.backbone = transxnet_t(num_classes=1000, img_size=Config.input_size)

        # 分类头
        self.head = nn.Sequential(
            nn.Linear(1000, 512),  # 根据backbone输出维度调整
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)


# 数据准备函数
def prepare_video_datasets():
    """准备视频帧数据集"""
    # 首先检查并提取图片
    if not check_and_extract_images():
        raise ValueError("图片提取失败")

    data_dict = defaultdict(list)

    # 遍历提取的图片
    for split in ['train', 'test']:
        split_dir = os.path.join(Config.extracted_data_dir, split)
        if not os.path.isdir(split_dir):
            continue

        for class_name in Config.class_names:
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            # 收集所有图片文件
            image_files = []
            for file in os.listdir(class_dir):
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    file_path = os.path.join(class_dir, file)
                    image_files.append(file_path)

            if split == 'train':
                data_dict[class_name].extend(image_files)
            else:
                # 为测试集使用不同的key
                data_dict[f"{class_name}_test"] = image_files

    # 分割训练集和测试集
    train_data = defaultdict(list)
    test_data = defaultdict(list)

    for cls in Config.class_names:
        train_paths = data_dict.get(cls, [])
        test_paths = data_dict.get(f"{cls}_test", [])

        # 随机打乱训练集
        if train_paths:
            np.random.shuffle(train_paths)
        if test_paths:
            np.random.shuffle(test_paths)

        train_data[cls] = train_paths
        test_data[cls] = test_paths

        print(f"{cls}: 训练集 {len(train_paths)} 张, 测试集 {len(test_paths)} 张")

    # 数据增强
    train_transform = transforms.Compose([
        transforms.Resize((Config.input_size, Config.input_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1))
    ])

    test_transform = transforms.Compose([
        transforms.Resize((Config.input_size, Config.input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    return {
        'train': VideoFrameDataset(train_data, train_transform),
        'test': VideoFrameDataset(test_data, test_transform)
    }


# 训练循环
def train_model_amp(model, dataloaders, criterion, optimizer):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler = torch.cuda.amp.GradScaler()
    history = defaultdict(list)
    best_acc = 0.0
    best_model_path = 'best_video_model.pth'

    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.num_epochs)

    for epoch in range(Config.num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        with tqdm(dataloaders['train'], desc=f'Train Epoch {epoch + 1}/{Config.num_epochs}') as pbar:
            for batch_idx, (inputs, labels) in enumerate(pbar):
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                # 混合精度训练
                with torch.cuda.amp.autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                pbar.set_postfix({
                    'Loss': loss.item(),
                    'Acc': 100. * correct / total,
                    'LR': optimizer.param_groups[0]['lr']
                })

        train_acc = 100. * correct / total
        history['train_acc'].append(train_acc)
        history['train_loss'].append(train_loss / len(dataloaders['train']))

        # 验证阶段
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        model.eval()

        with torch.no_grad(), tqdm(dataloaders['test'], desc='Validating') as pbar:
            for inputs, labels in pbar:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

                pbar.set_postfix({
                    'Val_Loss': loss.item(),
                    'Val_Acc': 100. * val_correct / val_total
                })

        val_acc = 100. * val_correct / val_total
        history['val_acc'].append(val_acc)
        history['val_loss'].append(val_loss / len(dataloaders['test']))

        # 更新学习率
        scheduler.step()

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'history': history
            }, best_model_path)
            print(f"✓ 保存最佳模型，验证准确率: {val_acc:.2f}%")

        print(f"Epoch {epoch + 1}/{Config.num_epochs}")
        print(f"训练准确率: {train_acc:.2f}%, 验证准确率: {val_acc:.2f}%")
        print(f"训练损失: {history['train_loss'][-1]:.4f}, 验证损失: {history['val_loss'][-1]:.4f}")
        print("-" * 50)

    return history


# 可视化函数
def enhanced_visualization(history, test_loader, model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载最佳模型
    best_model_path = 'best_video_model.pth'
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        print("✓ 已加载最佳模型进行可视化")
    else:
        print("⚠ 未找到最佳模型文件，使用最终模型")

    model = model.to(device)
    model.eval()

    # 绘制训练曲线
    plt.figure(figsize=(15, 6))

    plt.subplot(1, 2, 1)
    plt.plot(history['train_acc'], label='Train Acc', linewidth=2)
    plt.plot(history['val_acc'], label='Val Acc', linewidth=2)
    plt.title('准确率曲线', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('准确率 (%)', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(history['train_loss'], label='Train Loss', linewidth=2)
    plt.plot(history['val_loss'], label='Val Loss', linewidth=2)
    plt.title('损失曲线', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('损失', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('video_training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 生成混淆矩阵和收集预测结果
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc='生成预测'):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = outputs.max(1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    # 转换为numpy数组
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)

    # 计算基本准确率
    accuracy = (all_preds == all_labels).mean() * 100

    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)

    # 计算各项指标
    print("\n" + "=" * 80)
    print("模型评估指标")
    print("=" * 80)

    # 计算每个类别的指标
    num_classes = len(Config.class_names)
    precision_per_class = []
    recall_per_class = []
    f1_per_class = []
    support_per_class = []

    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = cm[i, :].sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        precision_per_class.append(precision)
        recall_per_class.append(recall)
        f1_per_class.append(f1)
        support_per_class.append(support)

        print(f"类别 {Config.class_names[i]}:")
        print(f"  - 精确度 (Precision): {precision:.4f}")
        print(f"  - 召回率 (Recall):    {recall:.4f}")
        print(f"  - F1分数:             {f1:.4f}")
        print(f"  - 支持度:             {support}")
        print()

    # 计算宏平均
    macro_precision = np.mean(precision_per_class)
    macro_recall = np.mean(recall_per_class)
    macro_f1 = np.mean(f1_per_class)

    # 计算加权平均
    weighted_precision = np.average(precision_per_class, weights=support_per_class)
    weighted_recall = np.average(recall_per_class, weights=support_per_class)
    weighted_f1 = np.average(f1_per_class, weights=support_per_class)

    # UAR (Unweighted Average Recall)
    uar = macro_recall
    # UF1 (Unweighted Average F1)
    uf1 = macro_f1

    print("整体指标:")
    print(f"准确率 (Accuracy):        {accuracy:.2f}%")
    print(f"宏平均精确度:             {macro_precision:.4f}")
    print(f"宏平均召回率 (UAR):       {uar:.4f}")
    print(f"宏平均F1分数 (UF1):       {uf1:.4f}")
    print(f"加权平均精确度:           {weighted_precision:.4f}")
    print(f"加权平均召回率:           {weighted_recall:.4f}")
    print(f"加权平均F1分数:           {weighted_f1:.4f}")
    print()

    # 打印分类报告
    from sklearn.metrics import classification_report
    print("详细分类报告:")
    report = classification_report(all_labels, all_preds,
                                   target_names=Config.class_names,
                                   digits=4)
    print(report)

    # 保存指标到文件
    with open('video_evaluation_metrics.txt', 'w', encoding='utf-8') as f:
        f.write("模型评估指标\n")
        f.write("=" * 50 + "\n")
        f.write(f"准确率 (Accuracy): {accuracy:.2f}%\n")
        f.write(f"宏平均精确度: {macro_precision:.4f}\n")
        f.write(f"宏平均召回率 (UAR): {uar:.4f}\n")
        f.write(f"宏平均F1分数 (UF1): {uf1:.4f}\n")
        f.write(f"加权平均精确度: {weighted_precision:.4f}\n")
        f.write(f"加权平均召回率: {weighted_recall:.4f}\n")
        f.write(f"加权平均F1分数: {weighted_f1:.4f}\n\n")
        f.write("分类报告:\n")
        f.write(report)

    # 绘制混淆矩阵
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=Config.class_names,
                yticklabels=Config.class_names)
    plt.title(f'混淆矩阵 (准确率: {accuracy:.2f}%, UAR: {uar:.4f}, UF1: {uf1:.4f})', fontsize=16, fontweight='bold')
    plt.xlabel('预测标签', fontsize=14)
    plt.ylabel('真实标签', fontsize=14)
    plt.tight_layout()
    plt.savefig('video_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"最佳模型在测试集上的准确率: {accuracy:.2f}%")
    print(f"最佳验证准确率: {max(history['val_acc']):.2f}%")
    print(f"UAR (宏平均召回率): {uar:.4f}")
    print(f"UF1 (宏平均F1分数): {uf1:.4f}")
    print("所有评估指标已保存到 'video_evaluation_metrics.txt'")

    return {
        'accuracy': accuracy,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'weighted_precision': weighted_precision,
        'weighted_recall': weighted_recall,
        'weighted_f1': weighted_f1,
        'uar': uar,
        'uf1': uf1,
        'confusion_matrix': cm
    }


def analyze_model(model, input_size=(1, 3, 256, 256)):
    """分析模型的参数量和计算量"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    # 创建随机输入
    dummy_input = torch.randn(input_size).to(device)

    # 使用thop计算参数量和FLOPs
    flops_thop, params_thop = profile(model, inputs=(dummy_input,), verbose=False)

    # 使用fvcore计算FLOPs（更准确）
    flops_fvcore = FlopCountAnalysis(model, dummy_input)
    total_flops = flops_fvcore.total()

    print("=" * 50)
    print("模型分析结果:")
    print(f"参数量 (Parameters): {params_thop / 1e6:.2f} M")
    print(f"FLOPs (thop): {flops_thop / 1e9:.2f} G")
    print(f"FLOPs (fvcore): {total_flops / 1e9:.2f} G")
    print("=" * 50)

    return params_thop, total_flops


def measure_inference_time(model, test_loader, repetitions=100):
    """测量模型推理时间"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    # 预热
    print("正在进行GPU预热...")
    dummy_input = torch.randn(1, 3, Config.input_size, Config.input_size).to(device)
    for _ in range(10):
        _ = model(dummy_input)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # 测量单张图片推理时间
    print("测量单张图片推理时间...")
    start_time = time.time()
    for _ in range(repetitions):
        with torch.no_grad():
            _ = model(dummy_input)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    single_image_time = (time.time() - start_time) * 1000 / repetitions

    # 测量批量推理时间
    print("测量批量推理时间...")
    batch_times = []
    for inputs, _ in test_loader:
        if len(batch_times) >= 10:
            break

        inputs = inputs.to(device)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start_time = time.time()
        with torch.no_grad():
            _ = model(inputs)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        batch_time = (time.time() - start_time) * 1000
        batch_times.append(batch_time)

    avg_batch_time = np.mean(batch_times) if batch_times else 0
    fps = Config.batch_size / (avg_batch_time / 1000) if avg_batch_time > 0 else 0

    print("=" * 50)
    print("推理时间分析:")
    print(f"单张图片推理时间: {single_image_time:.2f} ms")
    print(f"批量推理时间 ({Config.batch_size}张/批): {avg_batch_time:.2f} ms")
    print(f"推理速度: {fps:.2f} FPS")
    print("=" * 50)

    return single_image_time, avg_batch_time, fps


# 主流程
def main():
    set_seed(42)

    print("=" * 60)
    print("视频动作分类训练")
    print("=" * 60)

    # 准备数据
    print("\n1. 准备数据集...")
    datasets = prepare_video_datasets()

    # 创建数据加载器
    dataloaders = {
        'train': DataLoader(datasets['train'],
                            batch_size=Config.batch_size,
                            shuffle=True,
                            num_workers=Config.num_workers,
                            pin_memory=True,
                            drop_last=True),
        'test': DataLoader(datasets['test'],
                           batch_size=Config.batch_size,
                           shuffle=False,
                           num_workers=Config.num_workers,
                           pin_memory=True,
                           drop_last=False)
    }

    print(f"\n2. 初始化模型 (类别数: {Config.num_classes})...")
    # 初始化模型
    model = VideoClassificationModel(num_classes=Config.num_classes)

    # 模型分析
    print("\n3. 模型分析...")
    params, flops = analyze_model(model)
    single_time, batch_time, fps = measure_inference_time(model, dataloaders['test'])

    if torch.cuda.is_available():
        model = model.cuda()
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(),
                            lr=Config.learning_rate,
                            weight_decay=1e-4,
                            betas=(0.9, 0.999))

    # 训练模型
    print("\n4. 开始训练...")
    history = train_model_amp(model, dataloaders, criterion, optimizer)

    # 训练后再次测量推理时间
    print("\n5. 训练后推理时间测量...")
    single_time_after, batch_time_after, fps_after = measure_inference_time(model, dataloaders['test'])

    # 结果可视化
    print("\n6. 结果可视化...")
    enhanced_visualization(history, dataloaders['test'], model)

    # 保存最终模型
    torch.save(model.state_dict(), 'final_video_model.pth')
    print("\n✓ 训练完成！最终模型已保存为 'final_video_model.pth'")


if __name__ == '__main__':
    main()