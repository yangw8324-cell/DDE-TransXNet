"""
model_complexity_analysis.py
模型复杂度分析工具 - 对比FLOPs、参数量、推理延迟
"""

import os
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# 尝试导入thop，如果没有则提供备用方案
try:
    from thop import profile, clever_format
    HAS_THOP = True
except ImportError:
    HAS_THOP = False
    print("警告: thop未安装，将使用手动计算FLOPs。安装命令: pip install thop")

try:
    from fvcore.nn import FlopCountAnalysis, parameter_count
    HAS_FVCORE = True
except ImportError:
    HAS_FVCORE = False


# =========================
# 1. 模型构建函数
# =========================
def build_model(model_name, num_classes=7):
    """构建模型"""
    if model_name == "origin":
        from models.edgenext import edgenext_xx_small
        model = edgenext_xx_small(pretrained=False, num_classes=num_classes, classifier_dropout=0.2)
    elif model_name == "msf":
        from models.gedgenext import edgenext_xx_small
        model = edgenext_xx_small(pretrained=False, num_classes=num_classes, classifier_dropout=0.2)
    elif model_name == "msf_dgmsa":
        from models.ggedgenext import edgenext_xx_small
        model = edgenext_xx_small(pretrained=False, num_classes=num_classes, classifier_dropout=0.2)
    elif model_name == "full":
        from models.gggedgenext import edgenext_xx_small
        model = edgenext_xx_small(pretrained=False, num_classes=num_classes, classifier_dropout=0.2)
    elif model_name == "repvit":
        from models.repvit import repvit_m0_9
        model = repvit_m0_9(num_classes=num_classes, distillation=False)
    elif model_name == "transxnet":
        from models.transxnet import transxnet_t
        model = transxnet_t(num_classes=num_classes, img_size=256)
    elif model_name == "transxnet_g":
        from models.transxnetg import transxnet_t
        model = transxnet_t(num_classes=num_classes, img_size=256)
    elif model_name == "transxnet_gg":
        from models.transxnetgg import transxnet_t
        model = transxnet_t(num_classes=num_classes, img_size=256)
    elif model_name == "transxnet_ggg":
        from models.transxnetggg import transxnet_t
        model = transxnet_t(num_classes=num_classes, img_size=256)
    else:
        raise ValueError(f"不支持的模型: {model_name}")
    return model


# =========================
# 2. 手动计算参数量
# =========================
def count_parameters(model):
    """计算模型总参数量和可训练参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


# =========================
# 3. 计算FLOPs (thop方式)
# =========================
def compute_flops_thop(model, input_size=(1, 3, 256, 256), device="cpu"):
    """使用thop计算FLOPs和参数量"""
    if not HAS_THOP:
        return None, None

    model = model.to(device).eval()
    dummy_input = torch.randn(input_size).to(device)

    flops, params = profile(model, inputs=(dummy_input,), verbose=False)
    return flops, params


# =========================
# 4. 计算FLOPs (fvcore方式 - 更准确)
# =========================
def compute_flops_fvcore(model, input_size=(1, 3, 256, 256), device="cpu"):
    """使用fvcore计算FLOPs"""
    if not HAS_FVCORE:
        return None

    model = model.to(device).eval()
    dummy_input = torch.randn(input_size).to(device)

    flops = FlopCountAnalysis(model, dummy_input)
    total_flops = flops.total()
    return total_flops


# =========================
# 5. 手动估算FLOPs (备用方案)
# =========================
def estimate_flops_manual(model, input_size=(1, 3, 256, 256), device="cpu"):
    """
    手动估算FLOPs (当thop和fvcore都不可用时)
    基于各层类型的FLOPs计算规则
    """
    model = model.to(device).eval()

    total_flops = 0

    def conv_flops(module, input, output):
        """计算卷积层FLOPs"""
        batch_size = output.shape[0]
        output_height, output_width = output.shape[2], output.shape[3]

        kernel_ops = module.kernel_size[0] * module.kernel_size[1] * (module.in_channels / module.groups)
        output_ops = output_height * output_width * module.out_channels

        flops = kernel_ops * output_ops * batch_size
        if module.bias is not None:
            flops += output_ops * batch_size
        return flops

    def linear_flops(module, input, output):
        """计算全连接层FLOPs"""
        batch_size = input[0].shape[0]
        flops = module.in_features * module.out_features * batch_size
        if module.bias is not None:
            flops += module.out_features * batch_size
        return flops

    def bn_flops(module, input, output):
        """计算BatchNorm FLOPs"""
        return input[0].numel() * 2  # 乘法和加法

    def relu_flops(module, input, output):
        """计算ReLU FLOPs"""
        return input[0].numel()

    # 注册hook
    flops_dict = {}

    def hook_fn(name):
        def hook(module, input, output):
            if isinstance(module, nn.Conv2d):
                flops_dict[name] = conv_flops(module, input, output)
            elif isinstance(module, nn.Linear):
                flops_dict[name] = linear_flops(module, input, output)
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d, nn.GroupNorm, nn.LayerNorm)):
                flops_dict[name] = bn_flops(module, input, output)
            elif isinstance(module, (nn.ReLU, nn.GELU, nn.Hardswish, nn.SiLU)):
                flops_dict[name] = relu_flops(module, input, output)
        return hook

    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.BatchNorm1d,
                               nn.GroupNorm, nn.LayerNorm, nn.ReLU, nn.GELU, 
                               nn.Hardswish, nn.SiLU)):
            hooks.append(module.register_forward_hook(hook_fn(name)))

    # 前向传播
    dummy_input = torch.randn(input_size).to(device)
    with torch.no_grad():
        model(dummy_input)

    # 移除hooks
    for h in hooks:
        h.remove()

    total_flops = sum(flops_dict.values())
    return total_flops, flops_dict


# =========================
# 6. 测量推理延迟
# =========================
def measure_latency(model, input_size=(1, 3, 256, 256), 
                    device="cpu", 
                    warmup_iters=20, 
                    test_iters=100,
                    batch_sizes=[1, 4, 8, 16]):
    """
    测量模型推理延迟

    返回:
        latency_dict: 包含各batch size下的延迟信息
    """
    model = model.to(device).eval()
    latency_dict = {}

    for bs in batch_sizes:
        current_input_size = (bs,) + input_size[1:]
        dummy_input = torch.randn(current_input_size).to(device)

        # GPU同步 (如果使用GPU)
        if device == "cuda":
            torch.cuda.synchronize()

        # 预热
        with torch.no_grad():
            for _ in range(warmup_iters):
                _ = model(dummy_input)
                if device == "cuda":
                    torch.cuda.synchronize()

        # 正式测试
        if device == "cuda":
            torch.cuda.synchronize()

        start_time = time.time()
        with torch.no_grad():
            for _ in range(test_iters):
                _ = model(dummy_input)
                if device == "cuda":
                    torch.cuda.synchronize()

        end_time = time.time()

        total_time = (end_time - start_time) * 1000  # 转换为ms
        avg_time = total_time / test_iters
        throughput = bs * test_iters / ((end_time - start_time))  # images/sec

        latency_dict[bs] = {
            "batch_size": bs,
            "avg_latency_ms": avg_time,
            "total_time_ms": total_time,
            "throughput_imgs_per_sec": throughput,
            "fps": throughput
        }

    return latency_dict


# =========================
# 7. 测量内存占用
# =========================
def measure_memory(model, input_size=(1, 3, 256, 256), device="cpu"):
    """测量模型内存占用"""
    model = model.to(device).eval()

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

        dummy_input = torch.randn(input_size).to(device)

        with torch.no_grad():
            _ = model(dummy_input)

        memory_allocated = torch.cuda.memory_allocated() / (1024 ** 2)  # MB
        memory_reserved = torch.cuda.memory_reserved() / (1024 ** 2)  # MB
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)  # MB

        return {
            "allocated_mb": memory_allocated,
            "reserved_mb": memory_reserved,
            "peak_mb": peak_memory
        }
    else:
        # CPU内存估算 (粗略)
        param_size = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers()) / (1024 ** 2)
        return {
            "allocated_mb": param_size + buffer_size,
            "reserved_mb": param_size + buffer_size,
            "peak_mb": param_size + buffer_size
        }


# =========================
# 8. 综合评估函数
# =========================
def comprehensive_analysis(model_name, num_classes=7, input_size=(1, 3, 256, 256), 
                           device="cpu", save_dir="./complexity_analysis"):
    """
    对单个模型进行综合复杂度分析

    返回:
        result_dict: 包含所有指标的字典
    """
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"正在分析模型: {model_name}")
    print(f"{'='*60}")

    # 构建模型
    try:
        model = build_model(model_name, num_classes=num_classes)
    except Exception as e:
        print(f"构建模型失败: {e}")
        return None

    model = model.to(device)

    result = {
        "model_name": model_name,
        "num_classes": num_classes,
        "input_size": input_size,
        "device": device
    }

    # 1. 参数量
    print("\n[1/5] 计算参数量...")
    total_params, trainable_params = count_parameters(model)
    result["total_params"] = total_params
    result["trainable_params"] = trainable_params
    result["total_params_M"] = total_params / 1e6
    result["trainable_params_M"] = trainable_params / 1e6
    print(f"  总参数量: {total_params:,} ({total_params/1e6:.2f} M)")
    print(f"  可训练参数量: {trainable_params:,} ({trainable_params/1e6:.2f} M)")

    # 2. FLOPs
    print("\n[2/5] 计算FLOPs...")

    # 尝试thop
    flops_thop, params_thop = None, None
    if HAS_THOP:
        try:
            flops_thop, params_thop = compute_flops_thop(model, input_size, device)
            result["flops_thop"] = flops_thop
            result["flops_thop_G"] = flops_thop / 1e9 if flops_thop else None
            print(f"  thop FLOPs: {flops_thop/1e9:.2f} G")
            print(f"  thop Params: {params_thop/1e6:.2f} M")
        except Exception as e:
            print(f"  thop计算失败: {e}")

    # 尝试fvcore
    flops_fvcore = None
    if HAS_FVCORE:
        try:
            flops_fvcore = compute_flops_fvcore(model, input_size, device)
            result["flops_fvcore"] = flops_fvcore
            result["flops_fvcore_G"] = flops_fvcore / 1e9 if flops_fvcore else None
            print(f"  fvcore FLOPs: {flops_fvcore/1e9:.2f} G")
        except Exception as e:
            print(f"  fvcore计算失败: {e}")

    # 手动估算
    flops_manual, flops_breakdown = None, None
    if flops_thop is None and flops_fvcore is None:
        print("  使用手动估算...")
        try:
            flops_manual, flops_breakdown = estimate_flops_manual(model, input_size, device)
            result["flops_manual"] = flops_manual
            result["flops_manual_G"] = flops_manual / 1e9 if flops_manual else None
            print(f"  手动估算FLOPs: {flops_manual/1e9:.2f} G")
        except Exception as e:
            print(f"  手动估算失败: {e}")

    # 选择最佳FLOPs值
    if flops_thop is not None:
        result["flops_best"] = flops_thop
        result["flops_best_G"] = flops_thop / 1e9
    elif flops_fvcore is not None:
        result["flops_best"] = flops_fvcore
        result["flops_best_G"] = flops_fvcore / 1e9
    elif flops_manual is not None:
        result["flops_best"] = flops_manual
        result["flops_best_G"] = flops_manual / 1e9
    else:
        result["flops_best"] = None
        result["flops_best_G"] = None

    # 3. 推理延迟
    print("\n[3/5] 测量推理延迟...")
    latency_results = measure_latency(model, input_size, device)
    result["latency"] = latency_results

    for bs, lat_info in latency_results.items():
        print(f"  Batch={bs}: {lat_info['avg_latency_ms']:.2f} ms/batch, "
              f"{lat_info['fps']:.2f} FPS")

    # 4. 内存占用
    print("\n[4/5] 测量内存占用...")
    memory_info = measure_memory(model, input_size, device)
    result["memory"] = memory_info
    print(f"  峰值内存: {memory_info['peak_mb']:.2f} MB")

    # 5. 模型大小 (假设FP32)
    print("\n[5/5] 计算模型大小...")
    model_size_mb = total_params * 4 / (1024 ** 2)  # FP32 = 4 bytes
    result["model_size_fp32_mb"] = model_size_mb
    print(f"  FP32模型大小: {model_size_mb:.2f} MB")

    print(f"\n{'='*60}")
    print(f"模型 {model_name} 分析完成")
    print(f"{'='*60}")

    return result


# =========================
# 9. 批量对比分析
# =========================
def batch_comparison(model_names, num_classes=7, input_size=(1, 3, 256, 256),
                     device="cpu", save_dir="./complexity_analysis"):
    """
    批量对比多个模型的复杂度指标

    参数:
        model_names: 模型名称列表
        num_classes: 类别数
        input_size: 输入尺寸
        device: 计算设备
        save_dir: 结果保存目录
    """
    os.makedirs(save_dir, exist_ok=True)

    all_results = []

    for model_name in model_names:
        result = comprehensive_analysis(
            model_name, 
            num_classes=num_classes, 
            input_size=input_size,
            device=device,
            save_dir=save_dir
        )
        if result is not None:
            all_results.append(result)

    # 生成对比表格
    print(f"\n{'='*80}")
    print("综合对比结果")
    print(f"{'='*80}")

    comparison_data = []
    for r in all_results:
        row = {
            "Model": r["model_name"],
            "Params (M)": f"{r['total_params_M']:.2f}",
            "FLOPs (G)": f"{r.get('flops_best_G', 'N/A'):.2f}" if r.get('flops_best_G') is not None else "N/A",
            "Latency BS=1 (ms)": f"{r['latency'][1]['avg_latency_ms']:.2f}" if 1 in r['latency'] else "N/A",
            "Latency BS=8 (ms)": f"{r['latency'][8]['avg_latency_ms']:.2f}" if 8 in r['latency'] else "N/A",
            "FPS (BS=1)": f"{r['latency'][1]['fps']:.2f}" if 1 in r['latency'] else "N/A",
            "FPS (BS=8)": f"{r['latency'][8]['fps']:.2f}" if 8 in r['latency'] else "N/A",
            "Peak Memory (MB)": f"{r['memory']['peak_mb']:.2f}",
            "Model Size (MB)": f"{r['model_size_fp32_mb']:.2f}"
        }
        comparison_data.append(row)

    df = pd.DataFrame(comparison_data)
    print("\n", df.to_string(index=False))

    # 保存CSV
    csv_path = os.path.join(save_dir, "comparison_table.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n对比表格已保存: {csv_path}")

    # 绘制对比图
    plot_comparison(all_results, save_dir)

    # 保存详细JSON
    import json
    json_path = os.path.join(save_dir, "detailed_results.json")
    # 转换numpy类型为Python原生类型
    def convert_to_native(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(i) for i in obj]
        else:
            return obj

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(convert_to_native(all_results), f, indent=2, ensure_ascii=False)
    print(f"详细结果已保存: {json_path}")

    return all_results


# =========================
# 10. 绘制对比图表
# =========================
def plot_comparison(results, save_dir):
    """绘制对比图表"""

    model_names = [r["model_name"] for r in results]
    params = [r["total_params_M"] for r in results]
    flops = [r.get("flops_best_G", 0) or 0 for r in results]
    latency_bs1 = [r["latency"][1]["avg_latency_ms"] if 1 in r["latency"] else 0 for r in results]
    fps_bs1 = [r["latency"][1]["fps"] if 1 in r["latency"] else 0 for r in results]
    memory = [r["memory"]["peak_mb"] for r in results]

    # 创建图表
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Model Complexity Comparison", fontsize=16, fontweight='bold')

    colors = plt.cm.tab10(np.linspace(0, 1, len(model_names)))

    # 1. 参数量对比
    ax = axes[0, 0]
    bars = ax.bar(model_names, params, color=colors)
    ax.set_ylabel("Parameters (M)")
    ax.set_title("Parameters Comparison")
    ax.tick_params(axis='x', rotation=45)
    for bar, p in zip(bars, params):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f"{p:.2f}", ha='center', va='bottom', fontsize=8)

    # 2. FLOPs对比
    ax = axes[0, 1]
    bars = ax.bar(model_names, flops, color=colors)
    ax.set_ylabel("FLOPs (G)")
    ax.set_title("FLOPs Comparison")
    ax.tick_params(axis='x', rotation=45)
    for bar, f in zip(bars, flops):
        if f > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
                    f"{f:.2f}", ha='center', va='bottom', fontsize=8)

    # 3. 延迟对比 (BS=1)
    ax = axes[0, 2]
    bars = ax.bar(model_names, latency_bs1, color=colors)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Inference Latency (BS=1)")
    ax.tick_params(axis='x', rotation=45)
    for bar, l in zip(bars, latency_bs1):
        if l > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                    f"{l:.2f}", ha='center', va='bottom', fontsize=8)

    # 4. FPS对比
    ax = axes[1, 0]
    bars = ax.bar(model_names, fps_bs1, color=colors)
    ax.set_ylabel("FPS")
    ax.set_title("Throughput (BS=1)")
    ax.tick_params(axis='x', rotation=45)
    for bar, f in zip(bars, fps_bs1):
        if f > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                    f"{f:.1f}", ha='center', va='bottom', fontsize=8)

    # 5. 内存对比
    ax = axes[1, 1]
    bars = ax.bar(model_names, memory, color=colors)
    ax.set_ylabel("Memory (MB)")
    ax.set_title("Peak Memory Usage")
    ax.tick_params(axis='x', rotation=45)
    for bar, m in zip(bars, memory):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f"{m:.1f}", ha='center', va='bottom', fontsize=8)

    # 6. 效率散点图 (FLOPs vs Accuracy占位)
    ax = axes[1, 2]
    ax.scatter(flops, params, s=200, c=colors, alpha=0.7, edgecolors='black')
    for i, name in enumerate(model_names):
        ax.annotate(name, (flops[i], params[i]), 
                   textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("FLOPs (G)")
    ax.set_ylabel("Parameters (M)")
    ax.set_title("Efficiency Scatter (Params vs FLOPs)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(save_dir, "comparison_plots.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"对比图表已保存: {plot_path}")
    plt.close()

    # 绘制延迟随batch size变化的图
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, r in enumerate(results):
        batch_sizes = sorted(r["latency"].keys())
        latencies = [r["latency"][bs]["avg_latency_ms"] for bs in batch_sizes]
        ax.plot(batch_sizes, latencies, marker='o', label=r["model_name"], 
                color=colors[i], linewidth=2)

    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Latency vs Batch Size")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path2 = os.path.join(save_dir, "latency_vs_batchsize.png")
    plt.savefig(plot_path2, dpi=300, bbox_inches='tight')
    print(f"延迟曲线已保存: {plot_path2}")
    plt.close()


# =========================
# 11. 主函数
# =========================
def main():
    parser = argparse.ArgumentParser(description="模型复杂度分析工具")
    parser.add_argument("--models", nargs="+", 
                        default=["origin", "msf", "msf_dgmsa", "full", "repvit"],
                        help="要分析的模型列表")
    parser.add_argument("--num_classes", type=int, default=7)
    parser.add_argument("--input_size", type=int, nargs=3, default=[1, 3, 256, 256],
                        help="输入尺寸 (batch, channel, height, width)")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--save_dir", type=str, default="./complexity_analysis")
    parser.add_argument("--single", type=str, default=None,
                        help="只分析单个模型")
    args = parser.parse_args()

    # 设置设备
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA不可用，切换到CPU")
        args.device = "cpu"

    input_size = tuple(args.input_size)

    if args.single:
        # 单个模型分析
        result = comprehensive_analysis(
            args.single, 
            num_classes=args.num_classes,
            input_size=input_size,
            device=args.device,
            save_dir=args.save_dir
        )
    else:
        # 批量对比
        results = batch_comparison(
            args.models,
            num_classes=args.num_classes,
            input_size=input_size,
            device=args.device,
            save_dir=args.save_dir
        )


if __name__ == "__main__":
    main()