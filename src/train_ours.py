import os, sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
from typing import List
import time
from shutil import copyfile
from copy import deepcopy

from torch.utils.data import DataLoader
import numpy as np
import torch
import torch.nn.utils as nn_utils
from torch import Tensor
from torch.optim import Adam, lr_scheduler
import random
import math
import matplotlib.pyplot as plt

from dataset.base import CfdAutoDataset
from dataset import get_auto_dataset
from models.base_model import AutoCfdModel
from utils import (
    dump_json,
    plot_loss,
    get_output_dir,
    load_best_ckpt,
)
from utils_auto import init_model
from args import Args

from tree import quadtree_partition_parallel
    
GLOBAL_ARGS = Args().parse_args()

torch.cuda.set_device(GLOBAL_ARGS.device)

def sequential_sorting(patches_tensor, label_patches_tensor):
    # 获取 x, y, depth 的值并在 (k, k) 维度上进行平均
    depth = patches_tensor[:, :, :, :, -3].mean(dim=(2, 3))  # shape: (B, N)
    x = patches_tensor[:, :, :, :, -2].mean(dim=(2, 3))  # shape: (B, N)
    y = patches_tensor[:, :, :, :, -1].mean(dim=(2, 3))  # shape: (B, N)

    # 将 x, y, depth 合并成一个排序键 (先depth, 后x, 再后y)
    sort_key = depth * 1e6 + x * 1e3 + y  # shape: (B, N)

    # 使用 sort_key 进行排序
    _, sort_indices = torch.sort(sort_key, dim=1)  # 获取排序后的索引

    B, N, k, _, dim = patches_tensor.shape

    # 扩展 sort_indices 维度以匹配 patches_tensor 的维度
    sort_indices_expanded = sort_indices.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(B, N, k, k, dim)

    # 应用排序到 patches_tensor
    patches_ordered_tensor = patches_tensor.gather(1, sort_indices_expanded)  # (1,N,k,k,dim)

    sort_indices_expanded = sort_indices.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(B, N, k, k, dim - 3)
    # sort_indices_expanded = sort_indices.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(B, N, k, k, dim)
    #
    label_patches_ordered_tensor = label_patches_tensor.gather(1, sort_indices_expanded)

    return patches_ordered_tensor, label_patches_ordered_tensor

def smooth_curve(values, alpha=0.999):
    """对梯度或损失曲线进行平滑处理."""
    smoothed_values = []
    last = values[0]
    for value in values:
        smoothed_value = alpha * last + (1 - alpha) * value
        smoothed_values.append(smoothed_value)
        last = smoothed_value
    return smoothed_values

def plot_loss_curve(losses, epoch, output_dir, smooth=True, alpha=0.999):
    plt.figure()

    # 绘制原始损失曲线
    plt.plot(losses, label="Training Loss (Original)", linestyle='-', alpha=0.6)

    # 如果启用平滑，绘制平滑后的曲线
    if smooth:
        smoothed_losses = smooth_curve(losses, alpha=alpha)
        plt.plot(smoothed_losses, label="Training Loss (Smoothed)", linestyle='--', linewidth=2)

    plt.xlabel("Epoch")
    plt.ylabel("Loss (NMSE)")
    plt.title(f"Training Loss up to Epoch {epoch}")
    plt.yscale('log')  # 采用对数尺度，便于查看大范围变化
    plt.legend()
    plt.grid(True)

    # 保存图像
    plt.savefig(output_dir / f"train_loss_epoch_{epoch}.png")
    plt.close()

def record_gradients_merged(model):
    """记录每个模块的梯度范数，并进行合并."""
    grad_info = {}

    for name, param in model.named_parameters():
        if param.grad is not None:
            # 获取模块名称，比如 transformer.layers.0.self_attn
            module_name = ".".join(name.split(".")[:3])  # 假设要合并 transformer.layers.X.* 的梯度
            if module_name not in grad_info:
                grad_info[module_name] = []
            grad_info[module_name].append(param.grad.norm().item())

    # 对相同模块的梯度求平均值
    avg_grad_info = {key: np.mean(values) for key, values in grad_info.items()}

    return avg_grad_info

def plot_gradients_merged_with_smoothing(gradients_per_epoch, output_dir, epoch,
                                         smooth=True, alpha=0.999):
    """
    可视化合并后的每个模块的梯度变化，并且可以选择在同一图中加上平滑曲线.

    Parameters:
    - gradients_per_epoch: 每个 epoch 记录的梯度
    - output_dir: 保存路径
    - epoch: 当前 epoch
    - smooth: 是否在原始曲线上叠加平滑曲线
    - alpha: 平滑系数
    """
    plt.figure(figsize=(10, 6))

    # 获取所有模块名
    layer_names = gradients_per_epoch[0].keys()

    for layer_name in layer_names:
        grads = [epoch_grad[layer_name] for epoch_grad in gradients_per_epoch]

        # 绘制原始梯度曲线
        # plt.plot(grads, label=f"{layer_name} (Original)", linestyle='-', alpha=0.6)

        # 绘制平滑后的梯度曲线
        if smooth:
            smoothed_grads = smooth_curve(grads, alpha=alpha)
            plt.plot(smoothed_grads, label=f"{layer_name} (Smoothed)", linestyle='--', linewidth=2)

    plt.xlabel("Epoch")
    plt.ylabel("Gradient L2 Norm (Averaged)")
    plt.title(f"Averaged Gradient Norms up to Epoch {epoch}")
    plt.yscale("log")  # 使用对数尺度查看梯度
    plt.legend(loc="upper right", bbox_to_anchor=(1.3, 1))
    plt.grid(True)

    # 保存图像
    plt.tight_layout()
    plt.savefig(output_dir / f"averaged_gradient_norms_with_smoothing_epoch_{epoch}.png")
    plt.close()

def collate_fn_orig_CFDBench(batch: list):
    # batch is a list of tuples (input_frame, label_frame, case_params)
    inputs, labels, case_params = zip(*batch)
    inputs = torch.stack(inputs)  # (b, 3, h, w)
    labels = torch.stack(labels)  # (b, 3, h, w)
    
    inputs = inputs[:, :, :64, :64]
    labels = labels[:, :, :64, :64]

    # The last channel from features is the binary mask.
    labels = labels[:, :-1]  # (b, 2, h, w)
    mask = inputs[:, -1:]  # (b, 1, h, w)
    inputs = inputs[:, :-1]  # (b, 2, h, w)

    # Case params is a dict, turn it into a tensor
    keys = [
        x for x in case_params[0].keys() if x not in ["rotated", "dx", "dy"]
    ]
    case_params_vec = []
    for case_param in case_params:
        case_params_vec.append([case_param[k] for k in keys])
    case_params = torch.tensor(case_params_vec)  # (b, 5)
    # Build the kwargs dict for the model's forward method
    return dict(
        inputs=inputs.cuda(),
        label=labels.cuda(),
        mask=mask.cuda(),
        case_params=case_params.cuda(),
    )
    
def collate_fn_orig_ShockWave(batch: list):
    # batch is a list of tuples (input_frame, label_frame, case_params)
    inputs, labels = zip(*batch)
    inputs = torch.stack(inputs)  # (b, 3, h, w)
    labels = torch.stack(labels)  # (b, 3, h, w)
    mask = torch.ones_like(inputs[:, 1, :, :])  # (b, 1, h, w)

    case_params = torch.empty(0)
    # Build the kwargs dict for the model's forward method
    return dict(
        inputs=inputs.cuda(),
        label=labels.cuda(),
        mask=mask.cuda(),
        case_params=case_params.cuda(),
    )

def collate_fn_regular_tokenizer(batch: list, k: int = 2):
    k = 2
    # batch is a list of tuples (input_frame, label_frame, case_params)

    inputs, labels, case_params = zip(*batch)
    inputs = torch.stack(inputs)  # (b, t, 3, h, w)
    labels = torch.stack(labels)  # (b, 3, h, w)

    # For simplicity, we ignore batch size here and focus on individual frames
    inputs = inputs[:, :, :64, :64]  # Truncate inputs to 64x64
    labels = labels[:, :, :64, :64]  # Truncate labels to 64x64

    # Remove mask from the inputs
    inputs = inputs[:, :-1].squeeze(0)  # (b, 2, h, w) -> (2, h, w)
    mask = inputs[:, -1:].squeeze(0).permute(1, 2, 0)  # (b, 1, h, w) -> (h, w, 1)
    labels = labels[:, :-1].squeeze(0)  # (b, 2, h, w) -> (2, h, w)
    inputs_copy = inputs.permute(1, 2, 0).clone()

    h, w = inputs.shape[1], inputs.shape[2]  # h, w = 64, 64 for now
    # Reshape inputs and labels into tokens of shape (N, k, k, dim)
    inputs = split_into_tokens(inputs, k)  # (N, k, k, dim)
    labels = split_into_tokens(labels, k)  # (N, k, k, dim)

    # 生成并行化位置编码
    pos_encoding = generate_positional_encoding_parallel(h, w, k)  # (N, k, k, 2)

    # 创建一个全1的矩阵，形状与inputs相同，但通道数为1
    ones_matrix = torch.ones(inputs.shape[0], k, k, 1)  # (N, k, k, 1)

    # 拼接inputs，全1矩阵和pos_encoding
    inputs = torch.cat([inputs, ones_matrix, pos_encoding], dim=-1)  # (N, k, k, dim+1+2)

    inputs = inputs.unsqueeze(0)
    labels = labels.unsqueeze(0)

    keys = [
        x for x in case_params[0].keys() if x not in ["rotated", "dx", "dy"]
    ]
    case_params_vec = []
    for case_param in case_params:
        case_params_vec.append([case_param[k] for k in keys])

    case_params = torch.tensor(case_params_vec)  # (b, 5)

    max_size_para = torch.tensor([k]).unsqueeze(0).expand(case_params.shape[0], -1)
    case_params = torch.cat([case_params, max_size_para], dim=-1)  # (b, 6)

    return dict(
        inputs=inputs.cuda(),
        label=labels.cuda(),
        mask=mask.cuda(),
        case_params=case_params.cuda(),
        inputs_copy=inputs_copy.cuda(),
    )

def split_into_tokens(tensor, k: int):
    """
    将输入张量（如 (2, h, w)）切分为 k*k 的 token 块，返回形状为 (N, k, k, dim)。
    """
    c, h, w = tensor.shape
    # Reshape tensor into (c, h//k, k, w//k, k)
    tensor = tensor.reshape(c, h // k, k, w // k, k)  # 将 h 和 w 分别拆分为 k*k 的块
    tensor = tensor.permute(1, 3, 0, 2, 4)  # 调整维度顺序为 (h//k, w//k, c, k, k)

    # 合并 h//k 和 w//k，得到 (N, k, k, dim) 形状
    return tensor.reshape(-1, k, k, c)  # (N, k, k, dim)

def generate_positional_encoding_parallel(h: int, w: int, k: int):
    """
    并行生成位置编码，利用广播将位置坐标生成为张量，形状为 (N, k, k, 2)。
    """
    h_tokens, w_tokens = h // k, w // k  # 切分后的 token 数量

    # 使用 arange 生成坐标
    y_coords = torch.arange(0, h).view(h, 1).expand(h, w)  # 生成 y 坐标
    x_coords = torch.arange(0, w).view(1, w).expand(h, w)  # 生成 x 坐标

    # 将 x, y 坐标按照 k*k 切块，reshape 到 (N, k, k)
    x_tokens = x_coords.unfold(0, k, k).unfold(1, k, k)  # (h_tokens, w_tokens, k, k)
    y_tokens = y_coords.unfold(0, k, k).unfold(1, k, k)  # (h_tokens, w_tokens, k, k)

    # 将坐标归一化并扩展为 (N, k, k, 2)
    x_tokens = x_tokens / w  # 归一化 x 坐标
    y_tokens = y_tokens / h  # 归一化 y 坐标

    # 拼接 x 和 y 坐标，生成位置编码
    pos_encoding = torch.stack((x_tokens, y_tokens), dim=-1)  # (h_tokens, w_tokens, k, k, 2)

    return pos_encoding.reshape(-1, k, k, 2)  # (N, k, k, 2)

# collate_fn_train_oct_no_batch
def collate_fn_CFDBench(batch: list):
    k = 2
    min_common_refine_threshold_rate = 0.1
    max_common_refine_threshold_rate = 1.0
    min_integral_refine_threshold_rate = 0.1
    max_integral_refine_threshold_rate = 0.5
    
    inputs, labels, case_params = zip(*batch)
    inputs = torch.stack(inputs)  # (b, 3, h, w)
    labels = torch.stack(labels)  # (b, 3, h, w)
    inputs = inputs[:, :, :64, :64]
    labels = labels[:, :, :64, :64]

    labels = labels.permute(0, 2, 3, 1).squeeze(0)  # (b, 4, h, w) -> (h, w, 4)
    inputs = inputs.permute(0, 2, 3, 1).squeeze(0)  # (b, 4, h, w) -> (h, w, 4)
    
    # The last channel from features is the binary mask.
    labels = labels[:, :, :-1]
    inputs = inputs[:, :, :-1]
    
    mask = torch.ones_like(inputs[:, :, 1].unsqueeze(-1))  # (b, 1, h, w) -> (h, w, 1)
    inputs_copy = inputs.clone()

    max_size = random.randint(3, int(math.log(inputs.shape[0], k)) - 1)
    min_size = random.randint(1, max_size - 2)
    max_size = k ** max_size
    min_size = k ** min_size

    common_refine_threshold = random.uniform(min_common_refine_threshold_rate, max_common_refine_threshold_rate)
    integral_refine_threshold = random.uniform(min_integral_refine_threshold_rate, max_integral_refine_threshold_rate)
    vorticity_threshold = random.uniform(min_integral_refine_threshold_rate, max_integral_refine_threshold_rate)
    momentum_threshold = random.uniform(min_integral_refine_threshold_rate, max_integral_refine_threshold_rate)
    shear_threshold = random.uniform(min_integral_refine_threshold_rate, max_integral_refine_threshold_rate)

    regions, patches_ls, labels_ls = quadtree_partition_parallel(inputs,
                                                                 labels,
                                                                 feature_field=labels[:, :, 1:3],
                                                                 mask=mask,
                                                                 k=k,
                                                                 min_size=min_size,
                                                                 max_size=max_size,
                                                                 common_refine_threshold=common_refine_threshold,
                                                                 integral_refine_threshold=integral_refine_threshold,
                                                                 vorticity_threshold=vorticity_threshold,
                                                                 momentum_threshold=momentum_threshold,
                                                                 shear_threshold=shear_threshold,
                                                                 condition_type='grad',
                                                                 )  # diff, var, both, either, grad

    patches_tensor = patches_ls.reshape(patches_ls.shape[0],
                                        k,
                                        k,
                                        patches_ls.shape[-1])
    label_patches_tensor = labels_ls.reshape(labels_ls.shape[0],
                                             k,
                                             k,
                                             labels_ls.shape[-1])  # (N,k,k,dim)

    patches_tensor = patches_tensor.unsqueeze(0)
    label_patches_tensor = label_patches_tensor.unsqueeze(0)
    B, N, k, _, dim = patches_tensor.shape

    patches_ordered_tensor, label_patches_ordered_tensor = sequential_sorting(patches_tensor, label_patches_tensor)

    # Case params is a dict, turn it into a tensor
    keys = [
        x for x in case_params[0].keys() if x not in ["rotated", "dx", "dy"]
    ]
    case_params_vec = []
    for case_param in case_params:
        case_params_vec.append([case_param[k] for k in keys])

    case_params = torch.tensor(case_params_vec)  # (b, 5)

    max_size_para = torch.tensor([max_size]).unsqueeze(0).expand(case_params.shape[0], -1)
    case_params = torch.cat([case_params, max_size_para], dim=-1)  # (b, 6)
    
    return dict(
        inputs=patches_ordered_tensor.cuda(),
        label=label_patches_ordered_tensor.cuda(),
        mask=mask.cuda(),
        case_params=case_params.cuda(),
        inputs_copy=inputs_copy.cuda(),
    )

def collate_fn_shockWave(batch: list):
    k = 2
    min_common_refine_threshold_rate = 0.1
    max_common_refine_threshold_rate = 1.0
    min_integral_refine_threshold_rate = 0.1
    max_integral_refine_threshold_rate = 0.5
    
    inputs, labels = zip(*batch)
    inputs = torch.stack(inputs)  # (b, t, 3, h, w)
    labels = torch.stack(labels)  # (b, 3, h, w)
    inputs = inputs[:, :, :128, :128]
    labels = labels[:, :, :128, :128]

    labels = labels.permute(0, 2, 3, 1).squeeze(0)  # (b, 4, h, w) -> (h, w, 4)
    inputs = inputs.permute(0, 2, 3, 1).squeeze(0)  # (b, 4, h, w) -> (h, w, 4)
    
    mask = torch.ones_like(inputs[:, :, 1].unsqueeze(-1))  # (b, 1, h, w) -> (h, w, 1)
    inputs_copy = inputs.clone()

    max_size = random.randint(3, int(math.log(inputs.shape[0], k)) - 1)
    min_size = random.randint(1, max_size - 2)
    max_size = k ** max_size
    min_size = k ** min_size

    common_refine_threshold = random.uniform(min_common_refine_threshold_rate, max_common_refine_threshold_rate)
    integral_refine_threshold = random.uniform(min_integral_refine_threshold_rate, max_integral_refine_threshold_rate)
    vorticity_threshold = random.uniform(min_integral_refine_threshold_rate, max_integral_refine_threshold_rate)
    momentum_threshold = random.uniform(min_integral_refine_threshold_rate, max_integral_refine_threshold_rate)
    shear_threshold = random.uniform(min_integral_refine_threshold_rate, max_integral_refine_threshold_rate)

    regions, patches_ls, labels_ls = quadtree_partition_parallel(inputs,
                                                                 labels,
                                                                 feature_field=labels[:, :, 1:3],
                                                                 mask=mask,
                                                                 k=k,
                                                                 min_size=min_size,
                                                                 max_size=max_size,
                                                                 common_refine_threshold=common_refine_threshold,
                                                                 integral_refine_threshold=integral_refine_threshold,
                                                                 vorticity_threshold=vorticity_threshold,
                                                                 momentum_threshold=momentum_threshold,
                                                                 shear_threshold=shear_threshold,
                                                                 condition_type='grad',
                                                                 )  # diff, var, both, either, grad

    patches_tensor = patches_ls.reshape(patches_ls.shape[0],
                                        k,
                                        k,
                                        patches_ls.shape[-1])
    label_patches_tensor = labels_ls.reshape(labels_ls.shape[0],
                                             k,
                                             k,
                                             labels_ls.shape[-1])  # (N,k,k,dim)

    patches_tensor = patches_tensor.unsqueeze(0)
    label_patches_tensor = label_patches_tensor.unsqueeze(0)
    B, N, k, _, dim = patches_tensor.shape

    patches_ordered_tensor, label_patches_ordered_tensor = sequential_sorting(patches_tensor, label_patches_tensor)

    max_size_para = torch.tensor([max_size]).unsqueeze(0).expand(B, -1)
    
    return dict(
        inputs=patches_ordered_tensor.cuda(),
        label=label_patches_ordered_tensor.cuda(),
        mask=mask.cuda(),
        case_params=max_size_para.cuda(),
        inputs_copy=inputs_copy.cuda(),
    )

trian_epoch = 0

collate_fn = collate_fn_shockWave
# collate_fn = collate_fn_CFDBench

def evaluate(
        model: AutoCfdModel,
        data: CfdAutoDataset,
        output_dir: Path,
        batch_size: int = 2,
        plot_interval: int = 1,
        measure_time: bool = False,
):
    global trian_epoch

    loader = DataLoader(
        data, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )

    scores = {name: [] for name in model.loss_fn.get_score_names()}
    input_scores = deepcopy(scores)
    all_preds: List[Tensor] = []
    print("=== Evaluating ===")
    print(f"# examples: {len(data)}")
    print(f"Batch size: {batch_size}")
    print(f"# batches: {len(loader)}")
    print(f"Plot interval: {plot_interval}")
    print(f"Output dir: {output_dir}")
    start_time = time.time()
    model.eval()
    with torch.inference_mode():
        for step, batch in enumerate(loader):
            # inputs, labels, case_params = batch
            inputs = batch["inputs"]  # (b, N, k, k, dim)
            labels = batch["label"]  # (b, N, k, k, dim)

            input_loss: dict = model.loss_fn(
                labels=labels[:, :, :, :, :1], preds=inputs[:, :, :, :, :1]
            )
            for key in input_scores:
                input_scores[key].append(input_loss[key].cpu().tolist())

            outputs: dict = model(**batch)
            loss: dict = outputs["loss"]
            preds: Tensor = outputs["preds"]  # (b, N, k, k, dim)
            I_preds = inputs[:, :, :, :, :1] + model._output_normalizer.inverse(preds.reshape(-1, preds.shape[-1])).reshape(preds.shape)[:, :, :, :, :1]
            pred_loss: dict = model.loss_fn(
                labels=labels[:, :, :, :, :1], preds=I_preds
            )

            for key in scores:
                scores[key].append(pred_loss[key].cpu().tolist())
                
            all_preds.append(preds.cpu().detach())

    avg_scores = {}
    for key in scores:
        mean = np.mean(scores[key])
        input_mean = np.mean(input_scores[key])
        avg_scores[key] = mean
        avg_scores[f"input_{key}"] = input_mean
        print(f"Prediction {key}: {mean}")
        print(f"     Input {key}: {input_mean}")

    plot_loss(scores["nmse"], output_dir / "loss.png", log=False)
    return dict(
        scores=dict(
            mean=avg_scores,
            all=scores,
        ),
    )


def test(
        model: AutoCfdModel,
        data: CfdAutoDataset,
        output_dir: Path,
        infer_steps: int = 200,
        plot_interval: int = 10,
        batch_size: int = 1,
        measure_time: bool = False,
):
    assert infer_steps > 0
    assert plot_interval > 0
    output_dir.mkdir(exist_ok=True, parents=True)
    print("=== Testing ===")
    print(f"batch_size: {batch_size}")
    print(f"Plot interval: {plot_interval}")
    result = evaluate(
        model,
        data,
        output_dir=output_dir,
        batch_size=batch_size,
        plot_interval=plot_interval,
        measure_time=measure_time,
    )
    preds = result["preds"]
    scores = result["scores"]
    torch.save(preds, output_dir / "preds.pt")
    dump_json(scores, output_dir / "scores.json")
    print("=== Testing done ===")

def get_lr(step, model_size, warmup_steps=1000):
    """定义学习率调度策略：先线性增加后指数衰减"""
    step += 1
    return (model_size ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))

def train(
        model: AutoCfdModel,
        train_data: CfdAutoDataset,
        dev_data: CfdAutoDataset,
        output_dir: Path,
        num_epochs: int = 400,
        lr: float = 1e-3,
        warmup_steps: int = 4000,
        lr_step_size: int = 1,
        lr_gamma: float = 0.9,
        batch_size: int = 2,
        eval_batch_size: int = 2,
        log_interval: int = 10,
        eval_interval: int = 2,
        measure_time: bool = False,
        grad_clip_value: float = 300.0
):
    """
    Main function for training.

    ### Parameters
    - model
    - train_data
    - dev_data
    - output_dir
    ...
    - log_interval: log loss, learning rate etc. every `log_interval` steps.
    - measure_time: if `True`, will only run one epoch and print the time.
    """
    global trian_epoch
    accumulation_step = 200

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    output_dir.mkdir(exist_ok=True, parents=True)

    optimizer = Adam(model.parameters(), lr=lr)
    # 使用LambdaLR来实现线性上升然后指数下降的学习率调度策略
    scheduler = lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: get_lr(step, 256, warmup_steps)
    )

    print("====== Training ======")
    print(f"# batch: {batch_size}")
    print(f"# examples: {len(train_data)}")
    print(f"# step: {len(train_loader)}")
    print(f"# epoch: {num_epochs}")

    start_time = time.time()
    global_step = 0
    train_losses = []
    gradients_per_epoch = []

    for ep in range(num_epochs):
        ep_start_time = time.time()
        ep_train_losses = []
        trian_epoch = ep

        # accumulation_step = max(1, accumulation_step - 2)

        for step, batch in enumerate(train_loader):
            # Forward
            st = time.time()
            outputs: dict = model(**batch)

            # Backward
            loss: dict = outputs["loss"]
            loss["nmse"].backward()

            # 梯度截断 (在这里加入梯度截断)
            nn_utils.clip_grad_norm_(model.parameters(), grad_clip_value)

            # 记录梯度信息
            gradients = record_gradients_merged(model)
            gradients_per_epoch.append(gradients)

            if (step + 1) % accumulation_step == 0:
                optimizer.step()
                optimizer.zero_grad()
            scheduler.step()

            inputs = batch["inputs"]  # (b, N, k, k, dim)
            labels = batch["label"]  # (b, N, k, k, dim)
            preds: Tensor = outputs["preds"]  # (b, N, k, k, dim)


            # Log
            ep_train_losses.append(loss["nmse"].item())
            global_step += 1
            if global_step % log_interval == 0:
                
                inputs = batch["inputs"]  # (b, N, k, k, dim)
                labels = batch["label"]  # (b, N, k, k, dim)
                if GLOBAL_ARGS.model == "MSTransformer":
                    input_preds = labels[:, :, :, :, :] - inputs[:, :, :, :, :-3]
                    temp = input_preds.clone()
                    input_preds = model._output_normalizer(input_preds.reshape(-1, input_preds.shape[-1])).reshape(temp.shape)
                    input_loss: dict = model.loss_fn(
                        labels=torch.zeros_like(labels), preds=input_preds
                    )
                else:
                    input_loss: dict = model.loss_fn(
                        labels=labels, preds=inputs
                    )
                
                log_info = dict(
                    ep=ep,
                    step=step,
                    mse=f"{loss['mse'].item():.3e}/{input_loss['mse'].item():.3e}",
                    nmse=f"{loss['nmse'].item():.3e}/{input_loss['nmse'].item():.3e}",
                    lr=f"{scheduler.get_last_lr()[0]:.3e}",
                    time=round(time.time() - start_time),
                )
                print(log_info)

        if (step + 1) % accumulation_step == 0:
            optimizer.step()
            optimizer.zero_grad()

        # 可视化梯度曲线（可选，按需求设置）
        plot_gradients_merged_with_smoothing(gradients_per_epoch, output_dir, ep)

        if measure_time:
            print("Memory usage:")
            print(torch.cuda.memory_summary("cuda"))
            print("Time usage:")
            print(time.time() - ep_start_time)
            exit()

        # scheduler.step()
        train_losses += ep_train_losses
        plot_loss_curve(train_losses, ep, output_dir)

        # Plot
        if (ep + 1) % eval_interval == 0:
            ckpt_dir = output_dir / f"ckpt-{ep}"
            ckpt_dir.mkdir(exist_ok=True, parents=True)
            result = evaluate(
                model, dev_data, ckpt_dir, batch_size=eval_batch_size
            )
            dev_scores = result["scores"]
            dump_json(dev_scores, ckpt_dir / "dev_scores.json")
            dump_json(ep_train_losses, ckpt_dir / "train_loss.json")

            # Save checkpoint
            ckpt_path = ckpt_dir / "model.pt"
            print(f"Saving checkpoint to {ckpt_path}")
            if ckpt_path.exists():
                ckpt_backup_path = ckpt_dir / "backup_model.pt"
                print(f"Backing up old checkpoint to {ckpt_backup_path}")
                copyfile(ckpt_path, ckpt_backup_path)
            torch.save(model.state_dict(), ckpt_path)

            # Save average scores
            ep_scores = dict(
                ep=ep,
                train_loss=np.mean(ep_train_losses),
                dev_loss=np.mean(dev_scores["all"]["nmse"]),  # type: ignore
                time=time.time() - ep_start_time,
            )
            dump_json(ep_scores, ckpt_dir / "scores.json")
    print("====== Training done ======")
    dump_json(train_losses, output_dir / "train_losses.json")
    plot_loss(train_losses, output_dir / "train_losses.png", log=True)


def main():
    args = Args().parse_args()
    print("#" * 80)
    print(args)
    print("#" * 80)

    output_dir = get_output_dir(args, is_auto=True)
    output_dir.mkdir(exist_ok=True, parents=True)
    args.save(str(output_dir / "args.json"), with_reproducibility=False, repo_path=None)

    # Data
    print("Loading data...")
    data_dir = Path(args.data_dir)
    train_data, dev_data, test_data = get_auto_dataset(
        data_dir=data_dir,
        data_name=args.data_name,
        delta_time=args.delta_time,
        norm_props=bool(args.norm_props),
        norm_bc=bool(args.norm_bc),
        t_window=args.t_window,
    )
    assert train_data is not None
    assert dev_data is not None
    assert test_data is not None
    print(f"# train examples: {len(train_data)}")
    print(f"# dev examples: {len(dev_data)}")
    print(f"# test examples: {len(test_data)}")

    # Model
    print("Loading model")
    model = init_model(args)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {num_params} parameters")

    if "train" in args.mode:
        args.save(str(output_dir / "train_args.json"), with_reproducibility=False, repo_path=None)
        train(
            model,
            train_data=train_data,
            dev_data=dev_data,
            output_dir=output_dir,
            lr=args.lr,
            lr_step_size=args.lr_step_size,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            eval_interval=args.eval_interval,
            log_interval=args.log_interval,
            measure_time=args.measure_time,
        )
    if "test" in args.mode:
        args.save(str(output_dir / "test_args.json"), with_reproducibility=False, repo_path=None)
        # Test
        load_best_ckpt(model, output_dir)
        test_dir = output_dir / "test"
        test_dir.mkdir(exist_ok=True)
        test(
            model,
            test_data,
            output_dir / "test",
            batch_size=1,
            infer_steps=20,
            plot_interval=10,
        )

if __name__ == "__main__":
    main()
