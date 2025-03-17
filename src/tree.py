import math
import time

import torch
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import colors
import torch.nn.functional as F
from collections import defaultdict
import matplotlib.cm as cm
from matplotlib.patches import Rectangle

import torch.nn as nn
from einops import rearrange

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def pad_to_power_of_k(inputs, fill_value, k):
    def next_power_of_k(x, k):
        return k ** math.ceil(math.log(x, k))

    b, h, w, c = inputs.shape
    target_h = next_power_of_k(h, k)
    target_w = next_power_of_k(w, k)
    max_tgt = max(target_h, target_w)
    pad_h = max_tgt - h
    pad_w = max_tgt - w

    # 计算填充大小
    padding = (0, 0, 0, pad_w, pad_h, 0)  # 修正填充顺序
    padded_inputs = F.pad(inputs, padding, "constant", fill_value)
    return padded_inputs

def unified_condition_patches(regions,
                              masks,
                              nonzero_ratio_threshold,
                              min_size,
                              max_size,
                              common_refine_threshold=4.0,
                              integral_refine_threshold=0.1,
                              vorticity_threshold=0.5,
                              momentum_threshold=0.5,
                              shear_threshold=0.5,
                              condition_type='diff'):
    '''
    regions shape: num_of_patches, h, w, c
    masks shape: num_of_patches, h, w, 1
    nonzero_ratio_threshold: float
    min_size: int
    max_size: int
    common_refine_threshold: float
    integral_refine_threshold: float
    '''
    num_of_patches, height, width, _ = regions.shape

    # 计算每个patch的均值、绝对差异和非零区域
    # region_means = regions.mean(dim=(1, 2, 3), keepdim=True)
    # abs_diffs = torch.abs(regions - region_means)

    non_zero_mask = torch.any(regions != 0, dim=-1)
    non_zero_counts = non_zero_mask.sum(dim=(1, 2))
    total_elements = regions.shape[1] * regions.shape[2]

    results = torch.full((num_of_patches,), 2, dtype=torch.int64, device=regions.device)

    # 条件1: height > max_size，返回-1
    results[height > max_size] = -1

    # 条件2: height == max_size，返回1
    results[height == max_size] = 1

    # 条件3: height < min_size 或者该区域全为0，返回0
    zero_or_small = (height < min_size) | (non_zero_counts == 0)
    # results[zero_or_small] = 0

    valid_mask = (results == 2)

    if valid_mask.any():
        # 计算方差和非零比率
        # variance = regions[valid_mask].var(dim=(1, 2, 3))
        nonzero_ratio = non_zero_counts[valid_mask] / total_elements

        # **统一计算梯度**
        # 对于速度场的两个分量（假设为u和v，对应于regions的最后一个维度的0和1位置）
        u = regions[valid_mask, :, :, 0]
        v = regions[valid_mask, :, :, 1]

        # 计算u和v在x和y方向的梯度
        du_dx = torch.gradient(u, dim=2)[0]
        du_dy = torch.gradient(u, dim=1)[0]
        dv_dx = torch.gradient(v, dim=2)[0]
        dv_dy = torch.gradient(v, dim=1)[0]

        # **计算梯度的范数，用于common_condition和integral_condition**
        gradients_u = torch.sqrt(du_dx ** 2 + du_dy ** 2)
        gradients_v = torch.sqrt(dv_dx ** 2 + dv_dy ** 2)
        gradients_norm = torch.sqrt(gradients_u ** 2 + gradients_v ** 2)
        gradients = gradients_norm.mean(dim=(1, 2))

        # 计算common_refine_condition
        avg_gradient = gradients.mean()

        # print(gradients.shape, avg_gradient.shape,avg_gradient * common_refine_threshold)

        common_condition = gradients > (avg_gradient * common_refine_threshold)

        # 计算integral_refine_condition
        sorted_gradients = torch.sort(gradients).values
        threshold_index = int(len(sorted_gradients) * (1 - integral_refine_threshold))
        integral_condition = gradients >= sorted_gradients[threshold_index]

        # **方法1和方法4：计算涡量和旋度场的条件**
        # 计算涡量（旋度）
        vorticity = dv_dx - du_dy  # dv/dx - du/dy
        vorticity_magnitude = torch.abs(vorticity)
        vorticity_mean = vorticity_magnitude.mean(dim=(1, 2))

        # 涡量细分条件（方法1）
        vorticity_condition = vorticity_mean > vorticity_threshold * 0.5

        # **方法3：动量守恒偏差细分**
        # 计算每个patch的总动量
        momentum_x = u.sum(dim=(1, 2))
        momentum_y = v.sum(dim=(1, 2))
        momentum_magnitude = torch.sqrt(momentum_x ** 2 + momentum_y ** 2)
        avg_momentum = momentum_magnitude.mean()
        momentum_condition = momentum_magnitude > avg_momentum * momentum_threshold * 9

        # **方法7：Kelvin-Helmholtz 不稳定性细分**
        # Kelvin-Helmholtz 不稳定性检测：基于速度场剪切层的强度
        shear_strength = torch.abs(du_dy - dv_dx)  # 剪切强度
        kh_instability_condition = torch.any(shear_strength > shear_threshold, dim=(1, 2))

        mask_condition = torch.any(masks[valid_mask] != 1, dim=(1, 2, 3))
        ratio_condition = nonzero_ratio <= nonzero_ratio_threshold

        # if condition_type == 'diff':
        #     condition_result = diff_condition | mask_condition | ratio_condition | vorticity_condition | curl_condition | momentum_condition | instability_condition
        # elif condition_type == 'var':
        #     condition_result = var_condition | mask_condition | ratio_condition
        # elif condition_type == 'both':
        #     condition_result = (diff_condition & var_condition) | mask_condition | ratio_condition
        # elif condition_type == 'either':
        #     condition_result = (diff_condition | var_condition) | mask_condition | ratio_condition
        if condition_type == 'grad':
            condition_result = mask_condition | ratio_condition | integral_condition | common_condition
                    # condition_result = vorticity_condition
        # vorticity_condition | momentum_condition | kh_instability_condition
        else:
            raise ValueError("Invalid condition type specified")

        results[valid_mask] = torch.where(condition_result, 1, 2)

    return results

def quadtree_partition_parallel(
    inputs: torch.tensor, labels: torch.tensor, mask: torch.tensor,
    feature_field: torch.tensor,
    nonzero_ratio_threshold: float = 0.99, k: int = 2,
    min_size: int = 1, max_size: int = 4,
    common_refine_threshold=0.4,
    integral_refine_threshold=0.1,
    vorticity_threshold=0.5,
    momentum_threshold=0.5,
    shear_threshold=0.5,
    condition_type='both',
                                ):
    '''
    inputs: 输入图像，shape为(h,w,c)
    labels: 输入标签，shape为(h,w,c)
    mask: 输入mask，shape为(h,w,1) 0-1值
    feature_field: 输入特征场，shape为(h,w,c)
    '''
    inputs, labels, mask, feature_field = inputs.cuda(), labels.cuda(), mask.cuda(), feature_field.cuda()
    h_, w_, c = inputs.shape

    # 初始区域为整个图像
    # N,4
    # N是区域数，4是用于区域索引的左上角和右下角
    cur_regions_index = torch.tensor([[0, 0, h_ - 1, w_ - 1]], dtype=torch.long, device='cuda')  # shape: (N,4)

    regions_final_ls = []
    patches_final_ls = []
    labels_final_ls = []

    depth = 0

    # 从cur_regions_index中取出cur_regions, shape为(N,h_cur,w_cur,c)
    while cur_regions_index.shape[0] > 0:

        # print(cur_regions_index)

        def get_data(data_ls, x1, y1, x2, y2):
            '''
            data one: shape: (h, w, c), torch.tensor
            x1, y1, x2, y2 shape: (N,), torch.tensor
            return shape: (N, h_, w_, c)
            '''
            h_ = (x2[0] - x1[0] + 1).item()
            w_ = (y2[0] - y1[0] + 1).item()

            N = x1.shape[0]

            rows = torch.arange(h_, device='cuda').unsqueeze(0).expand(N, -1) + x1.unsqueeze(1)
            cols = torch.arange(w_, device='cuda').unsqueeze(0).expand(N, -1) + y1.unsqueeze(1)

            grid_rows = rows.unsqueeze(2).expand(N, h_, w_)
            grid_cols = cols.unsqueeze(1).expand(N, h_, w_)

            grid_rows = grid_rows.view(N, h_, w_)
            grid_cols = grid_cols.view(N, h_, w_)

            if isinstance(data_ls, list):
                data = []
                for data_one in data_ls:
                    data.append(data_one[grid_rows, grid_cols])
                return data
            else:
                return data_ls[grid_rows, grid_cols]

        # 提取当前区域
        x1s, y1s, x2s, y2s = cur_regions_index[:, 0], cur_regions_index[:, 1], cur_regions_index[:,
                                                                               2], cur_regions_index[:,
                                                                                   3]  # shape: (N,)

        # 确定每个区域的宽和高 (所有区域相同)
        h_cur = (x2s[0] - x1s[0] + 1).item()
        w_cur = (y2s[0] - y1s[0] + 1).item()

        # 这里一定能够整除
        h_sub = h_cur // k
        w_sub = w_cur // k

        # 如果当前区域的宽或高小于等于1，则不再细分
        if h_sub <= 0 or w_sub <= 0 or h_sub < min_size // k:
            break

        # 使用高级索引提取对应区域，shape为(N,h_cur,w_cur,c)
        cur_regions, cur_labels, cur_masks, cur_features = get_data([inputs, labels, mask, feature_field], x1s, y1s,
                                                                    x2s, y2s)
        # cur_regions shape: (N, h_cur, w_cur, c)
        # cur_labels shape: (N, h_cur, w_cur, c)
        # cur_masks shape: (N, h_cur, w_cur, 1)
        # cur_features shape: (N, h_cur, w_cur, c)

        # 接下来计算condition，得到每个区域的条件值con_res，shape为(N,)
        con_res = unified_condition_patches(cur_regions, cur_masks,
                                            nonzero_ratio_threshold,
                                            min_size, max_size,
                                            common_refine_threshold=common_refine_threshold,
                                            integral_refine_threshold=integral_refine_threshold,
                                            vorticity_threshold=vorticity_threshold,
                                            momentum_threshold=momentum_threshold,
                                            shear_threshold=shear_threshold,
                                            condition_type=condition_type)  # (N, )

        # print(con_res.shape)

        # 根据con_res，将其中值为0的区域舍弃（不储存不细分），将其中值为2的区域储存但不细分，将其中值为1的区域储存并细分，将其中值为-1的区域细分但不储存
        # 找到要存储的区域（值为1或2）的index，shape为(save_num,)
        # 找到要细分的区域（值为1或-1）的index，shape为(subdivide_num,)

        # 存储的逻辑：先细分，对细分后的区域进行存储
        # 细分的逻辑：先细分，让细分后的区域在下一轮循环进行进一步细分，然后对细分后的区域进行存储

        subdivide_index = torch.where((con_res == 1) | (con_res == -1) | (con_res == 2))[0]
        # 将con_res不等于1和-1和2的区域的值设为0
        con_res[(con_res != 1) & (con_res != -1) & (con_res != 2)] = 0
        # 去除con_res为0的区域
        con_res = con_res[con_res != 0]
        # 此时con_res的shape为(subdivide_num,)

        # 对每个区域进行k分
        to_subdivide_regions_index = cur_regions_index[subdivide_index]  # shape: (subdivide_num, 4)
        # 对to_subdivide_regions_index的每个区域k分后的新区域的index，shape为(subdivide_num, k*k, 4)，分成k*k个区域

        subdivide_num = to_subdivide_regions_index.shape[0]

        assert subdivide_num == con_res.shape[0]

        if subdivide_num == 0:
            break

        # print('height', h_cur, 'width', w_cur, 'subdivide_num', subdivide_num)

        # 使用 arange 生成子区域的行和列的偏移量 (k*k,)
        row_offsets = torch.arange(k, device='cuda').view(-1, 1) * h_sub  # (k, 1)
        col_offsets = torch.arange(k, device='cuda').view(1, -1) * w_sub  # (1, k)

        # 计算每个子区域的左上角 (x1, y1) 和右下角 (x2, y2)
        x1s = to_subdivide_regions_index[:, 0]  # (subdivide_num,)
        y1s = to_subdivide_regions_index[:, 1]  # (subdivide_num,)
        x1_sub = x1s.view(-1, 1, 1) + row_offsets  # (subdivide_num, k, 1)
        y1_sub = y1s.view(-1, 1, 1) + col_offsets  # (subdivide_num, 1, k)

        x2_sub = x1_sub + h_sub - 1  # (subdivide_num, k, 1)
        y2_sub = y1_sub + w_sub - 1  # (subdivide_num, 1, k)

        # 使用广播机制扩展到 (subdivide_num, k, k) 形状
        x1_sub = x1_sub.expand(-1, k, k)  # (subdivide_num, k, k)
        y1_sub = y1_sub.expand(-1, k, k)  # (subdivide_num, k, k)
        x2_sub = x2_sub.expand(-1, k, k)  # (subdivide_num, k, k)
        y2_sub = y2_sub.expand(-1, k, k)  # (subdivide_num, k, k)

        # 将 (k, k) 的网格拉平成 (k*k,)
        x1_sub = x1_sub.reshape(subdivide_num, k * k)
        y1_sub = y1_sub.reshape(subdivide_num, k * k)
        x2_sub = x2_sub.reshape(subdivide_num, k * k)
        y2_sub = y2_sub.reshape(subdivide_num, k * k)

        # 拼接成最终的索引，形状为 (subdivide_num, k*k, 4)
        subdivided_regions_index = torch.stack([x1_sub, y1_sub, x2_sub, y2_sub], dim=-1)  # (subdivide_num, k*k, 4)

        # 获取要进入下一轮循环的细分区域的index，为con_res==1和con_res==-1的区域
        next_loop_regions_index = subdivided_regions_index[(con_res == 1) | (con_res == -1)]

        # next_loop_regions_num = next_loop_regions_index.shape[0]
        # print('next_loop_regions_num', next_loop_regions_num)

        # 在此处更新cur_regions_index，shape为(next_loop_regions_num, 4)
        cur_regions_index = next_loop_regions_index.reshape(-1, 4)

        ##########至此，细分完成
        ##########接下来，完成存储

        # 接下来，添加con_res==1和con_res==2的区域的index，shape为(subdivide_save_num,)
        subdivide_save_regions_index = subdivided_regions_index[
            (con_res == 1) | (con_res == 2)]  # shape: (subdivide_save_num, k*k, 4)
        subdivide_save_num = subdivide_save_regions_index.shape[0]

        if subdivide_save_num == 0:
            # depth+=1
            continue

        subdivide_save_regions_index = subdivide_save_regions_index.reshape(-1, 4)  # shape: (subdivide_save_num*k*k, 4)

        # 添加con_res==2的区域

        # print('cell num',subdivide_save_regions_index.shape[0])
        regions_final_ls.append(subdivide_save_regions_index)

        # 提取每个区域的数据
        subdivide_save_regions, subdivide_save_labels = get_data([inputs, labels], subdivide_save_regions_index[:, 0],
                                                                 subdivide_save_regions_index[:, 1],
                                                                 subdivide_save_regions_index[:, 2],
                                                                 subdivide_save_regions_index[:, 3])
        # subdivide_save_regions shape: (subdivide_save_num*k*k, h_sub, w_sub, c)
        # subdivide_save_labels shape: (subdivide_save_num*k*k, h_sub, w_sub, c)

        # subdivide_save_num*k*k -> subdivide_save_num, k*k
        subdivide_save_regions = subdivide_save_regions.reshape(subdivide_save_num, k * k, h_sub, w_sub, c)
        subdivide_save_labels = subdivide_save_labels.reshape(subdivide_save_num, k * k, h_sub, w_sub, c)

        # 对(h_sub, w_sub)这个区域进行平均，得到(subdivide_save_num, k*k, c)的patch
        subdivide_save_patches = subdivide_save_regions.mean(dim=(2, 3))  # shape: (subdivide_save_num, k*k, c)
        subdivide_save_labels = subdivide_save_labels.mean(dim=(2, 3))

        # # 替换均值为L2范数
        # subdivide_save_patches = torch.sqrt(
        #     (subdivide_save_regions ** 2).mean(dim=(2, 3)))  # shape: (subdivide_save_num, k*k, c)
        # subdivide_save_labels = torch.sqrt((subdivide_save_labels ** 2).mean(dim=(2, 3)))

        # 对subdivide_save_patches加入位置信息，shape: (subdivide_save_num, k*k, c+3)
        # 位置信息是左上角x1 y1 depth
        subdivide_save_regions_index = subdivide_save_regions_index.reshape(subdivide_save_num, k * k, 4)
        x1 = subdivide_save_regions_index[:, :, 0].unsqueeze(-1)  # (subdivide_save_num, k*k, 1)
        y1 = subdivide_save_regions_index[:, :, 1].unsqueeze(-1)  # (subdivide_save_num, k*k, 1)
        depth_tensor = torch.full((subdivide_save_num, k * k, 1), depth, device='cuda')  # (subdivide_save_num, k*k, 1)
        subdivide_save_patches = torch.cat([subdivide_save_patches, depth_tensor, x1, y1],
                                           dim=-1)  # (subdivide_save_num, k*k, c+3)

        patches_final_ls.append(subdivide_save_patches)
        labels_final_ls.append(subdivide_save_labels)

        depth += 1

    # patches_final_ls->tensor
    regions_final = torch.cat(regions_final_ls, dim=0)
    patches_final = torch.cat(patches_final_ls, dim=0)
    labels_final = torch.cat(labels_final_ls, dim=0)
    # print(regions_final.shape, patches_final.shape, labels_final.shape)
    return regions_final, patches_final, labels_final

def visualize_quadtree(inputs: torch.tensor, regions: list, save_path: str = "quadtree_visualization"):
    fig, ax = plt.subplots()
    combined_image = torch.sum(inputs[0], dim=-1)
    cax = ax.imshow(combined_image, cmap='gray')

    # 绘制每个区域的矩形框
    for region in regions:
        x, y, height, width = region
        rect = patches.Rectangle((x - 0.5, y - 0.5), width, height, linewidth=0.4, edgecolor='r', facecolor='none')
        ax.add_patch(rect)

    fig.colorbar(cax, ax=ax, orientation='vertical')

    # 生成随机数并拼接到文件名
    random_num = random.randint(1000, 9999)
    final_save_path = f"{save_path}_{random_num}.png"

    # 保存图像
    plt.savefig(final_save_path)
    print(f"Image saved to {final_save_path}")
    plt.close(fig)  # 关闭图像，释放内存

def visualize_patches(inputs: torch.tensor, patches_ls: list, k: int, max_size: int,
                      save_path: str = "output_image.png"):
    depth_dict = {}

    # 处理每个patch_set并计算patch大小
    for patch_set in patches_ls:
        # print(patch_set.shape)
        x, y, depth = patch_set[0, 0, -3:].int().tolist()

        if depth not in depth_dict:
            depth_dict[depth] = []

        # 根据深度计算当前patch的大小
        patch_size = max_size // (k ** depth)

        # 将patch和其大小信息存入depth_dict
        depth_dict[depth].append((x, y, patch_set[:, :, :-3], patch_size))

    # 为每个depth绘制单独的图像
    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)
    combined_image = torch.sum(inputs, dim=-1)
    cax = ax.imshow(combined_image, cmap='gray')

    # 按照patch的深度排序绘制，确保较大patch先绘制
    for depth in sorted(depth_dict.keys()):
        patches_at_depth = depth_dict[depth]

        for (x, y, features, patch_size) in patches_at_depth:
            # 遍历每个patch内的k*k子区域，单独显示
            for i in range(k):
                for j in range(k):
                    sub_x = x + i * patch_size
                    sub_y = y + j * patch_size
                    feature_value = features[j, i].mean().item()

                    # 绘制每个子区域的色块
                    rect = patches.Rectangle((sub_x - 0.5, sub_y - 0.5), patch_size, patch_size,
                                             linewidth=0.4, edgecolor='r', facecolor='none')
                    ax.add_patch(rect)

                    # 在色块中心显示特征值
                    ax.text(sub_x + patch_size / 2 - 0.5, sub_y + patch_size / 2 - 0.5, f'{feature_value:.2f}',
                            color='white', fontsize=12 / math.log2(depth + 2), ha='center', va='center')

    fig.colorbar(cax, ax=ax, orientation='vertical')
    plt.title('Visualization of Patches with Features')

    # 生成随机数并拼接到文件名
    random_num = random.randint(1000, 9999)
    final_save_path = f"{save_path}_{random_num}.png"

    # 保存图像
    plt.savefig(final_save_path)
    print(f"Image saved to {final_save_path}")
    plt.close(fig)  # 关闭图像，释放内存

def reconstruct_image(inputs_shape: tuple,
                      patches_final: torch.tensor,
                      max_size: int,
                      k: int,
                      is_residual: bool = False
                      ):
    '''
    inputs_shape shape: (h, w, c)
    patches_final shape: (N, k, k, c+3)
    max_size: int
    k: int
    return img_reconstructed shape: (h, w, c)
    '''

    # patches 的 最后三个维度分别是 depth, x, y
    depth = patches_final[:, 0, 0, -3]  # (N,)
    x = patches_final[..., -2]  # (N, k, k)
    y = patches_final[..., -1]  # (N, k, k)

    # patches 的 元数据是 从头到倒数第四个
    data = patches_final[..., :-3]  # (N, k, k, c)

    # 根据深度计算当前patch的大小
    cell_size = int(max_size) // (k ** (depth + 1))  # (N,)
    min_depth = int(depth.min().item())
    max_depth = int(depth.max().item())

    # 初始化一张图，和inputs一样大小，初值为 NaN
    img_reconstructed = torch.full(inputs_shape, float('nan')).to(patches_final.device)  # (h, w, c)

    for cur_depth in range(min_depth, max_depth + 1):
        cur_depth_mask = (depth == cur_depth)

        cur_data = data[cur_depth_mask]  # (N, k, k, c)
        cur_x1 = x[cur_depth_mask].flatten().long()  # (N*k*k,)
        cur_y1 = y[cur_depth_mask].flatten().long()  # (N*k*k,)
        cur_data = rearrange(cur_data, 'n h w c -> (n h w) c')  # (N*k*k, c)

        cur_cell_size = cell_size[cur_depth_mask]
        cur_cell_size = int(cur_cell_size[0].item())  # 同层的patch size是一样的

        # 生成二维索引的网格
        grid_x, grid_y = torch.meshgrid(
            torch.arange(cur_cell_size),
            torch.arange(cur_cell_size)
        )
        grid_x = grid_x.flatten().cuda()
        grid_y = grid_y.flatten().cuda()

        # 对每个cell的左上角坐标加上网格偏移
        full_x = cur_x1[:, None] + grid_x  # (N*k*k, cur_cell_size^2)
        full_y = cur_y1[:, None] + grid_y  # (N*k*k, cur_cell_size^2)

        # 将偏移后的索引展平以适配 img_reconstructed 的大小
        full_x = full_x.flatten()
        full_y = full_y.flatten()

        # 使用 full_x 和 full_y 的高级索引更新图像
        if is_residual:
            img_reconstructed[full_x, full_y, :] += cur_data.repeat_interleave(cur_cell_size ** 2, dim=0)
        else:
            img_reconstructed[full_x, full_y, :] = cur_data.float().repeat_interleave(cur_cell_size ** 2, dim=0)

    return img_reconstructed

def visualize_patches_by_color(inputs: torch.tensor,
                               patches_tensor: torch.tensor,
                               k: int,
                               max_size: torch.tensor,
                               title: str = 'Visualization of Patches with Black and White Gradient',
                               sum_channels: bool = True,
                               cmap_name: str = 'viridis'
                               ):
    img = reconstruct_image(inputs.shape, patches_tensor, max_size, k)  # (h, w, c)

    # to cpu
    img = img.cpu().detach()
    data = patches_tensor[..., :-3]  # (N, k, k, c)
    cur_min = data.min().item()
    cur_max = data.max().item()

    # Plot setup
    fig, ax = plt.subplots(figsize=(30, 30), dpi=50)

    if sum_channels:
        # Sum across channels and display as grayscale
        img = img.sum(dim=-1)
        img = (img - cur_min) / (cur_max - cur_min)
        cax = ax.imshow(img, cmap=cmap_name)
        fig.colorbar(cax, ax=ax, orientation='vertical')
    else:
        # Display each channel independently in grayscale
        for i in range(img.shape[-1]):
            plt.figure(figsize=(5, 5), dpi=100)
            plt.imshow(img[:, :, i], cmap=cmap_name, vmin=0, vmax=1)
            plt.colorbar()
            plt.title(f"{title} - Channel {i+1}")
            save_path = f'../temp/{title}_channel_{i+1}.png'
            plt.savefig(save_path)
            print(f"Image for channel {i+1} saved to {save_path}")
            plt.show()

    # Save the summed image if sum_channels is True
    if sum_channels:
        plt.title(title)
        save_path = f'../temp/{title}.png'
        plt.savefig(save_path)
        print(f"Image saved to {save_path}")

def visualize_patches_by_color_beta(inputs_shape,
                               patches_tensor: torch.tensor,
                               title: str = 'Visualization of Patches with Black and White Gradient',
                               sum_channels: bool = True,
                               cmap_name: str = 'viridis'
                               ):
    
    img = reconstruct_amr_tokens(inputs_shape, patches_tensor, False)  # (h, w, c)

    # to cpu
    img = img.cpu().detach()
    data = patches_tensor[..., :-4]  # (N, k, k, c)
    cur_min = data.min().item()
    cur_max = data.max().item()

    # Plot setup
    fig, ax = plt.subplots(figsize=(5, 5), dpi=100)

    if sum_channels:
        # Sum across channels and display as grayscale
        img = img.sum(dim=-1)
        img = (img - cur_min) / (cur_max - cur_min)
        cax = ax.imshow(img, cmap=cmap_name)
        fig.colorbar(cax, ax=ax, orientation='vertical')
    else:
        # Display each channel independently in grayscale
        for i in range(img.shape[-1]):
            plt.figure(figsize=(5, 5), dpi=100)
            plt.imshow(img[:, :, i], cmap=cmap_name, vmin=0, vmax=1)
            plt.colorbar()
            plt.title(f"{title} - Channel {i+1}")
            save_path = f'../temp/{title}_channel_{i+1}.png'
            plt.savefig(save_path)
            print(f"Image for channel {i+1} saved to {save_path}")
            plt.show()

    # Save the summed image if sum_channels is True
    if sum_channels:
        plt.title(title)
        save_path = f'../temp/{title}.png'
        plt.savefig(save_path)
        print(f"Image saved to {save_path}")

def visualize_patches_by_color_with_borders(inputs: torch.tensor,
                                            patches_tensor: torch.tensor,
                                            k: int,
                                            max_size: torch.tensor,
                                            title: str = 'Visualization of Patches with Borders',
                                            sum_channels: bool = True,
                                            cmap_name: str = 'viridis',
                                            border_color: str = 'black',  # Set border color
                                            border_thickness: int = 0.15        # Set border thickness
                                            ):
    img = reconstruct_image(inputs.shape, patches_tensor, max_size, k)  # (h, w, c)

    # to cpu
    img = img.cpu().detach()
    data = patches_tensor[..., :-3]  # (N, k, k, c)
    cur_min = data.min().item()
    cur_max = data.max().item()

    # Plot setup
    fig, ax = plt.subplots(figsize=(30, 30), dpi=300)

    if sum_channels:
        # Sum across channels and display as grayscale
        img = img.sum(dim=-1)
        img = (img - cur_min) / (cur_max - cur_min)
        cax = ax.imshow(img, cmap=cmap_name, vmin=0, vmax=1.4)
        fig.colorbar(cax, ax=ax, orientation='vertical')
    else:
        # Display each channel independently in grayscale
        for i in range(img.shape[-1]):
            plt.figure(figsize=(5, 5), dpi=100)
            plt.imshow(img[:, :, i], cmap=cmap_name, vmin=0, vmax=1)
            plt.colorbar()
            plt.title(f"{title} - Channel {i+1}")
            save_path = f'../temp/{title}_channel_{i+1}.png'
            plt.savefig(save_path)
            print(f"Image for channel {i+1} saved to {save_path}")
            plt.show()

    # Draw borders for each patch cell
    depth = patches_tensor[:, 0, 0, -3]  # (N,)
    x = patches_tensor[..., -2]  # (N, k, k)
    y = patches_tensor[..., -1]  # (N, k, k)

    # Iterate over patches and draw borders
    for cur_depth in range(int(depth.min().item()), int(depth.max().item()) + 1):
        cur_depth_mask = (depth == cur_depth)

        cur_x1 = x[cur_depth_mask].flatten().long()  # (N*k*k,)
        cur_y1 = y[cur_depth_mask].flatten().long()  # (N*k*k/)
        
        # Compute the cell size directly for the current depth
        cur_cell_size = int(max_size // (k ** (cur_depth + 1)))  # Direct integer division

        # Plot the borders of each patch cell
        for cx, cy in zip(cur_x1, cur_y1):
            rect = Rectangle((cy.item()-0.5, cx.item()-0.5), cur_cell_size, cur_cell_size, 
                             linewidth=border_thickness, edgecolor=border_color, facecolor='none')
            ax.add_patch(rect)

    # Save the final image
    plt.title(title)
    save_path = f'../temp/{title}_with_borders.png'
    plt.savefig(save_path)
    print(f"Image with borders saved to {save_path}")

from matplotlib.patches import Rectangle
def visualize_individual_patches(patches_tensor: torch.tensor,
                                 inputs_shape: tuple,
                                 k: int,
                                 max_size: int,
                                 title_prefix: str = 'Patch Visualization',
                                 cmap_name: str = 'viridis',
                                 border_color: str = 'black',
                                 border_thickness: int = 0.15):
    '''
    patches_tensor shape: (N, k, k, c+3)
    max_size: int
    k: int
    Visualizes each depth independently with patches deployed according to position.
    '''
    depth = patches_tensor[:, 0, 0, -3]  # (N,)
    data = patches_tensor[..., :-3]  # (N, k, k, c)
    cur_min = data.min().item()
    cur_max = data.max().item()
    x = patches_tensor[..., -2]  # (N, k, k)
    y = patches_tensor[..., -1]  # (N, k, k)

    unique_depths = sorted(depth.unique().tolist())  # 获取所有深度的唯一值并排序

    for cur_depth in unique_depths:
        cur_depth_mask = (depth == cur_depth)
        cur_patches = patches_tensor[cur_depth_mask]  # 筛选当前 depth 的 patches

        # 使用 reconstruct_image 将当前 depth 的 patches 拼接为完整图像
        img_reconstructed = reconstruct_image(inputs_shape, cur_patches, max_size, k)

        # 将 img_reconstructed 数据归一化并转换为 float32 类型
        img_reconstructed = img_reconstructed.cpu().detach().sum(dim=-1).float()  # 将通道数据叠加，并转换为 float32
        img_reconstructed = (img_reconstructed - cur_min) / (cur_max - cur_min)  # Min-Max 归一化

        # 可视化并保存当前 depth 的拼接图像
        fig, ax = plt.subplots(figsize=(10, 10), dpi=100)
        cax = ax.imshow(img_reconstructed, cmap=cmap_name, vmin=0, vmax=1.6)
        # fig.colorbar(cax, ax=ax, orientation='vertical')

        # 绘制更浅层及当前层的 patch 边界
        for depth_level in unique_depths:
            if depth_level > cur_depth:  # 仅绘制小于等于当前深度的 patch 边界
                break

            depth_mask = (depth == depth_level)
            depth_x = x[depth_mask].flatten().long()
            depth_y = y[depth_mask].flatten().long()
            cell_size = int(max_size // (k ** (int(depth_level) + 1)))  # 计算当前 depth 的 cell 大小

            for cx, cy in zip(depth_x, depth_y):
                rect = Rectangle((cy.item() - 0.5, cx.item() - 0.5), cell_size, cell_size, 
                                 linewidth=border_thickness, edgecolor=border_color, facecolor='none')
                ax.add_patch(rect)

        # 添加标题并保存图像
        # plt.title(f"{title_prefix} - Depth {int(cur_depth)}")
        # 不显示坐标轴
        plt.axis('off')
        save_path = f'../temp/{title_prefix}_depth_{int(cur_depth)}_with_borders.png'
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.show()
        print(f"Image with borders for depth {int(cur_depth)} saved to {save_path}")

def visualize_individual_patches_(patches_tensor: torch.tensor,
                                 inputs_shape: tuple,
                                 k: int,
                                 max_size: int,
                                 title_prefix: str = 'Patch Visualization',
                                 cmap_name: str = 'viridis'):
    '''
    patches_tensor shape: (N, k, k, c+3)
    max_size: int
    k: int
    Visualizes each depth independently with patches deployed according to position.
    '''
    depth = patches_tensor[:, 0, 0, -3]  # (N,)
    data = patches_tensor[..., :-3]  # (N, k, k, c)
    cur_min = data.min().item()
    cur_max = data.max().item()

    for cur_depth in depth.unique():
        cur_depth_mask = (depth == cur_depth)
        cur_patches = patches_tensor[cur_depth_mask]  # 筛选当前 depth 的 patches

        # 使用 reconstruct_image 将当前 depth 的 patches 拼接为完整图像
        img_reconstructed = reconstruct_image(inputs_shape, cur_patches, max_size, k)

        # 将 img_reconstructed 数据归一化并转换为 float32 类型
        img_reconstructed = img_reconstructed.cpu().detach().sum(dim=-1).float()  # 将通道数据叠加，并转换为 float32
        img_reconstructed = (img_reconstructed - cur_min) / (cur_max - cur_min)  # Min-Max 归一化

        # 可视化并保存当前 depth 的拼接图像
        fig, ax = plt.subplots(figsize=(10, 10), dpi=100)
        cax = ax.imshow(img_reconstructed, cmap=cmap_name, vmin=0, vmax=1.6)
        # cax.set_clim(0, 1)  # 将 0 和 1 作为颜色映射的范围
        fig.colorbar(cax, ax=ax, orientation='vertical')
        plt.title(f"{title_prefix} - Depth {int(cur_depth.item())}")
        save_path = f'../temp/{title_prefix}_depth_{int(cur_depth.item())}.png'
        plt.savefig(save_path)
        plt.show()
        print(f"Image for depth {int(cur_depth.item())} saved to {save_path}")

def visualize_individual_patches__(patches_tensor: torch.tensor,
                                   k: int,
                                   max_size: int,
                                   title_prefix: str = 'Patch Visualization',
                                   cmap_name: str = 'viridis'):
    '''
    patches_tensor shape: (N, k, k, c+3)
    max_size: int
    k: int
    Visualizes each patch independently with normalization.
    '''
    # patches 的 最后三个维度分别是 depth, x, y
    depth = patches_tensor[:, 0, 0, -3]  # (N,)
    x = patches_tensor[..., -2]  # (N, k, k)
    y = patches_tensor[..., -1]  # (N, k, k)

    # patches 的 元数据是从头到倒数第四个
    data = patches_tensor[..., :-3]  # (N, k, k, c)
    cur_min = data.min().item()
    cur_max = data.max().item()
    # 根据深度计算当前patch的大小
    cell_size = max_size // (k ** (depth + 1))  # (N,)

    for idx, cur_depth in enumerate(depth.unique()):
        cur_depth_mask = (depth == cur_depth)
        cur_data = data[cur_depth_mask]  # (N, k, k, c)

        # 循环每个patch，生成单独的图像
        for i, patch_data in enumerate(cur_data):
            # 将数据归一化
            patch_data = patch_data.cpu().detach().numpy()
            patch_img = patch_data.sum(axis=-1)  # 将通道数据叠加
            patch_img = (patch_img - cur_min) / (cur_max - cur_min)  # Min-Max 归一化
            # print(patch_img.min(), patch_img.max())

            fig, ax = plt.subplots(figsize=(3, 3), dpi=100)
            cax = ax.imshow(patch_img, cmap=cmap_name, vmin=0, vmax=1.6)
            fig.colorbar(cax, ax=ax, orientation='vertical')
            plt.title(f"{title_prefix} - Depth {int(cur_depth.item())} - Patch {i}")
            save_path = f'../temp_vispatch/patch{int(cur_depth.item())}_{i}.png'
            plt.savefig(save_path)
            # plt.show()
            print(f"Patch image saved to {save_path}")
            

def visualize_patches_by_color___(inputs: torch.tensor,
                                  patches_tensor: torch.tensor,
                                  k: int,
                                  max_size: torch.tensor,
                                  title: str = 'Visualization of Patches with Black and White Gradient'
                                  ):
    inputs = inputs.cpu()
    patches_tensor = patches_tensor.cpu()
    max_size = max_size.item()
    # k = k.item()
    depth_dict = {}

    # 处理每个patch_set并计算patch大小
    for patch_set in patches_tensor:
        depth, x, y = patch_set[0, 0, -3:].int().tolist()

        if depth not in depth_dict:
            depth_dict[depth] = []

        # 根据深度计算当前patch的大小
        patch_size = max_size // (k ** (depth + 1))
        # print('depth', depth, 'x', x, 'y', y, 'patch_size', patch_size)

        # 将patch和其大小信息存入depth_dict
        depth_dict[depth].append((x, y, patch_set[:, :, :-3], patch_size))

    # 为每个depth绘制单独的图像
    fig, ax = plt.subplots(figsize=(10, 10), dpi=100)
    # combined_image = torch.sum(inputs, dim=-1) # (h, w)
    combined_image = torch.zeros_like(inputs).sum(dim=-1).cpu()
    cax = ax.imshow(combined_image, cmap='gray')

    # 获取灰度颜色映射
    cmap = cm.get_cmap('gray')

    # 按照patch的深度排序绘制，确保较大patch先绘制
    for depth in sorted(depth_dict.keys()):
        patches_at_depth = depth_dict[depth]

        for (x, y, features, patch_size) in patches_at_depth:
            # 遍历每个patch内的k*k子区域，单独显示
            for i in range(k):
                for j in range(k):
                    sub_x = x + i * patch_size
                    sub_y = y + j * patch_size
                    feature_value = features[i, j].mean().item()

                    # 将特征值映射到灰度颜色，并确保返回的是RGBA值
                    # normalized_value = feature_value / features.max().item()
                    color = cmap(feature_value)

                    # 绘制每个子区域的色块并填充颜色
                    rect = patches.Rectangle((sub_y - 0.5, sub_x - 0.5), patch_size, patch_size,
                                             linewidth=0.8, edgecolor='r', facecolor=color)
                    ax.add_patch(rect)

    fig.colorbar(cax, ax=ax, orientation='vertical')
    plt.title(title)
    plt.show()

    save_path = f'../temp/save_{title}.png'
    plt.savefig(save_path)


def show_regions_by_size(inputs: torch.tensor, regions: list):
    region_dict = {}
    for region in regions:
        x, y, height, width = region
        size = (height, width)
        if size not in region_dict:
            region_dict[size] = []
        region_dict[size].append(region)

    for size, region_list in region_dict.items():
        fig, ax = plt.subplots()
        combined_image = inputs[0, :, :, 0] + inputs[0, :, :, 1]
        cax = ax.imshow(combined_image, cmap='gray')

        for region in region_list:
            x, y, height, width = region
            rect = patches.Rectangle((x - 0.5, y - 0.5), width, height, linewidth=1, edgecolor='r', facecolor='none')
            ax.add_patch(rect)

        fig.colorbar(cax, ax=ax, orientation='vertical')
        plt.title(f"Regions of size {size}")
        plt.show()


if __name__ == '__main__':
    # 示例调用
    inputs = torch.randn(1, 18, 23, 2)  # 18, 23
    inputs[(inputs < 1)] = 0
    fill_value = 0.0
    # k-ary 树划分
    k = 2

    max_size = random.randint(1, int(math.sqrt(inputs.shape[1] // k)))
    min_size = random.randint(0, max_size)
    # max_size = k ** max_size
    # min_size = k ** min_size
    max_size = 16
    min_size = 1
    print("max_size: ", max_size)
    print("min_size: ", min_size)

    inputs = pad_to_power_of_k(inputs, fill_value, k)
    mask = torch.ones(inputs.shape)

    start_time = time.time()
    regions, patches_ls, labels_ls = quadtree_partition_parallel(inputs, inputs, mask, inputs, k=k, min_size=min_size,
                                                                 max_size=max_size
                                                                 , threshold_rate=0.1, nonzero_ratio_threshold=0.99,
                                                                 condition_type='either', max_depth=int(
            math.log(max_size / min_size, k * k)) + 1)
    print(f"partition time cost: {time.time() - start_time}")
    print(regions)
    print(len(patches_ls))
    regions = regions[0]
    patches_ls = patches_ls[0]

    # 输出划分结果
    # s = 0
    # for region in regions:
    #     print(f"Region: x={region[0]}, y={region[1]}, height={region[2]}, width={region[3]}")
    #     s += region[2] * region[3]
    # print(s, len(regions))

    # 可视化四叉树划分
    start_time = time.time()
    visualize_quadtree(inputs, regions)
    visualize_patches(inputs, patches_ls, k, max_size)
    visualize_patches_by_color(inputs, patches_ls, k, max_size)
    print(f"visualize time cost: {time.time() - start_time}")

    # new_region_index = k_maxary_tree_partition(inputs, regions, k, max_size, min_size)
    # new_region_index = new_region_index[0]

    # s = 0
    # for region in new_regions:
    #     print(f"new_regions: x={region[0]}, y={region[1]}, height={region[2]}, width={region[3]}")
    #     s += region[2] * region[3]
    # print(s, len(new_regions))

    # visualize_quadtree(inputs, new_region_index)
    # show_regions_by_size(inputs, new_region_index)
    # # new_regions.pop(0)
    # print(len(new_region_index))# print(new_regions)
    # print(len(set(new_region_index)))
    #
    #

    # def k_maxary_tree_partition(inputs: torch.tensor, regions: list, k: int = 2, max_size: int = 2, min_size: int = 2):
    #     b, h_, w_, c = inputs.shape
    #
    #     # 判断区间内是否包含更小的cell
    #     def is_within_region(rx, ry, rwidth, rheight, x, y, width, height):
    #         # 传入参数：小区域、大区域
    #         if x == rx and y == ry and width == rwidth and height == rheight:
    #             # 如果两个区域大小相同，返回false
    #             return False
    #         else:
    #             # 如果大区域包含小区域，则返回true
    #             return (x <= rx < x + width and x <= rx + rwidth <= x + width and
    #                     y <= ry < y + height and y <= ry + rheight <= y + height)
    #
    #     def partition(region: torch.tensor, x: int, y: int, height: int, width: int) -> list:
    #         results_ = []
    #         if height < min_size or width < min_size:
    #             # 如果当前区域的尺寸小于预设尺寸，则不再对当前区域进行划分
    #             return []
    #
    #         sub_regions = [(x, y, height, width)]
    #
    #         # 如果当前区域内可以被划分，则将sub_regions设为空
    #         for reg in regions:
    #             rx, ry, rheight, rwidth = reg
    #             if is_within_region(rx, ry, rwidth, rheight, x, y, width, height):
    #                 sub_regions = []
    #                 break
    #
    #         # 如果当前区域不可以被划分，且当前区域的尺寸合理，则直接返回当前区域
    #         if len(sub_regions) > 0:
    #             if min_size <= height <= max_size and min_size <= width <= max_size:
    #                 return sub_regions
    #
    #         # 如果当前区域可以被划分，对该区域进行进一步划分
    #         if min_size <= height <= max_size and min_size <= width <= max_size:
    #             results_.append((x, y, height, width))
    #
    #         k_height = height // k
    #         k_width = width // k
    #
    #         for i in range(k):
    #             for j in range(k):
    #                 # 确定新的左下角（源点在左下角）
    #                 sx = x + i * k_width
    #                 sy = y + j * k_height
    #                 if sx + k_width <= w_ and sy + k_height <= h_ and k_height > 0 and k_width > 0:
    #                     res = partition(region, sx, sy, k_height, k_width)
    #                     if res is not None:
    #                         results_.extend(res)
    #         return results_
    #
    #     results = []
    #     for batch in range(b):
    #         res = partition(inputs[batch], 0, 0, h_, w_)
    #         if res is not None:
    #             results.append(res)
    #     return results
    #
    #
    # def k_ary_tree_partition(inputs: torch.tensor, regions: list, k: int = 2):
    #     b, h_, w_, c = inputs.shape
    #
    #     def is_within_region(rx, ry, rwidth, rheight, x, y, width, height):
    #         if x == rx and y == ry and width == rwidth and height == rheight:
    #             return False
    #         else:
    #             return (x <= rx < x + width and x <= rx + rwidth <= x + width and
    #                     y <= ry < y + height and y <= ry + rheight <= y + height)
    #
    #     def partition(region: torch.tensor, x: int, y: int, height: int, width: int) -> list:
    #         results_ = []
    #         if height <= 1 or width <= 1:
    #             return [(x, y, height, width)]
    #
    #         sub_regions = [(x, y, height, width)]
    #         for reg in regions:
    #             rx, ry, rheight, rwidth = reg
    #             if is_within_region(rx, ry, rwidth, rheight, x, y, width, height):
    #                 sub_regions = []
    #                 break
    #
    #         if len(sub_regions) > 0:
    #             return sub_regions
    #
    #         results_.append((x, y, height, width))
    #
    #         k_height = height // k
    #         k_width = width // k
    #
    #         for i in range(k):
    #             for j in range(k):
    #                 sx = x + i * k_width
    #                 sy = y + j * k_height
    #                 if sx + k_width <= w_ and sy + k_height <= h_ and k_height > 0 and k_width > 0:
    #                     res = partition(region, sx, sy, k_height, k_width)
    #                     if res is not None:
    #                         results_.extend(res)
    #         return results_
    #
    #     results = []
    #     for batch in range(b):
    #         res = partition(inputs[batch], 0, 0, h_, w_)
    #         if res is not None:
    #             results.append(res)
    #     return results

    # def transform_to_patches(region_index: list, region_data: torch.tensor, k: int):
    #     # region_index shape: B, N, 4
    #     #
    #
    #     # 计算不同尺寸的最大宽度和高度
    #     unique_sizes = set((d[2], d[3]) for d in region_index)
    #
    #     patches_dict = defaultdict(list)
    #
    #     # 按照尺寸填充
    #     for size in unique_sizes:
    #         size_data = [d for d in region_index if (d[2], d[3]) == size]
    #
    #         num_patches = len(size_data) // (k * k)
    #         if num_patches * k * k != len(size_data):
    #             raise ValueError("数据长度必须是 k*k 的倍数")
    #
    #         max_width, max_height = size
    #         for patch_idx in range(num_patches):
    #             patch = torch.zeros((k, k, max_width, max_height, 2))
    #             for i in range(k):
    #                 for j in range(k):
    #                     cell_idx = patch_idx * (k * k) + i * k + j
    #                     x, y, width, height = size_data[cell_idx][:4]
    #                     patch[i, j, :width, :height, 0] = x
    #                     patch[i, j, :width, :height, 1] = y
    #             patches_dict[size].append(patch)
    #
    #     # 将列表转换为张量
    #     for size in patches_dict:
    #         patches_dict[size] = torch.stack(patches_dict[size])
    #
    #     return patches_dict
    #
    # # 转换为 patches
    # patches_dict = transform_to_patches(new_region_index, inputs, k)
    #
    # min_size = min(patches_dict.keys())
    # max_size = max(patches_dict.keys())
    #
    # sorted_patches = list(sorted(patches_dict.items(), key=lambda item: (item[0][0], item[0][1]), reverse=True))
    #
    # for i, (size, patches) in enumerate(sorted_patches):
    #     print(f"Patches of size {size}: shape = {patches.shape}")
    #
    # min_size = min_size[0]
    #
    # device = 'cuda'
    #
    # patches_tensor_ls = [torch.tensor(i[1], device=device) for i in sorted_patches]
    #
    # in_dim = patches_tensor_ls[0].shape[-1]
    # out_dim = in_dim
    #
    # # [k, k, k^0, k^0, dim], [k, k, k^1, k^1, dim], [k, k, k^2, k^2, dim] --> [k, k, 1, 1, dim] token --> transformer --> [h, w, C] --> MSE
    # # 并行化
    #
    # # [N, k, k, k^i, k^i,dim] i=0,1,2,... -> [N, k, k, k^min(i), k^min(i), dim]
    # # for i = 0,1,2,..
    # # -> [N*k*k, dim, k^i, k^i]
    # # -> [N*k*k, dim, k^(i-1), k^(i-1)]
    # # ..
    # # -> [N*k*k, dim, k^min(i), k^min(i)]
    # # -> [N, k, k, k^min(i), k^min(i), dim]
    #
    # # [N, k, k, k^i, k^i,dim] i=0,1,2,... -> [N, k, k, k^max(i), k^max(i), dim]
    # # 找到最大 patch
    # max_size_patch = None
    # max_size = max(max([patch.shape[2] for patch in patches_dict.values()]), max([patch.shape[3] for patch in patches_dict.values()]))
    #
    # # 假设 patches_dict 中存储的是大小不同的 patch
    # for size, patches in patches_dict.items():
    #     if size[0] == max_size and size[1] == max_size:
    #         max_size_patch = patches
    #         break
    #
    #
    # def apply_mflod(patch, frequencies, phases):
    #     """
    #     对patch进行多尺度傅里叶调制，将其转换为更具细节的表示。
    #     patch: [k, k, k^i, k^i, dim] 的输入
    #     frequencies: 傅里叶变换频率参数
    #     phases: 傅里叶变换相位参数
    #     """
    #     # 使用MFLOD进行傅里叶变换并生成LOD特征
    #     transformed_patch = torch.sin(frequencies * patch + phases)
    #     return transformed_patch
    #
    # def integrate_details(base_patch, small_patch):
    #     """
    #     将小patch的细节附加到基准patch上，使用傅里叶融合。
    #     base_patch: 最大的基准patch
    #     small_patch: 较小的patch
    #     """
    #     frequencies = torch.randn(base_patch.shape[-1])  # 频率参数，维度与特征维度一致
    #     phases = torch.randn(base_patch.shape[-1])       # 相位参数
    #
    #     # 对两个patch应用MFLOD
    #     base_patch_lod = apply_mflod(base_patch, frequencies, phases)
    #     small_patch_lod = apply_mflod(small_patch, frequencies, phases)
    #
    #     # 融合细节，使用逐元素相乘或加权和
    #     integrated_patch = base_patch_lod + small_patch_lod
    #     return integrated_patch
    #
    # def enhance_patch_with_lod(patches_dict):
    #     """
    #     选择最大的patch并使用小patch的LOD信息进行细节增强。
    #     patches_dict: 一个字典，包含不同尺度的patch。
    #     """
    #     # 找到最大patch
    #     max_size = max(patches_dict.keys())
    #     base_patch = patches_dict[max_size]
    #
    #     # 融合所有重叠的小patch
    #     for size, small_patches in patches_dict.items():
    #         if size != max_size:
    #             for small_patch in small_patches:
    #                 base_patch = integrate_details(base_patch, small_patch)
    #
    #     return base_patch
    #
    # # 示例调用
    # # 假设输入是一个patch字典，其中键为patch的尺寸，值为对应的patch张量
    # patches_dict = {
    #     (2, 2): torch.randn(256, 2, 2, 2, 2, 2),  # [num_patches, k, k, k^i, k^i, dim]
    #     (1, 1): torch.randn(249, 2, 2, 1, 1, 2)
    # }
    #
    # # 增强最大patch的细节
    # enhanced_patch = enhance_patch_with_lod(patches_dict)
    # print(f"Enhanced Patch Shape: {enhanced_patch.shape}")
    #
    #
    #
    # class PatchConvolver(nn.Module):
    #     def __init__(self, kernel_size, in_c, out_c):
    #         super(PatchConvolver, self).__init__()
    #         self.kernel_size = kernel_size
    #         self.conv = nn.Conv2d(in_c, out_c, kernel_size=self.kernel_size, stride=self.kernel_size)
    #         self.out_c = out_c
    #
    #     def forward(self, patches_tensor_ls, min_size):
    #         # patches_tensor_ls: [N, k, k, k^i, k^i,dim]
    #
    #         min_size = min_size
    #
    #         out_ls = []
    #         for patches_tensor in patches_tensor_ls:
    #             N, k, _, w, h, dim = patches_tensor.shape
    #             patches_tensor_reshape = patches_tensor.permute(0,1,2,5,3,4).reshape(N*k*k, dim, w,h,) # [N*k*k, dim, k^i, k^i]
    #             # print(patches_tensor_reshape.shape)
    #
    #             out = patches_tensor_reshape
    #             while 1:
    #                 if out.shape[-1] == min_size:
    #                     out_ls.append(out)
    #                     break
    #                 out = self.conv(out)
    #
    #         out_tensor = torch.cat(out_ls, dim=0) # list of [N*k*k, dim, k^min(i), k^min(i)]
    #
    #         N = out_tensor.shape[0] // (self.kernel_size * self.kernel_size)
    #
    #         out_tensor = out_tensor.reshape(N, self.kernel_size * self.kernel_size, self.out_c, min_size, min_size) # list of [N, k*k, dim, k^min(i), k^min(i)]
    #
    #         print(out_tensor.shape)
    #
    #         return out_tensor
    #
    # net = PatchConvolver(k, in_dim, out_dim)
    # net = net.to(device)
    # out = net(patches_tensor_ls, min_size)
    #
    # torch.Size([5, 4, 2, 16, 16])
    # torch.Size([489, 4, 2, 1, 1])
    # torch.Size([135, 4, 2, 2, 2])