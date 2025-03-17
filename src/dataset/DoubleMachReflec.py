from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
from bisect import bisect_right
import random

import torch
from torch import Tensor
from tqdm import tqdm
import numpy as np
import torch.nn.functional as F
import gc
import h5py

if __name__ == "__main__":
    from base import CfdDataset, CfdAutoDataset
    from utils import (
        load_json, normalize_bc, normalize_physics_props)  # type: ignore
else:
    from .base import CfdDataset, CfdAutoDataset
    from .utils import load_json, normalize_bc, normalize_physics_props

def load_case_data(case_dir: Path) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Load from the file that I have preprocessed, and pad the boundary
    conditions, turn into a numpy array of features.

    The shape of both u and v is (time steps, height, width)
    """

    u_file = case_dir / "u.npy"
    v_file = case_dir / "v.npy"
    density_file = case_dir / "density.npy"
    pressure_file = case_dir / "pressure.npy"
    
    density_beta_file = case_dir / "density_beta.npy"
    
    u = np.load(u_file)
    v = np.load(v_file)
    density = np.load(density_file)
    pressure = np.load(pressure_file)
    density_beta = np.load(density_beta_file)
    
    # 使用 memory-mapping 加载文件
    # shape = (201, 1200, 300)
    # dtype = 'float64'
    # u = np.memmap(u_file, dtype=dtype, mode='r', shape=shape)
    # v = np.memmap(v_file, dtype=dtype, mode='r', shape=shape)
    # density = np.memmap(density_file, dtype=dtype, mode='r', shape=shape)
    # pressure = np.memmap(pressure_file, dtype=dtype, mode='r', shape=shape)
    # density_beta = np.memmap(density_beta_file, dtype=dtype, mode='r', shape=shape)
    
    # Shape of u v density pressure: (time steps, height, width)

    features = np.stack([u, v, density, pressure, density_beta], axis=1)  # (T, 5, h, w)
    return features

class DoubleMachReflecFlowAutoDataset(CfdAutoDataset):

    data_delta_time = (
        0.001  # Time difference (s) between two frames in the data.
    )
    # data_max_time = 30  # Total time (s) in the data.

    def __init__(
        self,
        case_dirs: List[Path],
        norm_props: bool,
        norm_bc: bool,
        split: str,
        cache_dir: Path,
        delta_time: float = 0.001,
        stable_state_diff: float = 0.000001,
    ):
        self.case_dirs = case_dirs
        self.norm_props = norm_props
        self.norm_bc = norm_bc
        self.split = split
        self.cache_dir = cache_dir / split
        self.delta_time = delta_time
        self.stable_state_diff = stable_state_diff

        # The difference between input and output in number of frames.
        # self.time_step_size = int(self.delta_time / self.data_delta_time)
        
        self.time_step_size = 20
        self.t_win = 3
        
        print(f"Time step size: {self.time_step_size}")
        # print(self.time_step_size)
        # self.time_step_size = int(1.0)
        self.load_data(case_dirs, self.time_step_size)

    def downsample_tensor(self, tensor, target_resolution):
        """
        Downsamples the spatial dimensions of a tensor to a specific resolution using interpolation.

        Parameters:
        - tensor (torch.Tensor): The input tensor of shape [T, C, H, W]
        - target_resolution (tuple): The target spatial resolution, e.g., (512, 512).

        Returns:
        - torch.Tensor: The downsampled tensor.
        """
        # Perform interpolation to target resolution
        tensor_downsampled = F.interpolate(
            tensor,
            size=target_resolution,  # Target resolution (H, W)
            mode='bilinear',  # Bilinear interpolation for smooth downsampling
            align_corners=False
        )

        return tensor_downsampled # [T, C, H, W]
    
    def __del__(self):
        if hasattr(self, 'file'):
            if self.file:
                self.file.close()
        
    def load_cache(self):
        print(f"Loading from cache: {self.cache_dir}")
        self.file = h5py.File(self.cache_dir / 'data.h5', 'r')
        self.inputs = self.file['inputs']
        self.labels = self.file['labels']
        self.case_ids = self.file['case_ids']
        self.all_features = self.file['all_features']
        print(self.inputs.shape, self.labels.shape)
        
        unique_case_ids = np.unique(self.case_ids)
        self.case_lengths = []
        self.case_index = []
        self.case_start_idx = []
        self.case_start_logical_idx = []
        
        self.total_samples = 0
        
        start_index = 0
        
        for case_id in unique_case_ids:
            case_length = (self.case_ids == case_id).sum() 
            
            valid_sample_num = max(0, case_length - self.time_step_size * self.t_win)
            self.case_lengths.append(valid_sample_num)
            
            self.case_start_idx.append(start_index)
            start_index += case_length
            
            self.case_start_logical_idx.append(self.total_samples)
            self.total_samples += valid_sample_num
            
            self.case_index += [case_id] * valid_sample_num
    
    def make_cache(self):
        all_inputs: List[Tensor] = []
        all_labels: List[Tensor] = []
        all_case_ids: List[int] = []  # The case ID of each example
        all_features: List[np.ndarray] = []

        # Loop cases to create features and labels
        count_n = 0
        count_step = 10
        for case_id, case_dir in enumerate(self.case_dirs):
            print(f"Processing case {case_id} in {case_dir}")
            case_features = load_case_data(
                case_dir
            )  # (T, c, h, w)
            all_features.append(case_features)
            inputs = case_features[:-self.time_step_size, :]  # (T, 3, h, w)
            outputs = case_features[self.time_step_size:, :]  # (T, 3, h, w)
            assert len(inputs) == len(outputs)
            
            inputs = torch.tensor(inputs, dtype=torch.float32)
            outputs = torch.tensor(outputs, dtype=torch.float32)
            
            all_inputs.append(inputs)
            all_labels.append(outputs)
            all_case_ids.append(torch.full((len(outputs),), case_id, dtype=torch.long))
            
            # if i > count_step:
            #     break

            # if case_id > count_n:
            #     break

        inputs = torch.cat(all_inputs, dim=0) # (num_samples, 3, h, w)
        labels = torch.cat(all_labels, dim=0) # (num_samples, 3, h, w)
        case_ids = all_case_ids
        
        inputs = self.downsample_tensor(inputs, (1024, 256))
        labels = self.downsample_tensor(labels, (1024, 256))
        print(inputs.shape, labels.shape)

        # Cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        with h5py.File(self.cache_dir / "data.h5", 'w') as f:
            f.create_dataset('inputs', data=inputs)
            f.create_dataset('labels', data=labels)
            f.create_dataset('case_ids', data=case_ids)
            f.create_dataset('all_features', data=all_features)
            print(f"Data saved to {self.cache_dir / 'data.h5'}")
        
    def load_data(self, case_dirs, time_step_size: int):
        """
        This will set the following attributes:
            self.case_dirs: List[Path]
            self.inputs: List[Tensor]  # (2, h, w)
            self.labels: List[Tensor]  # (2, h, w)
            self.case_ids: List[int]  # Each sample's case ID
        """
        # Cache preprocessing for speedup
        if self.cache_dir.exists():
            self.load_cache()
            return
        
        self.make_cache()
        self.load_cache()

    def __getitem__(self, idx: int):
        # inputs = self.inputs[idx]  # (3, h, w)
        # label = self.labels[idx]  # (1, h, w)
        # case_id = self.case_ids[idx]
        
        # inputs = self.inputs[[idx,idx+self.time_step_size]]
        # label = self.labels[idx+self.t_win * self.time_step_size]
        
        case_id = self.case_index[idx]
        case_start_idx = self.case_start_idx[case_id]
        local_idx = idx - self.case_start_logical_idx[case_id]
        assert local_idx >= 0 and local_idx < self.case_lengths[case_id]
        
        # print(f"case_id: {case_id}, case_start_idx: {case_start_idx}, local_idx: {local_idx}")
        
        inputs = self.inputs[[case_start_idx + local_idx, case_start_idx + local_idx + self.time_step_size, case_start_idx + local_idx + self.time_step_size * 2]]
        label = self.labels[case_start_idx + local_idx + (self.t_win - 1) * self.time_step_size]
        
        inputs = torch.tensor(inputs, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.float32)
        
        return inputs, label

    def __len__(self):
        # return len(self.inputs) - self.time_step_size * self.t_win
        return self.total_samples

def get_DoubleMachReflec_auto_datasets(
    data_dir: Path,
    subset_name: str,
    norm_props: bool,
    norm_bc: bool,
    delta_time: float = 0.1,
    stable_state_diff: float = 0.001,
    seed: int = 0,
    load_splits: List[str] = ["train", "dev", "test"],
) -> Tuple[
    Optional[DoubleMachReflecFlowAutoDataset],
    Optional[DoubleMachReflecFlowAutoDataset],
    Optional[DoubleMachReflecFlowAutoDataset],
]:
    print(data_dir, subset_name)
    case_dirs = []
    # for name in ["prop", "bc", "geo"]:
    for name in ["2d"]:
        if name in subset_name:
            case_dir = data_dir / name
            this_case_dirs = sorted(
                case_dir.glob("case*"), key=lambda x: int(x.name[4:])
            )
            case_dirs += this_case_dirs
            print(case_dirs)

    assert case_dirs
    
    train_case_dirs = case_dirs[:-1]
    dev_case_dirs = [case_dirs[-1]]
    test_case_dirs = [case_dirs[-1]]

    # random.seed(seed)
    # random.shuffle(case_dirs)
    # # Split into train, dev, test
    # num_cases = len(case_dirs)
    # num_train = int(num_cases * 0.8)
    # num_dev = int(num_cases * 0.1)
    # train_case_dirs = case_dirs[:num_train]
    # dev_case_dirs = case_dirs[num_train : num_train + num_dev]
    # test_case_dirs = case_dirs[num_train + num_dev :]
    
    print("==== Number of cases in different splits ====")
    print(
        f"train: {len(train_case_dirs)}, "
        f"dev: {len(dev_case_dirs)}, "
        f"test: {len(test_case_dirs)}"
    )
    print("=============================================")
    
    if __name__ == "__main__":
        cache_dir = r"../dataset/cache/DoubleMachReflec"
    else:
        cache_dir = r"./dataset/cache/DoubleMachReflec"
        
    kwargs: dict[str, Any] = dict(
        delta_time=delta_time,
        stable_state_diff=stable_state_diff,
        norm_props=norm_props,
        norm_bc=norm_bc,
        cache_dir=Path(cache_dir, subset_name),
    )
    if "train" in load_splits:
        train_data = DoubleMachReflecFlowAutoDataset(
            train_case_dirs, split="train", **kwargs
        )
    else:
        train_data = None
    gc.collect()
    if "dev" in load_splits:
        dev_data = DoubleMachReflecFlowAutoDataset(
            dev_case_dirs, split="dev", **kwargs
        )
    else:
        dev_data = None
    gc.collect()
    if "test" in load_splits:
        test_data = DoubleMachReflecFlowAutoDataset(
            test_case_dirs, split="test", **kwargs
        )
    else:
        test_data = None
    gc.collect()
    return train_data, dev_data, test_data

if __name__ == "__main__":
    case_dir = Path("../../data/DoubleMachReflec/2d/case0000")

    # dataset = DoubleMachReflecFlowAutoDataset(
    #     [case_dir],
    #     norm_props=True,
    #     norm_bc=True,
    #     cache_dir=Path("./cache/DoubleMachReflec/test"),
    #     split="test",
    # )
    # inputs, labels = dataset[1]
    # print("autoregressive example")
    # print(inputs.shape, labels.shape)
    
    get_DoubleMachReflec_auto_datasets(
        Path("../../data/DoubleMachReflec"),
        "2d",
        norm_props=True,
        norm_bc=True,
    )