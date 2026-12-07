"""只读已提取的 HDF5。点和标签始终使用同一采样索引。"""
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class AirplaneDataset(Dataset):
    def __init__(self, data_dir, split, num_points=256, limit=0, seed=42, augment=False):
        if split not in {"train", "val", "test"}:
            raise ValueError("Unknown split")
        if not 1 <= num_points <= 2048 or limit < 0:
            raise ValueError("num_points 须为 1..2048；limit >= 0（0 表示全部）")
        if augment and split != "train":
            raise ValueError("验证和测试不能使用随机增强")
        path = Path(data_dir) / f"{split}.h5"
        with h5py.File(path, "r") as f:
            self.points = f["data"][:].astype(np.float32)
            self.labels = f["seg"][:].astype(np.int64)
            self.model_ids = f["model_id"].asstr()[:].tolist()
            category = f["label"][:]
        if self.points.shape[1:] != (2048, 3) or self.labels.shape != self.points.shape[:2]:
            raise ValueError(f"Invalid shapes in {path}")
        if not np.isfinite(self.points).all() or not np.isin(self.labels, [0, 1, 2, 3]).all():
            raise ValueError(f"Invalid coordinates/labels in {path}")
        if not (category == 0).all() or not len(self.points):
            raise ValueError("Expected nonempty airplane-only data")
        indices = np.arange(len(self.points))
        if limit and limit < len(indices):
            indices = np.sort(np.random.default_rng(seed).choice(indices, limit, replace=False))
        self.indices = indices
        self.num_points = num_points
        self.seed = seed
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original_index = int(self.indices[index])
        points = self.points[original_index].copy()
        labels = self.labels[original_index]
        # 先按完整物体中心和最大半径归一化，再同步采样。
        points -= points.mean(axis=0, keepdims=True)
        radius = np.linalg.norm(points, axis=1).max()
        if radius <= 1e-8:
            raise ValueError("Degenerate point cloud")
        points /= radius
        if self.augment:
            choice = np.random.choice(len(points), self.num_points, replace=False)
        else:
            # 验证/测试固定采样；2048 点时保留原始顺序。
            choice = (np.arange(len(points)) if self.num_points == len(points) else
                      np.random.default_rng(self.seed + original_index).choice(
                          len(points), self.num_points, replace=False))
        points = points[choice].copy()
        labels = labels[choice].copy()
        if self.augment:
            # 保留飞机标准朝向，仅作轻微尺度和位置增强。
            points *= np.random.uniform(0.9, 1.1)
            points += np.random.uniform(-0.02, 0.02, size=(1, 3)).astype(np.float32)
        return {"points": torch.from_numpy(points.astype(np.float32)),
                "target": torch.from_numpy(labels), "index": original_index}
