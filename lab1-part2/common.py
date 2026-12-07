"""指标、CPU 设置和本项目检查点协议。"""
import json
import random
from pathlib import Path
import numpy as np
import torch

BASE = Path(__file__).resolve().parent


def configure(seed, threads):
    if threads < 1:
        raise ValueError("threads must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


class Metrics:
    def __init__(self):
        self.correct = 0
        self.total = 0
        self.shape_ious = []
        self.intersections = np.zeros(4, dtype=np.int64)
        self.unions = np.zeros(4, dtype=np.int64)

    def update(self, predictions, targets):
        predictions = np.asarray(predictions)
        targets = np.asarray(targets)
        self.correct += int((predictions == targets).sum())
        self.total += int(targets.size)
        for pred, truth in zip(predictions, targets):
            part_ious = []
            for part in range(4):
                intersection = int(((pred == part) & (truth == part)).sum())
                union = int(((pred == part) | (truth == part)).sum())
                self.intersections[part] += intersection
                self.unions[part] += union
                # ShapeNetPart 常用约定：预测和真值都没有该部件时 IoU=1。
                part_ious.append(intersection / union if union else 1.0)
            self.shape_ious.append(float(np.mean(part_ious)))

    def result(self):
        if not self.total:
            raise ValueError("No evaluated points")
        return {"point_accuracy": self.correct / self.total,
                "instance_miou": float(np.mean(self.shape_ious)),
                "per_part_iou": [float(i/u) if u else None
                                 for i, u in zip(self.intersections, self.unions)],
                "num_shapes": len(self.shape_ious), "num_points": self.total}


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load_checkpoint(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到权重 {path}。先使用本项目 train.py 生成，或由教师提供兼容权重。")
    # 项目保存的内容仅含 Tensor 和普通 Python 数据；兼容 PyTorch 2.2+。
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != "fxia22_airplane_v1":
        raise ValueError("不兼容的权重格式。本项目不直接加载 TensorFlow 或其他仓库的 pth。")
    if checkpoint.get("part_ids") != [0, 1, 2, 3]:
        raise ValueError("Expected airplane labels 0..3")
    return checkpoint


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    device = next(model.parameters()).device
    metrics = Metrics()
    for batch in loader:
        log_probs, _, _ = model(batch["points"].to(device).transpose(1, 2))
        predictions = log_probs.argmax(dim=2).cpu().numpy()
        metrics.update(predictions, batch["target"].cpu().numpy())
    return metrics.result()


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请启用 GPU 或选择 --device cpu")
    return torch.device(name)
