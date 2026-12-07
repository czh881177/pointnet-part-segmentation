"""首先使用此文件：CPU 小规模训练，使用 val 选择最佳模型；不读取 test。

本文件未运行，仅静态检查；不能保证某台 CPU 在一节课内收敛。
上游模型：fxia22/pointnet.pytorch；本文件为 HDF5 训练适配驱动。
"""
import argparse
import csv
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from common import BASE, configure, evaluate, save_json, select_device
from dataset import AirplaneDataset
from pointnet.model import PointNetDenseCls, feature_transform_regularizer
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "data")
    parser.add_argument("--out", type=Path, default=BASE / "checkpoints")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--feature-transform", action="store_true")
    parser.add_argument("--num-points", type=int, default=256)
    parser.add_argument("--train-limit", type=int, default=300, help="0 为全部 1958 个训练物体")
    parser.add_argument("--val-limit", type=int, default=0, help="0 为全部 391 个验证物体")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 2 or args.epochs < 1 or args.lr <= 0 or args.patience < 1 or args.seed < 0:
        parser.error("batch-size >=2; epochs/lr/patience >0; seed >=0")
    configure(args.seed, args.threads)
    train_data = AirplaneDataset(args.data, "train", args.num_points, args.train_limit,
                                 seed=args.seed, augment=True)
    val_data = AirplaneDataset(args.data, "val", args.num_points, args.val_limit,
                               seed=args.seed, augment=False)
    if len(train_data) < 2:
        raise ValueError("Training requires at least two shapes")
    batch_size = min(args.batch_size, len(train_data))
    generator = torch.Generator().manual_seed(args.seed)
    # 最后一批只有一个样本时丢弃该批，避免 standard 的 T-Net 全连接 BatchNorm 报错。
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              drop_last=(len(train_data) % batch_size == 1),
                              num_workers=0, generator=generator)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0)
    device = select_device(args.device)
    model_config = {"feature_transform": args.feature_transform}
    model = PointNetDenseCls(k=4, **model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "best.pt").exists():
        raise FileExistsError("输出目录已有 best.pt；请用 --out 指定新的目录，避免混合实验。")
    save_json(args.out / "config.json", {**vars(args), "data": str(args.data), "out": str(args.out),
               "train_count": len(train_data), "val_count": len(val_data),
               "train_indices": train_data.indices.tolist(), "val_indices": val_data.indices.tolist()})
    best_score = -1.0
    stale = 0
    print("模型:", model_config, "训练:", len(train_data), "验证:", len(val_data))
    print("参数量:", sum(p.numel() for p in model.parameters()))
    with (args.out / "history.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "train_loss", "val_accuracy", "val_miou", "seconds", "lr"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            model.train()
            total_loss = 0.0
            seen = 0
            learning_rate = optimizer.param_groups[0]["lr"]
            for batch in train_loader:
                points = batch["points"].to(device)
                target = batch["target"].to(device)
                optimizer.zero_grad(set_to_none=True)
                log_probs, _, transform = model(points.transpose(1, 2))
                # HDF5 标签已经为 0..3，不减 1。上游模型输出 log_softmax。
                loss = F.nll_loss(log_probs.reshape(-1, 4), target.reshape(-1))
                if args.feature_transform:
                    loss = loss + 0.001 * feature_transform_regularizer(transform)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(points)
                seen += len(points)
            validation = evaluate(model, val_loader)
            score = validation["instance_miou"]
            row = {"epoch": epoch, "train_loss": total_loss / seen,
                   "val_accuracy": validation["point_accuracy"], "val_miou": score,
                   "seconds": time.perf_counter() - start, "lr": learning_rate}
            writer.writerow(row); stream.flush()
            print(f"Epoch {epoch:03d}: loss={row['train_loss']:.4f}, "
                  f"val_acc={row['val_accuracy']:.4f}, val_mIoU={score:.4f}, "
                  f"seconds={row['seconds']:.1f}")
            if score > best_score:
                best_score = score
                stale = 0
                # 只保存本项目 test.py 需要的权重与基础类型元数据。
                torch.save({"format": "fxia22_airplane_v1", "epoch": epoch,
                            "model_config": model_config, "part_ids": [0, 1, 2, 3],
                            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "seed": args.seed,
                            "num_points": args.num_points, "val_miou": score,
                            "train_count": len(train_data), "val_count": len(val_data)},
                           args.out / "best.pt")
            else:
                stale += 1
            scheduler.step()
            if stale >= args.patience:
                print("验证指标连续未改善，提前停止。")
                break
    print("最佳验证 mIoU:", best_score, "权重:", (args.out / "best.pt").resolve())
    print("训练结束后，另行运行 test.py 评估保留的 test；不要用 test 选择训练参数。")


if __name__ == "__main__":
    main()
