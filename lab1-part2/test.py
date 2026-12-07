"""训练完成后使用：加载兼容检查点，在 test 上评估并导出真值/预测点云。

本文件未运行，仅静态检查。默认 CPU，可用 --device cuda 指定 GPU。
例：python test.py --checkpoint checkpoints/best.pt --num-points 2048
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from common import BASE, Metrics, configure, load_checkpoint, save_json, select_device
from dataset import AirplaneDataset
from pointnet.model import PointNetDenseCls

COLORS = np.array([[66, 135, 245], [245, 158, 66], [63, 184, 114], [208, 84, 164]], dtype=np.uint8)


def write_ply(path, xyz, labels):
    colors = COLORS[labels]
    with Path(path).open("w", encoding="ascii", newline="\n") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write(f"element vertex {len(xyz)}\n")
        stream.write("property float x\nproperty float y\nproperty float z\n")
        stream.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(stream, np.c_[xyz, colors], fmt=["%.9g"] * 3 + ["%d"] * 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "data")
    parser.add_argument("--checkpoint", type=Path, default=BASE / "checkpoints/best.pt")
    parser.add_argument("--out", type=Path, default=BASE / "test_results")
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="0 表示全部测试实例；非零为固定子集")
    parser.add_argument("--export-count", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--show", action="store_true", help="评估后用 Open3D 展示首个真值/预测")
    args = parser.parse_args()
    if args.batch_size < 1 or args.export_count < 0:
        parser.error("batch-size >=1; export-count >=0")
    checkpoint = load_checkpoint(args.checkpoint)
    seed = int(checkpoint["seed"])
    configure(seed, args.threads)
    device = select_device(args.device)
    model = PointNetDenseCls(k=4, **checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    data = AirplaneDataset(args.data, "test", args.num_points, args.limit, seed=seed)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = Metrics()
    exported = []
    with torch.no_grad():
        for batch in loader:
            log_probs, _, _ = model(batch["points"].to(device).transpose(1, 2))
            pred = log_probs.argmax(dim=2).cpu().numpy()
            truth = batch["target"].cpu().numpy()
            metrics.update(pred, truth)
            for j in range(len(pred)):
                if len(exported) >= args.export_count:
                    break
                index = int(batch["index"][j])
                stem = f"test_{index:04d}"
                xyz = batch["points"][j].cpu().numpy()
                write_ply(args.out / f"{stem}_pred.ply", xyz, pred[j])
                write_ply(args.out / f"{stem}_gt.ply", xyz, truth[j])
                np.savez_compressed(args.out / f"{stem}.npz", points=xyz,
                                    pred_labels=pred[j], true_labels=truth[j])
                exported.append({"stem": stem, "test_index": index, "model_id": data.model_ids[index]})
    report = metrics.result()
    report.update({"checkpoint": str(args.checkpoint.resolve()), "split": "test",
                   "points_per_shape": args.num_points, "limit": args.limit,
                   "train_points_per_shape": checkpoint["num_points"],
                   "model_config": checkpoint["model_config"], "exports": exported})
    save_json(args.out / "metrics.json", report)
    for key in ["point_accuracy", "instance_miou", "per_part_iou", "num_shapes"]:
        print(key, report[key])
    print("保存目录:", args.out.resolve())
    if args.show:
        if not exported:
            raise ValueError("--show 要求 --export-count >=1")
        import open3d as o3d  # 只在明确要求 GUI 时导入
        stem = exported[0]["stem"]
        gt = o3d.io.read_point_cloud(str(args.out / f"{stem}_gt.ply"))
        pred = o3d.io.read_point_cloud(str(args.out / f"{stem}_pred.ply"))
        pred.translate((2.5, 0, 0))
        o3d.visualization.draw_geometries([gt, pred], window_name="Left: GT | Right: prediction", up=[0, 1, 0])


if __name__ == "__main__":
    main()
