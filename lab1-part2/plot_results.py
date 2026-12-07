"""只读本次运行结果，绘制学习曲线与真值/预测图；不导入 PyTorch。"""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
COLORS = np.array([[66, 135, 245], [245, 158, 66], [63, 184, 114], [208, 84, 164]]) / 255.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-dir', type=Path, default=BASE / 'checkpoints_selfstudy')
    parser.add_argument('--test-dir', type=Path, default=BASE / 'test_results_selfstudy')
    parser.add_argument('--out', type=Path, default=BASE / 'report_figures')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    history = args.train_dir / 'history.csv'
    if not history.exists():
        raise FileNotFoundError(f'先训练，再绘图：{history}')
    with history.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('尚无完整轮次记录，请至少完成一轮训练和验证。')
    epochs = [int(r['epoch']) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [float(r['train_loss']) for r in rows], marker='o')
    axes[0].set(xlabel='Epoch', ylabel='Training loss', title='Training loss')
    axes[1].plot(epochs, [float(r['val_miou']) for r in rows], marker='o')
    axes[1].set(xlabel='Epoch', ylabel='Validation instance mIoU', ylim=(0, 1), title='Validation mIoU')
    fig.tight_layout(); fig.savefig(args.out / 'learning_curves.png', dpi=150); plt.close(fig)
    print('已保存学习曲线；完整轮数:', len(rows))
    for file in sorted(args.test_dir.glob('test_*.npz'))[:3]:
        with np.load(file) as sample:
            points = sample['points']; truth = sample['true_labels']; pred = sample['pred_labels']
        fig = plt.figure(figsize=(10, 4))
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        radius = max(float(np.ptp(points, axis=0).max()) / 2, 1e-3)
        for j, (labels, title) in enumerate([(truth, 'Ground truth'), (pred, 'Prediction')], 1):
            ax = fig.add_subplot(1, 2, j, projection='3d')
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=COLORS[labels], s=2)
            ax.set_xlim(center[0]-radius, center[0]+radius)
            ax.set_ylim(center[1]-radius, center[1]+radius)
            ax.set_zlim(center[2]-radius, center[2]+radius)
            ax.set_box_aspect((1, 1, 1))
            ax.set(xlabel='X', ylabel='Y', zlabel='Z', title=title)
        fig.suptitle(file.stem + ' | colors = part IDs 0, 1, 2, 3')
        fig.tight_layout(); fig.savefig(args.out / (file.stem + '_comparison.png'), dpi=150); plt.close(fig)
    if not list(args.test_dir.glob('test_*.npz')):
        print('尚无测试 NPZ，仅生成学习曲线；测试后再次运行即可生成对照图。')
    print('图像目录:', args.out.resolve())


if __name__ == '__main__':
    main()
