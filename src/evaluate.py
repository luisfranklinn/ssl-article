"""
Evaluate the trained colorizer:
  - PSNR and SSIM on the test split
  - Visual grid of grey → predicted colour → ground truth
"""
import argparse
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from dataset import STL10Colorization, lab_to_rgb
from model import UNetColorizer


@torch.no_grad()
def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # STL-10 has a dedicated test split (8 000 labelled images)
    test_set    = STL10Colorization(root=args.data_dir, split="test", download=True)
    test_loader = DataLoader(test_set, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.workers)

    model = UNetColorizer(base_features=64).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    psnr_scores, ssim_scores = [], []
    sample_L, sample_ab_pred, sample_ab_gt = [], [], []

    for batch_idx, (L, ab_gt) in enumerate(test_loader):
        L, ab_gt = L.to(device), ab_gt.to(device)
        ab_pred  = model(L)

        # Move to CPU for metric computation
        L_cpu       = L.cpu()
        ab_pred_cpu = ab_pred.cpu()
        ab_gt_cpu   = ab_gt.cpu()

        for i in range(L_cpu.size(0)):
            pred_rgb = lab_to_rgb(L_cpu[i], ab_pred_cpu[i])
            gt_rgb   = lab_to_rgb(L_cpu[i], ab_gt_cpu[i])

            psnr_scores.append(psnr(gt_rgb, pred_rgb, data_range=1.0))
            ssim_scores.append(ssim(gt_rgb, pred_rgb, data_range=1.0, channel_axis=2))

        # Save first batch for visualisation
        if batch_idx == 0:
            sample_L       = L_cpu[:args.n_samples]
            sample_ab_pred = ab_pred_cpu[:args.n_samples]
            sample_ab_gt   = ab_gt_cpu[:args.n_samples]

    mean_psnr = np.mean(psnr_scores)
    mean_ssim = np.mean(ssim_scores)
    print(f"PSNR : {mean_psnr:.4f} dB")
    print(f"SSIM : {mean_ssim:.4f}")

    # Save metrics to file
    with open(os.path.join(args.results_dir, "metrics.txt"), "w") as f:
        f.write(f"PSNR: {mean_psnr:.4f} dB\nSSIM: {mean_ssim:.4f}\n")
        f.write(f"n_samples: {len(psnr_scores)}\n")

    # --------------------------------------------------------- visual grid
    n = args.n_samples
    fig, axes = plt.subplots(n, 3, figsize=(9, n * 3))
    col_titles = ["Escala de Cinza (entrada)", "Colorização Predita", "Ground Truth"]

    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11, fontweight="bold")

    for i in range(n):
        # Grey (replicate L to 3 channels for display)
        L_display = sample_L[i]          # (1, H, W) normalised
        L_rgb     = (L_display.squeeze(0).numpy() + 1.0) / 2.0  # [0,1]
        L_rgb     = np.stack([L_rgb] * 3, axis=-1)

        pred_rgb = lab_to_rgb(sample_L[i], sample_ab_pred[i])
        gt_rgb   = lab_to_rgb(sample_L[i], sample_ab_gt[i])

        for col, img in enumerate([L_rgb, pred_rgb, gt_rgb]):
            axes[i, col].imshow(img)
            axes[i, col].axis("off")

    plt.tight_layout()
    out_path = os.path.join(args.results_dir, "qualitative_results.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Visual grid saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate U-Net colorizer")
    parser.add_argument("--checkpoint",  default="../models/best_model.pth")
    parser.add_argument("--data_dir",    default="../data")
    parser.add_argument("--results_dir", default="../results")
    parser.add_argument("--batch_size",  type=int, default=64)
    default_workers = 0 if sys.platform == "win32" else 4
    parser.add_argument("--workers",     type=int, default=default_workers)
    parser.add_argument("--n_samples",   type=int, default=8,
                        help="Number of images to show in the visual grid")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    evaluate(args)
