# modules/visualizer.py

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os


def show_comparison(original, reconstructed, metrics, save_folder="data/compressed"):
    os.makedirs(save_folder, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(reconstructed)
    axes[1].set_title(f"Reconstructed (K={metrics['k']})")
    axes[1].axis("off")

    fig.suptitle(
        f"MSE: {metrics['mse']:.6f}  |  PSNR: {metrics['psnr']:.2f} dB  |  "
        f"Compression: {metrics['compression_ratio']:.2f}x  |  Variance: {metrics.get('retained_variance', 0):.2f}%",
        fontsize=11
    )

    save_path = os.path.join(save_folder, "comparison.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.show()
    print(f"Saved: {save_path}")


def plot_variance_curve(matrix, save_folder="data/compressed"):
    os.makedirs(save_folder, exist_ok=True)

    matrix_2d = matrix.reshape(-1, matrix.shape[-1]) if matrix.ndim == 3 else matrix
    cov_matrix = np.cov(matrix_2d.T)
    eigenvalues = np.sort(np.linalg.eigh(cov_matrix)[0])[::-1]
    cumulative_variance = np.cumsum(eigenvalues) / np.sum(eigenvalues) * 100
    x = np.arange(len(cumulative_variance))

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#0d0d0d")

    ax.fill_between(x, cumulative_variance, alpha=0.15, color="#00f0ff")
    ax.plot(x, cumulative_variance, color="#00f0ff", linewidth=2.5, zorder=5)

    ax.axhline(y=95, color="#ff4d4d", linestyle="--", linewidth=1.5, alpha=0.9)
    ax.axhline(y=90, color="#ffaa00", linestyle="--", linewidth=1.5, alpha=0.9)

    ax.text(len(x) * 0.02, 95.8, "95% Threshold", color="#ff4d4d", fontsize=9, fontweight="bold")
    ax.text(len(x) * 0.02, 90.8, "90% Threshold", color="#ffaa00", fontsize=9, fontweight="bold")

    ax.set_xlabel("Number of Components (K)", color="#cccccc", fontsize=12)
    ax.set_ylabel("Cumulative Variance (%)", color="#cccccc", fontsize=12)
    ax.set_title("Variance Preserved vs Principal Components", color="white", fontsize=14, fontweight="bold", pad=15)

    ax.tick_params(colors="#888888")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")

    ax.grid(True, color="#1f1f1f", linewidth=0.8, linestyle="-")
    ax.set_ylim([cumulative_variance.min() - 2, 101])

    save_path = os.path.join(save_folder, "variance_curve.png")
    plt.savefig(save_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    dummy_orig = np.random.rand(256, 256, 3)
    dummy_recon = np.clip(dummy_orig + np.random.normal(0, 0.02, dummy_orig.shape), 0, 1)
    metrics = {"mse": 0.0004, "psnr": 33.97, "compression_ratio": 4.5, "k": 50, "retained_variance": 94.5}
    show_comparison(dummy_orig, dummy_recon, metrics)
    plot_variance_curve(dummy_orig)