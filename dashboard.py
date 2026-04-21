# dashboard.py

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


def launch_dashboard(original, reconstructed, metrics, matrix, title="Compressed Image"):
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle(title, fontsize=15, fontweight="bold")

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(original)
    ax1.set_title("Original Image")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(reconstructed)
    ax2.set_title(f"Reconstructed (K={metrics['k']})")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    diff = np.abs(original - reconstructed)
    diff_normalized = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)
    diff_gray = np.mean(diff_normalized, axis=2)
    im = ax3.imshow(diff_gray, cmap="RdYlGn_r", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    ax3.set_title("Difference Map\n(Green=Low Error | Red=High Error)")
    ax3.axis("off")

    matrix_2d = matrix.reshape(-1, matrix.shape[-1]) if matrix.ndim == 3 else matrix
    cov_matrix = np.cov(matrix_2d.T)
    eigenvalues = np.sort(np.linalg.eigh(cov_matrix)[0])[::-1]
    cumulative_variance = np.cumsum(eigenvalues) / np.sum(eigenvalues) * 100

    ax4 = fig.add_subplot(gs[1, :2])
    ax4.set_facecolor("#0d0d0d")
    ax4.fill_between(range(len(cumulative_variance)), cumulative_variance, alpha=0.15, color="#00f0ff")
    ax4.plot(cumulative_variance, color="#00f0ff", linewidth=2.5, zorder=5)
    ax4.axhline(y=95, color="#ff4d4d", linestyle="--", linewidth=1.5, alpha=0.9)
    ax4.axhline(y=90, color="#ffaa00", linestyle="--", linewidth=1.5, alpha=0.9)
    ax4.axvline(x=metrics["k"], color="#00ff99", linestyle="--", linewidth=1.5, label=f"K={metrics['k']}")
    ax4.text(metrics["k"] + 1, cumulative_variance.min(), f"K={metrics['k']}", color="#00ff99", fontsize=9, fontweight="bold")
    ax4.text(2, 95.8, "95% Threshold", color="#ff4d4d", fontsize=8, fontweight="bold")
    ax4.text(2, 90.8, "90% Threshold", color="#ffaa00", fontsize=8, fontweight="bold")
    ax4.set_xlabel("Number of Components (K)", color="#cccccc", fontsize=10)
    ax4.set_ylabel("Cumulative Variance (%)", color="#cccccc", fontsize=10)
    ax4.set_title("Variance Preserved vs Components", color="white", fontsize=11, fontweight="bold")
    ax4.tick_params(colors="#888888")
    for spine in ax4.spines.values():
        spine.set_edgecolor("#333333")
    ax4.grid(True, color="#1f1f1f", linewidth=0.8)
    ax4.set_ylim([cumulative_variance.min() - 2, 101])

    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis("off")
    labels = ["MSE", "PSNR (dB)", "Compression Ratio", "Components (K)", "Retained Variance (%)"]
    values = [
        f"{metrics['mse']:.6f}",
        f"{metrics['psnr']:.2f}",
        f"{metrics['compression_ratio']:.2f}x",
        f"{metrics['k']}",
        f"{metrics.get('retained_variance', 0):.2f}%"
    ]
    for i, (label, value) in enumerate(zip(labels, values)):
        ax5.text(0.05, 0.85 - i * 0.17, label, fontsize=10, color="gray", transform=ax5.transAxes)
        ax5.text(0.05, 0.78 - i * 0.17, value, fontsize=13, fontweight="bold", transform=ax5.transAxes)
    ax5.set_title("Metrics Summary")

    plt.savefig("data/compressed/dashboard.png", bbox_inches="tight")
    plt.show()