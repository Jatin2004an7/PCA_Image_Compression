# modules/metrics.py

import numpy as np


def mean_squared_error(original, reconstructed):
    return np.mean((original - reconstructed) ** 2)


def psnr(original, reconstructed):
    mse = mean_squared_error(original, reconstructed)
    if mse == 0:
        return float('inf')
    return 10 * np.log10(1.0 / mse)


def compression_ratio(k, image_size=256):
    original_size = image_size * image_size
    compressed_size = k * image_size + k * image_size + k
    return original_size / compressed_size


def evaluate(original, reconstructed, k, image_size=256):
    mse = mean_squared_error(original, reconstructed)
    psnr_val = psnr(original, reconstructed)
    ratio = compression_ratio(k, image_size)

    print(f"MSE              : {mse:.6f}")
    print(f"PSNR             : {psnr_val:.2f} dB")
    print(f"Compression Ratio: {ratio:.2f}x")
    print(f"Components (K)   : {k}")

    return {"mse": mse, "psnr": psnr_val, "compression_ratio": ratio, "k": k}


if __name__ == "__main__":
    dummy_orig = np.random.rand(256, 256)
    dummy_recon = dummy_orig + np.random.normal(0, 0.01, dummy_orig.shape)
    dummy_recon = np.clip(dummy_recon, 0, 1)
    evaluate(dummy_orig, dummy_recon, k=50)