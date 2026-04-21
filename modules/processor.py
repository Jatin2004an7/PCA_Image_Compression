# modules/processor.py

import cv2
import numpy as np
import os


def preprocess_image(image_path, output_size=(512, 512), save_folder="data/compressed"):
    os.makedirs(save_folder, exist_ok=True)

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at: {image_path}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, output_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float64) / 255.0

    filename = os.path.splitext(os.path.basename(image_path))[0]
    save_path = os.path.join(save_folder, f"{filename}_preprocessed.png")
    cv2.imwrite(save_path, cv2.cvtColor((normalized * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

    return normalized, save_path


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/test.png"
    matrix, out = preprocess_image(path)
    print(f"Shape: {matrix.shape} | Range: [{matrix.min():.2f}, {matrix.max():.2f}]")
    print(f"Saved: {out}")