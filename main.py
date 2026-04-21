# main.py

from modules.camera import capture_image
from modules.processor import preprocess_image
from modules.pca_engine import apply_pca, reconstruct_image
from modules.metrics import evaluate
from modules.visualizer import show_comparison, plot_variance_curve
from dashboard import launch_dashboard
from modules.detector import detect_object


def main():
    print("=== Variance Preserving Image Compression Using PCA ===\n")

    print("[1/5] Capturing image...")
    image_path = capture_image()
    if image_path is None:
        print("No image captured. Exiting.")
        return

    print("[2/5] Preprocessing...")
    matrix, preprocessed_path = preprocess_image(image_path)

    print("[3/5] Applying PCA...")
    compressed, k, retained_variance = apply_pca(matrix)

    print("[4/5] Reconstructing image...")
    reconstructed = reconstruct_image(compressed)

    print("[5/5] Evaluating metrics...")
    metrics = evaluate(matrix, reconstructed, k)
    metrics["retained_variance"] = retained_variance

    print("\n--- Results ---")
    print(f"Components Selected (K) : {k}")
    print(f"Retained Variance       : {retained_variance:.2f}%")

    title = detect_object(image_path)

    show_comparison(matrix, reconstructed, metrics)
    plot_variance_curve(matrix)
    launch_dashboard(matrix, reconstructed, metrics, matrix, title)

    print("\nDone! Check data/compressed/ for saved outputs.")


if __name__ == "__main__":
    main()