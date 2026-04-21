# modules/pca_engine.py

import numpy as np


def apply_pca_channel(channel, variance_threshold=0.98, min_components=50):
    mean = np.mean(channel, axis=0)
    centered = channel - mean

    cov_matrix = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    sorted_idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[sorted_idx]
    eigenvectors = eigenvectors[:, sorted_idx]

    explained_variance = np.cumsum(eigenvalues) / np.sum(eigenvalues)
    k = np.argmax(explained_variance >= variance_threshold) + 1
    k = max(k, min_components)

    selected_vectors = eigenvectors[:, :k]
    compressed = np.dot(centered, selected_vectors)
    retained_variance = explained_variance[k - 1] * 100

    return compressed, selected_vectors, mean, k, retained_variance


def apply_pca(matrix, variance_threshold=0.98, min_components=50):
    results = []
    for c in range(3):
        channel = matrix[:, :, c]
        compressed, vectors, mean, k, variance = apply_pca_channel(channel, variance_threshold, min_components)
        results.append((compressed, vectors, mean, k, variance))

    k = results[0][3]
    retained_variance = np.mean([r[4] for r in results])

    return results, k, retained_variance


def reconstruct_image(results):
    channels = []
    for compressed, vectors, mean, k, variance in results:
        reconstructed = np.dot(compressed, vectors.T) + mean
        reconstructed = np.clip(reconstructed, 0, 1)
        channels.append(reconstructed)

    return np.stack(channels, axis=2)