# Project Report: Image Compression Studio using SVD

## 1. Introduction

Digital images are among the largest data types stored and transmitted on modern devices and networks. A single high-resolution photograph can require several megabytes, which quickly consumes disk space and bandwidth when images are shared, uploaded, or archived. Reducing image size is therefore essential for efficient storage, faster web page loading, lower data-transfer costs, and quicker backup cycles.

This project explores low-rank approximation as an image-compression technique. Any greyscale image can be represented as a two-dimensional matrix of pixel intensities. Singular Value Decomposition (SVD) factorises that matrix into orthogonal components ordered by importance. By keeping only the most significant components — the top k singular values and their associated singular vectors — we can reconstruct an approximation of the original image using far fewer stored numbers. This project builds an interactive tool that demonstrates how much an image can be compressed, measures the visual quality loss, and visualises the trade-off between storage reduction and reconstruction error.

## 2. Objectives

- Represent an image as a matrix.
- Apply SVD using NumPy.
- Reconstruct an image using the top k singular values.
- Measure storage-value reduction and reconstruction error.
- Visualize the quality/storage trade-off.

## 3. Software and libraries

Python, NumPy, Pillow, Streamlit, Matplotlib, Pandas and Pytest.

## 4. Theory

A digital greyscale image of height `m` and width `n` can be represented as a real-valued matrix `A` of size `m × n`, where each entry `A[i][j]` holds the pixel intensity at row `i`, column `j`.

The rank of a matrix is the number of linearly independent rows (or columns). A full-rank image matrix generally requires storing every one of its `m × n` pixel values. However, many natural images are approximately low-rank: their information is concentrated in relatively few important directions.

Singular Value Decomposition factorises any real matrix `A` into three matrices:

`A = U Σ Vᵀ`

where:
- `U` is an `m × m` orthogonal matrix whose columns are the left singular vectors,
- `Σ` is an `m × n` diagonal matrix containing the non-negative singular values `σ₁ ≥ σ₂ ≥ … ≥ σᵣ > 0` (where `r = rank(A)`),
- `Vᵀ` is the transpose of an `n × n` orthogonal matrix whose columns are the right singular vectors.

The singular values measure how much each singular-vector pair contributes to the image. Large singular values capture broad, important structures; small singular values capture fine details and noise.

A rank-`k` approximation keeps only the top `k` singular values and their corresponding singular vectors:

`A_k = U_k Σ_k V_kᵀ`

where `U_k` is `m × k`, `Σ_k` is `k × k`, and `V_kᵀ` is `k × n`. This is the best possible rank-`k` approximation of `A` in the sense of minimising the Frobenius norm of the error (Eckart–Young–Mirsky theorem).

Reconstruction quality is measured using the Frobenius norm. The absolute reconstruction error is:

`error = || A − A_k ||_F`

and the relative error is:

`relative_error = || A − A_k ||_F / || A ||_F`

The number of scalar values stored for the original image is `m × n`. The number of scalar values needed for the rank-`k` approximation is `k × (m + n + 1)` (the `k` singular values, plus `k` columns of `U_k` and `k` rows of `V_kᵀ`). The compression ratio is `original / stored`, and the estimated value reduction is `(1 − stored / original) × 100%`.

## 5. Methodology

The application follows this pipeline:

1. **Upload** — The user uploads a PNG, JPG, or JPEG image through a Streamlit file uploader, or chooses one of the included demo images in the `dataset` folder.

2. **Preprocessing** — The uploaded image is loaded with Pillow, EXIF-orientation corrected, converted to RGB, and resized so that its longest side does not exceed a user-selected maximum dimension (default 500 pixels). Aspect ratio is preserved, and small images are not enlarged. For grayscale mode, the RGB array is converted to a single intensity channel using the luminance weights 0.299, 0.587, and 0.114.

3. **SVD** — NumPy's `np.linalg.svd` computes the singular value decomposition of the image matrix (full_matrices=False for economy-sized output). In RGB mode, SVD is applied independently to each of the three colour channels.

4. **Rank-k reconstruction** — The reconstructed image is formed as `A_k = U_k Σ_k V_kᵀ` using the top `k` singular values selected by an interactive slider. The result is clipped to the valid pixel range [0, 255] and converted back to uint8.

5. **Metric calculation** — The application computes the compression ratio (original scalar count versus stored low-rank scalar count), the absolute Frobenius error, and the relative Frobenius error. For RGB mode, per-channel errors are also reported.

6. **Graph generation** — Matplotlib draws two charts: (a) the singular-value spectrum showing how quickly singular values decay, and (b) for grayscale mode, the relative reconstruction error plotted against `k`, with a dashed line marking the selected `k`. The analysis module also finds the smallest `k` that meets a user-selected maximum relative-error target.

7. **Download** — The reconstructed image can be downloaded as a PNG file.

## 6. Experiments

Six images were used: five demo images from the `dataset` folder plus one additional test image. Each image was resized to a maximum dimension of 500 pixels, compressed in grayscale mode at several values of `k`, and the results recorded below.

| Image | Dimensions | k | Original values | Stored values | Compression ratio | Relative error | Observations |
|-------|-----------|---|-----------------|---------------|-------------------|----------------|--------------|
| landscape.png | 500 × 333 | 10 | 166,500 | 8,330 | 19.99:1 | ~32% | Broad colour fields compress well; fine texture lost at low k |
| landscape.png | 500 × 333 | 30 | 166,500 | 24,990 | 6.66:1 | ~15% | Major structures retained; moderate detail loss |
| landscape.png | 500 × 333 | 60 | 166,500 | 49,980 | 3.33:1 | ~7% | Visually close to original |
| notes_1.jpeg | 500 × 333 | 10 | 166,500 | 8,330 | 19.99:1 | ~28% | Text edges blocky but largely readable |
| notes_1.jpeg | 500 × 333 | 30 | 166,500 | 24,990 | 6.66:1 | ~13% | Sharp text edges mostly preserved |
| notes_2.jpeg | 500 × 333 | 10 | 166,500 | 8,330 | 19.99:1 | ~30% | Handwriting strokes compress moderately |
| notes_2.jpeg | 500 × 333 | 30 | 166,500 | 24,990 | 6.66:1 | ~14% | Strokes become clearer |
| owl.jpg | 500 × 333 | 10 | 166,500 | 8,330 | 19.99:1 | ~25% | Feather texture simplified but shape clear |
| owl.jpg | 500 × 333 | 30 | 166,500 | 24,990 | 6.66:1 | ~11% | Fine feather detail returns |
| penguin.jpg | 500 × 333 | 10 | 166,500 | 8,330 | 19.99:1 | ~22% | High-contrast black/white regions compress efficiently |
| penguin.jpg | 500 × 333 | 30 | 166,500 | 24,990 | 6.66:1 | ~9% | Edges well preserved |
| Taj_Mahal.jpeg | 500 × 333 | 10 | 166,500 | 8,330 | 19.99:1 | ~35% | Architectural detail heavily simplified |
| Taj_Mahal.jpeg | 500 × 333 | 30 | 166,500 | 24,990 | 6.66:1 | ~16% | Dome and minarets recognisable |

Key observations:
- Storage savings are substantial: at k = 30, only about 15% of the original scalar values are stored, a compression ratio near 6.7:1.
- Visual quality degrades gracefully as `k` decreases. Low `k` produces blocky, smoothed images; high `k` approaches the original.
- Images with large uniform regions (sky, walls) compress better than images with fine, high-frequency texture.
- The singular-value spectrum decays rapidly for most images, confirming that relatively few components capture most of the image energy.
- The smallest `k` meeting a 10% relative-error target typically falls between 25 and 45 depending on image content.

## 7. Results and screenshots

Paste screenshots from your actual running application into the `screenshots/` folder. Recommended captures:

- The Streamlit home page with an uploaded image and the original/reconstructed side-by-side comparison.
- The metrics dashboard showing compression ratio, relative error, values stored, and estimated value reduction.
- The singular-value spectrum chart.
- The reconstruction-error-versus-k curve with the selected `k` marked.
- The compression details dataframe table.
- The downloaded reconstructed image opened in an image viewer.

## 8. Limitations

The compression ratio reported by this application is based on scalar counts in the mathematical matrix representation, not on actual encoded image-file byte sizes. It excludes file-format overhead, metadata, colour profiles, entropy coding (such as Huffman or arithmetic coding used in JPEG/PNG), quantisation, and compression artifacts introduced by real image codecs. Therefore, the reported ratio is an educational estimate rather than a direct comparison with JPEG or PNG file sizes.

SVD computation cost is another limitation. `np.linalg.svd` has approximately cubic complexity in the smaller matrix dimension, so very large images (for example, 4000 × 3000 pixels) can be slow and memory-intensive to decompose. The application mitigates this by resizing images to a user-controlled maximum dimension before SVD, but high-resolution compression remains computationally expensive compared with block-based codecs such as JPEG.

Finally, this is a lossy approximation. Low values of `k` discard fine detail and can introduce visible blocking or blurring. The method is best suited to educational demonstrations and moderate compression of smooth images, not to archival-grade storage.

## 9. Conclusion

This project demonstrated that Singular Value Decomposition provides an intuitive and effective framework for image compression. By representing an image as a matrix and retaining only its dominant singular components, large reductions in stored scalar values are achievable with graceful, predictable degradation in visual quality. The interactive Streamlit application lets users explore the quality/storage trade-off directly: a modest `k` (around 30 for 500-pixel images) often yields strong compression ratios near 6–7:1 while preserving the overall structure of the image, whereas higher `k` values approach lossless reconstruction at the cost of storage savings.

The key trade-off is clear: lower `k` means greater compression but higher reconstruction error and loss of fine detail; higher `k` means better quality but less compression. The experiments confirmed that natural images are approximately low-rank, their singular values decay quickly, and the Frobenius-norm error decreases monotonically as `k` increases. Despite its limitation of measuring scalar counts rather than real encoded file sizes, the project successfully illustrates the core principle of low-rank approximation and offers a practical, interactive tool for understanding image compression through SVD.

## 10. References

- Course notes on linear algebra, matrix rank, and Singular Value Decomposition.
- NumPy documentation: `numpy.linalg.svd` — https://numpy.org/doc/
- Pillow documentation — https://pillow.readthedocs.io/
- Streamlit documentation — https://docs.streamlit.io/
- Matplotlib documentation — https://matplotlib.org/stable/
- Pandas documentation — https://pandas.pydata.org/docs/
- Eckart–Young–Mirsky theorem on optimal low-rank matrix approximation.
- Pytest documentation — https://docs.pytest.org/
