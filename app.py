import io
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from image_utils import load_image, to_grayscale, resize_image
from svd_engine import compress_grayscale, compress_rgb, estimate_storage
from analysis import find_minimum_k, build_error_curve

st.set_page_config(page_title="Image Compression Studio", page_icon="🖼️", layout="wide")

st.title("🖼️ Image Compression Studio")
st.caption("Explore low-rank image compression using Singular Value Decomposition (SVD).")

with st.sidebar:
    st.header("Image settings")
    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    use_rgb = st.toggle("Colour (RGB) compression", value=False,
                        help="When enabled, each colour channel is compressed independently.")
    max_dimension = st.slider("Maximum image dimension", 100, 1000, 500, 50)
    st.markdown("---")
    st.caption("Tip: start with a smaller image for faster SVD calculations.")

if uploaded is None:
    st.info("Upload an image from the sidebar to begin. You can try one of the five demo images in the `dataset` folder.")
    demo_files = sorted((__import__("pathlib").Path(__file__).parent / "dataset").glob("*.png"))
    if demo_files:
        st.subheader("Included demo images")
        cols = st.columns(min(3, len(demo_files)))
        for i, path in enumerate(demo_files):
            with cols[i % len(cols)]:
                st.image(str(path), caption=path.name, use_container_width=True)
    st.stop()

try:
    image = load_image(uploaded)
    image = resize_image(image, max_dimension)
except Exception as exc:
    st.error(f"Could not read this image: {exc}")
    st.stop()

height, width = image.shape[:2]
st.write(f"**Image dimensions:** {width} × {height} pixels")

if use_rgb:
    if image.ndim == 2:
        st.warning("The uploaded image is grayscale. RGB mode will still work by repeating its grayscale channel.")
    max_k = min(height, width)
else:
    gray = to_grayscale(image)
    max_k = min(gray.shape)

if max_k < 1:
    st.error("This image has invalid dimensions.")
    st.stop()

default_k = min(30, max_k)
k = st.slider("Number of singular values (k)", min_value=1, max_value=max_k,
              value=default_k, help="A larger k generally gives better quality and uses more values.")

quality_target = st.slider("Target maximum relative error (%)", 1, 40, 10)

with st.spinner("Calculating SVD and reconstructing image..."):
    if use_rgb:
        reconstructed, details = compress_rgb(image, k)
        source_for_metrics = image.astype(np.float64)
        reconstruction_for_metrics = reconstructed.astype(np.float64)
        singular_values = details["singular_values"]
        stored_values = details["stored_values"]
        original_values = details["original_values"]
        channel_errors = details["channel_errors"]
        error = float(np.linalg.norm(source_for_metrics - reconstruction_for_metrics))
        relative_error = error / (np.linalg.norm(source_for_metrics) or 1.0)
        error_curve = None
    else:
        gray = to_grayscale(image).astype(np.float64)
        reconstructed, details = compress_grayscale(gray, k)
        error = details["error"]
        relative_error = details["relative_error"]
        singular_values = details["singular_values"]
        stored_values = details["stored_values"]
        original_values = details["original_values"]
        error_curve = build_error_curve(gray, details["U"], details["s"], details["Vt"])
        channel_errors = None

ratio = original_values / stored_values if stored_values else float("inf")
storage_percent = stored_values / original_values * 100 if original_values else 0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Compression ratio", f"{ratio:.2f}:1")
m2.metric("Relative error", f"{relative_error * 100:.2f}%")
m3.metric("Values stored", f"{stored_values:,}")
m4.metric("Estimated value reduction", f"{100-storage_percent:.1f}%")

left, right = st.columns(2)
with left:
    st.subheader("Original image")
    st.image(image, clamp=True, use_container_width=True)
with right:
    st.subheader(f"Reconstructed image (k = {k})")
    st.image(np.clip(reconstructed, 0, 255).astype(np.uint8),
             clamp=True, use_container_width=True)

st.caption("Storage figures compare the number of scalar values in the mathematical representation. They do not include file-format overhead, metadata, or entropy coding, so they are an educational estimate rather than an actual JPEG/PNG file-size comparison.")

st.markdown("---")
st.subheader("Singular values")
fig1, ax1 = plt.subplots(figsize=(9, 3.5))
ax1.plot(np.arange(1, len(singular_values) + 1), singular_values, linewidth=1.5)
ax1.set_xlabel("Singular value index")
ax1.set_ylabel("Magnitude")
ax1.set_title("Singular value spectrum")
ax1.grid(True, alpha=0.3)
st.pyplot(fig1)
plt.close(fig1)

if not use_rgb:
    st.subheader("Reconstruction error against k")
    ks, errors = error_curve
    fig2, ax2 = plt.subplots(figsize=(9, 3.5))
    ax2.plot(ks, np.array(errors) * 100, marker="o", markersize=3)
    ax2.axvline(k, linestyle="--", alpha=0.7, label=f"Selected k = {k}")
    ax2.set_xlabel("Number of singular values (k)")
    ax2.set_ylabel("Relative Frobenius error (%)")
    ax2.set_title("Quality versus compression")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    st.pyplot(fig2)
    plt.close(fig2)

    recommended_k, recommended_error = find_minimum_k(gray, quality_target / 100)
    if recommended_k is None:
        st.warning(f"No k reached the target error of {quality_target}%. Use a larger k or relax the target.")
    else:
        st.success(f"Suggested smallest k for at most {quality_target}% relative error: **{recommended_k}** "
                   f"(measured error: {recommended_error * 100:.2f}%).")
else:
    st.info("The RGB mode calculates each channel separately. The singular-value chart shows the red channel's spectrum for a clear, single-chart view.")
    st.write("**Per-channel relative errors:** " + ", ".join(f"{x*100:.2f}%" for x in channel_errors))

st.markdown("---")
st.subheader("Compression details")
details_table = pd.DataFrame({
    "Metric": ["Original matrix values", "Values stored at selected k", "Compression ratio", "Frobenius error", "Relative error"],
    "Value": [f"{original_values:,}", f"{stored_values:,}", f"{ratio:.3f}:1",
              f"{error:.3f}", f"{relative_error*100:.3f}%"]
})
st.dataframe(details_table, hide_index=True, use_container_width=True)

buffer = io.BytesIO()
Image_array = np.clip(reconstructed, 0, 255).astype(np.uint8)
from PIL import Image
Image.fromarray(Image_array).save(buffer, format="PNG")
st.download_button("⬇️ Download reconstructed image", data=buffer.getvalue(),
                   file_name="svd_compressed_image.png", mime="image/png")

st.caption("SVD is computed with NumPy. Results can vary with image dimensions and content.")
