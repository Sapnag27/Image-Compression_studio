# Image Compression Studio using SVD — Fixed Edition

This is the corrected project package. The SVD implementation is in `svd_engine.py`.
It deliberately does **not** use the module name `compression.py`, because some Python
installations (including newer versions) may already provide a package named `compression`.
That name collision caused the import error in the earlier version.

## Features
- Upload PNG/JPG/JPEG images.
- Grayscale conversion and SVD-based rank-k reconstruction.
- Interactive k slider.
- Original/reconstructed image comparison.
- Compression scalar-count estimate and Frobenius reconstruction error.
- Singular-value and error-versus-k charts.
- Smallest k recommendation for a selected relative-error target.
- Optional RGB compression (separate SVD per channel).
- Download reconstructed image as PNG.
- Five demo images, tests, report template and AI verification log template.

## Recommended setup on macOS

Open Terminal in this folder. Python 3.10–3.12 is recommended for broad package
compatibility. If `python3.12` is installed, use it in the first command:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

If you only have `python3`, use this instead of the first line:

```bash
python3 -m venv .venv
```

Then run the remaining commands. The app normally opens at http://localhost:8501.

To stop Streamlit, press `Control + C` in Terminal.

## Verify imports and run tests

With `.venv` activated:

```bash
python -c "from svd_engine import compress_grayscale, compress_rgb, estimate_storage; print('SVD engine import OK')"
pytest -q
```

## Important metric note
The compression ratio compares scalar counts in the original matrix and low-rank
factor representation. It is an educational estimate, not an exact PNG/JPEG file-size
ratio; it excludes metadata, encoding, quantization and file-format overhead.

## Dataset
Five generated demo images are included for testing. Add at least five team-owned
photos or scanned class notes for the assignment submission. Do not publish private
or sensitive documents in a public GitHub repository.
