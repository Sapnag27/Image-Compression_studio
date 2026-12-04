# AI Verification Log

Complete this log honestly before submission.

| Item | Verification performed | Result / notes |
|---|---|---|
| NumPy SVD | Checked `A = U @ diag(s) @ Vt` reconstruction on a small matrix | To be completed |
| Rank-k approximation | Compared full rank and reduced rank output | To be completed |
| Frobenius norm | Compared calculated error with `numpy.linalg.norm(A-Ak, 'fro')` | To be completed |
| Compression estimate | Manually checked `k(m+n+1)` formula | To be completed |
| Grayscale conversion | Tested an RGB image and a grayscale image | To be completed |
| RGB compression | Tested three-channel processing | To be completed |
| Automated tests | Ran `pytest -q` | To be completed |
| Limitations | Confirmed scalar-count estimate is not actual encoded file size | To be completed |

Record the prompts/tools used, the code you changed, and the tests you personally ran. Do not mark a test as passed until you have run it.
