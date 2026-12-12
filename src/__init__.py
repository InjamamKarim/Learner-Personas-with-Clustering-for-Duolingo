"""Duolingo behavioral learner segmentation package."""

import os

# Prevent Apple Accelerate / OpenBLAS thread contention on small matrix operations in GMM/KMeans.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
