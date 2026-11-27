"""Project package. Limits BLAS threads before numpy loads: the models here are
small, and several fits run side by side, so one thread per process is faster
than letting each fit grab every core."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
