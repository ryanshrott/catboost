"""Memory of the process across trainings: each one gives back what it used."""

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("CATBOOST_NATIVE_METAL_TESTS") != "1", reason="set CATBOOST_NATIVE_METAL_TESTS=1")

SCRIPT = r"""
import ctypes, gc, os
import numpy as np
from catboost import CatBoostRegressor, Pool

lib = ctypes.CDLL("/usr/lib/libproc.dylib")


def footprint_mb():
    # rusage_info_v4.ri_phys_footprint: what Activity Monitor shows, GPU buffers included
    info = (ctypes.c_uint64 * 60)()
    assert lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) == 0
    return info[9] / 2 ** 20


rng = np.random.default_rng(0)
rows, words = 60000, np.array(["w%d" % i for i in range(700)])
data = [[float(a), "c%d" % b, " ".join(t)] for a, b, t in zip(
    rng.normal(size=rows), rng.integers(0, 900, rows), words[rng.integers(0, 700, (rows, 12))])]
label = np.array([row[0] + (" w7 " in row[2]) for row in data])
pool = Pool(data, label, cat_features=[1], text_features=[2])
sizes, predictions = [], []
for _ in range(8):
    model = CatBoostRegressor(iterations=6, depth=7, task_type="GPU", allow_writing_files=False, verbose=False).fit(pool)
    predictions.append(model.predict(pool))
    del model
    gc.collect()
    sizes.append(footprint_mb())
assert all((p == predictions[0]).all() for p in predictions)
print(" ".join("%.0f" % s for s in sizes))
"""


def test_repeated_training_does_not_accumulate_memory():
    result = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=600,
                            env={**os.environ, "CATBOOST_METAL_FAST_PROFILE": "1"})
    assert result.returncode == 0, result.stderr[-2000:]
    assert "Metal fast setup seconds" in result.stdout + result.stderr, "the fast engine did not train this model"
    sizes = [float(value) for value in result.stdout.strip().splitlines()[-1].split()]
    # The first trainings warm caches up; after them the size must stay level.
    # Without the fix it grows by the GPU buffers of one training every time.
    assert min(sizes[-3:]) < min(sizes[1:4]) + 40, sizes
