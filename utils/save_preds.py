"""utils/save_preds.py - save per-clip probabilities so every downstream
analysis (ensemble, McNemar, bootstrap, calibration) uses the same arrays."""
import os
import numpy as np


def save_preds(path, y_true, y_prob, clip_paths):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    assert len(y_true) == len(y_prob) == len(clip_paths)
    np.savez(path, y_true=np.asarray(y_true), y_prob=np.asarray(y_prob),
             clip_path=np.asarray(clip_paths))
    print(f"  preds -> {path}  ({len(y_true):,} clips)")
