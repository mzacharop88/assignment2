import sys
import h5py
import numpy as np

if len(sys.argv) != 3:
    print("Usage: python3 verify.py <file1.mat> <file2.mat>")
    sys.exit(1)

f1_path, f2_path = sys.argv[1], sys.argv[2]

def load_knn(h5file):
    idx_candidates = ['idx', 'I', 'indices']
    dist_candidates = ['dist', 'D', 'distances']

    idx_key = next((k for k in idx_candidates if k in h5file), None)
    dist_key = next((k for k in dist_candidates if k in h5file), None)

    if idx_key is None or dist_key is None:
        raise KeyError(f"Could not find index/distance keys. Available keys: {list(h5file.keys())}")

    return np.array(h5file[idx_key]), np.array(h5file[dist_key])

with h5py.File(f1_path, 'r') as f1, h5py.File(f2_path, 'r') as f2:
    idx1, dist1 = load_knn(f1)
    idx2, dist2 = load_knn(f2)

print(f"Comparing '{f1_path}' vs '{f2_path}' | Shape: {idx1.shape}")

# Ο άξονας των K=10 γειτόνων είναι ο μικρότερος (0 αν (10, n), 1 αν (n, 10))
k_axis = 0 if idx1.shape[0] == 10 else 1

# 1. Σύγκριση ταξινομημένων αποστάσεων ανά σημείο (αγνοεί τη σειρά ισόπαλων γειτόνων)
sorted_dist1 = np.sort(dist1, axis=k_axis)
sorted_dist2 = np.sort(dist2, axis=k_axis)
max_diff = np.max(np.abs(sorted_dist1 - sorted_dist2))
print(f"Max sorted distance difference: {max_diff:.3e}")

# 2. Σύγκριση δεικτών
if np.array_equal(idx1, idx2):
    print("Indices: 100% EXACT MATCH!")
elif max_diff < 1e-11:
    set_match = np.array_equal(np.sort(idx1, axis=k_axis), np.sort(idx2, axis=k_axis))
    if set_match:
        print("Indices: 100% MATCH (identical neighbor sets, tie-breaking order differs)!")
    else:
        print("Indices: 100% VALID (identical distances, tie-breaking at the K-th boundary)!")
else:
    diff_mask = np.abs(sorted_dist1 - sorted_dist2) > 1e-11
    diff_points = np.sum(np.any(diff_mask, axis=k_axis))
    print(f"WARNING: Found {diff_points} points with distance discrepancy!")
