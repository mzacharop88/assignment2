import sys
import h5py
import numpy as np

if len(sys.argv) != 3:
    print("Usage: python3 verify.py <file1.mat> <file2.mat>")
    sys.exit(1)

f1_path, f2_path = sys.argv[1], sys.argv[2]

with h5py.File(f1_path, 'r') as f1, h5py.File(f2_path, 'r') as f2:
    # Προσαρμογή σε περίπτωση που τα πεδία λέγονται idx/dist ή I/D
    idx_key = 'idx' if 'idx' in f1 else 'I'
    dist_key = 'dist' if 'dist' in f1 else 'D'

    idx1, dist1 = np.array(f1[idx_key]), np.array(f1[dist_key])
    idx2, dist2 = np.array(f2[idx_key]), np.array(f2[dist_key])

print(f"Comparing '{f1_path}' vs '{f2_path}' | Shape: {idx1.shape}")

# 1. Έλεγχος αποστάσεων (επιτρέπουμε μικρό σφάλμα κινητής υποδιαστολής < 1e-11)
max_diff = np.max(np.abs(dist1 - dist2))
print(f"Max absolute distance difference: {max_diff:.3e}")

# 2. Έλεγχος δεικτών (αν υπάρχουν ισοπαλίες στην απόσταση, ελέγχουμε τα σύνολα γειτόνων ανά σειρά)
if np.array_equal(idx1, idx2):
    print("Indices: 100% EXACT MATCH!")
else:
    # Σε περίπτωση ισοπαλίας ίσων αποστάσεων, μπορεί να διαφέρει η σειρά 2 ισόπαλων γειτόνων
    # Βεβαιωνόμαστε ότι τα sorted σύνολα γειτόνων κάθε σημείου είναι ίδια
    # (Αν τα δεδομένα είναι αποθηκευμένα column-major στο MATLAB, ο άξονας των K γειτόνων είναι ο μικρότερος)
    k_axis = 0 if idx1.shape[0] == 10 else 1
    set_match = np.array_equal(np.sort(idx1, axis=k_axis), np.sort(idx2, axis=k_axis))
    if set_match and max_diff < 1e-11:
        print("Indices: 100% MATCH (modulo tie-breaking order)!")
    else:
        diff_count = np.sum(idx1 != idx2)
        print(f"WARNING: Found {diff_count} mismatched indices!")
