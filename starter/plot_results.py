import csv
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

# Διαβάζουμε το times.csv και κρατάμε τον ελάχιστο χρόνο ανά (data, part, p) για thread=1
min_times = {}
with open("times.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for r in reader:
        if int(r["thread"]) != 1:
            continue
        key = (r["data"], int(r["part"]), int(r["p"]))
        t = float(r["total"])
        if key not in min_times or t < min_times[key]:
            min_times[key] = t

labels = {
    1: "Part 1 (Standard Ring)",
    2: "Part 2 (Symmetric + Reduce)",
    3: "Part 3 (Traveling Answers)",
}
markers = {1: "o", 2: "s", 3: "^"}

# --- 1. Scaling Plots για το personal dataset (όλες οι τιμές p) ---
pers_data = defaultdict(list)
for (data, part, p), t in min_times.items():
    if data == "personal":
        pers_data[part].append((p, t))

if pers_data:
    procs = sorted({p for pts in pers_data.values() for p, _ in pts})
    p_min = min(procs)

    # Time vs p
    plt.figure(figsize=(8, 5))
    for part in sorted(pers_data.keys()):
        pts = sorted(pers_data[part])
        xs = [x for x, _ in pts]
        ys = [y for _, y in pts]
        plt.plot(xs, ys, marker=markers.get(part, "o"), linewidth=2, label=labels[part])
    plt.title("Execution Time vs Processes (personal)")
    plt.xlabel("Number of MPI Processes (p)")
    plt.ylabel("Time (sec)")
    plt.xticks(procs)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("personal_scaling_time.png", dpi=300)
    plt.close()

    # Speedup vs p
    plt.figure(figsize=(8, 5))
    plt.plot(procs, [p / p_min for p in procs], "k--", alpha=0.7, label="Ideal Linear Speedup")
    for part in sorted(pers_data.keys()):
        pts = sorted(pers_data[part])
        t_base = next((t for p, t in pts if p == p_min), None)
        if t_base is None:
            continue
        xs = [p for p, _ in pts]
        ys = [t_base / t for _, t in pts]
        plt.plot(xs, ys, marker=markers.get(part, "o"), linewidth=2, label=labels[part])
    plt.title(f"Strong Scaling Speedup (personal, base p={p_min})")
    plt.xlabel("Number of MPI Processes (p)")
    plt.ylabel(f"Speedup (T({p_min}) / T(p))")
    plt.xticks(procs)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("personal_scaling_speedup.png", dpi=300)
    plt.close()

    # Efficiency vs p (δυναμικά όρια για super-linear speedup)
    plt.figure(figsize=(8, 5))
    plt.axhline(100, color="k", linestyle="--", alpha=0.6, label="100% Ideal Efficiency")
    max_eff = 100.0
    for part in sorted(pers_data.keys()):
        pts = sorted(pers_data[part])
        t_base = next((t for p, t in pts if p == p_min), None)
        if t_base is None:
            continue
        xs = [p for p, _ in pts]
        ys = [(t_base / t) / (p / p_min) * 100.0 for p, t in pts]
        max_eff = max(max_eff, max(ys))
        plt.plot(xs, ys, marker=markers.get(part, "o"), linewidth=2, label=labels[part])
    plt.title(f"Parallel Efficiency (personal, base p={p_min})")
    plt.xlabel("Number of MPI Processes (p)")
    plt.ylabel("Efficiency (%)")
    plt.xticks(procs)
    plt.ylim(0, max_eff + 12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("personal_scaling_efficiency.png", dpi=300)
    plt.close()

# --- 2. Σύγκριση Datasets για p = 64 ---
available_ds = {data for (data, part, p) in min_times.keys() if p == 64}
datasets = [d for d in ["mnist", "personal", "sift1m", "gist1m"] if d in available_ds]

if datasets:
    x = np.arange(len(datasets))
    width = 0.25

    plt.figure(figsize=(9, 5))
    max_val = 0.0
    for idx, part in enumerate([1, 2, 3]):
        vals = [min_times.get((d, part, 64), 0.0) for d in datasets]
        max_val = max(max_val, max(vals))
        bars = plt.bar(x + (idx - 1) * width, vals, width, label=labels[part])
        for bar, v in zip(bars, vals):
            if v > 0:
                plt.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1f}s",
                         ha="center", va="bottom", fontsize=8)
    plt.title("Execution Time at p = 64 (128 cores, progress thread ON)")
    plt.xlabel("Dataset")
    plt.ylabel("Time (sec)")
    plt.xticks(x, datasets)
    plt.ylim(0, max_val * 1.12)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("datasets_p64_comparison.png", dpi=300)
    plt.close()

# --- 3. Σύγκριση Μνήμης (MaxRSS) Part 2 vs Part 3 (λογαριθμική κλίμακα) ---
try:
    mem_map = defaultdict(dict)
    with open("memory.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if not r["max_rss_mb"]:
                continue
            part = int(r["part"])
            thread = int(r["thread"])
            if part in (2, 3) and thread == 1:
                key = (r["data"], int(r["p"]))
                val = float(r["max_rss_mb"])
                if part not in mem_map[key] or val < mem_map[key][part]:
                    mem_map[key][part] = val

    if mem_map:
        keys = sorted(mem_map.keys())
        cats = [f"{d}\np={p}" for d, p in keys]
        x = np.arange(len(cats))
        width = 0.35

        m2_vals = [mem_map[k].get(2, 0.0) for k in keys]
        m3_vals = [mem_map[k].get(3, 0.0) for k in keys]

        plt.figure(figsize=(10, 5.5))
        bars2 = plt.bar(x - width / 2, m2_vals, width, label="Part 2 (O(n·K))")
        bars3 = plt.bar(x + width / 2, m3_vals, width, label="Part 3 (O((n/p)·K))")

        plt.yscale("log")
        plt.title("Peak Memory per Process (MaxRSS, log scale)")
        plt.xlabel("Dataset & Processes")
        plt.ylabel("MaxRSS (MB, log scale)")
        plt.xticks(x, cats)
        plt.ylim(1, max(m2_vals + m3_vals) * 2.5)
        plt.grid(axis="y", which="both", linestyle="--", alpha=0.45)

        for bars in (bars2, bars3):
            for bar in bars:
                v = bar.get_height()
                if v > 0:
                    lbl = f"{v/1024:.1f}G" if v >= 1024 else f"{v:.0f}M"
                    plt.text(bar.get_x() + bar.get_width() / 2, v * 1.12, lbl,
                             ha="center", va="bottom", fontsize=7.5)

        plt.legend()
        plt.tight_layout()
        plt.savefig("memory_comparison.png", dpi=300)
        plt.close()
except FileNotFoundError:
    pass

# --- 4. 5 Επαναλήψεις του Part 3 (personal, p = 64, thread = 1) + Μέσος Όρος ---
rep_jobs = {"2829722", "2829734", "2829738", "2829739", "2829744"}
rep_runs = []
with open("times.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for r in reader:
        if r["job"] in rep_jobs:
            rep_runs.append((int(r["job"]), float(r["total"])))

if rep_runs:
    rep_runs.sort(key=lambda x: x[0])
    vals = np.array([t for _, t in rep_runs])
    mean_val = float(np.mean(vals))
    std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    bar_labels = [f"Run {i+1}\n(job {j})" for i, (j, _) in enumerate(rep_runs)] + ["Mean"]
    heights = list(vals) + [mean_val]
    colors = ["#1f77b4"] * len(vals) + ["#d62728"]

    plt.figure(figsize=(9, 5.2))
    bars = plt.bar(bar_labels, heights, color=colors, width=0.58, edgecolor="black", linewidth=0.6)
    plt.axhline(mean_val, color="#d62728", linestyle="--", linewidth=1.6, alpha=0.85,
                label=f"Mean = {mean_val:.3f} s (σ = {std_val:.3f} s)")

    for bar, v in zip(bars, heights):
        # Μικρό λευκό φόντο στην ετικέτα ώστε να μην πέφτει πάνω στη διακεκομμένη γραμμή
        plt.text(bar.get_x() + bar.get_width() / 2, v + 0.06, f"{v:.3f} s",
                 ha="center", va="bottom", fontsize=9, fontweight="bold",
                 bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.8))

    plt.ylim(vals.min() - 0.8, vals.max() + 0.5)
    plt.title("Part 3 Variance Across 5 Repeated Runs (personal, p = 64, 128 cores)")
    plt.ylabel("Execution Time (sec)")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig("part3_5runs_mean.png", dpi=300)
    plt.close()

print("Τα διαγράμματα αποθηκεύτηκαν επιτυχώς!")
