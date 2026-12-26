import csv
from collections import defaultdict

rows = []
with open("memory.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for r in reader:
        if not r["max_rss_mb"]:
            continue
        rows.append({
            "job": r["job"],
            "step": int(r["step"]),
            "data": r["data"],
            "part": int(r["part"]),
            "p": int(r["p"]),
            "thread": int(r["thread"]),
            "total": float(r["total"]),
            "max_rss_mb": float(r["max_rss_mb"]),
        })

rows.sort(key=lambda x: (x["data"], x["p"], x["part"], x["thread"]))

print("=" * 86)
print(f"{'Dataset':<10} {'Part':<6} {'p':<5} {'Thread':<7} {'Total(s)':<10} {'MaxRSS (MB)':<13} {'MaxRSS (GB)':<12} {'Job.Step'}")
print("-" * 86)

for r in rows:
    rss_mb = r["max_rss_mb"]
    rss_gb = rss_mb / 1024.0
    print(
        f"{r['data']:<10} {r['part']:<6} {r['p']:<5} {r['thread']:<7} "
        f"{r['total']:<10.3f} {rss_mb:<13.1f} {rss_gb:<12.3f} {r['job']}.{r['step']}"
    )

print("=" * 86)
print("\nΣύγκριση Μνήμης (Part 2 vs Part 3) ανά dataset & p:")
print("-" * 65)

by_key = defaultdict(dict)
for r in rows:
    if r["part"] in (2, 3):
        key = (r["data"], r["p"])
        prev = by_key[key].get(r["part"])
        if prev is None or r["max_rss_mb"] < prev:
            by_key[key][r["part"]] = r["max_rss_mb"]

for (data, p) in sorted(by_key.keys()):
    m2 = by_key[(data, p)].get(2)
    m3 = by_key[(data, p)].get(3)
    if m2 is not None and m3 is not None:
        diff = m2 - m3
        pct = (diff / m2) * 100.0
        print(f"{data:<10} p={p:<3} | Part 2: {m2:>8.1f} MB | Part 3: {m3:>8.1f} MB | Διαφορά: {diff:>7.1f} MB ({pct:>4.1f}%)")
