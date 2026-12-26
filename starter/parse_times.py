import glob
import re
import csv
import os

def detect_dataset(filename):
    name = os.path.basename(filename).lower()
    if "mnist" in name:
        return "mnist"
    elif "sift1m" in name or "sift" in name:
        return "sift1m"
    elif "gist1m" in name or "gist" in name:
        return "gist1m"
    elif any(k in name for k in ("pers", "scale_", "p1_", "p3_")):
        return "personal"
    return "unknown"

def parse_rss_to_mb(rss_str):
    if not rss_str:
        return None
    s = rss_str.strip().upper()
    try:
        if s.endswith("K"):
            return float(s[:-1]) / 1024.0
        elif s.endswith("M"):
            return float(s[:-1])
        elif s.endswith("G"):
            return float(s[:-1]) * 1024.0
        return float(s) / (1024.0 * 1024.0)
    except ValueError:
        return None

def parse_out_file(filepath):
    dataset = detect_dataset(filepath)
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    # 1. Βρίσκουμε το JobID
    job_id = None
    for line in lines:
        m = re.match(r"job\s+(\d+)\s+on", line.strip())
        if m:
            job_id = m.group(1)
            break

    # 2. Διαβάζουμε τα εκτυπωμένα timings των Part 1, 2, 3
    runs = []
    current_p_override = None
    current_thread_override = None

    for line in lines:
        s = line.strip()

        # Εντοπισμός αλλαγής p ή thread από τα headers (π.χ. "=== p = 32 ===" ή "thread = 0")
        mp = re.search(r"===\s*p\s*=\s*(\d+)\s*===", s)
        if mp:
            current_p_override = int(mp.group(1))
        mt = re.search(r"thread\s*=\s*([01])", s)
        if mt:
            current_thread_override = int(mt.group(1))

        # Part 1: Total time: X s | Compute: Y s | Exposed Wait: Z s
        m1 = re.match(
            r"Total time:\s*([\d.]+)\s*s\s*\|\s*Compute:\s*([\d.]+)\s*s\s*\|\s*Exposed Wait:\s*([\d.]+)\s*s",
            s
        )
        if m1:
            runs.append({
                "part": 1,
                "total": float(m1.group(1)),
                "compute": float(m1.group(2)),
                "wait": float(m1.group(3)),
                "p": current_p_override,
                "thread": current_thread_override,
            })
            continue

        # Part 2 & 3: Part X | p = P | n = N | d = D | Time = T sec
        m23 = re.match(
            r"Part\s+([23])\s*\|\s*p\s*=\s*(\d+)\s*\|\s*n\s*=\s*(\d+)\s*\|\s*d\s*=\s*(\d+)\s*\|\s*Time\s*=\s*([\d.]+)\s*sec",
            s
        )
        if m23:
            runs.append({
                "part": int(m23.group(1)),
                "p": int(m23.group(2)),
                "n": int(m23.group(3)),
                "d": int(m23.group(4)),
                "total": float(m23.group(5)),
                "compute": None,
                "wait": None,
                "thread": current_thread_override,
            })

    # 3. Διαβάζουμε τον πίνακα sacct στο τέλος του .out
    sacct_steps = []
    for line in lines:
        s = line.strip()
        # Ταιριάζει γραμμές τύπου: 2829724.6   32   64   00:01:44   2164308K   COMPLETED
        ms = re.match(r"^(\d+)\.(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)$", s)
        if ms:
            j_id, step, ntasks, alloc_cpus, elapsed, max_rss, state = ms.groups()
            if job_id is None:
                job_id = j_id
            sacct_steps.append({
                "job": j_id,
                "step": int(step),
                "ntasks": int(ntasks),
                "alloc_cpus": int(alloc_cpus),
                "elapsed": elapsed,
                "max_rss_raw": max_rss,
                "max_rss_mb": parse_rss_to_mb(max_rss),
                "state": state,
            })

    # Κρατάμε μόνο τα COMPLETED steps για αντιστοίχιση 1-προς-1 με τα runs
    completed_steps = [st for st in sacct_steps if st["state"].startswith("COMPLETED")]

    records = []
    if len(completed_steps) == len(runs):
        for st, r in zip(completed_steps, runs):
            p = r["p"] if r["p"] is not None else st["ntasks"]
            # Αν alloc_cpus == 2 * p τότε thread = 1 (εκτός αν δηλώθηκε ρητά thread=0)
            if r["thread"] is not None:
                thread = r["thread"]
            else:
                thread = 1 if st["alloc_cpus"] >= 2 * p else 0
            records.append({
                "job": st["job"],
                "step": st["step"],
                "data": dataset,
                "part": r["part"],
                "p": p,
                "thread": thread,
                "total": round(r["total"], 6),
                "compute": r["compute"],
                "wait": r["wait"],
                "max_rss_raw": st["max_rss_raw"],
                "max_rss_mb": round(st["max_rss_mb"], 2) if st["max_rss_mb"] is not None else None,
            })
    else:
        print(f"[WARNING] {filepath}: {len(runs)} runs vs {len(completed_steps)} COMPLETED sacct steps — ελέγξτε το αρχείο!")
        for i, r in enumerate(runs):
            p = r["p"] if r["p"] is not None else -1
            thread = r["thread"] if r["thread"] is not None else 1
            records.append({
                "job": job_id or "UNKNOWN",
                "step": i,
                "data": dataset,
                "part": r["part"],
                "p": p,
                "thread": thread,
                "total": round(r["total"], 6),
                "compute": r["compute"],
                "wait": r["wait"],
                "max_rss_raw": "",
                "max_rss_mb": None,
            })

    return records

def main():
    out_files = sorted(glob.glob("*.out"))
    all_records = []
    for f in out_files:
        recs = parse_out_file(f)
        all_records.extend(recs)

    # 1. Γράφουμε το επίσημο times.csv (ακριβώς με το format που ζητάει η εκφώνηση)
    with open("times.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["job", "step", "data", "part", "p", "thread", "total"])
        for r in all_records:
            writer.writerow([r["job"], r["step"], r["data"], r["part"], r["p"], r["thread"], r["total"]])

    # 2. Γράφουμε το βοηθητικό memory.csv (με MaxRSS + compute/exposed_wait για Part 1)
    with open("memory.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["job", "step", "data", "part", "p", "thread", "total", "compute", "exposed_wait", "max_rss_raw", "max_rss_mb"])
        for r in all_records:
            writer.writerow([
                r["job"], r["step"], r["data"], r["part"], r["p"], r["thread"],
                r["total"], r["compute"], r["wait"], r["max_rss_raw"], r["max_rss_mb"]
            ])

    print(f"Διαβάστηκαν {len(out_files)} .out αρχεία → {len(all_records)} εγγραφές.")
    print("Παρήχθησαν: times.csv και memory.csv")

if __name__ == "__main__":
    main()
