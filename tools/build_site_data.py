"""Rebuilds web/data/landmarks.json (the figures and drawings on the website) from the
ISBI 2015 annotations in DentaVision_Project/dataset/AnnotationsByMD.

    python tools/build_site_data.py
"""
import glob
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "DentaVision_Project", "dataset", "AnnotationsByMD")
MM_PER_PX = 0.1


def load(folder):
    out = {}
    for path in sorted(glob.glob(os.path.join(BASE, folder, "*.txt"))):
        pts = []
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                parts = line.strip().split(",")
                if len(parts) == 2:
                    pts.append((float(parts[0]), float(parts[1])))
                if len(pts) == 19:
                    break
        out[os.path.basename(path)] = np.array(pts)
    return out


def angle(v, p1, p2):
    a, b = p1 - v, p2 - v
    return math.degrees(math.acos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))


def main():
    junior, senior = load("400_junior"), load("400_senior")
    keys = sorted(set(junior) & set(senior))
    J = np.stack([junior[k] for k in keys])
    S = np.stack([senior[k] for k in keys])
    dist_mm = np.linalg.norm(S - J, axis=2) * MM_PER_PX
    both = (S + J) / 2

    classes = {"I": 0, "II": 0, "III": 0}
    sna, snb, anb = [], [], []
    for P in both:
        a, b = angle(P[1], P[0], P[4]), angle(P[1], P[0], P[5])
        sna.append(a), snb.append(b), anb.append(a - b)
        classes["III" if a - b < 0 else "II" if a - b > 4 else "I"] += 1

    data = {
        "size": [1935, 2400],
        "mean": np.round(both.mean(0), 1).tolist(),
        "points": np.round(both).astype(int).tolist(),
        "obs_mm_mean": round(float(dist_mm.mean()), 2),
        "obs_mm_per": np.round(dist_mm.mean(0), 2).tolist(),
        "obs_over2mm": round(float((dist_mm > 2).mean() * 100), 1),
        "classes": classes,
        "sna": round(float(np.mean(sna)), 1),
        "snb": round(float(np.mean(snb)), 1),
        "anb": round(float(np.mean(anb)), 1),
    }
    out = os.path.join(ROOT, "web", "data", "landmarks.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    print(f"Wrote {out}: {len(keys)} patients, mean disagreement {data['obs_mm_mean']} mm, classes {classes}")


if __name__ == "__main__":
    main()
