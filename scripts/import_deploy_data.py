# -*- coding: utf-8 -*-
"""
Copies the data/models/results of the previous (Streamlit) `deploy/` folder into this project.

    python scripts/import_deploy_data.py "C:\\Users\\you\\Documents\\FG001\\deploy"

It copies only the files the web app needs and never deletes anything.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WANTED = [
    "data/FD001_test_only.npz", "data/predictions.npz", "models/quick_grid.npz",
    "results/central.json", "results/local.json", "results/fedavg.json", "results/fedprox_experiments.json",
    "results/attacks_table.csv", "results/dp_table.csv", "results/compression_table.csv", "results/clients_scaling.csv",
]

if len(sys.argv) != 2:
    sys.exit(__doc__)
src = Path(sys.argv[1])
if not src.is_dir():
    sys.exit(f"Folder not found: {src}")

copied, missing = 0, []
for rel in WANTED:
    f = src / rel
    if f.exists():
        (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, ROOT / rel)
        copied += 1
        print(f"  copied  {rel}")
    else:
        missing.append(rel)
print(f"\n{copied}/{len(WANTED)} files copied.")
if missing:
    print("Missing in the source folder (the matching pages will show 'no results yet'):")
    for rel in missing:
        print("  -", rel)
