import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tensorboard.backend.event_processing import event_accumulator
from fpdf import FPDF
from datetime import datetime

# ========= CONFIG =========
LOG_DIR = "logs/tensorboard/train_20251208_082116"   # change to your latest run
EXPORT_DIR = Path("results/tensorboard_export")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = EXPORT_DIR / "tensorboard_export.csv"
PDF_PATH = EXPORT_DIR / "tensorboard_report.pdf"
# ==========================

print(f"📂 Loading TensorBoard logs from: {LOG_DIR}")

# Load TensorBoard data
ea = event_accumulator.EventAccumulator(LOG_DIR)
ea.Reload()
tags = ea.Tags()['scalars']
print(f"Found {len(tags)} metric tags")

# ---- 1️⃣  EXPORT TO CSV ----
records = []
for tag in tags:
    for e in ea.Scalars(tag):
        records.append({
            'step': e.step,
            'tag': tag,
            'value': e.value,
            'wall_time': e.wall_time
        })

df = pd.DataFrame(records)
df.to_csv(CSV_PATH, index=False)
print(f"✅ Exported CSV → {CSV_PATH} ({len(df)} rows)")

# ---- 2️⃣  GENERATE PLOTS ----
plot_dir = EXPORT_DIR / "plots"
plot_dir.mkdir(exist_ok=True)

summary = []
for tag in tags:
    tag_df = df[df['tag'] == tag]
    if tag_df.empty:
        continue
    
    steps = tag_df['step'].values
    values = tag_df['value'].values

    mean_val = np.mean(values)
    max_val = np.max(values)
    min_val = np.min(values)
    summary.append((tag, len(values), mean_val, max_val, min_val))

    plt.figure(figsize=(8, 4))
    plt.plot(steps, values, label=tag.replace("/", " → "))
    plt.title(tag)
    plt.xlabel("Step / Episode")
    plt.ylabel("Value")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / f"{tag.replace('/', '_')}.png", dpi=150)
    plt.close()

print(f"✅ Saved {len(summary)} plots to {plot_dir}")

# ---- 3️⃣  BUILD PDF REPORT ----
pdf = FPDF()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()

pdf.set_font("Arial", 'B', 16)
pdf.cell(0, 10, "MetaWorldX Traffic RL - TensorBoard Report", ln=True, align='C')
pdf.set_font("Arial", '', 12)
pdf.multi_cell(0, 8,
    f"Export generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    f"Log directory: {LOG_DIR}\n\n"
    f"This report summarizes the scalar metrics logged during training.\n\n"
)

pdf.set_font("Arial", 'B', 12)
pdf.cell(0, 10, "Metric Summary", ln=True)
pdf.set_font("Arial", '', 11)

for tag, count, mean_val, max_val, min_val in summary:
    pdf.cell(0, 8, f"{tag}: samples={count}, mean={mean_val:.3f}, max={max_val:.3f}, min={min_val:.3f}", ln=True)

for img_file in sorted(plot_dir.glob("*.png")):
    pdf.add_page()
    pdf.image(str(img_file), x=10, y=30, w=180)
    pdf.set_y(20)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, img_file.stem.replace("_", " "), ln=True, align='C')

pdf.output(PDF_PATH)
print(f"📄 PDF report created → {PDF_PATH}")

print("\n🎯 Export complete: both CSV and PDF versions are ready.")
