import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


# ---------------------------
# Configuration
# ---------------------------
CSV_PATH_1 = "./data_storage/e30k_lre4_05to05/loss_log.csv"
CSV_PATH_2 = "./data_storage/e30k_lre3_05to05/loss_log.csv"
CSV_PATH_3 = "./data_storage/e100k_lre5_05to05/loss_log.csv"

EMA_ALPHA = 0.005            # smoothing factor

# ---------------------------
# Load data
# ---------------------------
df_1 = pd.read_csv(CSV_PATH_1, header=None)
if CSV_PATH_2 is not None:
    df_2 = pd.read_csv(CSV_PATH_2, header=None)
if CSV_PATH_3 is not None:
    df_3 = pd.read_csv(CSV_PATH_3, header=None)

loss_1 = df_1[0].to_numpy()
loss_1 = np.clip(loss_1, 1e-12, None)

if CSV_PATH_2 is not None:
    loss_2 = df_2[0].to_numpy()
    loss_2 = np.clip(loss_2, 1e-12, None)

if CSV_PATH_3 is not None:
    loss_3 = df_3[0].to_numpy()
    loss_3 = np.clip(loss_3, 1e-12, None)

steps1 = np.arange(len(loss_1))
if CSV_PATH_2 is not None:
    steps2 = np.arange(len(loss_2))
if CSV_PATH_3 is not None:
    steps3 = np.arange(len(loss_3))

# ---------------------------
# Exponential Moving Average
# ---------------------------
ema_1 = np.zeros_like(loss_1)
ema_1[0] = loss_1[0]

if CSV_PATH_2 is not None:
    ema_2 = np.zeros_like(loss_2)
    ema_2[0] = loss_2[0]

if CSV_PATH_3 is not None:
    ema_3 = np.zeros_like(loss_3)
    ema_3[0] = loss_3[0]

for i in range(1, len(loss_1)):
    ema_1[i] = EMA_ALPHA * loss_1[i] + (1 - EMA_ALPHA) * ema_1[i - 1]

if CSV_PATH_2 is not None:
    for i in range(1, len(loss_2)):    
        ema_2[i] = EMA_ALPHA * loss_2[i] + (1 - EMA_ALPHA) * ema_2[i - 1]

if CSV_PATH_3 is not None:
    for i in range(1, len(loss_3)):    
        ema_3[i] = EMA_ALPHA * loss_3[i] + (1 - EMA_ALPHA) * ema_3[i - 1]

# ---------------------------
# Plot styling (publication quality)
# ---------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, ax = plt.subplots(figsize=(6, 4))  # good size for papers

# Raw loss (transparent)
if CSV_PATH_2 is None and CSV_PATH_3 is None:
    ax.plot(
        steps1,
        loss_1,
        color="#4C72B0",
        alpha=0.35,
        linewidth=1.2,
        label="Training Loss"
    )

# Smoothed loss
if CSV_PATH_2 is None and CSV_PATH_3 is None:
    label_1 = f"Smoothed Loss (EMA, α={EMA_ALPHA})"
else:
    label_1 = "Smoothed Loss M4"
ax.plot(
    steps1,
    ema_1,
    color="#DD8452",
    linewidth=2.2,
    label=label_1
)
if CSV_PATH_2 is not None:
    ax.plot(
        steps2,
        ema_2,
        color="#4C72B0",
        linewidth=2.2,
        label="Smoothed Loss M6"
    )
if CSV_PATH_3 is not None:
    ax.plot(
        steps3,
        ema_3,
        color="#009E73",
        linewidth=2.2,
        label="Smoothed Loss M8"
    )
# Log scale
ax.set_yscale("log")

min_1 = np.min(ema_1)
ax.axhline(min_1, color="#DD8452", linestyle=":", alpha=0.5)

if CSV_PATH_2 is not None:
    min_2 = np.min(ema_2)
    ax.axhline(min_2, color="#4C72B0", linestyle=":", alpha=0.5)

if CSV_PATH_3 is not None:
    min_3 = np.min(ema_3)
    ax.axhline(min_3, color="#009E73", linestyle=":", alpha=0.5)


def format_k(x, pos):
    if x >= 1000:
        return f"{x/1000:.0f}k"
    return f"{x:.0f}"


ax.xaxis.set_major_formatter(FuncFormatter(format_k))

# Labels
ax.set_xlabel("Training Step")
ax.set_ylabel("Loss")

# Grid
ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)

# Legend
ax.legend(frameon=False)

# Layout
fig.tight_layout()

# Save vector graphic
# plt.savefig(OUTPUT_FILE, bbox_inches="tight")
plt.show()
