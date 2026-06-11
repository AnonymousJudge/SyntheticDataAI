import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


# ---------------------------
# Configuration
# ---------------------------
CSV_PATH_1 = "./data_storage/real/loss_30k_05.csv"
CSV_PATH_2 = "./data_storage/augmented/loss_30k_05.csv"
CSV_PATH_3 = "./data_storage/synthetic/loss_30k_05.csv"
CSV_PATH_4 = "./data_storage/real_aug/loss_30k_05.csv"
CSV_PATH_5 = "./data_storage/real_synth/loss_30k_05.csv"
CSV_PATH_6 = "./data_storage/real_aug_synth/loss_30k_05.csv"

EMA_ALPHA = 0.005            # smoothing factor

# ---------------------------
# Load data
# ---------------------------
df_1 = pd.read_csv(CSV_PATH_1, header=None)
if CSV_PATH_2 is not None:
    df_2 = pd.read_csv(CSV_PATH_2, header=None)
if CSV_PATH_3 is not None:
    df_3 = pd.read_csv(CSV_PATH_3, header=None)
if CSV_PATH_4 is not None:
    df_4 = pd.read_csv(CSV_PATH_4, header=None)
if CSV_PATH_5 is not None:
    df_5 = pd.read_csv(CSV_PATH_5, header=None)
if CSV_PATH_6 is not None:
    df_6 = pd.read_csv(CSV_PATH_6, header=None)

loss_1 = df_1[0].to_numpy()
loss_1 = np.clip(loss_1, 1e-12, None)

if CSV_PATH_2 is not None:
    loss_2 = df_2[0].to_numpy()
    loss_2 = np.clip(loss_2, 1e-12, None)

if CSV_PATH_3 is not None:
    loss_3 = df_3[0].to_numpy()
    loss_3 = np.clip(loss_3, 1e-12, None)

if CSV_PATH_4 is not None:
    loss_4 = df_4[0].to_numpy()
    loss_4 = np.clip(loss_4, 1e-12, None)

if CSV_PATH_5 is not None:
    loss_5 = df_5[0].to_numpy()
    loss_5 = np.clip(loss_5, 1e-12, None)

if CSV_PATH_6 is not None:
    loss_6 = df_6[0].to_numpy()
    loss_6 = np.clip(loss_6, 1e-12, None)

steps1 = np.arange(len(loss_1))
if CSV_PATH_2 is not None:
    steps2 = np.arange(len(loss_2))
if CSV_PATH_3 is not None:
    steps3 = np.arange(len(loss_3))
if CSV_PATH_4 is not None:
    steps4 = np.arange(len(loss_4))
if CSV_PATH_5 is not None:
    steps5 = np.arange(len(loss_5))
if CSV_PATH_6 is not None:
    steps6 = np.arange(len(loss_6))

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

if CSV_PATH_4 is not None:
    ema_4 = np.zeros_like(loss_4)
    ema_4[0] = loss_4[0]

if CSV_PATH_5 is not None:
    ema_5 = np.zeros_like(loss_5)
    ema_5[0] = loss_5[0]

if CSV_PATH_6 is not None:
    ema_6 = np.zeros_like(loss_6)
    ema_6[0] = loss_6[0]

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

if CSV_PATH_4 is not None:
    for i in range(1, len(loss_4)):
        ema_4[i] = EMA_ALPHA * loss_4[i] + (1 - EMA_ALPHA) * ema_4[i - 1]

if CSV_PATH_5 is not None:
    for i in range(1, len(loss_5)):
        ema_5[i] = EMA_ALPHA * loss_5[i] + (1 - EMA_ALPHA) * ema_5[i - 1]

if CSV_PATH_6 is not None:
    for i in range(1, len(loss_6)):
        ema_6[i] = EMA_ALPHA * loss_6[i] + (1 - EMA_ALPHA) * ema_6[i - 1]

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
        alpha=0.35,
        linewidth=1.2,
        label="Training Loss"
    )

# Smoothed loss
if CSV_PATH_2 is None and CSV_PATH_3 is None:
    label_1 = f"Smoothed Loss (EMA, α={EMA_ALPHA})"
else:
    label_1 = "Loss real data"
ax.plot(
    steps1,
    loss_1,
    linewidth=2.2,
    label=label_1
)
if CSV_PATH_2 is not None:
    ax.plot(
        steps2,
        loss_2,
        linewidth=2.2,
        label="Loss augmented data"
    )
if CSV_PATH_3 is not None:
    ax.plot(
        steps3,
        loss_3,
        linewidth=2.2,
        label="Loss synthetic data"
    )
if CSV_PATH_4 is not None:
    ax.plot(
        steps4,
        loss_4,
        linewidth=2.2,
        label="Loss real, augmented data"
    )
if CSV_PATH_5 is not None:
    ax.plot(
        steps5,
        loss_5,
        linewidth=2.2,
        label="Loss real, synthetic data"
    )
if CSV_PATH_6 is not None:
    ax.plot(
        steps6,
        loss_6,
        linewidth=2.2,
        label="Loss real, augmented, synthetic data"
    )

ticks = [0.3, 0.2, 0.1]

min_1 = np.min(loss_1)
ax.axhline(min_1, linestyle=":", alpha=0.5)
ticks.append(min_1)


if CSV_PATH_2 is not None:
    min_2 = np.min(loss_2)
    ax.axhline(min_2, linestyle=":", alpha=0.5)
    ticks.append(min_2)

if CSV_PATH_3 is not None:
    min_3 = np.min(loss_3)
    ax.axhline(min_3, linestyle=":", alpha=0.5)
    ticks.append(min_3)

if CSV_PATH_4 is not None:
    min_4 = np.min(loss_4)
    ax.axhline(min_4, linestyle=":", alpha=0.5)
    ticks.append(min_4)

if CSV_PATH_5 is not None:
    min_5 = np.min(loss_5)
    ax.axhline(min_5, linestyle=":", alpha=0.5)
    ticks.append(min_5)

if CSV_PATH_6 is not None:
    min_6 = np.min(loss_6)
    ax.axhline(min_6, linestyle=":", alpha=0.5)
    ticks.append(min_6)

# Log scale
ax.set_yscale("log")

ax.set_yticks(sorted(ticks, reverse=True))

ax.yaxis.set_major_formatter(ScalarFormatter())


def format_k(x, pos):
    if x >= 1000:
        return f"{x/1000:.0f}k"
    return f"{x:.0f}"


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
