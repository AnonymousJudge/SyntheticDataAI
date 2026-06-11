import pandas as pd
import numpy as np
import sys
import seaborn as sns
import matplotlib.pyplot as plt


def compute_global_stats(df):
    values = df.values.flatten()

    return {
        "min": np.min(values),
        "max": np.max(values),
        "mean": np.mean(values),
        "std": np.std(values),
        "q05": np.quantile(values, 0.05),
        "q25": np.quantile(values, 0.25),
        "median": np.quantile(values, 0.5),
        "q75": np.quantile(values, 0.75),
        "q95": np.quantile(values, 0.95)
    }


def compute_feature_stats(df):
    stats = pd.DataFrame({
        "min": df.min(),
        "max": df.max(),
        "mean": df.mean(),
        "std": df.std(),
        "q05": df.quantile(0.05),
        "q25": df.quantile(0.25),
        "median": df.quantile(0.5),
        "q75": df.quantile(0.75),
        "q95": df.quantile(0.95),
    })

    return stats


def plot_feature_heatmap(feature_diff, file1, file2):

    plt.figure(figsize=(12, 8))

    sns.heatmap(
        feature_diff,
        cmap="coolwarm",
        center=0,
        annot=False,
    )

    plt.title("Feature Statistics Difference")
    plt.xlabel("Statistics")
    plt.ylabel("Feature Index")

    plt.tight_layout()
    plt.savefig("feature_stats_difference_heatmap.png", dpi=300)
    plt.show()


def main(file1, file2):

    print("\n============================")
    print("Comparing:")
    print(file1)
    print(file2)
    print("============================")

    df1 = pd.read_csv(file1, header=None)
    df2 = pd.read_csv(file2, header=None)

    # ---- Global stats ----
    g1 = compute_global_stats(df1)
    g2 = compute_global_stats(df2)

    print("\nGlobal statistics difference (file1 - file2):")

    for k in g1.keys():
        diff = g1[k] - g2[k]
        print(f"{k:10s}: {g1[k]:.4f} {g2[k]:.4f} {diff:.4f}")

    # ---- Feature stats ----
    f1 = compute_feature_stats(df1)
    f2 = compute_feature_stats(df2)

    # Combine all stats into one table
    combined = pd.concat(
        {
            "file1": f1,
            "file2": f2,
            "diff (f1 - f2)": f1 - f2
        },
        axis=1
    )

    # print("\nFeature statistics (file1, file2, difference):")
    # print(combined)

    feature_diff = f1 - f2
    plot_feature_heatmap(feature_diff, file1, file2)
    # optional save
    # feature_diff.to_csv("feature_stats_difference.csv")


if __name__ == "__main__":

    if len(sys.argv) < 3:
        print("Usage: python compare_timeseries.py file1.csv file2.csv")
        sys.exit(1)

    main(sys.argv[1], sys.argv[2])
