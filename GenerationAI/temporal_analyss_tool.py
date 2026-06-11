import pandas as pd
import numpy as np
import sys
from statsmodels.tsa.stattools import acf
import matplotlib.pyplot as plt


def compute_feature_acf(df, max_lag=20):

    acf_values = []

    for col in df.columns:
        series = pd.to_numeric(df[col], errors='coerce').dropna().values

        if len(series) < 2:
            acf_col = np.zeros(max_lag + 1)
        elif np.var(series) == 0:
            # constant series (like all zeros)
            acf_col = np.zeros(max_lag + 1)
            acf_col[0] = 1.0
        else:
            acf_col = acf(series, nlags=max_lag, fft=True)

        acf_values.append(acf_col)

    return np.array(acf_values)


def lag_structure_distance(acf1, acf2):
    return np.linalg.norm(acf1 - acf2)


def main(files, max_lag=20):

    datasets = {}
    acfs = {}

    for f in files:
        df = pd.read_csv(f)
        datasets[f] = df

        acf_matrix = compute_feature_acf(df, max_lag)
        acfs[f] = acf_matrix

        mean_acf = acf_matrix.mean(axis=0)

        print("\nFile:", f)
        print("Mean ACF:", mean_acf)

        plt.plot(mean_acf, label=str(f).split("\\")[-1].split(".")[0])

    plt.title("Mean ACF Comparison")
    plt.xlabel("Lag")
    plt.ylabel("Autocorrelation")
    plt.legend()
    plt.show()

    print("\nLag Structure Distances")

    file_list = list(files)

    for i in range(len(file_list)):
        for j in range(i + 1, len(file_list)):

            f1 = file_list[i]
            f2 = file_list[j]

            dist = lag_structure_distance(acfs[f1], acfs[f2])

            print(f"{str(f1).split("\\")[-1].split(".")[0]} vs {str(f2).split("\\")[-1].split(".")[0]}: {dist:.4f}")


if __name__ == "__main__":

    if len(sys.argv) < 3:
        print("Usage: python temporal_structure_compare.py file1.csv file2.csv [file3.csv]")
        sys.exit(1)

    main(sys.argv[1:])
