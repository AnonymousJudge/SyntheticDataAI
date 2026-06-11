import pandas as pd
import numpy as np
import sys
import matplotlib.pyplot as plt


def compute_spearman_corr(df):
    return df.corr(method="spearman")


def matrix_distance(m1, m2):
    diff = m1.values - m2.values
    return np.linalg.norm(np.nan_to_num(diff))


def plot_corr_matrix(matrix, title):
    plt.figure(figsize=(6,5))
    plt.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.show()


def main(files):

    corr_matrices = {}

    for f in files:
        df = pd.read_csv(f)
        corr = compute_spearman_corr(df)

        corr_matrices[f] = corr

        print("\nFile:", f)
        print("Correlation matrix shape:", corr.shape)

        plot_corr_matrix(corr,"")

    print("\nCorrelation Matrix Distances")

    file_list = list(files)

    for i in range(len(file_list)):
        for j in range(i+1, len(file_list)):

            f1 = file_list[i]
            f2 = file_list[j]

            dist = matrix_distance(corr_matrices[f1], corr_matrices[f2])

            print(f"{f1} vs {f2}: {dist:.4f}")


if __name__ == "__main__":

    if len(sys.argv) < 3:
        print("Usage: python correlation_structure_compare.py file1.csv file2.csv [file3.csv]")
        sys.exit(1)

    main(sys.argv[1:])