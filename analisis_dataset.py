
import pandas as pd

df = pd.read_excel("datasets/dataset_gabungan.xlsx")

print("=== JUMLAH DATA PER WILAYAH ===")
print(df.groupby("region").size().sort_values(ascending=False))

print("\n=== STATUS LABEL PER WILAYAH ===")
tabel = pd.crosstab(
    df["region"],
    df["sentiment"]
)

print(tabel)

print("\n=== JUMLAH KOMENTAR BELUM DILABELI ===")
print(
    df[df["sentiment"] == "belum_dilabeli"]
    .groupby("region")
    .size()
    .sort_values(ascending=False)
)

print("\n=== JUMLAH KOMENTAR PER STATUS ===")
print(df["sentiment"].value_counts())
