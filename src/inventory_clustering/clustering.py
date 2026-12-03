"""
clustering.py — K-Means final, profil klaster, centroid, dan PCA 2D.

Fungsi yang tersedia:
    jalankan_kmeans(df_scaled, k, random_state, n_init) -> KMeans
    profil_klaster(df_agregasi)                        -> pd.DataFrame
    tabel_centroid(model, scaler, df_agregasi)         -> tuple[DataFrame, DataFrame]
    pca_2d(df_scaled, random_state)                    -> tuple[np.ndarray, float]
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import (
    FITUR_Z,
    RANDOM_STATE_DEFAULT,
    N_INIT_DEFAULT,
)


def jalankan_kmeans(
    df_scaled: pd.DataFrame,
    k: int,
    random_state: int = RANDOM_STATE_DEFAULT,
    n_init: int = N_INIT_DEFAULT,
) -> KMeans:
    """Jalankan K-Means dengan parameter sesuai spesifikasi.

    Args:
        df_scaled: DataFrame berisi kolom z-score.
        k: Jumlah klaster.
        random_state: Random state, default 42.
        n_init: Jumlah inisialisasi, default 10.

    Returns:
        Objek ``KMeans`` yang sudah di-fit. Label klaster tersedia di
        ``model.labels_`` dan dapat ditambahkan ke DataFrame.
    """
    X = df_scaled[FITUR_Z].values
    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=n_init,
        random_state=random_state,
    )
    model.fit(X)
    return model


def profil_klaster(df_agregasi: pd.DataFrame) -> pd.DataFrame:
    """Hitung profil (ringkasan) per klaster.

    DataFrame ``df_agregasi`` harus memiliki kolom ``Cluster`` yang sudah
    ditambahkan sebelum memanggil fungsi ini.

    Args:
        df_agregasi: DataFrame agregasi per barang + kolom ``Cluster``.

    Returns:
        DataFrame profil klaster dengan kolom:
        ``Cluster, Jumlah_Barang, Rata2_Total_Keluar, Rata2_Frekuensi,
        Rata2_Sisa_Stok, Persentase``.
    """
    total = len(df_agregasi)
    profil = (
        df_agregasi.groupby("Cluster", as_index=False)
        .agg(
            Jumlah_Barang=("Nama Barang", "size"),
            Rata2_Total_Keluar=("Total_Keluar", "mean"),
            Rata2_Frekuensi=("Frekuensi_Transaksi", "mean"),
            Rata2_Sisa_Stok=("Sisa Stok", "mean"),
        )
        .sort_values("Cluster")
        .reset_index(drop=True)
    )
    profil["Persentase"] = (profil["Jumlah_Barang"] / total * 100).round(2)
    profil["Rata2_Total_Keluar"] = profil["Rata2_Total_Keluar"].round(2)
    profil["Rata2_Frekuensi"] = profil["Rata2_Frekuensi"].round(2)
    profil["Rata2_Sisa_Stok"] = profil["Rata2_Sisa_Stok"].round(2)
    return profil


def tabel_centroid(
    model: KMeans,
    scaler: StandardScaler,
    df_agregasi: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Buat dua tabel centroid: nilai z-score dan satuan asli.

    Args:
        model: Objek KMeans yang sudah di-fit.
        scaler: Objek StandardScaler yang sudah di-fit.
        df_agregasi: DataFrame agregasi per barang + kolom ``Cluster``.

    Returns:
        Tuple ``(centroid_z, centroid_asli)`` berisi DataFrame centroid
        dalam z-score dan satuan asli, masing-masing dengan kolom
        ``Cluster, Z_Total_Keluar, Z_Frekuensi_Transaksi, Z_Sisa_Stok_Terakhir,
        Jumlah_Barang``.
    """
    centers = model.cluster_centers_
    k = len(centers)

    # Centroid z-score
    centroid_z = pd.DataFrame(
        centers,
        columns=["Z_Total_Keluar", "Z_Frekuensi_Transaksi", "Z_Sisa_Stok_Terakhir"],
    )
    centroid_z.insert(0, "Cluster", range(k))

    # Tambahkan jumlah barang per klaster
    jumlah_per_klaster = (
        df_agregasi.groupby("Cluster")["Nama Barang"]
        .count()
        .reset_index()
        .rename(columns={"Nama Barang": "Jumlah_Barang"})
    )
    centroid_z = centroid_z.merge(jumlah_per_klaster, on="Cluster", how="left")

    # Round z-score
    for col in ["Z_Total_Keluar", "Z_Frekuensi_Transaksi", "Z_Sisa_Stok_Terakhir"]:
        centroid_z[col] = centroid_z[col].round(4)

    # Centroid satuan asli (inverse transform)
    centers_asli = scaler.inverse_transform(centers)
    centroid_asli = pd.DataFrame(
        centers_asli,
        columns=["Total_Keluar", "Frekuensi_Transaksi", "Sisa_Stok"],
    )
    centroid_asli.insert(0, "Cluster", range(k))
    centroid_asli = centroid_asli.merge(jumlah_per_klaster, on="Cluster", how="left")

    for col in ["Total_Keluar", "Frekuensi_Transaksi", "Sisa_Stok"]:
        centroid_asli[col] = centroid_asli[col].round(4)

    return centroid_z, centroid_asli


def pca_2d(
    df_scaled: pd.DataFrame,
    random_state: int = RANDOM_STATE_DEFAULT,
) -> tuple[np.ndarray, float]:
    """Reduksi dimensi ke 2 komponen PCA.

    Args:
        df_scaled: DataFrame berisi kolom z-score.
        random_state: Random state untuk PCA, default 42.

    Returns:
        Tuple ``(coords, variansi_pct)`` di mana:
        - ``coords``: array shape ``(n, 2)`` koordinat PCA.
        - ``variansi_pct``: persentase variansi yang dijelaskan 2 komponen (%).
    """
    X = df_scaled[FITUR_Z].values
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X)
    variansi_pct = float(pca.explained_variance_ratio_.sum() * 100)
    return coords, round(variansi_pct, 2)
