"""test_clustering.py — Unit test untuk modul clustering.py."""

import pytest
import numpy as np


def test_ac10_ukuran_klaster(df_hasil_k4):
    """AC10: Ukuran klaster K=4 adalah [103, 13, 3, 2] (diurutkan besar ke kecil)."""
    df_hasil, _, _ = df_hasil_k4
    ukuran = sorted(df_hasil["Cluster"].value_counts().tolist(), reverse=True)
    expected = sorted([103, 13, 3, 2], reverse=True)
    assert ukuran == expected, f"Ukuran klaster: {ukuran}, diharapkan {expected}"


def test_ac12_variansi_pca(df_scaled):
    """AC12: Variansi PCA 2 komponen = 96.27%."""
    from inventory_clustering.clustering import pca_2d
    _, variansi_pct = pca_2d(df_scaled)
    assert abs(variansi_pct - 96.27) < 0.1, f"Variansi PCA: {variansi_pct:.2f}%"


def test_jumlah_label_sama_dengan_klaster(df_hasil_k4):
    """Semua baris memiliki label Cluster yang valid."""
    df_hasil, _, _ = df_hasil_k4
    assert df_hasil["Cluster"].isna().sum() == 0
    assert df_hasil["Cluster"].nunique() == 4


def test_profil_klaster_persentase(df_hasil_k4):
    """Total persentase profil klaster = 100%."""
    from inventory_clustering.clustering import profil_klaster
    df_hasil, _, _ = df_hasil_k4
    profil = profil_klaster(df_hasil)
    total_pct = profil["Persentase"].sum()
    assert abs(total_pct - 100.0) < 0.1, f"Total persentase: {total_pct}"


def test_centroid_jumlah_barang(df_hasil_k4, scaler, model_k4):
    """Centroid memiliki kolom Jumlah_Barang yang benar."""
    from inventory_clustering.clustering import tabel_centroid
    df_hasil, _, _ = df_hasil_k4
    centroid_z, centroid_asli = tabel_centroid(model_k4, scaler, df_hasil)
    assert "Jumlah_Barang" in centroid_z.columns
    assert centroid_z["Jumlah_Barang"].sum() == 121


def test_pca_bentuk_array(df_scaled):
    """Output PCA memiliki bentuk (n_barang, 2)."""
    from inventory_clustering.clustering import pca_2d
    coords, _ = pca_2d(df_scaled)
    assert coords.shape == (len(df_scaled), 2)
