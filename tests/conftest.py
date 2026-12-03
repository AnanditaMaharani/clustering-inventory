"""conftest.py — Fixture pytest bersama untuk seluruh modul test."""

import sys
from pathlib import Path
import pytest
import pandas as pd

# Tambahkan src/ ke sys.path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from inventory_clustering.config import DATA_SAMPLE_PATH


@pytest.fixture(scope="session")
def sample_bytes() -> bytes:
    """Baca file contoh sebagai bytes."""
    with open(DATA_SAMPLE_PATH, "rb") as f:
        return f.read()


@pytest.fixture(scope="session")
def df_raw(sample_bytes):
    """DataFrame mentah hasil parsing file contoh."""
    from inventory_clustering.loader import parse_raw_csv
    df, _ = parse_raw_csv(sample_bytes)
    return df


@pytest.fixture(scope="session")
def df_clean(df_raw):
    """DataFrame setelah konversi tipe dan hapus duplikat."""
    from inventory_clustering.cleaning import konversi_tipe, hapus_duplikat_persis
    df, _ = konversi_tipe(df_raw)
    df, _ = hapus_duplikat_persis(df)
    return df


@pytest.fixture(scope="session")
def df_selection(df_clean):
    """DataFrame setelah pilih kolom analisis."""
    from inventory_clustering.cleaning import pilih_kolom
    return pilih_kolom(df_clean)


@pytest.fixture(scope="session")
def df_agregasi(df_selection):
    """DataFrame hasil agregasi per barang."""
    from inventory_clustering.features import agregasi_per_barang
    return agregasi_per_barang(df_selection)


@pytest.fixture(scope="session")
def df_scaled_scaler(df_agregasi):
    """Tuple (df_scaled, scaler) hasil standardisasi."""
    from inventory_clustering.features import standardisasi
    return standardisasi(df_agregasi)


@pytest.fixture(scope="session")
def df_scaled(df_scaled_scaler):
    return df_scaled_scaler[0]


@pytest.fixture(scope="session")
def scaler(df_scaled_scaler):
    return df_scaled_scaler[1]


@pytest.fixture(scope="session")
def tabel_k(df_scaled):
    """Tabel evaluasi K."""
    from inventory_clustering.evaluation import evaluasi_k
    return evaluasi_k(df_scaled)


@pytest.fixture(scope="session")
def model_k4(df_scaled):
    """Model KMeans K=4."""
    from inventory_clustering.clustering import jalankan_kmeans
    return jalankan_kmeans(df_scaled, k=4)


@pytest.fixture(scope="session")
def df_hasil_k4(df_agregasi, model_k4, scaler, df_scaled):
    """DataFrame hasil klasterisasi K=4 + label."""
    from inventory_clustering.clustering import tabel_centroid
    from inventory_clustering.labeling import beri_label_kategori
    df = df_agregasi.copy()
    df["Cluster"] = model_k4.labels_
    centroid_z, _ = tabel_centroid(model_k4, scaler, df)
    label_map = beri_label_kategori(centroid_z)
    df["Kategori"] = df["Cluster"].map(label_map)
    return df, centroid_z, label_map
