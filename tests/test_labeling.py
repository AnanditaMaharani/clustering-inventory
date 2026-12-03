"""test_labeling.py — Unit test untuk modul labeling.py."""

import pytest
import pandas as pd
from inventory_clustering.labeling import beri_label_kategori
from inventory_clustering.config import LABEL_STOK_MENUMPUK


def _buat_centroid(data: list[dict]) -> pd.DataFrame:
    """Helper: buat DataFrame centroid_z dari list dict."""
    return pd.DataFrame(data)


def test_ac11_label_kategori(df_hasil_k4):
    """AC11: Kategori — Rendah 103, Sedang 13, Tinggi 3, Stok Menumpuk 2."""
    df_hasil, _, label_map = df_hasil_k4
    kategori_count = df_hasil["Kategori"].value_counts().to_dict()
    assert kategori_count.get("Rendah", 0) == 103, f"Rendah: {kategori_count.get('Rendah')}"
    assert kategori_count.get("Sedang", 0) == 13, f"Sedang: {kategori_count.get('Sedang')}"
    assert kategori_count.get("Tinggi", 0) == 3, f"Tinggi: {kategori_count.get('Tinggi')}"
    assert kategori_count.get(LABEL_STOK_MENUMPUK, 0) == 2, f"Stok Menumpuk: {kategori_count.get(LABEL_STOK_MENUMPUK)}"


def test_label_2_klaster():
    """2 klaster penggunaan → label Rendah dan Tinggi."""
    centroid_z = _buat_centroid([
        {"Cluster": 0, "Z_Total_Keluar": -0.5, "Z_Frekuensi_Transaksi": -0.5, "Z_Sisa_Stok_Terakhir": 0.0},
        {"Cluster": 1, "Z_Total_Keluar": 1.5, "Z_Frekuensi_Transaksi": 1.5, "Z_Sisa_Stok_Terakhir": 0.1},
    ])
    label_map = beri_label_kategori(centroid_z)
    kategori_values = set(label_map.values())
    assert "Rendah" in kategori_values
    assert "Tinggi" in kategori_values
    assert LABEL_STOK_MENUMPUK not in kategori_values


def test_label_5_klaster_tidak_crash():
    """5+ klaster penggunaan → tidak crash, beri nama Level."""
    centroid_z = _buat_centroid([
        {"Cluster": i, "Z_Total_Keluar": float(i), "Z_Frekuensi_Transaksi": float(i), "Z_Sisa_Stok_Terakhir": 0.0}
        for i in range(5)
    ])
    label_map = beri_label_kategori(centroid_z)
    assert len(label_map) == 5
    assert all("Level" in v or v == LABEL_STOK_MENUMPUK for v in label_map.values())


def test_label_tanpa_stok_menumpuk():
    """Bila tidak ada klaster stok menumpuk, semua diberi label penggunaan."""
    centroid_z = _buat_centroid([
        {"Cluster": 0, "Z_Total_Keluar": -0.5, "Z_Frekuensi_Transaksi": -0.5, "Z_Sisa_Stok_Terakhir": 0.0},
        {"Cluster": 1, "Z_Total_Keluar": 0.0, "Z_Frekuensi_Transaksi": 0.0, "Z_Sisa_Stok_Terakhir": 0.5},
        {"Cluster": 2, "Z_Total_Keluar": 1.0, "Z_Frekuensi_Transaksi": 1.0, "Z_Sisa_Stok_Terakhir": 0.3},
    ])
    label_map = beri_label_kategori(centroid_z)
    assert LABEL_STOK_MENUMPUK not in label_map.values()
    assert len(label_map) == 3


def test_label_stok_menumpuk_teridentifikasi():
    """Klaster dengan Z_Sisa_Stok > 2 dan skor_pakai < 0.5 → Stok Menumpuk."""
    centroid_z = _buat_centroid([
        {"Cluster": 0, "Z_Total_Keluar": -0.5, "Z_Frekuensi_Transaksi": -0.5, "Z_Sisa_Stok_Terakhir": 3.0},  # stok menumpuk
        {"Cluster": 1, "Z_Total_Keluar": 1.0, "Z_Frekuensi_Transaksi": 1.0, "Z_Sisa_Stok_Terakhir": 0.0},
    ])
    label_map = beri_label_kategori(centroid_z)
    assert label_map[0] == LABEL_STOK_MENUMPUK


def test_label_1_klaster_penggunaan():
    """1 klaster sisa → label Rendah."""
    centroid_z = _buat_centroid([
        {"Cluster": 0, "Z_Total_Keluar": -0.5, "Z_Frekuensi_Transaksi": -0.5, "Z_Sisa_Stok_Terakhir": 0.0},
    ])
    label_map = beri_label_kategori(centroid_z)
    assert label_map[0] == "Rendah"
