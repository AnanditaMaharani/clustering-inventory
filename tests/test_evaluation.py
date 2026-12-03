"""test_evaluation.py — Unit test untuk modul evaluation.py."""

import pytest
import numpy as np
from inventory_clustering.evaluation import evaluasi_k, usulan_k


def test_ac6_wcss(tabel_k):
    """AC6: Nilai WCSS untuk K=1 sampai K=4 sesuai nilai acuan."""
    tol = 1e-3
    expected = {1: 363.0000, 2: 209.2185, 3: 122.1983, 4: 77.1506}
    for k, val_exp in expected.items():
        baris = tabel_k[tabel_k["K"] == k]
        assert len(baris) > 0, f"K={k} tidak ada di tabel"
        wcss = baris["WCSS"].values[0]
        assert abs(wcss - val_exp) < tol, f"WCSS K={k}: {wcss:.4f}, diharapkan {val_exp}"


def test_ac7_silhouette(tabel_k):
    """AC7: Silhouette K=2, 3, 4 sesuai nilai acuan."""
    tol = 1e-3
    expected = {2: 0.8237, 3: 0.8276, 4: 0.6481}
    for k, val_exp in expected.items():
        baris = tabel_k[tabel_k["K"] == k]
        sil = baris["Silhouette"].values[0]
        assert abs(sil - val_exp) < tol, f"Silhouette K={k}: {sil:.4f}, diharapkan {val_exp}"


def test_ac8_davies_bouldin(tabel_k):
    """AC8: Davies-Bouldin K=2, 3, 4 sesuai nilai acuan."""
    tol = 1e-3
    expected = {2: 0.4368, 3: 0.3866, 4: 0.6216}
    for k, val_exp in expected.items():
        baris = tabel_k[tabel_k["K"] == k]
        db = baris["Davies_Bouldin"].values[0]
        assert abs(db - val_exp) < tol, f"Davies-Bouldin K={k}: {db:.4f}, diharapkan {val_exp}"


def test_ac9_usulan_k(tabel_k):
    """AC9: Usulan K Elbow=4, Silhouette=3."""
    k_elbow, k_sil = usulan_k(tabel_k)
    assert k_elbow == 4, f"K Elbow: {k_elbow}, diharapkan 4"
    assert k_sil == 3, f"K Silhouette: {k_sil}, diharapkan 3"


def test_kolom_tabel_k(tabel_k):
    """Tabel evaluasi memiliki semua kolom yang diperlukan."""
    expected_cols = {"K", "WCSS", "Silhouette", "Davies_Bouldin", "Ukuran_Klaster", "Penurunan_WCSS_pct"}
    assert expected_cols.issubset(set(tabel_k.columns))


def test_usulan_k_kurva_sintetis():
    """Test usulan_k dengan kurva WCSS sintetis yang diketahui elbow-nya."""
    import pandas as pd
    # Kurva WCSS yang jelas elbow-nya di K=3
    data = pd.DataFrame({
        "K": [1, 2, 3, 4, 5],
        "WCSS": [100, 60, 30, 28, 27],
        "Silhouette": [float("nan"), 0.5, 0.7, 0.65, 0.6],
    })
    k_elbow, k_sil = usulan_k(data)
    assert k_elbow == 3
    assert k_sil == 3


def test_k1_tidak_ada_silhouette(df_scaled):
    """K=1 tidak memiliki nilai Silhouette dan Davies-Bouldin."""
    tabel = evaluasi_k(df_scaled, k_max=3)
    baris_k1 = tabel[tabel["K"] == 1]
    assert len(baris_k1) == 1
    assert np.isnan(baris_k1["Silhouette"].values[0])
    assert np.isnan(baris_k1["Davies_Bouldin"].values[0])
