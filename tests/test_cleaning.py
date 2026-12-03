"""test_cleaning.py — Unit test untuk modul cleaning.py."""

import pytest
import pandas as pd
from inventory_clustering.cleaning import (
    konversi_tipe,
    hapus_duplikat_persis,
    pilih_kolom,
    periksa_nilai_negatif,
)


def test_ac2_gagal_konversi_nol(df_raw):
    """AC2: Tidak ada nilai yang gagal dikonversi."""
    _, jumlah_gagal = konversi_tipe(df_raw)
    assert jumlah_gagal["Tanggal"] == 0
    assert jumlah_gagal["Jumlah"] == 0
    assert jumlah_gagal["Sisa Stok"] == 0


def test_ac3_duplikat_dihapus(df_raw):
    """AC3: 4 duplikat ditemukan dan dihapus → 492 baris tersisa."""
    df_konv, _ = konversi_tipe(df_raw)
    df_bersih, n_hapus = hapus_duplikat_persis(df_konv)
    assert n_hapus == 4, f"Duplikat dihapus: {n_hapus}, diharapkan 4"
    assert len(df_bersih) == 492, f"Baris tersisa: {len(df_bersih)}, diharapkan 492"


def test_tipe_tanggal_benar(df_clean):
    """Kolom Tanggal bertipe datetime setelah konversi."""
    import pandas as pd
    assert pd.api.types.is_datetime64_any_dtype(df_clean["Tanggal"])


def test_tipe_numerik_benar(df_clean):
    """Kolom Jumlah dan Sisa Stok bertipe numerik."""
    assert pd.api.types.is_numeric_dtype(df_clean["Jumlah"])
    assert pd.api.types.is_numeric_dtype(df_clean["Sisa Stok"])


def test_tidak_ada_duplikat_tersisa(df_clean):
    """Tidak ada duplikat setelah proses cleaning."""
    assert df_clean.duplicated().sum() == 0


def test_pilih_kolom_benar(df_clean):
    """pilih_kolom hanya mengembalikan 4 kolom yang diperlukan."""
    df_sel = pilih_kolom(df_clean)
    assert set(df_sel.columns) == {"Tanggal", "Nama Barang", "Jumlah", "Sisa Stok"}


def test_tidak_ada_nilai_negatif(df_clean):
    """Tidak ada nilai negatif pada data contoh."""
    negatif = periksa_nilai_negatif(df_clean)
    assert negatif["Jumlah"] == 0
    assert negatif["Sisa Stok"] == 0


def test_df_raw_tidak_dimodifikasi(df_raw):
    """Fungsi cleaning tidak mengubah df_raw asli."""
    kolom_awal = df_raw.columns.tolist()
    dtype_awal = df_raw.dtypes.to_dict()
    konversi_tipe(df_raw)  # pastikan tidak mengubah df_raw
    assert df_raw.columns.tolist() == kolom_awal
    for col, dtype in dtype_awal.items():
        assert df_raw[col].dtype == dtype, f"Kolom {col} berubah dtype"
