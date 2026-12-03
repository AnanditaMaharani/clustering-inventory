"""test_features.py — Unit test untuk modul features.py."""

import pytest
import numpy as np
import pandas as pd


def test_ac4_jumlah_barang_unik(df_agregasi):
    """AC4: Jumlah barang unik setelah agregasi = 121."""
    assert len(df_agregasi) == 121, f"Jumlah barang: {len(df_agregasi)}, diharapkan 121"


def test_ac5_rata_rata_std(df_agregasi):
    """AC5: Rata-rata dan std sesuai nilai acuan notebook."""
    tol = 1e-3

    mean_keluar = df_agregasi["Total_Keluar"].mean()
    std_keluar = df_agregasi["Total_Keluar"].std(ddof=0)
    assert abs(mean_keluar - 11.6033) < tol, f"Mean Total_Keluar: {mean_keluar}"
    assert abs(std_keluar - 21.5972) < tol, f"Std Total_Keluar: {std_keluar}"

    mean_freq = df_agregasi["Frekuensi_Transaksi"].mean()
    std_freq = df_agregasi["Frekuensi_Transaksi"].std(ddof=0)
    assert abs(mean_freq - 4.0661) < tol, f"Mean Frekuensi: {mean_freq}"
    assert abs(std_freq - 7.2371) < tol, f"Std Frekuensi: {std_freq}"

    mean_stok = df_agregasi["Sisa Stok"].mean()
    std_stok = df_agregasi["Sisa Stok"].std(ddof=0)
    assert abs(mean_stok - 8.6198) < tol, f"Mean Sisa Stok: {mean_stok}"
    assert abs(std_stok - 23.7042) < tol, f"Std Sisa Stok: {std_stok}"


def test_kolom_agregasi(df_agregasi):
    """Kolom agregasi sesuai spesifikasi."""
    expected = {"Nama Barang", "Total_Keluar", "Frekuensi_Transaksi", "Sisa Stok"}
    assert expected.issubset(set(df_agregasi.columns))


def test_z_score_mean_nol(df_scaled):
    """Mean z-score ≈ 0 untuk setiap fitur."""
    from inventory_clustering.config import FITUR_Z
    for col in FITUR_Z:
        mean_z = df_scaled[col].mean()
        assert abs(mean_z) < 1e-10, f"Mean z-score {col}: {mean_z}"


def test_z_score_std_satu(df_scaled):
    """Std z-score ≈ 1 (populasi) untuk setiap fitur."""
    from inventory_clustering.config import FITUR_Z
    for col in FITUR_Z:
        std_z = df_scaled[col].std(ddof=0)
        assert abs(std_z - 1.0) < 1e-10, f"Std z-score {col}: {std_z}"


def test_sisa_stok_adalah_terakhir(df_selection, df_agregasi):
    """Sisa Stok pada agregasi adalah nilai transaksi terakhir per barang."""
    # Pilih satu barang yang muncul beberapa kali
    barang_multi = (
        df_selection.groupby("Nama Barang")["Nama Barang"]
        .count()
        .where(lambda x: x > 1)
        .dropna()
    )
    if len(barang_multi) == 0:
        pytest.skip("Tidak ada barang dengan lebih dari 1 transaksi")

    nama = barang_multi.index[0]
    # Simulasi logika agregasi: tambahkan Urutan_Asli lalu sort stable
    transaksi = df_selection[df_selection["Nama Barang"] == nama].copy()
    transaksi["_urut"] = range(len(transaksi))
    transaksi = transaksi.sort_values(["Tanggal", "_urut"], kind="stable")
    stok_terakhir_expected = int(transaksi["Sisa Stok"].iloc[-1])

    stok_agregasi = int(df_agregasi.loc[
        df_agregasi["Nama Barang"] == nama, "Sisa Stok"
    ].values[0])
    assert stok_agregasi == stok_terakhir_expected, (
        f"Sisa Stok '{nama}': agregasi={stok_agregasi}, expected={stok_terakhir_expected}"
    )
