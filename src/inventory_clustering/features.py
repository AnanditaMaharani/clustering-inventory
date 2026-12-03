"""
features.py — Agregasi per barang dan standardisasi fitur.

Fungsi yang tersedia:
    agregasi_per_barang(df_selection)       -> pd.DataFrame
    standardisasi(df_agregasi)              -> tuple[pd.DataFrame, StandardScaler]
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import FITUR, FITUR_Z


def agregasi_per_barang(df_selection: pd.DataFrame) -> pd.DataFrame:
    """Agregasi transaksi barang keluar per nama barang.

    Logika identik dengan notebook Tahap 5:
    - ``Total_Keluar``: jumlah total unit keluar.
    - ``Frekuensi_Transaksi``: jumlah baris transaksi.
    - ``Sisa Stok``: nilai sisa stok pada **transaksi terakhir** (urut tanggal
      lalu urutan asli baris, stable sort).

    Args:
        df_selection: DataFrame dengan kolom
            ``[Tanggal, Nama Barang, Jumlah, Sisa Stok]``.

    Returns:
        DataFrame agregasi per ``Nama Barang``.
    """
    df_selection = df_selection.copy()
    df_selection["Urutan_Asli"] = df_selection.index
    df_urut = df_selection.sort_values(
        ["Tanggal", "Urutan_Asli"], kind="stable"
    )

    df_agregasi = (
        df_urut.groupby("Nama Barang", as_index=False)
        .agg(
            Total_Keluar=("Jumlah", "sum"),
            Frekuensi_Transaksi=("Nama Barang", "size"),
            **{"Sisa Stok": ("Sisa Stok", "last")},
        )
    )

    # Pastikan tipe integer untuk kolom yang seharusnya integer
    df_agregasi["Total_Keluar"] = df_agregasi["Total_Keluar"].astype(int)
    df_agregasi["Frekuensi_Transaksi"] = df_agregasi["Frekuensi_Transaksi"].astype(int)
    df_agregasi["Sisa Stok"] = df_agregasi["Sisa Stok"].astype(int)

    return df_agregasi.reset_index(drop=True)


def standardisasi(
    df_agregasi: pd.DataFrame,
) -> tuple[pd.DataFrame, StandardScaler]:
    """Standardisasi fitur menggunakan StandardScaler (ddof=0, populasi).

    Fitur yang distandardisasi: ``Total_Keluar``, ``Frekuensi_Transaksi``,
    ``Sisa Stok``. Hasil z-score disimpan dalam kolom ``Z_Total_Keluar``,
    ``Z_Frekuensi_Transaksi``, ``Z_Sisa_Stok_Terakhir``.

    Args:
        df_agregasi: DataFrame hasil :func:`agregasi_per_barang`.

    Returns:
        Tuple ``(df_scaled, scaler)`` di mana ``df_scaled`` adalah DataFrame
        dengan kolom z-score ditambahkan, dan ``scaler`` adalah objek
        ``StandardScaler`` yang sudah di-fit.
    """
    scaler = StandardScaler()

    # Pilih hanya fitur yang akan distandardisasi
    X = df_agregasi[FITUR].values.astype(float)

    # Tangani fitur dengan variansi nol
    X_scaled = scaler.fit_transform(X)

    # Ganti NaN akibat variansi nol dengan 0
    X_scaled = np.nan_to_num(X_scaled, nan=0.0)

    df_scaled = df_agregasi.copy()
    for i, nama_z in enumerate(FITUR_Z):
        df_scaled[nama_z] = X_scaled[:, i]

    return df_scaled, scaler


def statistik_sebelum(df_agregasi: pd.DataFrame) -> pd.DataFrame:
    """Hitung statistik deskriptif fitur sebelum standardisasi.

    Args:
        df_agregasi: DataFrame hasil agregasi.

    Returns:
        DataFrame statistik (mean, std, min, max).
    """
    return df_agregasi[FITUR].describe().round(4)


def statistik_sesudah(df_scaled: pd.DataFrame) -> pd.DataFrame:
    """Hitung statistik deskriptif fitur setelah standardisasi.

    Args:
        df_scaled: DataFrame setelah standardisasi.

    Returns:
        DataFrame statistik z-score (mean ≈ 0, std ≈ 1).
    """
    return df_scaled[FITUR_Z].describe().round(4)
