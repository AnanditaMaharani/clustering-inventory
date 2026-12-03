"""
cleaning.py — Fungsi cleaning dan pra-pemrosesan data inventori.

Fungsi yang tersedia:
    profil_kualitas_data(df)          -> dict
    konversi_tipe(df_raw, format_tanggal) -> tuple[pd.DataFrame, dict]
    hapus_duplikat_persis(df)         -> tuple[pd.DataFrame, int]
    pilih_kolom(df)                   -> pd.DataFrame
    rapikan_nama_barang(df)           -> pd.DataFrame
"""

from typing import Optional
import pandas as pd

from .config import FORMAT_TANGGAL_DEFAULT, KOLOM_WAJIB


def profil_kualitas_data(df: pd.DataFrame) -> dict:
    """Hitung profil kualitas data: nilai kosong, duplikat, dan tipe data.

    Args:
        df: DataFrame yang akan diperiksa.

    Returns:
        Dict berisi:
        - ``kosong``: Series jumlah NaN per kolom.
        - ``teks_kosong``: Series jumlah string kosong per kolom teks.
        - ``duplikat``: int jumlah baris duplikat.
        - ``dtypes``: Series tipe data per kolom.
    """
    kosong = df.isnull().sum()

    kolom_teks = df.select_dtypes(exclude="number").columns
    teks_kosong = (
        df[kolom_teks]
        .apply(lambda kolom: kolom.astype(str).str.strip().eq(""))
        .sum()
    )

    duplikat = int(df.duplicated().sum())
    dtypes = df.dtypes.astype(str)

    return {
        "kosong": kosong,
        "teks_kosong": teks_kosong,
        "duplikat": duplikat,
        "dtypes": dtypes,
    }


def konversi_tipe(
    df_raw: pd.DataFrame,
    format_tanggal: str = FORMAT_TANGGAL_DEFAULT,
) -> tuple[pd.DataFrame, dict]:
    """Konversi tipe data kolom Tanggal, Jumlah, dan Sisa Stok.

    Tidak mengubah ``df_raw`` — selalu bekerja pada salinan.

    Args:
        df_raw: DataFrame mentah (semua kolom bertipe string).
        format_tanggal: Format string tanggal, default ``"%m/%d/%Y"``.

    Returns:
        Tuple ``(df_clean, jumlah_gagal)`` di mana ``jumlah_gagal`` berisi
        jumlah nilai yang gagal dikonversi per kolom.
    """
    df = df_raw.copy()

    df["Tanggal"] = pd.to_datetime(df["Tanggal"], format=format_tanggal, errors="coerce")
    for kolom in ["Jumlah", "Sisa Stok"]:
        df[kolom] = pd.to_numeric(df[kolom], errors="coerce")

    jumlah_gagal = {
        "Tanggal": int(df["Tanggal"].isna().sum()),
        "Jumlah": int(df["Jumlah"].isna().sum()),
        "Sisa Stok": int(df["Sisa Stok"].isna().sum()),
    }

    return df, jumlah_gagal


def hapus_duplikat_persis(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Hapus baris yang seluruh kolomnya identik (duplikat persis).

    Args:
        df: DataFrame yang sudah dikonversi tipenya.

    Returns:
        Tuple ``(df_bersih, jumlah_dihapus)``.
    """
    jumlah_awal = len(df)
    df_bersih = df.drop_duplicates().reset_index(drop=True)
    jumlah_dihapus = jumlah_awal - len(df_bersih)
    return df_bersih, jumlah_dihapus


def pilih_kolom(df: pd.DataFrame) -> pd.DataFrame:
    """Pilih kolom yang diperlukan untuk analisis (Tahap 4 notebook).

    Kolom yang dipilih: Tanggal, Nama Barang, Jumlah, Sisa Stok.
    Baris dengan nilai NaT/NaN pada kolom analisis dibuang.

    Args:
        df: DataFrame setelah konversi tipe dan hapus duplikat.

    Returns:
        DataFrame hanya berisi kolom analisis, tanpa baris NaT/NaN.
    """
    df_selection = df[["Tanggal", "Nama Barang", "Jumlah", "Sisa Stok"]].copy()
    df_selection = df_selection.dropna(subset=["Tanggal", "Jumlah", "Sisa Stok"])
    df_selection = df_selection.reset_index(drop=True)
    return df_selection


def rapikan_nama_barang(df: pd.DataFrame) -> pd.DataFrame:
    """Normalisasi nama barang: strip, ganti tab & spasi ganda, ubah ke upper.

    Toggle opsional — jika diaktifkan, jumlah barang unik bisa berubah.

    Args:
        df: DataFrame yang mengandung kolom ``Nama Barang``.

    Returns:
        DataFrame baru dengan kolom ``Nama Barang`` yang sudah dirapikan.
    """
    import re
    df = df.copy()
    df["Nama Barang"] = (
        df["Nama Barang"]
        .str.strip()
        .apply(lambda x: re.sub(r"[\t ]+", " ", x))
        .str.upper()
    )
    return df


def periksa_nilai_negatif(df: pd.DataFrame) -> dict:
    """Hitung jumlah nilai negatif pada kolom Jumlah dan Sisa Stok.

    Args:
        df: DataFrame setelah konversi tipe.

    Returns:
        Dict berisi ``{"Jumlah": int, "Sisa Stok": int}``.
    """
    hasil = {}
    for kolom in ["Jumlah", "Sisa Stok"]:
        if kolom in df.columns:
            hasil[kolom] = int((df[kolom] < 0).sum())
        else:
            hasil[kolom] = 0
    return hasil


def kelompok_duplikat(df: pd.DataFrame) -> pd.DataFrame:
    """Kembalikan seluruh baris yang termasuk dalam kelompok duplikat.

    Args:
        df: DataFrame mentah.

    Returns:
        DataFrame baris-baris duplikat (termasuk baris asli), diurutkan.
    """
    mask = df.duplicated(keep=False)
    return df[mask].sort_values(by=list(df.columns)).reset_index(drop=True)
