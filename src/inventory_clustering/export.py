"""
export.py — Fungsi ekspor hasil klasterisasi ke CSV dan Excel.

Fungsi yang tersedia:
    to_csv_bytes(df_hasil)                          -> bytes
    to_excel_bytes(df_hasil, profil, centroid_z, centroid_asli, tabel_k) -> bytes
"""

import io
import pandas as pd

from .config import KOLOM_EKSPOR


def to_csv_bytes(df_hasil: pd.DataFrame) -> bytes:
    """Konversi DataFrame hasil klasterisasi ke bytes CSV.

    Kolom yang diekspor: ``Nama Barang, Total_Keluar, Frekuensi_Transaksi,
    Sisa Stok, Cluster, Kategori``.

    Args:
        df_hasil: DataFrame hasil klasterisasi (harus mengandung kolom ekspor).

    Returns:
        Bytes konten CSV (UTF-8 with BOM agar Excel bisa buka langsung).
    """
    kolom_ada = [k for k in KOLOM_EKSPOR if k in df_hasil.columns]
    csv_bytes = df_hasil[kolom_ada].to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    return csv_bytes


def to_excel_bytes(
    df_hasil: pd.DataFrame,
    profil: pd.DataFrame,
    centroid_z: pd.DataFrame,
    centroid_asli: pd.DataFrame,
    tabel_k: pd.DataFrame,
) -> bytes:
    """Konversi hasil ke bytes Excel multi-sheet.

    Sheet yang dibuat:
    - ``Hasil``: data klasterisasi per barang.
    - ``Profil Klaster``: ringkasan per klaster.
    - ``Centroid Z-Score``: centroid dalam z-score.
    - ``Centroid Asli``: centroid dalam satuan asli.
    - ``Perbandingan K``: tabel evaluasi K.

    Args:
        df_hasil: DataFrame hasil klasterisasi.
        profil: DataFrame profil klaster.
        centroid_z: DataFrame centroid z-score.
        centroid_asli: DataFrame centroid satuan asli.
        tabel_k: DataFrame tabel evaluasi K.

    Returns:
        Bytes konten Excel (.xlsx).
    """
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        kolom_ada = [k for k in KOLOM_EKSPOR if k in df_hasil.columns]
        df_hasil[kolom_ada].to_excel(writer, sheet_name="Hasil", index=False)
        profil.to_excel(writer, sheet_name="Profil Klaster", index=False)
        centroid_z.to_excel(writer, sheet_name="Centroid Z-Score", index=False)
        centroid_asli.to_excel(writer, sheet_name="Centroid Asli", index=False)
        tabel_k.to_excel(writer, sheet_name="Perbandingan K", index=False)
    buffer.seek(0)
    return buffer.read()
