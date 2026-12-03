"""
labeling.py — Pelabelan kategori klaster K-Means.

Fungsi yang tersedia:
    beri_label_kategori(centroid_z, ambang_stok, ambang_pakai) -> dict[int, str]
"""

import pandas as pd

from .config import (
    AMBANG_STOK_DEFAULT,
    AMBANG_PAKAI_DEFAULT,
    LABEL_STOK_MENUMPUK,
    LABEL_PENGGUNAAN,
)


def beri_label_kategori(
    centroid_z: pd.DataFrame,
    ambang_stok: float = AMBANG_STOK_DEFAULT,
    ambang_pakai: float = AMBANG_PAKAI_DEFAULT,
) -> dict[int, str]:
    """Beri label kategori pada setiap klaster berdasarkan centroid z-score.

    Logika identik dengan notebook (dengan perbaikan: tidak crash bila klaster
    penggunaan > 3):

    1. Hitung ``skor_penggunaan = (Z_Total_Keluar + Z_Frekuensi_Transaksi) / 2``.
    2. Klaster dengan ``Z_Sisa_Stok_Terakhir > ambang_stok`` DAN
       ``skor_penggunaan < ambang_pakai`` → "Stok Menumpuk".
    3. Klaster sisanya diurutkan dari skor_penggunaan terendah ke tertinggi:
       - 1 klaster → ["Rendah"]
       - 2 klaster → ["Rendah", "Tinggi"]
       - 3 klaster → ["Rendah", "Sedang", "Tinggi"]
       - > 3 klaster → "Penggunaan Level 1 (Terendah)" … "Penggunaan Level N (Tertinggi)"

    Args:
        centroid_z: DataFrame centroid z-score dengan kolom
            ``[Cluster, Z_Total_Keluar, Z_Frekuensi_Transaksi, Z_Sisa_Stok_Terakhir]``.
        ambang_stok: Ambang batas Z_Sisa_Stok_Terakhir untuk "Stok Menumpuk".
        ambang_pakai: Ambang batas skor_penggunaan untuk "Stok Menumpuk".

    Returns:
        Dict ``{cluster_id: nama_kategori}``.
    """
    df = centroid_z.copy()

    df["skor_penggunaan"] = (
        df["Z_Total_Keluar"] + df["Z_Frekuensi_Transaksi"]
    ) / 2

    # Identifikasi klaster "Stok Menumpuk"
    mask_stok = (
        (df["Z_Sisa_Stok_Terakhir"] > ambang_stok)
        & (df["skor_penggunaan"] < ambang_pakai)
    )

    label_map: dict[int, str] = {}

    # Tandai klaster stok menumpuk
    for _, baris in df[mask_stok].iterrows():
        label_map[int(baris["Cluster"])] = LABEL_STOK_MENUMPUK

    # Klaster sisanya → urutkan berdasarkan skor_penggunaan
    df_sisa = df[~mask_stok].sort_values("skor_penggunaan").reset_index(drop=True)
    n_sisa = len(df_sisa)

    if n_sisa == 0:
        pass
    elif n_sisa <= len(LABEL_PENGGUNAAN):
        # Pilih label yang sesuai jumlah (dari urutan: Rendah, Sedang, Tinggi)
        if n_sisa == 1:
            label_pilih = ["Rendah"]
        elif n_sisa == 2:
            label_pilih = ["Rendah", "Tinggi"]
        else:
            label_pilih = LABEL_PENGGUNAAN[:n_sisa]
        for i, baris in df_sisa.iterrows():
            label_map[int(baris["Cluster"])] = label_pilih[i]
    else:
        # > 3 klaster penggunaan: beri nama level berurutan
        for i, baris in df_sisa.iterrows():
            if i == 0:
                nama = f"Penggunaan Level {i + 1} (Terendah)"
            elif i == n_sisa - 1:
                nama = f"Penggunaan Level {i + 1} (Tertinggi)"
            else:
                nama = f"Penggunaan Level {i + 1}"
            label_map[int(baris["Cluster"])] = nama

    return label_map
