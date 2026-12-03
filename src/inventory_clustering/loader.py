"""
loader.py — Parsing file CSV berformat khusus (baris dibungkus kutip luar).

Fungsi utama:
    parse_raw_csv(file_bytes, encoding, perbaikan_pola)
        -> tuple[pd.DataFrame, pd.DataFrame]
"""

import csv
import io
from typing import Optional

import pandas as pd

from .config import KOLOM_SEMUA


def parse_raw_csv(
    file_bytes: bytes,
    encoding: str = "ISO-8859-1",
    perbaikan_pola: Optional[dict[str, str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parsing file CSV inventori yang setiap barisnya dibungkus kutip luar.

    Args:
        file_bytes: Isi file dalam bentuk bytes.
        encoding: Encoding file, default ``ISO-8859-1``.
        perbaikan_pola: Dict {pola_lama: pola_baru} untuk perbaikan baris
            dengan jumlah kolom tidak sesuai. Default menggunakan pola bawaan.

    Returns:
        Tuple ``(df_raw, df_bermasalah)`` di mana:
        - ``df_raw``: DataFrame seluruh baris yang berhasil di-parse.
        - ``df_bermasalah``: DataFrame baris yang gagal parse (kolumnya:
          ``Nomor_Baris_File``, ``Jumlah_Kolom_Terbaca``, ``Isi_Baris``).
    """
    if perbaikan_pola is None:
        perbaikan_pola = {"´,´, X": "´ X"}

    # Decode bytes → teks
    text = file_bytes.decode(encoding, errors="replace")
    raw_lines = text.splitlines()

    if not raw_lines:
        return pd.DataFrame(columns=KOLOM_SEMUA), pd.DataFrame()

    # ── Baca header ────────────────────────────────────────────────────────────
    header_line = raw_lines[0].rstrip("\r\n")
    try:
        header_outer = next(csv.reader([header_line]))
        # Filter field non-kosong
        header_nonempty = [v for v in header_outer if v != ""]

        # Mode kutip luar: seluruh konten ada dalam satu field (setelah filter empty)
        # Format: "col1,col2,...colN",, → outer parse → ['col1,...colN', '', '']
        # Filter non-empty → 1 elemen yang berisi semua kolom dipisah koma
        if len(header_nonempty) == 1:
            # Coba parse inner — jika menghasilkan lebih dari 1 kolom, ini mode kutip luar
            inner_candidate = next(csv.reader([header_nonempty[0].strip()]))
            if len(inner_candidate) > 1:
                header = inner_candidate
                mode_kutip_luar = True
            else:
                header = header_outer
                mode_kutip_luar = False
        else:
            # CSV normal: header sudah terparsing jadi banyak field
            header = header_outer
            mode_kutip_luar = False
    except StopIteration:
        return pd.DataFrame(columns=KOLOM_SEMUA), pd.DataFrame()

    data_mentah: list[list[str]] = []
    baris_bermasalah: list[dict] = []

    # ── Proses setiap baris data ───────────────────────────────────────────────
    for nomor_baris, raw_line in enumerate(raw_lines[1:], start=2):
        raw_line = raw_line.rstrip("\r\n")
        if not raw_line.strip():
            continue

        if mode_kutip_luar:
            fields = _parse_baris_kutip_luar(
                raw_line, header, nomor_baris, perbaikan_pola, baris_bermasalah
            )
        else:
            fields = _parse_baris_normal(
                raw_line, header, nomor_baris, baris_bermasalah
            )

        if fields is not None:
            data_mentah.append(fields)

    # ── Bentuk DataFrame ───────────────────────────────────────────────────────
    df_raw = pd.DataFrame(data_mentah, columns=header)
    # Pastikan semua kolom bertipe string
    df_raw = df_raw.astype(str)

    df_bermasalah = (
        pd.DataFrame(baris_bermasalah)
        if baris_bermasalah
        else pd.DataFrame(columns=["Nomor_Baris_File", "Jumlah_Kolom_Terbaca", "Isi_Baris"])
    )

    return df_raw, df_bermasalah


def _parse_baris_kutip_luar(
    raw_line: str,
    header: list[str],
    nomor_baris: int,
    perbaikan_pola: dict[str, str],
    baris_bermasalah: list[dict],
) -> Optional[list[str]]:
    """Parse satu baris yang dibungkus kutip luar."""
    try:
        outer_fields = next(csv.reader([raw_line]))
    except Exception:
        baris_bermasalah.append({
            "Nomor_Baris_File": nomor_baris,
            "Jumlah_Kolom_Terbaca": 0,
            "Isi_Baris": raw_line,
        })
        return None

    bagian = [v for v in outer_fields if v != ""]
    line = ",".join(bagian)

    try:
        fields = next(csv.reader([line]))
    except Exception:
        baris_bermasalah.append({
            "Nomor_Baris_File": nomor_baris,
            "Jumlah_Kolom_Terbaca": 0,
            "Isi_Baris": line,
        })
        return None

    # Terapkan perbaikan pola jika jumlah kolom tidak sesuai
    if len(fields) != len(header):
        for pola_lama, pola_baru in perbaikan_pola.items():
            line = line.replace(pola_lama, pola_baru)
        try:
            fields = next(csv.reader([line]))
        except Exception:
            pass

    if len(fields) == len(header):
        return fields

    baris_bermasalah.append({
        "Nomor_Baris_File": nomor_baris,
        "Jumlah_Kolom_Terbaca": len(fields),
        "Isi_Baris": line,
    })
    return None


def _parse_baris_normal(
    raw_line: str,
    header: list[str],
    nomor_baris: int,
    baris_bermasalah: list[dict],
) -> Optional[list[str]]:
    """Parse satu baris CSV standar (tanpa kutip luar)."""
    try:
        fields = next(csv.reader([raw_line]))
    except Exception:
        baris_bermasalah.append({
            "Nomor_Baris_File": nomor_baris,
            "Jumlah_Kolom_Terbaca": 0,
            "Isi_Baris": raw_line,
        })
        return None

    if len(fields) == len(header):
        return fields

    baris_bermasalah.append({
        "Nomor_Baris_File": nomor_baris,
        "Jumlah_Kolom_Terbaca": len(fields),
        "Isi_Baris": raw_line,
    })
    return None
