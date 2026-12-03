"""test_loader.py — Unit test untuk modul loader.py."""

import pytest
from inventory_clustering.loader import parse_raw_csv


def test_ac1_ukuran_data(df_raw):
    """AC1: Hasil parsing 496 baris × 10 kolom, 0 baris bermasalah."""
    assert df_raw.shape == (496, 10), f"Ukuran tidak sesuai: {df_raw.shape}"


def test_ac1_tidak_ada_baris_bermasalah(sample_bytes):
    """AC1: Tidak ada baris yang gagal di-parse."""
    _, df_bermasalah = parse_raw_csv(sample_bytes)
    assert len(df_bermasalah) == 0, f"Terdapat {len(df_bermasalah)} baris bermasalah"


def test_nama_kolom(df_raw):
    """Header 10 kolom sesuai spesifikasi."""
    expected = [
        "No Barang Keluar", "Tanggal", "Pelanggan", "User",
        "Nama Barang", "Grup", "Lokasi", "Satuan", "Jumlah", "Sisa Stok",
    ]
    assert df_raw.columns.tolist() == expected


def test_semua_kolom_string(df_raw):
    """Semua kolom bertipe string (object) setelah parsing."""
    non_str = [c for c in df_raw.columns if str(df_raw[c].dtype) != "object"]
    assert non_str == [], f"Kolom bukan string: {non_str}"



def test_baris_kutip_luar():
    """Parse baris yang dibungkus kutip luar secara manual."""
    # Simulasi: satu baris dibungkus kutip ganda luar
    header = '"No Barang Keluar,Tanggal,Nama Barang"'
    row = '"KB001,01/01/2023,Barang A"'
    content = f"{header}\n{row}\n".encode("ISO-8859-1")
    df, masalah = parse_raw_csv(content)
    assert len(df) == 1
    assert len(masalah) == 0


def test_baris_kosong_dilewati():
    """Baris kosong tidak dimasukkan ke DataFrame."""
    header = '"No Barang Keluar,Tanggal,Nama Barang"'
    row = '"KB001,01/01/2023,Barang A"'
    content = f"{header}\n\n{row}\n".encode("ISO-8859-1")
    df, _ = parse_raw_csv(content)
    assert len(df) == 1


def test_kolom_tidak_cocok():
    """Baris dengan jumlah kolom tidak sesuai masuk baris_bermasalah."""
    header = '"A,B,C"'
    row_bad = '"X,Y"'  # hanya 2 field, bukan 3
    content = f"{header}\n{row_bad}\n".encode("ISO-8859-1")
    df, masalah = parse_raw_csv(content)
    assert len(df) == 0
    assert len(masalah) == 1


def test_encoding_utf8():
    """Parser bisa membaca file UTF-8 normal (CSV standar)."""
    header = "A,B,C"
    row = "1,2,3"
    content = f"{header}\n{row}\n".encode("utf-8")
    df, masalah = parse_raw_csv(content, encoding="utf-8")
    assert len(df) == 1
    assert len(masalah) == 0
