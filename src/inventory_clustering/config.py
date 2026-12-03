"""
config.py — Konstanta dan konfigurasi global aplikasi Inventory Clustering.
"""

from pathlib import Path

# ── Jalur ──────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_SAMPLE_PATH = ROOT_DIR / "data" / "sample" / "Barang_Keluar_RAW.csv"

# ── Kolom ──────────────────────────────────────────────────────────────────────
KOLOM_WAJIB = ["Tanggal", "Nama Barang", "Jumlah", "Sisa Stok"]
KOLOM_SEMUA = [
    "No Barang Keluar", "Tanggal", "Pelanggan", "User",
    "Nama Barang", "Grup", "Lokasi", "Satuan", "Jumlah", "Sisa Stok",
]

# ── Fitur klasterisasi ─────────────────────────────────────────────────────────
FITUR = ["Total_Keluar", "Frekuensi_Transaksi", "Sisa Stok"]
FITUR_Z = ["Z_Total_Keluar", "Z_Frekuensi_Transaksi", "Z_Sisa_Stok_Terakhir"]

# ── Format tanggal ─────────────────────────────────────────────────────────────
FORMAT_TANGGAL_DEFAULT = "%m/%d/%Y"
FORMAT_TANGGAL_ALTERNATIF = ["%d/%m/%Y", "%Y-%m-%d", "%m/%d/%Y"]

# ── Encoding CSV ───────────────────────────────────────────────────────────────
ENCODING_DEFAULT = "ISO-8859-1"
ENCODING_PILIHAN = ["ISO-8859-1", "utf-8", "utf-8-sig", "cp1252"]

# ── Parameter K-Means ──────────────────────────────────────────────────────────
K_DEFAULT = 4
K_MIN = 2
K_MAX_ABSOLUT = 9
RANDOM_STATE_DEFAULT = 42
N_INIT_DEFAULT = 10

# ── Parameter evaluasi K ───────────────────────────────────────────────────────
K_EVAL_MIN = 1
K_EVAL_MAX = 9

# ── Parameter pelabelan ────────────────────────────────────────────────────────
AMBANG_STOK_DEFAULT = 2.0
AMBANG_PAKAI_DEFAULT = 0.5

# ── Ekspor ─────────────────────────────────────────────────────────────────────
KOLOM_EKSPOR = [
    "Nama Barang", "Total_Keluar", "Frekuensi_Transaksi", "Sisa Stok",
    "Cluster", "Kategori",
]
NAMA_FILE_EKSPOR = "Hasil_Klasterisasi_Barang.csv"

# ── Warna klaster (Plotly) ─────────────────────────────────────────────────────
WARNA_KLASTER = [
    "#4F8EF7", "#FF6B6B", "#FFD93D", "#6BCB77",
    "#C77DFF", "#FF9A3C", "#00C9FF", "#FF6FD8", "#A8FF78",
]

# ── Nama kategori label ────────────────────────────────────────────────────────
LABEL_STOK_MENUMPUK = "Stok Menumpuk"
LABEL_PENGGUNAAN = ["Rendah", "Sedang", "Tinggi"]
