# Inventory Clustering App

Aplikasi Streamlit interaktif untuk mengelompokkan barang gudang berdasarkan pola pengeluaran menggunakan **K-Means Clustering**.

## Fitur Utama

- **Upload CSV** atau gunakan data contoh (`Barang_Keluar_RAW.csv`)
- **Parsing cerdas** untuk format CSV yang dibungkus kutip luar
- **Cleaning otomatis**: deteksi duplikat, konversi tipe, nilai negatif
- **Agregasi per barang**: Total Keluar, Frekuensi Transaksi, Sisa Stok terakhir
- **Standardisasi Z-Score** (StandardScaler, ddof=0)
- **Pemilihan K** interaktif: grafik Elbow, Silhouette, Davies-Bouldin
- **K-Means K=4** (default) dengan label kategori: Rendah / Sedang / Tinggi / Stok Menumpuk
- **Visualisasi PCA 2D** (variansi 96.27%), scatter 3D, bar chart distribusi
- **Edit label manual** via `st.data_editor`
- **Ekspor** ke CSV dan Excel multi-sheet

## Instalasi

```bash
# Clone atau buka folder proyek
cd inventory-clustering-app

# Install dependensi
pip install -r requirements.txt

# Jalankan aplikasi
streamlit run app.py
```

## Struktur Folder

```
inventory-clustering-app/
├── app.py                      # Entry point Streamlit
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml             # Tema gelap & upload config
├── data/
│   └── sample/
│       └── Barang_Keluar_RAW.csv
├── src/
│   └── inventory_clustering/
│       ├── __init__.py
│       ├── config.py           # Konstanta global
│       ├── loader.py           # Parser CSV kustom
│       ├── cleaning.py         # Cleaning & preprocessing
│       ├── features.py         # Agregasi & standardisasi
│       ├── evaluation.py       # Evaluasi K (Elbow, Silhouette, DB)
│       ├── clustering.py       # K-Means, profil, centroid, PCA
│       ├── labeling.py         # Pelabelan kategori
│       ├── charts.py           # Grafik Plotly
│       └── export.py           # Ekspor CSV & Excel
└── tests/
    ├── conftest.py
    ├── test_loader.py
    ├── test_cleaning.py
    ├── test_features.py
    ├── test_evaluation.py
    ├── test_clustering.py
    └── test_labeling.py
```

## Format CSV Input

File CSV harus memiliki 10 kolom berikut (urutan sesuai):

| Kolom | Tipe | Keterangan |
|-------|------|-----------|
| No Barang Keluar | str | ID transaksi |
| Tanggal | `MM/DD/YYYY` | Tanggal keluar |
| Pelanggan | str | Nama pelanggan |
| User | str | Operator |
| Nama Barang | str | **Kunci agregasi** |
| Grup | str | Kategori grup |
| Lokasi | str | Lokasi penyimpanan |
| Satuan | str | Satuan barang |
| Jumlah | int | Unit keluar |
| Sisa Stok | int | Stok tersisa |

**Catatan khusus data contoh:**
- Encoding: `ISO-8859-1`
- Setiap baris dibungkus tanda kutip luar (handled otomatis)
- Karakter tab (`\t`) pada nama barang tetap dipertahankan (kecuali toggle "Rapikan Nama" aktif)

## Menjalankan Unit Test

```bash
cd inventory-clustering-app
pytest tests/ -v
```

## Nilai Acuan (K=4, Data Contoh)

| Metrik | Nilai |
|--------|-------|
| Baris raw | 496 |
| Duplikat dihapus | 4 |
| Baris bersih | 492 |
| Barang unik | 121 |
| Elbow K | 4 |
| Silhouette K | 3 |
| Variansi PCA | 96.27% |
| Klaster Rendah | 103 barang |
| Klaster Sedang | 13 barang |
| Klaster Tinggi | 3 barang |
| Stok Menumpuk | 2 barang |

## Catatan Analitis

- **Distribusi sangat tidak seimbang** (103/13/3/2) adalah normal untuk data inventori yang condong ke kanan.
- **Silhouette tertinggi di K=3** namun K=4 dipilih karena memisahkan klaster *Stok Menumpuk*.
- **`Sisa Stok = last`**: nilai stok pada transaksi terakhir (urut tanggal).
- **Toggle "Rapikan Nama"** hanya diaktifkan jika normalisasi nama barang diperlukan (default OFF agar jumlah barang = 121).
