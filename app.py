"""
app.py — Entry point Streamlit: Aplikasi Klasterisasi Barang Inventori.

Jalankan dengan: streamlit run app.py
Tema dasar ada di .streamlit/config.toml
"""

import sys
from pathlib import Path

# Tambahkan src/ ke sys.path agar import modul berjalan
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
import streamlit as st

from inventory_clustering.config import (
    DATA_SAMPLE_PATH,
    ENCODING_DEFAULT,
    FORMAT_TANGGAL_DEFAULT,
    FORMAT_TANGGAL_ALTERNATIF,
    K_DEFAULT,
    K_MIN,
    K_MAX_ABSOLUT,
    RANDOM_STATE_DEFAULT,
    N_INIT_DEFAULT,
    AMBANG_STOK_DEFAULT,
    AMBANG_PAKAI_DEFAULT,
    KOLOM_WAJIB,
)
from inventory_clustering.loader import parse_raw_csv
from inventory_clustering.cleaning import (
    profil_kualitas_data,
    konversi_tipe,
    hapus_duplikat_persis,
    pilih_kolom,
    rapikan_nama_barang,
    periksa_nilai_negatif,
    kelompok_duplikat,
)
from inventory_clustering.features import (
    agregasi_per_barang,
    standardisasi,
    statistik_sebelum,
    statistik_sesudah,
)
from inventory_clustering.evaluation import evaluasi_k, usulan_k
from inventory_clustering.clustering import (
    jalankan_kmeans,
    profil_klaster,
    tabel_centroid,
    pca_2d,
)
from inventory_clustering.labeling import beri_label_kategori
from inventory_clustering.charts import (
    grafik_elbow,
    grafik_silhouette,
    grafik_pca_scatter,
    grafik_bar_kategori,
    grafik_scatter_3d,
)
from inventory_clustering.export import to_csv_bytes, to_excel_bytes

# ── Palet ──────────────────────────────────────────────────────────────────────
INK = "#16181D"
PAPER = "#F4F1EA"
PANEL = "#FBFAF6"
SAND = "#EBE7DC"
HAIR = "#D8D2C4"
MUTED = "#6B6A63"
ACCENT = "#E8501C"
GREEN = "#1F6B52"
AMBER = "#B7791F"
PALET = [ACCENT, GREEN, "#2B4C7E", AMBER, "#7A3E65", "#4A4F57"]

# ── Konfigurasi halaman ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Inventory Clustering",
    page_icon=":material/inventory_2:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20..24,300..500,0,0&display=swap');

:root {{
  --ink: {INK}; --paper: {PAPER}; --panel: {PANEL}; --sand: {SAND};
  --hair: {HAIR}; --muted: {MUTED}; --accent: {ACCENT};
  --green: {GREEN}; --amber: {AMBER};
}}

.stApp {{ background: var(--paper); color: var(--ink); font-family: 'IBM Plex Sans', sans-serif; }}
.stApp p, .stApp label, .stApp li {{ font-family: 'IBM Plex Sans', sans-serif; }}
h1, h2, h3, h4 {{ font-family: 'Bricolage Grotesque', sans-serif !important; letter-spacing: -0.02em; color: var(--ink); }}
header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 2rem; padding-bottom: 4rem; max-width: 1280px; }}

/* ikon */
.mi {{
  font-family: 'Material Symbols Outlined'; font-weight: 400; font-style: normal;
  font-size: 18px; line-height: 1; letter-spacing: normal; text-transform: none;
  display: inline-block; white-space: nowrap; vertical-align: -3px;
  font-feature-settings: 'liga'; -webkit-font-feature-settings: 'liga';
}}

/* masthead */
.mast {{ display: flex; align-items: flex-end; justify-content: space-between;
  border-bottom: 2px solid var(--ink); padding-bottom: 14px; margin-bottom: 22px; gap: 24px; }}
.mast-title {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 2.1rem; font-weight: 700;
  letter-spacing: -0.03em; line-height: 1; margin: 0; }}
.mast-title em {{ font-style: normal; color: var(--accent); }}
.mast-meta {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: var(--muted);
  text-transform: uppercase; letter-spacing: 0.08em; text-align: right; line-height: 1.6; }}

/* kepala halaman per tahap */
.phead {{ display: flex; gap: 18px; align-items: baseline; margin: 6px 0 18px 0; }}
.phead-no {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; font-weight: 600;
  color: var(--paper); background: var(--ink); padding: 3px 8px; border-radius: 2px; }}
.phead-t {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.6rem; font-weight: 700;
  letter-spacing: -0.02em; margin: 0; }}
.phead-d {{ color: var(--muted); font-size: 0.9rem; margin: 2px 0 0 0; }}

/* judul seksi */
.sec {{ display: flex; align-items: center; gap: 8px; margin: 28px 0 10px 0;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; font-weight: 600;
  text-transform: uppercase; letter-spacing: 0.1em; color: var(--ink);
  border-bottom: 1px solid var(--hair); padding-bottom: 8px; }}
.sec .mi {{ color: var(--accent); font-size: 18px; }}

/* strip statistik */
.strip {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 1px; background: var(--hair); border: 1px solid var(--hair); border-radius: 3px;
  overflow: hidden; margin: 6px 0 14px 0; }}
.cell {{ background: var(--panel); padding: 14px 16px 12px 16px; }}
.cell-l {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.66rem; color: var(--muted);
  text-transform: uppercase; letter-spacing: 0.09em; }}
.cell-v {{ font-family: 'IBM Plex Mono', monospace; font-size: 1.7rem; font-weight: 500;
  color: var(--ink); margin: 6px 0 4px 0; letter-spacing: -0.03em; }}
.cell-s {{ font-size: 0.76rem; color: var(--muted); display: flex; align-items: center; gap: 4px; }}
.cell-s.ok {{ color: var(--green); }}
.cell-s.warn {{ color: var(--amber); }}
.cell-s .mi {{ font-size: 15px; vertical-align: -3px; }}

/* callout */
.note {{ display: flex; gap: 12px; align-items: flex-start; padding: 12px 14px;
  background: var(--panel); border: 1px solid var(--hair); border-radius: 3px;
  font-size: 0.9rem; color: var(--ink); margin: 8px 0; line-height: 1.5; }}
.note .mi {{ color: var(--muted); margin-top: 1px; }}
.note.warn {{ background: #FBF3E2; border-color: #E6CF9C; }}
.note.warn .mi {{ color: var(--amber); }}
.note.key {{ background: var(--ink); border-color: var(--ink); color: var(--paper); }}
.note.key .mi {{ color: var(--accent); }}
.note b {{ font-weight: 600; }}

/* tab */
.stTabs [data-baseweb="tab-list"] {{ gap: 0; border-bottom: 1px solid var(--hair); }}
.stTabs [data-baseweb="tab"] {{ height: 46px; padding: 0 18px; background: transparent;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; font-weight: 500;
  letter-spacing: 0.04em; color: var(--muted); }}
.stTabs [data-baseweb="tab"]:hover {{ color: var(--ink); background: var(--sand); }}
.stTabs [aria-selected="true"] {{ color: var(--ink) !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: var(--accent); height: 3px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* tombol */
.stButton > button, .stDownloadButton > button {{
  border-radius: 3px; border: 1px solid var(--ink); background: var(--ink); color: var(--paper);
  font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; font-weight: 500;
  letter-spacing: 0.03em; padding: 0.55rem 1rem; transition: all .12s ease; }}
.stButton > button:hover, .stDownloadButton > button:hover {{
  background: var(--accent); border-color: var(--accent); color: #fff; }}
.stButton > button[kind="secondary"] {{ background: transparent; color: var(--ink); }}
.stButton > button[kind="secondary"]:hover {{ background: var(--ink); color: var(--paper); border-color: var(--ink); }}

/* input */
[data-testid="stFileUploaderDropzone"] {{ background: var(--panel); border: 1.5px dashed var(--ink);
  border-radius: 3px; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: var(--accent); background: #FFF7F2; }}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, .stNumberInput input, .stTextInput input {{
  border-radius: 3px !important; background: var(--panel) !important; border-color: var(--hair) !important; }}
label[data-testid="stWidgetLabel"] p {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
  text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); }}

/* tabel */
[data-testid="stDataFrame"] {{ border: 1px solid var(--hair); border-radius: 3px; background: var(--panel); }}
[data-testid="stExpander"] {{ border: 1px solid var(--hair); border-radius: 3px; background: var(--panel); }}
[data-testid="stExpander"] summary {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; }}
[data-testid="stAlert"] {{ border-radius: 3px; border: 1px solid var(--hair); }}

/* sidebar */
[data-testid="stSidebar"] {{ background: var(--sand); border-right: 1px solid var(--hair); }}
[data-testid="stSidebar"] hr {{ border-color: var(--hair); }}
.brand {{ display: flex; align-items: center; gap: 10px; margin-bottom: 4px; }}
.brand-mark {{ width: 34px; height: 34px; background: var(--ink); color: var(--accent);
  display: flex; align-items: center; justify-content: center; border-radius: 3px; }}
.brand-mark .mi {{ font-size: 20px; vertical-align: 0; }}
.brand-t {{ font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.15rem;
  letter-spacing: -0.02em; line-height: 1.05; }}
.brand-s {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.64rem; color: var(--muted);
  text-transform: uppercase; letter-spacing: 0.1em; }}

.steps {{ margin: 6px 0 4px 0; }}
.step {{ display: flex; align-items: center; gap: 10px; padding: 7px 0;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.76rem; color: var(--muted); position: relative; }}
.step .dot {{ width: 20px; height: 20px; border-radius: 50%; border: 1.5px solid var(--muted);
  display: flex; align-items: center; justify-content: center; font-size: 0.62rem; background: var(--paper); }}
.step.done {{ color: var(--ink); }}
.step.done .dot {{ background: var(--green); border-color: var(--green); color: #fff; }}
.step.done .dot .mi {{ font-size: 13px; vertical-align: 0; }}
.step.now {{ color: var(--ink); font-weight: 600; }}
.step.now .dot {{ border-color: var(--accent); color: var(--accent); }}

/* chip kategori */
.chip {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 2px;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; border: 1px solid var(--hair);
  background: var(--panel); margin: 2px 6px 2px 0; }}
.chip i {{ width: 8px; height: 8px; border-radius: 1px; display: inline-block; }}

.stPlotlyChart {{ border: 1px solid var(--hair); border-radius: 3px; background: var(--panel); padding: 6px; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ── Komponen UI ────────────────────────────────────────────────────────────────

def ico(nama: str) -> str:
    """Ikon Material Symbols (outlined) sebagai HTML."""
    return f"<span class='mi'>{nama}</span>"


def masthead(sumber: str = "") -> None:
    meta = f"Sumber data<br><b style='color:{INK}'>{sumber}</b>" if sumber else "Belum ada data"
    st.markdown(
        f"""
        <div class='mast'>
          <div>
            <div class='mast-title'>Inventory <em>Clustering</em></div>
            <div style='color:{MUTED};font-size:.9rem;margin-top:8px'>
              Pengelompokan barang gudang berdasarkan pola pengeluaran dengan K-Means.
            </div>
          </div>
          <div class='mast-meta'>{meta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_head(no: str, judul: str, deskripsi: str = "") -> None:
    desk = f"<p class='phead-d'>{deskripsi}</p>" if deskripsi else ""
    st.markdown(
        f"""
        <div class='phead'>
          <span class='phead-no'>{no}</span>
          <div><h2 class='phead-t'>{judul}</h2>{desk}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(judul: str, ikon: str = "arrow_right_alt") -> None:
    st.markdown(f"<div class='sec'>{ico(ikon)}<span>{judul}</span></div>", unsafe_allow_html=True)


def stat_strip(items: list) -> None:
    """items: list of (label, value, sub, tone) — sub dan tone opsional; tone: ok | warn | None."""
    sel = []
    for it in items:
        label, value = it[0], it[1]
        sub = it[2] if len(it) > 2 else ""
        tone = it[3] if len(it) > 3 else None
        ikon = {"ok": "check_circle", "warn": "warning"}.get(tone, "")
        sub_html = (
            f"<div class='cell-s {tone or ''}'>{ico(ikon) if ikon else ''}{sub}</div>" if sub else ""
        )
        sel.append(
            f"<div class='cell'><div class='cell-l'>{label}</div>"
            f"<div class='cell-v'>{value}</div>{sub_html}</div>"
        )
    st.markdown(f"<div class='strip'>{''.join(sel)}</div>", unsafe_allow_html=True)


def note(isi: str, jenis: str = "info", ikon: str | None = None) -> None:
    default = {"info": "info", "warn": "warning", "key": "lightbulb"}
    st.markdown(
        f"<div class='note {jenis}'>{ico(ikon or default.get(jenis, 'info'))}<div>{isi}</div></div>",
        unsafe_allow_html=True,
    )


def tema_plotly(fig):
    """Samakan tampilan grafik Plotly dengan tema aplikasi."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=12),
        colorway=PALET,
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
        title=dict(font=dict(family="Bricolage Grotesque, sans-serif", size=16)),
    )
    fig.update_xaxes(gridcolor=HAIR, zerolinecolor=HAIR, linecolor=INK, ticks="outside")
    fig.update_yaxes(gridcolor=HAIR, zerolinecolor=HAIR, linecolor=INK, ticks="outside")
    return fig


def tampil_grafik(fig) -> None:
    st.plotly_chart(tema_plotly(fig), use_container_width=True)


def cek_kolom_wajib(df: pd.DataFrame) -> list[str]:
    """Kembalikan daftar kolom wajib yang tidak ada di DataFrame."""
    return [k for k in KOLOM_WAJIB if k not in df.columns]


def reset_state():
    """Kosongkan seluruh session_state."""
    for kunci in list(st.session_state.keys()):
        del st.session_state[kunci]


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        f"""
        <div class='brand'>
          <div class='brand-mark'>{ico('inventory_2')}</div>
          <div><div class='brand-t'>Inventory<br>Clustering</div></div>
        </div>
        <div class='brand-s' style='margin-top:6px'>K-Means / Barang Keluar</div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    section("Progres", "route")
    stepper_slot = st.empty()  # diisi di akhir skrip agar status selalu terbaru

    st.divider()
    section("Data", "tune")

    rapikan_nama = st.toggle(
        "Rapikan nama barang",
        value=False,
        help="Strip, hapus tab & spasi ganda, ubah ke UPPERCASE. "
             "Default OFF agar jumlah barang unik tetap 121.",
        key="rapikan_nama",
    )

    st.divider()
    if st.button("Reset aplikasi", use_container_width=True, type="secondary",
                 icon=":material/restart_alt:"):
        reset_state()
        st.rerun()


# ── Masthead + tab ─────────────────────────────────────────────────────────────

masthead(st.session_state.get("sumber_nama", ""))

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    ":material/upload_file:  Upload",
    ":material/cleaning_services:  Cleaning",
    ":material/functions:  Agregasi",
    ":material/query_stats:  Pemilihan K",
    ":material/hub:  Hasil Klaster",
    ":material/download:  Ekspor",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — UPLOAD & PARSING
# ══════════════════════════════════════════════════════════════════════════════

RESET_HILIR = ["df_raw", "df_bermasalah", "df_clean", "df_selection",
               "df_agregasi", "df_scaled", "scaler", "tabel_k",
               "k_elbow", "k_sil", "df_hasil", "label_map", "label_map_aktif", "profil",
               "centroid_z", "centroid_asli", "pca_coords", "variansi_pct"]

with tab1:
    page_head("01", "Upload dan Parsing", "Muat file CSV barang keluar, lalu periksa hasil pembacaannya.")
    note(
        "Kolom yang dibutuhkan: <b>No Barang Keluar, Tanggal, Pelanggan, User, Nama Barang, "
        "Grup, Lokasi, Satuan, Jumlah, Sisa Stok</b>."
    )

    col_up, col_sample = st.columns([2, 1], gap="large")
    with col_up:
        uploaded_file = st.file_uploader(
            "File CSV",
            type=["csv"],
            help="Format CSV inventori barang keluar.",
            key="uploaded_file",
        )
    with col_sample:
        st.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
        gunakan_sample = st.button(
            "Gunakan data contoh",
            use_container_width=True,
            help="Memuat Barang_Keluar_RAW.csv dari folder data/sample/",
            key="btn_sample",
            icon=":material/dataset:",
        )

    # Tentukan sumber data
    file_bytes = None
    sumber_nama = ""

    if gunakan_sample:
        try:
            with open(DATA_SAMPLE_PATH, "rb") as f:
                file_bytes = f.read()
            sumber_nama = DATA_SAMPLE_PATH.name
            st.session_state["file_bytes"] = file_bytes
            st.session_state["sumber_nama"] = sumber_nama
            for k in RESET_HILIR:
                if k in st.session_state:
                    del st.session_state[k]
        except FileNotFoundError:
            st.error(
                f"File contoh tidak ditemukan: {DATA_SAMPLE_PATH}\n"
                "Pastikan file `Barang_Keluar_RAW.csv` ada di `data/sample/`.",
                icon=":material/error:",
            )

    elif uploaded_file is not None:
        if (
            "sumber_nama" not in st.session_state
            or st.session_state.get("sumber_nama") != uploaded_file.name
        ):
            file_bytes = uploaded_file.read()
            sumber_nama = uploaded_file.name
            st.session_state["file_bytes"] = file_bytes
            st.session_state["sumber_nama"] = sumber_nama
            for k in RESET_HILIR:
                if k in st.session_state:
                    del st.session_state[k]

    # Jalankan parsing jika ada file_bytes baru
    if "file_bytes" in st.session_state and "df_raw" not in st.session_state:
        try:
            with st.spinner("Memproses file CSV..."):
                df_raw, df_bermasalah = parse_raw_csv(
                    st.session_state["file_bytes"],
                    encoding=st.session_state.get("encoding", ENCODING_DEFAULT),
                )
            st.session_state["df_raw"] = df_raw
            st.session_state["df_bermasalah"] = df_bermasalah
        except Exception as e:
            st.error(
                f"Gagal memuat file: {e}\nSaran: periksa encoding dan format file CSV.",
                icon=":material/error:",
            )

    # Tampilkan hasil parsing
    if "df_raw" in st.session_state:
        df_raw = st.session_state["df_raw"]
        df_bermasalah = st.session_state["df_bermasalah"]

        section("Ringkasan file", "description")

        kolom_hilang = cek_kolom_wajib(df_raw)
        if kolom_hilang:
            st.error(
                f"Kolom wajib tidak ditemukan: **{', '.join(kolom_hilang)}**\n\n"
                f"Kolom yang terbaca: `{', '.join(df_raw.columns.tolist())}`",
                icon=":material/error:",
            )
        else:
            stat_strip([
                ("Baris data", f"{len(df_raw):,}"),
                ("Kolom", len(df_raw.columns)),
                ("Baris bermasalah", len(df_bermasalah),
                 "Tidak ada" if len(df_bermasalah) == 0 else "Perlu diperiksa",
                 "ok" if len(df_bermasalah) == 0 else "warn"),
                ("Encoding", st.session_state.get("encoding", ENCODING_DEFAULT)),
            ])

            section("Preview 5 baris pertama", "table_view")
            st.dataframe(
                df_raw.head(),
                use_container_width=True,
                column_config={col: st.column_config.TextColumn(col, width="medium") for col in df_raw.columns},
            )

            if len(df_bermasalah) > 0:
                note("Ditemukan baris yang gagal di-parse:", "warn")
                st.dataframe(df_bermasalah, use_container_width=True)
            else:
                st.success("Semua baris berhasil di-parse tanpa masalah.", icon=":material/check_circle:")
    else:
        st.info("Upload file CSV atau pilih data contoh untuk memulai.", icon=":material/arrow_upward:")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — CLEANING
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    page_head("02", "Cleaning Data", "Konversi tipe, pemeriksaan nilai negatif, dan penghapusan duplikat.")

    if "df_raw" not in st.session_state:
        st.info("Selesaikan tahap Upload dan Parsing terlebih dahulu.", icon=":material/lock:")
    else:
        df_raw = st.session_state["df_raw"]

        cleaning_key = (
            st.session_state.get("encoding"),
            st.session_state.get("rapikan_nama"),
        )
        if "df_clean" not in st.session_state or st.session_state.get("_cleaning_key") != cleaning_key:
            try:
                with st.spinner("Menjalankan cleaning..."):
                    df_clean, jumlah_gagal = konversi_tipe(
                        df_raw, format_tanggal=FORMAT_TANGGAL_DEFAULT
                    )

                    if jumlah_gagal["Tanggal"] > 0:
                        st.warning(
                            f"{jumlah_gagal['Tanggal']} tanggal gagal dikonversi dengan format "
                            f"`{FORMAT_TANGGAL_DEFAULT}`. Coba format lain di bawah.",
                            icon=":material/warning:",
                        )

                    profil_awal = profil_kualitas_data(df_clean)
                    negatif = periksa_nilai_negatif(df_clean)
                    grup_dup = kelompok_duplikat(df_clean)

                    df_clean_nodup, n_dihapus = hapus_duplikat_persis(df_clean)

                    if st.session_state.get("rapikan_nama", False):
                        n_unik_before = df_clean_nodup["Nama Barang"].nunique()
                        df_clean_nodup = rapikan_nama_barang(df_clean_nodup)
                        n_unik_after = df_clean_nodup["Nama Barang"].nunique()
                    else:
                        n_unik_before = n_unik_after = None

                    st.session_state["df_clean"] = df_clean_nodup
                    st.session_state["jumlah_gagal"] = jumlah_gagal
                    st.session_state["profil_awal"] = profil_awal
                    st.session_state["negatif"] = negatif
                    st.session_state["grup_dup"] = grup_dup
                    st.session_state["n_dihapus"] = n_dihapus
                    st.session_state["n_unik_before"] = n_unik_before
                    st.session_state["n_unik_after"] = n_unik_after
                    st.session_state["_cleaning_key"] = cleaning_key
                    for k in ["df_selection", "df_agregasi", "df_scaled", "scaler",
                              "tabel_k", "k_elbow", "k_sil", "df_hasil", "label_map", "label_map_aktif",
                              "profil", "centroid_z", "centroid_asli", "pca_coords", "variansi_pct"]:
                        if k in st.session_state:
                            del st.session_state[k]
            except Exception as e:
                st.error(f"Terjadi kesalahan saat cleaning: {e}", icon=":material/error:")

        if "df_clean" in st.session_state:
            df_clean = st.session_state["df_clean"]
            jumlah_gagal = st.session_state["jumlah_gagal"]
            profil_awal = st.session_state["profil_awal"]
            negatif = st.session_state["negatif"]
            grup_dup = st.session_state["grup_dup"]
            n_dihapus = st.session_state["n_dihapus"]

            neg_j = negatif.get("Jumlah", 0)
            neg_s = negatif.get("Sisa Stok", 0)

            stat_strip([
                ("Baris awal", f"{len(df_raw):,}"),
                ("Duplikat dihapus", n_dihapus,
                 "Bersih" if n_dihapus == 0 else "Dihapus", "ok" if n_dihapus == 0 else "warn"),
                ("Baris tersisa", f"{len(df_clean):,}"),
                ("Gagal konversi tanggal", jumlah_gagal["Tanggal"],
                 "", "ok" if jumlah_gagal["Tanggal"] == 0 else "warn"),
                ("Negatif Jumlah", neg_j, "", "ok" if neg_j == 0 else "warn"),
                ("Negatif Sisa Stok", neg_s, "", "ok" if neg_s == 0 else "warn"),
            ])

            if jumlah_gagal["Tanggal"] > 0:
                section("Format tanggal alternatif", "event")
                fmt_alt = st.selectbox(
                    "Pilih format tanggal",
                    FORMAT_TANGGAL_ALTERNATIF,
                    key="fmt_tanggal_alt",
                )
                if st.button("Terapkan format tanggal", key="btn_fmt_alt", icon=":material/event_available:"):
                    df_clean_refmt, gagal_baru = konversi_tipe(df_raw, format_tanggal=fmt_alt)
                    df_clean_refmt, _ = hapus_duplikat_persis(df_clean_refmt)
                    if st.session_state.get("rapikan_nama"):
                        df_clean_refmt = rapikan_nama_barang(df_clean_refmt)
                    st.session_state["df_clean"] = df_clean_refmt
                    st.session_state["jumlah_gagal"] = gagal_baru
                    st.success(f"Format diterapkan. Gagal: {gagal_baru['Tanggal']}", icon=":material/check_circle:")

            if neg_j > 0 or neg_s > 0:
                note(
                    f"Ditemukan nilai negatif — Jumlah: <b>{neg_j}</b>, Sisa Stok: <b>{neg_s}</b>. "
                    "Data tetap diproses sesuai notebook.",
                    "warn",
                )

            if len(grup_dup) > 0:
                with st.expander(f"Kelompok duplikat ({len(grup_dup)} baris)", expanded=False,
                                 icon=":material/content_copy:"):
                    st.dataframe(grup_dup, use_container_width=True)

            if st.session_state.get("rapikan_nama") and st.session_state.get("n_unik_before") is not None:
                n_b = st.session_state["n_unik_before"]
                n_a = st.session_state["n_unik_after"]
                note(
                    f"Normalisasi nama barang aktif: <b>{n_b}</b> menjadi <b>{n_a}</b> barang unik "
                    f"(berkurang {n_b - n_a}).",
                    "info", "match_case",
                )

            section("Statistik deskriptif", "analytics")
            col_j, col_s = st.columns(2, gap="large")
            with col_j:
                st.markdown("**Jumlah**")
                st.dataframe(df_clean["Jumlah"].describe().round(4).to_frame(), use_container_width=True)
            with col_s:
                st.markdown("**Sisa Stok**")
                st.dataframe(df_clean["Sisa Stok"].describe().round(4).to_frame(), use_container_width=True)

            section("Ringkasan setelah cleaning", "fact_check")
            col_a, col_b = st.columns(2, gap="large")
            with col_a:
                st.markdown(f"- **Baris**: {len(df_clean)}")
                st.markdown(f"- **Kolom**: {len(df_clean.columns)}")
                st.markdown(f"- **Duplikat dihapus**: {n_dihapus}")
            with col_b:
                st.markdown(f"- **Tanggal gagal konversi**: {jumlah_gagal['Tanggal']}")
                st.markdown(f"- **Jumlah gagal konversi**: {jumlah_gagal['Jumlah']}")
                st.markdown(f"- **Sisa Stok gagal konversi**: {jumlah_gagal['Sisa Stok']}")
            st.success("Cleaning selesai. Lanjutkan ke tab Agregasi.", icon=":material/check_circle:")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — AGREGASI & STANDARDISASI
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    page_head("03", "Agregasi dan Standardisasi", "Ringkas transaksi per barang, lalu ubah ke skala z-score.")

    if "df_clean" not in st.session_state:
        st.info("Selesaikan tahap Cleaning terlebih dahulu.", icon=":material/lock:")
    else:
        df_clean = st.session_state["df_clean"]

        if "df_agregasi" not in st.session_state:
            try:
                with st.spinner("Menghitung agregasi dan standardisasi..."):
                    df_selection = pilih_kolom(df_clean)

                    n_barang = df_selection["Nama Barang"].nunique()
                    if n_barang < 3:
                        st.error(
                            f"Jumlah barang unik ({n_barang}) terlalu sedikit untuk klasterisasi. "
                            "Dibutuhkan minimal 3 barang unik.",
                            icon=":material/error:",
                        )
                        st.stop()

                    df_agregasi = agregasi_per_barang(df_selection)
                    df_scaled, scaler = standardisasi(df_agregasi)

                    st.session_state["df_selection"] = df_selection
                    st.session_state["df_agregasi"] = df_agregasi
                    st.session_state["df_scaled"] = df_scaled
                    st.session_state["scaler"] = scaler
                    for k in ["tabel_k", "k_elbow", "k_sil", "df_hasil", "label_map", "label_map_aktif",
                              "profil", "centroid_z", "centroid_asli", "pca_coords", "variansi_pct"]:
                        if k in st.session_state:
                            del st.session_state[k]
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}", icon=":material/error:")

        if "df_agregasi" in st.session_state:
            df_agregasi = st.session_state["df_agregasi"]
            df_scaled = st.session_state["df_scaled"]

            stat_strip([
                ("Barang unik", len(df_agregasi), f"dari {len(st.session_state['df_clean'])} baris transaksi"),
                ("Fitur klaster", 3, "Total keluar, frekuensi, sisa stok"),
            ])

            section("Tabel 1 / Statistik sebelum standardisasi", "straighten")
            stat_sebelum_df = pd.DataFrame({
                "Variabel": ["Total_Keluar", "Frekuensi_Transaksi", "Sisa Stok"],
                "Rata-rata": [
                    df_agregasi["Total_Keluar"].mean().round(4),
                    df_agregasi["Frekuensi_Transaksi"].mean().round(4),
                    df_agregasi["Sisa Stok"].mean().round(4),
                ],
                "Standar Deviasi": [
                    df_agregasi["Total_Keluar"].std(ddof=0).round(4),
                    df_agregasi["Frekuensi_Transaksi"].std(ddof=0).round(4),
                    df_agregasi["Sisa Stok"].std(ddof=0).round(4),
                ],
            })
            st.dataframe(stat_sebelum_df, use_container_width=True, hide_index=True)

            section("Tabel 2 / Hasil standardisasi per barang", "table_rows")
            st.caption(f"Ukuran data: {df_scaled.shape[0]} baris x {df_scaled.shape[1]} kolom")
            st.dataframe(
                df_scaled.round(4),
                use_container_width=True,
                column_config={
                    "Nama Barang": st.column_config.TextColumn("Nama Barang", width="large"),
                },
                height=350,
            )

            section("Tabel 3 / Statistik setelah standardisasi (mean mendekati 0, std = 1)", "balance")
            stat_sesudah = statistik_sesudah(df_scaled)
            st.dataframe(stat_sesudah, use_container_width=True)
            st.success("Standardisasi selesai. Lanjutkan ke tab Pemilihan K.", icon=":material/check_circle:")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — PEMILIHAN K
# ══════════════════════════════════════════════════════════════════════════════

with tab4:
    page_head("04", "Pemilihan Jumlah Klaster", "Bandingkan metode Elbow dan Silhouette sebelum menentukan K.")

    if "df_scaled" not in st.session_state:
        st.info("Selesaikan tahap Agregasi terlebih dahulu.", icon=":material/lock:")
    else:
        df_scaled = st.session_state["df_scaled"]
        n_barang = len(df_scaled)
        k_max_efektif = min(K_MAX_ABSOLUT, n_barang - 1)

        if "tabel_k" not in st.session_state:
            try:
                with st.spinner(f"Mengevaluasi K = 1 sampai {k_max_efektif}..."):
                    tabel_k = evaluasi_k(
                        df_scaled,
                        k_max=k_max_efektif,
                        random_state=int(st.session_state.get("random_state", RANDOM_STATE_DEFAULT)),
                        n_init=int(st.session_state.get("n_init", N_INIT_DEFAULT)),
                    )
                    k_elbow, k_sil = usulan_k(tabel_k)
                    st.session_state["tabel_k"] = tabel_k
                    st.session_state["k_elbow"] = k_elbow
                    st.session_state["k_sil"] = k_sil
            except Exception as e:
                st.error(f"Terjadi kesalahan evaluasi K: {e}", icon=":material/error:")

        if "tabel_k" in st.session_state:
            tabel_k = st.session_state["tabel_k"]
            k_elbow = st.session_state["k_elbow"]
            k_sil = st.session_state["k_sil"]

            sil_sub = ""
            if k_sil in tabel_k["K"].values:
                sil_sub = f"Silhouette = {tabel_k.loc[tabel_k['K'] == k_sil, 'Silhouette'].values[0]:.4f}"

            stat_strip([
                ("K usulan / Elbow", k_elbow, "Jarak terbesar ke garis WCSS"),
                ("K usulan / Silhouette", k_sil, sil_sub),
                ("K dipakai notebook", K_DEFAULT, "Dapat diubah di tab Hasil Klaster"),
            ])

            note(
                f"Elbow menyarankan <b>K={k_elbow}</b> dan Silhouette menyarankan <b>K={k_sil}</b>. "
                f"Notebook memilih <b>K={K_DEFAULT}</b> karena memberi pemisahan yang lebih informatif "
                "(klaster <i>Stok Menumpuk</i> terpisah).",
                "key",
            )

            section("Grafik Elbow", "show_chart")
            tampil_grafik(grafik_elbow(tabel_k, k_elbow))

            section("Grafik Silhouette", "bar_chart")
            tampil_grafik(grafik_silhouette(tabel_k, k_sil))

            section("Tabel perbandingan K", "table_chart")
            st.dataframe(
                tabel_k.style.format({
                    "WCSS": "{:.4f}",
                    "Silhouette": "{:.4f}",
                    "Davies_Bouldin": "{:.4f}",
                    "Penurunan_WCSS_pct": "{:.2f}%",
                }),
                use_container_width=True,
                hide_index=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — HASIL KLASTER
# ══════════════════════════════════════════════════════════════════════════════

with tab5:
    page_head("05", "Hasil Klasterisasi", "Pilih K, beri nama kategori, lalu telusuri anggota tiap klaster.")

    if "tabel_k" not in st.session_state:
        st.info("Selesaikan tahap Pemilihan K terlebih dahulu.", icon=":material/lock:")
    else:
        df_scaled = st.session_state["df_scaled"]
        df_agregasi = st.session_state["df_agregasi"]
        scaler = st.session_state["scaler"]
        tabel_k = st.session_state["tabel_k"]
        k_elbow = st.session_state["k_elbow"]
        n_barang = len(df_scaled)
        k_max_efektif = min(K_MAX_ABSOLUT, n_barang - 1)

        k_tersedia = list(range(K_MIN, k_max_efektif + 1))
        k_default_idx = k_tersedia.index(K_DEFAULT) if K_DEFAULT in k_tersedia else 0
        k_pilih = st.select_slider(
            "Jumlah klaster (K)",
            options=k_tersedia,
            value=k_tersedia[k_default_idx],
            key="k_pilih",
        )

        rand_st = int(st.session_state.get("random_state", RANDOM_STATE_DEFAULT))
        n_init_val = int(st.session_state.get("n_init", N_INIT_DEFAULT))
        amb_stok = float(st.session_state.get("ambang_stok", AMBANG_STOK_DEFAULT))
        amb_pakai = float(st.session_state.get("ambang_pakai", AMBANG_PAKAI_DEFAULT))
        n_contoh_val = int(st.session_state.get("n_contoh", 5))

        clustering_key = (k_pilih, rand_st, n_init_val, amb_stok, amb_pakai)
        if (
            "df_hasil" not in st.session_state
            or st.session_state.get("_clustering_key") != clustering_key
        ):
            try:
                with st.spinner(f"Menjalankan K-Means dengan K={k_pilih}..."):
                    model = jalankan_kmeans(df_scaled, k_pilih, rand_st, n_init_val)
                    df_hasil = df_agregasi.copy()
                    df_hasil["Cluster"] = model.labels_

                    centroid_z, centroid_asli = tabel_centroid(model, scaler, df_hasil)
                    label_map = beri_label_kategori(centroid_z, amb_stok, amb_pakai)
                    df_hasil["Kategori"] = df_hasil["Cluster"].map(label_map)

                    profil = profil_klaster(df_hasil)
                    pca_coords, variansi_pct = pca_2d(df_scaled, rand_st)

                    df_hasil["PCA1"] = pca_coords[:, 0]
                    df_hasil["PCA2"] = pca_coords[:, 1]

                    row_k = tabel_k[tabel_k["K"] == k_pilih]
                    wcss_k = row_k["WCSS"].values[0] if len(row_k) > 0 else None
                    sil_k = row_k["Silhouette"].values[0] if len(row_k) > 0 else None

                    st.session_state.update({
                        "df_hasil": df_hasil,
                        "label_map": label_map,
                        "profil": profil,
                        "centroid_z": centroid_z,
                        "centroid_asli": centroid_asli,
                        "pca_coords": pca_coords,
                        "variansi_pct": variansi_pct,
                        "wcss_k": wcss_k,
                        "sil_k": sil_k,
                        "_clustering_key": clustering_key,
                    })
                    st.session_state.pop("label_map_aktif", None)

                    if len([v for v in label_map.values() if "Level" in v]) > 0:
                        st.warning(
                            "Jumlah klaster penggunaan lebih dari 3. Label diberi nama otomatis "
                            "'Penggunaan Level N'. Anda bisa mengedit label di bawah.",
                            icon=":material/warning:",
                        )
            except Exception as e:
                st.error(f"Terjadi kesalahan klasterisasi: {e}", icon=":material/error:")

        if "df_hasil" in st.session_state:
            df_hasil = st.session_state["df_hasil"]
            label_map = st.session_state["label_map"]
            profil = st.session_state["profil"]
            centroid_z = st.session_state["centroid_z"]
            centroid_asli = st.session_state["centroid_asli"]
            variansi_pct = st.session_state["variansi_pct"]
            wcss_k = st.session_state.get("wcss_k")
            sil_k = st.session_state.get("sil_k")

            stat_strip([
                (f"WCSS (K={k_pilih})", f"{wcss_k:.4f}" if wcss_k is not None else "-"),
                ("Silhouette score",
                 f"{sil_k:.4f}" if sil_k is not None and not np.isnan(sil_k) else "-"),
                ("Variansi PCA 2D", f"{variansi_pct:.2f}%"),
            ])

            # ── Edit label ───────────────────────────────────────────────────
            section("Edit label kategori", "edit")
            df_label_edit = pd.DataFrame([
                {"Cluster": k, "Kategori": v} for k, v in sorted(label_map.items())
            ])
            df_label_edited = st.data_editor(
                df_label_edit,
                column_config={
                    "Cluster": st.column_config.NumberColumn("Cluster", disabled=True),
                    "Kategori": st.column_config.TextColumn("Kategori (bisa diedit)"),
                },
                use_container_width=True,
                hide_index=True,
                key="editor_label",
            )
            label_map_aktif = dict(zip(df_label_edited["Cluster"], df_label_edited["Kategori"]))
            st.session_state["label_map_aktif"] = label_map_aktif
            df_hasil["Kategori"] = df_hasil["Cluster"].map(label_map_aktif)

            # ── Profil klaster ───────────────────────────────────────────────
            section("Profil klaster", "pie_chart")
            profil_tampil = profil.copy()
            profil_tampil["Kategori"] = profil_tampil["Cluster"].map(label_map_aktif)
            st.dataframe(profil_tampil, use_container_width=True, hide_index=True)

            chips = "".join(
                f"<span class='chip'><i style='background:{PALET[int(c) % len(PALET)]}'></i>"
                f"Klaster {int(c)} / {v}</span>"
                for c, v in sorted(label_map_aktif.items())
            )
            st.markdown(chips, unsafe_allow_html=True)

            section("Interpretasi singkat", "notes")
            for _, baris in profil_tampil.iterrows():
                kat = baris["Kategori"]
                n = int(baris["Jumlah_Barang"])
                pct = baris["Persentase"]
                keluar = baris["Rata2_Total_Keluar"]
                st.markdown(
                    f"- **Klaster {int(baris['Cluster'])} / {kat}**: "
                    f"{n} barang ({pct}%) dengan rata-rata keluar **{keluar:.2f} unit**."
                )

            klaster_kecil = profil[profil["Jumlah_Barang"] == 1]
            if len(klaster_kecil) > 0:
                note(
                    "Terdapat klaster berisi 1 barang, kemungkinan outlier. "
                    "Pertimbangkan nilai K yang berbeda.",
                    "warn",
                )

            # ── Centroid ─────────────────────────────────────────────────────
            col_cz, col_ca = st.columns(2, gap="large")
            with col_cz:
                section("Centroid z-score", "my_location")
                centroid_z_tampil = centroid_z.copy()
                centroid_z_tampil["Kategori"] = centroid_z_tampil["Cluster"].map(label_map_aktif)
                st.dataframe(centroid_z_tampil, use_container_width=True, hide_index=True)
            with col_ca:
                section("Centroid satuan asli", "my_location")
                centroid_asli_tampil = centroid_asli.copy()
                centroid_asli_tampil["Kategori"] = centroid_asli_tampil["Cluster"].map(label_map_aktif)
                st.dataframe(centroid_asli_tampil, use_container_width=True, hide_index=True)

            # ── Grafik ───────────────────────────────────────────────────────
            section("Scatter plot PCA 2D", "scatter_plot")
            tampil_grafik(grafik_pca_scatter(df_hasil, variansi_pct, label_map_aktif))

            section("Distribusi barang per kategori", "stacked_bar_chart")
            tampil_grafik(grafik_bar_kategori(profil, label_map_aktif))

            with st.expander("Scatter 3D (fitur asli)", expanded=False, icon=":material/view_in_ar:"):
                tampil_grafik(grafik_scatter_3d(df_hasil, label_map_aktif))

            # ── Anggota klaster ──────────────────────────────────────────────
            section("Daftar anggota klaster", "list_alt")

            col_f1, col_f2 = st.columns([1, 2], gap="large")
            with col_f1:
                klaster_filter = st.selectbox(
                    "Filter klaster",
                    ["Semua"] + sorted(label_map_aktif.keys()),
                    format_func=lambda x: "Semua" if x == "Semua" else f"Cluster {x} / {label_map_aktif.get(x, '')}",
                    key="filter_klaster",
                )
            with col_f2:
                cari = st.text_input("Cari nama barang", placeholder="Ketik nama barang...", key="cari_barang")

            df_tampil = df_hasil[["Nama Barang", "Total_Keluar", "Frekuensi_Transaksi", "Sisa Stok", "Cluster", "Kategori"]].copy()
            if klaster_filter != "Semua":
                df_tampil = df_tampil[df_tampil["Cluster"] == klaster_filter]
            if cari:
                df_tampil = df_tampil[df_tampil["Nama Barang"].str.contains(cari, case=False, na=False)]

            st.dataframe(
                df_tampil,
                use_container_width=True,
                column_config={
                    "Nama Barang": st.column_config.TextColumn("Nama Barang", width="large"),
                },
                height=400,
                hide_index=True,
            )

            section(f"Top {n_contoh_val} barang per klaster (berdasarkan total keluar)", "trending_up")
            for klaster_id, nama_kat in sorted(label_map_aktif.items()):
                subset = df_hasil[df_hasil["Cluster"] == klaster_id].nlargest(n_contoh_val, "Total_Keluar")
                with st.expander(f"Cluster {klaster_id} / {nama_kat}", expanded=False):
                    st.dataframe(
                        subset[["Nama Barang", "Total_Keluar", "Frekuensi_Transaksi", "Sisa Stok"]],
                        use_container_width=True, hide_index=True,
                    )

            st.success("Klasterisasi selesai. Lanjutkan ke tab Ekspor untuk mengunduh hasil.",
                       icon=":material/check_circle:")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — EKSPOR
# ══════════════════════════════════════════════════════════════════════════════

with tab6:
    page_head("06", "Ekspor Hasil", "Unduh hasil klasterisasi dalam format CSV atau Excel.")

    if "df_hasil" not in st.session_state:
        st.info("Selesaikan tahap Hasil Klaster terlebih dahulu.", icon=":material/lock:")
    else:
        df_hasil = st.session_state["df_hasil"]
        profil = st.session_state["profil"]
        centroid_z = st.session_state["centroid_z"]
        centroid_asli = st.session_state["centroid_asli"]
        tabel_k = st.session_state["tabel_k"]

        # Pakai label hasil edit pengguna bila ada, jika tidak pakai label otomatis
        label_map_ekspor = st.session_state.get("label_map_aktif") or st.session_state.get("label_map", {})
        df_hasil["Kategori"] = df_hasil["Cluster"].map(label_map_ekspor)

        stat_strip([
            ("Total barang diekspor", len(df_hasil)),
            ("Jumlah klaster", df_hasil["Cluster"].nunique()),
        ])
        section("Pratinjau 10 baris pertama", "table_view")
        st.dataframe(
            df_hasil[["Nama Barang", "Total_Keluar", "Frekuensi_Transaksi", "Sisa Stok", "Cluster", "Kategori"]].head(10),
            use_container_width=True, hide_index=True,
        )

        section("Unduh", "download")
        col_d1, col_d2 = st.columns(2, gap="large")
        with col_d1:
            st.markdown("**CSV**")
            st.caption("Kolom: Nama Barang, Total_Keluar, Frekuensi_Transaksi, Sisa Stok, Cluster, Kategori")
            csv_bytes = to_csv_bytes(df_hasil)
            st.download_button(
                label="Download CSV",
                data=csv_bytes,
                file_name="Hasil_Klasterisasi_Barang.csv",
                mime="text/csv",
                use_container_width=True,
                key="btn_csv",
                icon=":material/csv:",
            )

        with col_d2:
            st.markdown("**Excel (.xlsx)**")
            st.caption("Sheet: Hasil, Profil Klaster, Centroid Z-Score, Centroid Asli, Perbandingan K")
            excel_bytes = to_excel_bytes(df_hasil, profil, centroid_z, centroid_asli, tabel_k)
            st.download_button(
                label="Download Excel",
                data=excel_bytes,
                file_name="Hasil_Klasterisasi_Barang.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key="btn_xlsx",
                icon=":material/table:",
            )


# ── Stepper sidebar (diisi terakhir agar status terbaru) ───────────────────────

_tahap = [
    ("Upload", "df_raw"),
    ("Cleaning", "df_clean"),
    ("Agregasi", "df_agregasi"),
    ("Pemilihan K", "tabel_k"),
    ("Hasil klaster", "df_hasil"),
]
_html, _sudah_now = [], False
for _i, (_nama, _kunci) in enumerate(_tahap, start=1):
    if _kunci in st.session_state:
        _html.append(f"<div class='step done'><span class='dot'>{ico('check')}</span>{_nama}</div>")
    elif not _sudah_now:
        _html.append(f"<div class='step now'><span class='dot'>{_i}</span>{_nama}</div>")
        _sudah_now = True
    else:
        _html.append(f"<div class='step'><span class='dot'>{_i}</span>{_nama}</div>")
stepper_slot.markdown(f"<div class='steps'>{''.join(_html)}</div>", unsafe_allow_html=True)