"""
charts.py — Fungsi pembuat grafik Plotly interaktif.

Semua fungsi mengembalikan objek ``plotly.graph_objects.Figure`` dan
tidak mengandung import streamlit.
"""

from typing import Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from .config import WARNA_KLASTER


def _warna(idx: int) -> str:
    """Ambil warna klaster berdasarkan indeks (modulo)."""
    return WARNA_KLASTER[idx % len(WARNA_KLASTER)]


def grafik_elbow(
    tabel_k: pd.DataFrame,
    k_elbow: int,
) -> go.Figure:
    """Grafik Elbow WCSS vs K.

    Args:
        tabel_k: DataFrame hasil evaluasi_k.
        k_elbow: K usulan metode Elbow (ditandai dengan marker merah).

    Returns:
        Objek Figure Plotly.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=tabel_k["K"],
        y=tabel_k["WCSS"],
        mode="lines+markers",
        name="WCSS",
        line=dict(color="#4F8EF7", width=2),
        marker=dict(size=8, color="#4F8EF7"),
        hovertemplate="K=%{x}<br>WCSS=%{y:.4f}<extra></extra>",
    ))

    # Tandai K usulan Elbow
    wcss_elbow = tabel_k.loc[tabel_k["K"] == k_elbow, "WCSS"].values
    if len(wcss_elbow) > 0:
        fig.add_trace(go.Scatter(
            x=[k_elbow],
            y=[wcss_elbow[0]],
            mode="markers",
            name=f"K Elbow = {k_elbow}",
            marker=dict(size=14, color="#FF6B6B", symbol="star"),
            hovertemplate=f"K Elbow={k_elbow}<br>WCSS={wcss_elbow[0]:.4f}<extra></extra>",
        ))

    fig.update_layout(
        title="Grafik Elbow — WCSS vs Jumlah Klaster (K)",
        xaxis_title="Jumlah Klaster (K)",
        yaxis_title="WCSS (Within-Cluster Sum of Squares)",
        xaxis=dict(tickmode="linear", tick0=1, dtick=1),
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=420,
    )
    return fig


def grafik_silhouette(
    tabel_k: pd.DataFrame,
    k_silhouette: int,
) -> go.Figure:
    """Grafik Silhouette Score vs K.

    Args:
        tabel_k: DataFrame hasil evaluasi_k (K >= 2).
        k_silhouette: K dengan Silhouette terbaik.

    Returns:
        Objek Figure Plotly.
    """
    df_sil = tabel_k.dropna(subset=["Silhouette"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_sil["K"],
        y=df_sil["Silhouette"],
        mode="lines+markers",
        name="Silhouette",
        line=dict(color="#6BCB77", width=2),
        marker=dict(size=8, color="#6BCB77"),
        hovertemplate="K=%{x}<br>Silhouette=%{y:.4f}<extra></extra>",
    ))

    sil_best = df_sil.loc[df_sil["K"] == k_silhouette, "Silhouette"].values
    if len(sil_best) > 0:
        fig.add_trace(go.Scatter(
            x=[k_silhouette],
            y=[sil_best[0]],
            mode="markers",
            name=f"K Terbaik = {k_silhouette}",
            marker=dict(size=14, color="#FFD93D", symbol="star"),
            hovertemplate=f"K Terbaik={k_silhouette}<br>Sil={sil_best[0]:.4f}<extra></extra>",
        ))

    fig.update_layout(
        title="Grafik Silhouette Score vs Jumlah Klaster (K)",
        xaxis_title="Jumlah Klaster (K)",
        yaxis_title="Silhouette Score",
        xaxis=dict(tickmode="linear", tick0=2, dtick=1),
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=420,
    )
    return fig


def grafik_pca_scatter(
    df_hasil: pd.DataFrame,
    variansi_pct: float,
    label_map: dict[int, str],
) -> go.Figure:
    """Scatter plot 2D PCA per klaster.

    Args:
        df_hasil: DataFrame hasil klasterisasi dengan kolom
            ``[Nama Barang, PCA1, PCA2, Cluster, Kategori]``.
        variansi_pct: Persentase variansi yang dijelaskan 2 komponen PCA.
        label_map: Dict {cluster_id: nama_kategori}.

    Returns:
        Objek Figure Plotly.
    """
    fig = go.Figure()

    for klaster_id, nama_kat in sorted(label_map.items()):
        subset = df_hasil[df_hasil["Cluster"] == klaster_id]
        n = len(subset)
        fig.add_trace(go.Scatter(
            x=subset["PCA1"],
            y=subset["PCA2"],
            mode="markers",
            name=f"Cluster {klaster_id} — {nama_kat} (n={n})",
            marker=dict(
                size=9,
                color=_warna(klaster_id),
                opacity=0.85,
                line=dict(width=0.5, color="white"),
            ),
            text=subset["Nama Barang"],
            hovertemplate=(
                "<b>%{text}</b><br>"
                f"Klaster: {klaster_id} ({nama_kat})<br>"
                "PCA1: %{x:.4f}<br>"
                "PCA2: %{y:.4f}<extra></extra>"
            ),
        ))

    fig.update_layout(
        title=f"Scatter PCA 2D — Variansi Dijelaskan: {variansi_pct:.2f}%",
        xaxis_title="Komponen PCA 1",
        yaxis_title="Komponen PCA 2",
        template="plotly_dark",
        legend=dict(orientation="v", x=1.01, y=1),
        height=520,
    )
    return fig


def grafik_bar_kategori(
    profil: pd.DataFrame,
    label_map: dict[int, str],
) -> go.Figure:
    """Bar chart jumlah barang per kategori.

    Args:
        profil: DataFrame profil klaster.
        label_map: Dict {cluster_id: nama_kategori}.

    Returns:
        Objek Figure Plotly.
    """
    df = profil.copy()
    df["Kategori"] = df["Cluster"].map(label_map)
    df = df.sort_values("Jumlah_Barang", ascending=False)

    warna_list = [_warna(c) for c in df["Cluster"].tolist()]

    fig = go.Figure(go.Bar(
        x=df["Kategori"],
        y=df["Jumlah_Barang"],
        marker_color=warna_list,
        text=df["Jumlah_Barang"],
        textposition="outside",
        hovertemplate="Kategori: %{x}<br>Jumlah Barang: %{y}<extra></extra>",
    ))

    fig.update_layout(
        title="Jumlah Barang per Kategori",
        xaxis_title="Kategori",
        yaxis_title="Jumlah Barang",
        template="plotly_dark",
        height=380,
    )
    return fig


def grafik_scatter_3d(
    df_hasil: pd.DataFrame,
    label_map: dict[int, str],
) -> go.Figure:
    """Scatter 3D menggunakan tiga fitur asli.

    Args:
        df_hasil: DataFrame hasil klasterisasi dengan kolom
            ``[Nama Barang, Total_Keluar, Frekuensi_Transaksi, Sisa Stok, Cluster, Kategori]``.
        label_map: Dict {cluster_id: nama_kategori}.

    Returns:
        Objek Figure Plotly.
    """
    fig = go.Figure()
    for klaster_id, nama_kat in sorted(label_map.items()):
        subset = df_hasil[df_hasil["Cluster"] == klaster_id]
        n = len(subset)
        fig.add_trace(go.Scatter3d(
            x=subset["Total_Keluar"],
            y=subset["Frekuensi_Transaksi"],
            z=subset["Sisa Stok"],
            mode="markers",
            name=f"Cluster {klaster_id} — {nama_kat} (n={n})",
            marker=dict(
                size=6,
                color=_warna(klaster_id),
                opacity=0.8,
            ),
            text=subset["Nama Barang"],
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Total Keluar: %{x}<br>"
                "Frekuensi: %{y}<br>"
                "Sisa Stok: %{z}<extra></extra>"
            ),
        ))

    fig.update_layout(
        title="Scatter 3D — Fitur Asli",
        scene=dict(
            xaxis_title="Total Keluar",
            yaxis_title="Frekuensi Transaksi",
            zaxis_title="Sisa Stok",
        ),
        template="plotly_dark",
        height=560,
    )
    return fig
