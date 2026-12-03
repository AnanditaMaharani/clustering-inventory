"""
evaluation.py — Evaluasi K-Means untuk berbagai nilai K.

Fungsi yang tersedia:
    evaluasi_k(df_scaled, k_max, random_state, n_init) -> pd.DataFrame
    usulan_k(tabel_k)                                  -> tuple[int, int]
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

from .config import K_EVAL_MIN, K_EVAL_MAX, RANDOM_STATE_DEFAULT, N_INIT_DEFAULT, FITUR_Z


def evaluasi_k(
    df_scaled: pd.DataFrame,
    k_max: int = K_EVAL_MAX,
    random_state: int = RANDOM_STATE_DEFAULT,
    n_init: int = N_INIT_DEFAULT,
) -> pd.DataFrame:
    """Evaluasi K-Means untuk K = 1 sampai k_max.

    Metrik yang dihitung:
    - ``WCSS`` (inertia)
    - ``Silhouette`` (hanya K >= 2)
    - ``Davies_Bouldin`` (hanya K >= 2)
    - ``Ukuran_Klaster``: ukuran klaster diurutkan besar ke kecil, dipisah `` ; ``
    - ``Penurunan_WCSS_pct``: penurunan WCSS relatif dari K sebelumnya

    Args:
        df_scaled: DataFrame hasil standardisasi (berisi kolom z-score).
        k_max: K maksimum yang dievaluasi.
        random_state: Random state untuk KMeans.
        n_init: Jumlah inisialisasi KMeans.

    Returns:
        DataFrame tabel evaluasi dengan kolom
        ``[K, WCSS, Silhouette, Davies_Bouldin, Ukuran_Klaster, Penurunan_WCSS_pct]``.
    """
    X = df_scaled[FITUR_Z].values
    n_barang = len(X)
    k_max_efektif = min(k_max, n_barang - 1)
    k_max_efektif = max(k_max_efektif, 1)

    hasil = []
    for k in range(K_EVAL_MIN, k_max_efektif + 1):
        kmeans = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=n_init,
            random_state=random_state,
        )
        label = kmeans.fit_predict(X)
        wcss = float(kmeans.inertia_)

        if k >= 2:
            try:
                sil = float(silhouette_score(X, label))
            except Exception:
                sil = float("nan")
            try:
                db = float(davies_bouldin_score(X, label))
            except Exception:
                db = float("nan")
        else:
            sil = float("nan")
            db = float("nan")

        ukuran = " ; ".join(
            str(s) for s in sorted(np.bincount(label).tolist(), reverse=True)
        )
        hasil.append({
            "K": k,
            "WCSS": round(wcss, 4),
            "Silhouette": round(sil, 4) if not np.isnan(sil) else float("nan"),
            "Davies_Bouldin": round(db, 4) if not np.isnan(db) else float("nan"),
            "Ukuran_Klaster": ukuran,
        })

    tabel_k = pd.DataFrame(hasil)

    # Hitung penurunan WCSS (%)
    penurunan = -tabel_k["WCSS"].pct_change() * 100
    tabel_k["Penurunan_WCSS_pct"] = penurunan.round(2)

    return tabel_k


def usulan_k(tabel_k: pd.DataFrame) -> tuple[int, int]:
    """Tentukan K usulan berdasarkan metode Elbow dan Silhouette terbaik.

    Implementasi Elbow identik dengan notebook: jarak titik terbesar ke garis
    yang menghubungkan titik pertama dan terakhir pada kurva WCSS ternormalisasi.

    Args:
        tabel_k: DataFrame hasil :func:`evaluasi_k`.

    Returns:
        Tuple ``(k_elbow, k_silhouette)``.
    """
    x = tabel_k["K"].to_numpy(float)
    y = tabel_k["WCSS"].to_numpy(float)

    # Normalisasi ke [0, 1]
    xn = (x - x.min()) / (x.max() - x.min()) if x.max() != x.min() else x * 0
    yn = (y - y.min()) / (y.max() - y.min()) if y.max() != y.min() else y * 0

    garis = np.array([xn[-1] - xn[0], yn[-1] - yn[0]])
    norm = np.linalg.norm(garis)
    if norm > 0:
        garis /= norm

    jarak = [
        abs(garis[0] * (b - yn[0]) - garis[1] * (a - xn[0]))
        for a, b in zip(xn, yn)
    ]
    k_elbow = int(x[np.argmax(jarak)])

    # K dengan Silhouette tertinggi (hanya K >= 2)
    tabel_sil = tabel_k.dropna(subset=["Silhouette"])
    if len(tabel_sil) > 0:
        k_silhouette = int(tabel_sil.loc[tabel_sil["Silhouette"].idxmax(), "K"])
    else:
        k_elbow_val = k_elbow
        k_silhouette = k_elbow_val

    return k_elbow, k_silhouette
