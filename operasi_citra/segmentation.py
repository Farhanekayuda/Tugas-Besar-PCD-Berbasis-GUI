

import numpy as np
from . import bantu
from .bantu import (
    _cek_kernel_ganjil,
    _gray,
    _ke_array,
    _ke_citra,
)
from .basic_ops import nilai_otsu, thresholding


# 6. SEGMENTATION
def segmentasi_global(img, T):
    """Segmentasi threshold global."""
    return thresholding(img, T)


def segmentasi_otsu(img):
    """Segmentasi threshold otomatis (Otsu)."""
    return thresholding(img, nilai_otsu(_ke_array(img.convert("L"))))


def _box_mean(arr, k):
    """Rata-rata lokal k x k dengan integral image (cepat)."""
    p = np.pad(arr, k // 2, mode="edge")
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def segmentasi_adaptif(img, blok, C):
    """Threshold adaptif: piksel menjadi putih bila lebih terang dari (rata-rata lokal - C)."""
    _cek_kernel_ganjil(blok)
    gray = _gray(img)
    return _ke_citra(np.where(gray > _box_mean(gray, blok) - C, 255, 0))


def segmentasi_kmeans(img, k, iterasi):
    """Segmentasi K-Means clustering pada warna piksel; tiap piksel diganti warna pusat klasternya."""
    if k < 2 or iterasi < 1:
        raise ValueError("Jumlah klaster minimal 2 dan iterasi minimal 1.")
    arr = _ke_array(img)
    X = arr.reshape(-1, 1) if arr.ndim == 2 else arr.reshape(-1, arr.shape[2])
    X = X.astype(np.float32)
    pusat = X[bantu.rng.choice(len(X), k, replace=False)]
    for _ in range(iterasi):
        jarak = np.stack([((X - c) ** 2).sum(axis=1) for c in pusat], axis=1)
        label = jarak.argmin(axis=1)
        for j in range(k):
            if (label == j).any():
                pusat[j] = X[label == j].mean(axis=0)
    hasil = pusat[label].reshape(arr.shape)
    return _ke_citra(hasil)
