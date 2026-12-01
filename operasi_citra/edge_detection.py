# Fungsi operasi deteksi tepi citra
"""
edge_detection.py - Menu Edge Detection

Isi    : Sobel, Prewitt, Robert, Laplacian, LoG, Canny, Compass.
Penulis: Muhammad Radithia Fathir (2407126081)

Setiap fungsi menerima citra PIL (mode 'L' = grayscale atau 'RGB' = berwarna) dan
mengembalikan citra PIL baru.
"""

import numpy as np
from .bantu import (
    _gray,
    _ke_citra,
    _konvolusi,
    _normalisasi,
    _per_kanal,
)


# 5. EDGE DETECTION
def _gradien(img, kx, ky):
    kx, ky = np.asarray(kx, np.float32), np.asarray(ky, np.float32)
    return _per_kanal(img, lambda k: np.sqrt(_konvolusi(k, kx) ** 2 + _konvolusi(k, ky) ** 2))


def sobel(img):
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    return _gradien(img, kx, kx.T)


def prewitt(img):
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
    return _gradien(img, kx, kx.T)


def robert(img):
    """Operator Robert (gradien silang 2x2): |f(x,y)-f(x+1,y+1)| dan |f(x+1,y)-f(x,y+1)|."""
    def magnitudo(k):
        p = np.pad(k, ((0, 1), (0, 1)), mode="edge")
        g1 = p[:-1, :-1] - p[1:, 1:]
        g2 = p[:-1, 1:] - p[1:, :-1]
        return np.sqrt(g1 ** 2 + g2 ** 2)
    return _per_kanal(img, magnitudo)


def laplacian(img):
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
    return _per_kanal(img, lambda k: np.abs(_konvolusi(k, kernel)))


def _kernel_gauss(sigma):
    r = int(np.ceil(3 * sigma))
    t = np.arange(-r, r + 1)
    g = np.exp(-(t ** 2) / (2 * sigma ** 2))
    k = np.outer(g, g)
    return (k / k.sum()).astype(np.float32)


def log_edge(img, sigma):
    """Laplacian of Gaussian (LoG): kernel LoG dengan sigma tertentu, magnitudo dinormalisasi."""
    if sigma <= 0:
        raise ValueError("Sigma harus lebih besar dari 0.")
    r = int(np.ceil(3 * sigma))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    r2 = x ** 2 + y ** 2
    kernel = -(1 / (np.pi * sigma ** 4)) * (1 - r2 / (2 * sigma ** 2)) * np.exp(-r2 / (2 * sigma ** 2))
    kernel -= kernel.mean()                      # jumlah kernel = 0
    return _per_kanal(img, lambda k: _normalisasi(np.abs(_konvolusi(k, kernel))))


def canny(img, sigma, ambang_rendah, ambang_tinggi):
    """Canny: (1) Gaussian, (2) gradien Sobel, (3) non-maximum suppression,
    (4) double threshold, (5) hysteresis. Hasil citra biner."""
    if sigma <= 0:
        raise ValueError("Sigma harus lebih besar dari 0.")
    if not 0 <= ambang_rendah < ambang_tinggi:
        raise ValueError("Syarat: 0 <= ambang rendah < ambang tinggi.")
    g = _konvolusi(_gray(img), _kernel_gauss(sigma))
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
    gx, gy = _konvolusi(g, kx), _konvolusi(g, kx.T)
    mag = np.hypot(gx, gy)
    sudut = np.degrees(np.arctan2(gy, gx)) % 180

    p = np.pad(mag, 1)
    kiri, kanan, atas, bawah = p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1]
    ka, ki, ba_ka, ba_ki = p[:-2, 2:], p[:-2, :-2], p[2:, 2:], p[2:, :-2]
    n1 = np.where((sudut < 22.5) | (sudut >= 157.5), kiri,
         np.where(sudut < 67.5, ki,
         np.where(sudut < 112.5, atas, ka)))
    n2 = np.where((sudut < 22.5) | (sudut >= 157.5), kanan,
         np.where(sudut < 67.5, ba_ka,
         np.where(sudut < 112.5, bawah, ba_ki)))
    nms = np.where((mag >= n1) & (mag >= n2), mag, 0)

    kuat = nms >= ambang_tinggi
    lemah = (nms >= ambang_rendah) & ~kuat
    for _ in range(200):
        pk = np.pad(kuat, 1)
        tetangga = np.zeros_like(kuat)
        for dy in range(3):
            for dx in range(3):
                tetangga |= pk[dy:dy + kuat.shape[0], dx:dx + kuat.shape[1]]
        baru = kuat | (lemah & tetangga)
        if (baru == kuat).all():
            break
        kuat = baru
    return _ke_citra(np.where(kuat, 255, 0))


def compass(img):
    """Operator Compass (Kirsch): respon maksimum dari 8 arah mata angin."""
    cincin = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    nilai = [5, 5, 5, -3, -3, -3, -3, -3]
    kernels = []
    for s in range(8):
        k = np.zeros((3, 3), np.float32)
        for (r, c), v in zip(cincin, nilai[-s:] + nilai[:-s] if s else nilai):
            k[r, c] = v
        kernels.append(k)
    return _per_kanal(img, lambda kn: np.max([_konvolusi(kn, k) for k in kernels], axis=0))
