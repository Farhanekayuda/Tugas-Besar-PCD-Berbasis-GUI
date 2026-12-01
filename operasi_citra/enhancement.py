# fungsi peningkatan kualitas citra
"""
enhancement.py - Menu Enhancement

Isi    : Brightness, Contrast, Hist. Equalization, Smoothing, Sharpening (domain spasial dan frekuensi), Geometrics correction.
Penulis: Muhammad Radithia Fathir (2407126081)

Setiap fungsi menerima citra PIL (mode 'L' = grayscale atau 'RGB' = berwarna) dan
mengembalikan citra PIL baru.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from .bantu import (
    _cek_kernel_ganjil,
    _ke_array,
    _ke_citra,
    _per_kanal,
    _sampel_bilinear,
)
from .basic_ops import konvolusi_kernel


# 3. ENHANCEMENT
def brightness(img, nilai):
    """Brightness: f + nilai (positif = lebih terang, negatif = lebih gelap)."""
    return _ke_citra(_ke_array(img).astype(np.int16) + nilai)


def contrast(img, l_min, l_max):
    """Contrast stretching ke rentang [l_min, l_max]:
    f' = (f - fMin) / (fMax - fMin) * (LMax - LMin) + LMin"""
    if not (0 <= l_min < l_max <= 255):
        raise ValueError("Syarat: 0 <= L min < L max <= 255.")
    arr = _ke_array(img).astype(np.float32)
    f_min, f_max = arr.min(), arr.max()
    if f_max == f_min:
        raise ValueError("Citra hanya memiliki satu nilai intensitas, tidak bisa diregangkan.")
    return _ke_citra((arr - f_min) / (f_max - f_min) * (l_max - l_min) + l_min)


def _equalize_kanal(kanal):
    hist = np.bincount(kanal.ravel(), minlength=256)
    cdf = hist.cumsum()
    cdf_min = cdf[np.nonzero(cdf)[0][0]]
    if cdf[-1] == cdf_min:
        return kanal
    tabel = np.clip(np.rint((cdf - cdf_min) / (cdf[-1] - cdf_min) * 255), 0, 255).astype(np.uint8)
    return tabel[kanal]


def hist_equalization(img):
    """Pemerataan histogram (citra berwarna diproses pada kanal luminans Y)."""
    if img.mode == "L":
        return Image.fromarray(_equalize_kanal(_ke_array(img)), "L")
    y, cb, cr = img.convert("YCbCr").split()
    y = Image.fromarray(_equalize_kanal(_ke_array(y)), "L")
    return Image.merge("YCbCr", (y, cb, cr)).convert("RGB")


def hitung_histogram(img):
    """Mengembalikan dict {kanal: array 256 elemen jumlah piksel}."""
    arr = _ke_array(img)
    if arr.ndim == 2:
        return {"Gray": np.bincount(arr.ravel(), minlength=256)}
    return {n: np.bincount(arr[:, :, i].ravel(), minlength=256) for i, n in enumerate(("R", "G", "B"))}


# Smoothing : Spatial Domain
def mean_filter(img, k):
    _cek_kernel_ganjil(k)
    return konvolusi_kernel(img, np.ones((k, k)) / (k * k))


def gaussian_filter(img, k, sigma):
    _cek_kernel_ganjil(k)
    if sigma <= 0:
        raise ValueError("Sigma harus lebih besar dari 0.")
    r = np.arange(k) - k // 2
    g1 = np.exp(-(r ** 2) / (2 * sigma ** 2))
    kernel = np.outer(g1, g1)
    return konvolusi_kernel(img, kernel / kernel.sum())


def lowpass_filtering(img, jenis, k, sigma):
    """Lowpass filtering spasial: jenis 'Mean' atau 'Gaussian'."""
    return mean_filter(img, k) if jenis == "Mean" else gaussian_filter(img, k, sigma)


def _median_2d(arr, k):
    pad = k // 2
    jendela = sliding_window_view(np.pad(arr, pad, mode="edge"), (k, k))
    h, w = arr.shape
    hasil = np.empty((h, w), np.float32)
    for r in range(0, h, 64):                      
        blok = jendela[r:r + 64].reshape(min(64, h - r), w, -1)
        hasil[r:r + 64] = np.median(blok, axis=2)
    return hasil


def median_filtering(img, k):
    """Median filter k x k (efektif untuk noise impulse / salt-and-pepper)."""
    _cek_kernel_ganjil(k)
    return _per_kanal(img, lambda kn: _median_2d(kn, k))


# Sharpening : Spatial Domain 
def highpass_filtering(img):
    """Highpass filtering: kernel 3x3 dengan jumlah elemen 0 (menonjolkan tepi)."""
    return konvolusi_kernel(img, [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])


def highboost_filtering(img, A):
    """Highboost: g = A * f - (A - 1) * f_lowpass (lowpass = Gaussian 5x5)."""
    if A < 1:
        raise ValueError("Faktor A harus >= 1.")
    arr = _ke_array(img).astype(np.float32)
    low = _ke_array(gaussian_filter(img, 5, 1.0)).astype(np.float32)
    return _ke_citra(A * arr - (A - 1) * low)


# Domain Frekuensi
def _jarak(shape):
    """Matriks jarak D(u,v) dari titik pusat spektrum."""
    u = np.arange(shape[0]) - shape[0] / 2
    v = np.arange(shape[1]) - shape[1] / 2
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


def _filter_frekuensi(img, buat_H):
    """Filtering domain frekuensi: FFT -> kalikan H(u,v) -> inverse FFT (tiap kanal)."""
    def proses(ch):
        F = np.fft.fftshift(np.fft.fft2(ch))
        G = F * buat_H(_jarak(ch.shape))
        return np.real(np.fft.ifft2(np.fft.ifftshift(G)))
    return _per_kanal(img, proses)


def _cek_d0(d0, n=1):
    if d0 <= 0:
        raise ValueError("Frekuensi cutoff D0 harus lebih besar dari 0.")
    if n < 1:
        raise ValueError("Orde n harus >= 1.")


def ilpf(img, d0):
    """Ideal Lowpass Filter: H = 1 jika D <= D0, selain itu 0."""
    _cek_d0(d0)
    return _filter_frekuensi(img, lambda D: (D <= d0).astype(np.float32))


def blpf(img, d0, n):
    """Butterworth Lowpass Filter: H = 1 / (1 + (D/D0)^(2n))."""
    _cek_d0(d0, n)
    return _filter_frekuensi(img, lambda D: 1.0 / (1.0 + (D / d0) ** (2 * n)))


def ihpf(img, d0):
    """Ideal Highpass Filter: H = 0 jika D <= D0, selain itu 1."""
    _cek_d0(d0)
    return _filter_frekuensi(img, lambda D: (D > d0).astype(np.float32))


def bhpf(img, d0, n):
    """Butterworth Highpass Filter: H = 1 / (1 + (D0/D)^(2n))."""
    _cek_d0(d0, n)
    return _filter_frekuensi(img, lambda D: 1.0 / (1.0 + (d0 / np.maximum(D, 1e-6)) ** (2 * n)))


# Geometrics correction 
def koreksi_geometri(img, jenis, k):
    """Koreksi distorsi geometri dengan pemetaan balik (inverse mapping) dan interpolasi bilinear.
    jenis: 'Radial (barrel/pincushion)', 'Shear Horizontal', 'Shear Vertikal'
    k    : besar koreksi (radial: koefisien distorsi, shear: kemiringan)."""
    arr = _ke_array(img)
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    if jenis.startswith("Radial"):
        nx, ny = (xx - cx) / max(cx, 1), (yy - cy) / max(cy, 1)
        f = 1 + k * (nx ** 2 + ny ** 2)
        xs, ys = cx + nx * f * cx, cy + ny * f * cy
    elif jenis == "Shear Horizontal":
        xs, ys = xx - k * (yy - cy), yy
    else:
        xs, ys = xx, yy - k * (xx - cx)
    return _ke_citra(_sampel_bilinear(arr, xs, ys))
