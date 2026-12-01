"""
basic_ops.py - Menu Basic Ops

Isi    : Negative, Arithmetic, Boolean, Geometrics, Thresholding, Convolution, Fourier Transform, Colouring.
Penulis: Muhammad Fikry Efendi (2407112294)

Setiap fungsi menerima citra PIL (mode 'L' = grayscale atau 'RGB' = berwarna) dan
mengembalikan citra PIL baru.
"""

import numpy as np
from PIL import Image
from .bantu import (
    _gray,
    _ke_array,
    _ke_citra,
    _konvolusi,
    _per_kanal,
    _samakan,
)


# 2.BASIC OPS
# Negative
def negatif(img):
    """Negatif: nilai baru = 255 - nilai lama."""
    return _ke_citra(255 - _ke_array(img).astype(np.int16))


# Arithmetic (operand = angka konstanta ATAU citra PIL lain) 
def tambah(img, operand):
    """Add (+): f + c, atau f + g jika operand berupa citra."""
    if isinstance(operand, Image.Image):
        operand = _ke_array(_samakan(img, operand)).astype(np.int16)
    return _ke_citra(_ke_array(img).astype(np.int16) + operand)


def kurang(img, operand):
    """Subtract (-): f - c, atau f - g jika operand berupa citra."""
    if isinstance(operand, Image.Image):
        operand = _ke_array(_samakan(img, operand)).astype(np.int16)
    return _ke_citra(_ke_array(img).astype(np.int16) - operand)


def kali(img, operand):
    """Multiply (*): f * c; untuk dua citra f * g / 255 (dinormalisasi)."""
    a = _ke_array(img).astype(np.float32)
    if isinstance(operand, Image.Image):
        return _ke_citra(a * _ke_array(_samakan(img, operand)) / 255.0)
    return _ke_citra(a * operand)


def bagi(img, operand):
    """Divide (/): f / c; untuk dua citra f / (g + 1) * 255 (+1 agar tidak bagi nol)."""
    a = _ke_array(img).astype(np.float32)
    if isinstance(operand, Image.Image):
        g = _ke_array(_samakan(img, operand)).astype(np.float32)
        return _ke_citra(a / (g + 1.0) * 255.0)
    if operand == 0:
        raise ValueError("Pembagi tidak boleh 0.")
    return _ke_citra(a / operand)


# Boolean 
def bool_not(img):
    return _ke_citra(np.bitwise_not(_ke_array(img)))


def bool_and(a, b):
    return _ke_citra(np.bitwise_and(_ke_array(a), _ke_array(_samakan(a, b))))


def bool_or(a, b):
    return _ke_citra(np.bitwise_or(_ke_array(a), _ke_array(_samakan(a, b))))


def bool_xor(a, b):
    return _ke_citra(np.bitwise_xor(_ke_array(a), _ke_array(_samakan(a, b))))


# Geometrics 
def translasi(img, dx, dy):
    """Translation: geser dx (kanan) dan dy (bawah); area kosong diisi hitam."""
    arr = _ke_array(img)
    h, w = arr.shape[:2]
    hasil = np.zeros_like(arr)
    x0, x1 = max(0, dx), min(w, w + dx)
    y0, y1 = max(0, dy), min(h, h + dy)
    if x1 > x0 and y1 > y0:
        hasil[y0:y1, x0:x1] = arr[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return _ke_citra(hasil)


def rotasi(img, sudut):
    """Rotation terhadap titik pusat; sudut positif = berlawanan arah jarum jam."""
    return img.rotate(sudut, resample=Image.BILINEAR, fillcolor=0 if img.mode == "L" else (0, 0, 0))


def zoom(img, skala_x, skala_y):
    """Zooming: ubah ukuran dengan faktor skala x dan y (interpolasi bilinear)."""
    if skala_x <= 0 or skala_y <= 0:
        raise ValueError("Faktor skala harus lebih besar dari 0.")
    w, h = img.size
    return img.resize((max(1, int(w * skala_x)), max(1, int(h * skala_y))), Image.BILINEAR)


def flipping(img, mode):
    """Flipping: mode 'Horizontal', 'Vertikal', atau 'Horizontal + Vertikal'."""
    arr = _ke_array(img)
    if mode == "Horizontal":
        arr = arr[:, ::-1]
    elif mode == "Vertikal":
        arr = arr[::-1, :]
    else:
        arr = arr[::-1, ::-1]
    return _ke_citra(arr)


def cropping(img, x1, y1, x2, y2):
    """Cropping area (x1,y1)=pojok kiri-atas sampai (x2,y2)=pojok kanan-bawah."""
    w, h = img.size
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"Area crop tidak valid. Syarat: 0 <= x1 < x2 <= {w} dan 0 <= y1 < y2 <= {h}.")
    return img.crop((x1, y1, x2, y2))


# Thresholding 
def thresholding(img, T):
    """Citra biner: piksel > T menjadi 255, selain itu 0."""
    return _ke_citra(np.where(_gray(img) > T, 255, 0))


def nilai_otsu(gray_uint8):
    """Nilai threshold optimal metode Otsu (memaksimalkan varians antar kelas)."""
    hist = np.bincount(gray_uint8.ravel(), minlength=256).astype(np.float64)
    total = gray_uint8.size
    jumlah_semua = np.dot(np.arange(256), hist)
    bobot_b, jumlah_b, terbaik, T = 0.0, 0.0, 0.0, 0
    for t in range(256):
        bobot_b += hist[t]
        if bobot_b == 0:
            continue
        bobot_f = total - bobot_b
        if bobot_f == 0:
            break
        jumlah_b += t * hist[t]
        antar = bobot_b * bobot_f * (jumlah_b / bobot_b - (jumlah_semua - jumlah_b) / bobot_f) ** 2
        if antar > terbaik:
            terbaik, T = antar, t
    return T


# Convolution (kernel buatan sendiri) 
def konvolusi_kernel(img, matriks, normalisasi=False):
    """Konvolusi dengan kernel sembarang (list of list, ukuran ganjil).
    Jika normalisasi=True dan jumlah elemen kernel tidak nol, kernel dibagi jumlahnya."""
    kernel = np.asarray(matriks, dtype=np.float32)
    if kernel.ndim != 2 or kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("Kernel harus berbentuk matriks dengan jumlah baris dan kolom ganjil (3x3, 5x5, ...).")
    if normalisasi and kernel.sum() != 0:
        kernel = kernel / kernel.sum()
    return _per_kanal(img, lambda k: _konvolusi(k, kernel))


# Fourier Transform 
def fourier_spektrum(img):
    """Spektrum magnitudo Fourier (grayscale): log(1 + |F|) dengan frekuensi nol di tengah."""
    F = np.fft.fftshift(np.fft.fft2(_gray(img)))
    spektrum = np.log1p(np.abs(F))
    return _ke_citra(spektrum / spektrum.max() * 255)


# Colouring 
def grayscale(img):
    return img.convert("L")


def pseudo_warna(img):
    """Pseudo-colouring: tiap tingkat keabuan dipetakan ke warna (colormap 'jet')."""
    x = np.linspace(0, 1, 256)
    lut = np.stack([np.clip(1.5 - np.abs(4 * x - 3), 0, 1),
                    np.clip(1.5 - np.abs(4 * x - 2), 0, 1),
                    np.clip(1.5 - np.abs(4 * x - 1), 0, 1)], axis=1) * 255
    return _ke_citra(lut[_ke_array(img.convert("L"))])


def _min_max(arr):
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(arr)


def komponen_warna(img, model):
    """Memecah citra ke komponen model warna. Mengembalikan list [(nama, array 2D uint8), ...].
    model: 'RGB', 'HSV', 'CMY', 'YUV', 'YIQ'."""
    rgb = img.convert("RGB")
    R, G, B = [_ke_array(rgb)[:, :, i].astype(np.float32) for i in range(3)]
    if model == "RGB":
        komp = [("R", R), ("G", G), ("B", B)]
    elif model == "HSV":
        hsv = _ke_array(rgb.convert("HSV")).astype(np.float32)
        komp = [("H", hsv[:, :, 0]), ("S", hsv[:, :, 1]), ("V", hsv[:, :, 2])]
    elif model == "CMY":
        komp = [("C", 255 - R), ("M", 255 - G), ("Y", 255 - B)]
    elif model == "YUV":
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        komp = [("Y", Y), ("U", _min_max(0.492 * (B - Y))), ("V", _min_max(0.877 * (R - Y)))]
    elif model == "YIQ":
        komp = [("Y", 0.299 * R + 0.587 * G + 0.114 * B),
                ("I", _min_max(0.596 * R - 0.274 * G - 0.322 * B)),
                ("Q", _min_max(0.211 * R - 0.523 * G + 0.312 * B))]
    else:
        raise ValueError("Model warna tidak dikenal.")
    return [(n, np.clip(np.rint(a), 0, 255).astype(np.uint8)) for n, a in komp]
