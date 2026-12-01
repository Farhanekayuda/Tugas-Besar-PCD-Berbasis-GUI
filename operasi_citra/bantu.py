"""
bantu.py - Fungsi bantu bersama

Isi    : dipakai oleh semua modul operasi (konversi array<->citra, konvolusi dasar, interpolasi, generator angka acak).
Penulis: Farhan Eka Yuda (2407111187)

Setiap fungsi menerima citra PIL (mode 'L' = grayscale atau 'RGB' = berwarna) dan
mengembalikan citra PIL baru.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

# generator angka acak bersama (dipakai modul noise dan segmentation)
rng = np.random.default_rng()


# 1. FUNGSI BANTU
def _ke_citra(arr):
    """Array NumPy -> citra PIL; nilai dibulatkan dan dibatasi (clip) ke 0-255."""
    arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "L" if arr.ndim == 2 else "RGB")


def _ke_array(img):
    return np.array(img)


def _samakan(img1, img2):
    """Menyamakan mode dan ukuran citra kedua dengan citra pertama (syarat operasi dua citra)."""
    img2 = img2.convert(img1.mode)
    if img2.size != img1.size:
        img2 = img2.resize(img1.size, Image.BILINEAR)
    return img2


def _per_kanal(img, fungsi):
    """Menerapkan fungsi 2D pada tiap kanal citra (1 kanal grayscale, 3 kanal RGB)."""
    arr = _ke_array(img).astype(np.float32)
    if arr.ndim == 2:
        return _ke_citra(fungsi(arr))
    return _ke_citra(np.stack([fungsi(arr[:, :, c]) for c in range(arr.shape[2])], axis=2))


def _gray(img):
    """Citra -> array grayscale float32."""
    return _ke_array(img.convert("L")).astype(np.float32)


def _cek_kernel_ganjil(k):
    if k < 3 or k % 2 == 0:
        raise ValueError("Ukuran kernel harus bilangan ganjil dan minimal 3 (contoh: 3, 5, 7).")


def _konvolusi(arr, kernel):
    """Konvolusi 2D satu kanal dengan padding tepi (ukuran hasil = ukuran citra asal)."""
    kh, kw = kernel.shape
    pad = ((kh // 2, kh // 2), (kw // 2, kw // 2))
    jendela = sliding_window_view(np.pad(arr, pad, mode="edge"), (kh, kw))
    return np.einsum("ijkl,kl->ij", jendela, kernel[::-1, ::-1])


def _normalisasi(arr):
    """Skala linear agar nilai maksimum menjadi 255."""
    m = arr.max()
    return arr * (255.0 / m) if m > 0 else arr


def _sampel_bilinear(arr, xs, ys):
    """Mengambil nilai citra pada koordinat pecahan (xs, ys) dengan interpolasi bilinear.
    Koordinat di luar citra menghasilkan piksel hitam."""
    h, w = arr.shape[:2]
    valid = (xs >= 0) & (xs <= w - 1) & (ys >= 0) & (ys <= h - 1)
    xs, ys = np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    wx, wy = xs - x0, ys - y0
    if arr.ndim == 3:
        wx, wy, valid = wx[..., None], wy[..., None], valid[..., None]
    a = arr.astype(np.float32)
    atas = a[y0, x0] * (1 - wx) + a[y0, x1] * wx
    bawah = a[y1, x0] * (1 - wx) + a[y1, x1] * wx
    return np.where(valid, atas * (1 - wy) + bawah * wy, 0)
