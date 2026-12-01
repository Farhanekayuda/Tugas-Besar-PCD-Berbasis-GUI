# fungsi noise citra
"""
noise.py - Menu Noise

Isi    : Gaussian, Rayleigh, Erlang (Gamma), Exponential, Uniform, Impulse.
Penulis: Muhammad Radithia Fathir (2407126081)

Setiap fungsi menerima citra PIL (mode 'L' = grayscale atau 'RGB' = berwarna) dan
mengembalikan citra PIL baru.
"""

import numpy as np
from . import bantu
from .bantu import _ke_array, _ke_citra


# 4. NOISE
def _noise_aditif(img, sampel):
    arr = _ke_array(img).astype(np.float32)
    return _ke_citra(arr + sampel(arr.shape))


def noise_gaussian(img, mean, sigma):
    """Gaussian noise N(mean, sigma)."""
    if sigma < 0:
        raise ValueError("Sigma tidak boleh negatif.")
    return _noise_aditif(img, lambda s: bantu.rng.normal(mean, sigma, s))


def noise_rayleigh(img, a):
    """Rayleigh noise dengan parameter skala a."""
    if a <= 0:
        raise ValueError("Parameter a harus lebih besar dari 0.")
    return _noise_aditif(img, lambda s: bantu.rng.rayleigh(a, s))


def noise_erlang(img, k, skala):
    """Erlang (Gamma) noise: bentuk k (bilangan bulat) dan skala."""
    if k < 1 or skala <= 0:
        raise ValueError("Bentuk k harus >= 1 dan skala harus lebih besar dari 0.")
    return _noise_aditif(img, lambda s: bantu.rng.gamma(k, skala, s))


def noise_eksponensial(img, skala):
    """Exponential noise dengan skala (1/lambda)."""
    if skala <= 0:
        raise ValueError("Skala harus lebih besar dari 0.")
    return _noise_aditif(img, lambda s: bantu.rng.exponential(skala, s))


def noise_uniform(img, a, b):
    """Uniform noise pada rentang [a, b]."""
    if a >= b:
        raise ValueError("Batas bawah a harus lebih kecil dari batas atas b.")
    return _noise_aditif(img, lambda s: bantu.rng.uniform(a, b, s))


def noise_impuls(img, p_salt, p_pepper):
    """Impulse (salt-and-pepper) noise dengan peluang salt (putih) dan pepper (hitam) per piksel."""
    if not (0 <= p_salt <= 1 and 0 <= p_pepper <= 1 and p_salt + p_pepper <= 1):
        raise ValueError("Peluang harus 0-1 dan jumlah salt + pepper tidak boleh lebih dari 1.")
    arr = _ke_array(img).copy()
    u = bantu.rng.random(arr.shape[:2])
    arr[u < p_pepper] = 0
    arr[u > 1 - p_salt] = 255
    return _ke_citra(arr)
