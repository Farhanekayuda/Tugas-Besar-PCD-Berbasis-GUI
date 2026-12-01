import tkinter as tk
import webbrowser
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk
import numpy as np

import operasi_citra as oc

NAMA_APLIKASI = "Pengolahan Citra Digital dengan GUI Berbasis Python"
NAMA_TIM = "RFF-2024 A"
TAHUN = "2026"
ANGGOTA = [
    ("Farhan Eka Yuda", "2407111187"),
    ("Muhammad Fikry Efendi", "2407112294"),
    ("Muhammad Radithia Fathir", "2407126081"),
]
LINK_GITHUB = ""      
LINK_YOUTUBE = ""    

MAX_SISI = 1200       
FILTER_CITRA = [("Citra", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.gif *.jfif *.webp"), ("Semua file", "*.*")]



class DialogParameter(tk.Toplevel):
    """Dialog untuk meminta parameter. fields: list of (label, nilai_awal, tipe)
    dengan tipe int / float (kolom angka) atau list pilihan (kolom combobox, hasil berupa string)."""

    def __init__(self, parent, judul, fields):
        super().__init__(parent)
        self.title(judul)
        self.transient(parent)
        self.resizable(False, False)
        self.hasil = None
        self.fields = fields
        self.widgets = []
        for i, (label, awal, tipe) in enumerate(fields):
            ttk.Label(self, text=label).grid(row=i, column=0, sticky="w", padx=12, pady=5)
            if isinstance(tipe, (list, tuple)):
                w = ttk.Combobox(self, values=list(tipe), state="readonly", width=26)
                w.set(awal)
            else:
                w = ttk.Entry(self, width=12)
                w.insert(0, str(awal))
            w.grid(row=i, column=1, padx=12, pady=5, sticky="w")
            self.widgets.append(w)
        tombol = ttk.Frame(self)
        tombol.grid(row=len(fields), column=0, columnspan=2, pady=10)
        ttk.Button(tombol, text="OK", command=self._ok).pack(side="left", padx=5)
        ttk.Button(tombol, text="Batal", command=self.destroy).pack(side="left", padx=5)
        self.bind("<Return>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self.destroy())
        self.wait_visibility()
        self.grab_set()
        self.widgets[0].focus_set()
        self.wait_window(self)

    def _ok(self):
        try:
            self.hasil = [w.get().strip() if isinstance(t, (list, tuple)) else t(w.get().strip())
                          for w, (_, _, t) in zip(self.widgets, self.fields)]
        except ValueError:
            messagebox.showerror("Input tidak valid", "Isi semua kolom dengan angka yang benar.", parent=self)
            return
        self.destroy()


class DialogOperand(tk.Toplevel):
    """Dialog operasi aritmatika: operand berupa konstanta atau citra lain dari file."""

    def __init__(self, parent, judul, konstanta_awal=50.0):
        super().__init__(parent)
        self.title(judul)
        self.transient(parent)
        self.resizable(False, False)
        self.hasil = None
        self.mode = tk.StringVar(value="konstanta")
        ttk.Radiobutton(self, text="Dengan konstanta :", variable=self.mode, value="konstanta").grid(
            row=0, column=0, sticky="w", padx=12, pady=(12, 4))
        self.entry = ttk.Entry(self, width=10)
        self.entry.insert(0, str(konstanta_awal))
        self.entry.grid(row=0, column=1, padx=12, pady=(12, 4))
        ttk.Radiobutton(self, text="Dengan citra lain (pilih file)", variable=self.mode, value="citra").grid(
            row=1, column=0, columnspan=2, sticky="w", padx=12, pady=4)
        tombol = ttk.Frame(self)
        tombol.grid(row=2, column=0, columnspan=2, pady=10)
        ttk.Button(tombol, text="OK", command=self._ok).pack(side="left", padx=5)
        ttk.Button(tombol, text="Batal", command=self.destroy).pack(side="left", padx=5)
        self.bind("<Return>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self.destroy())
        self.wait_visibility()
        self.grab_set()
        self.wait_window(self)

    def _ok(self):
        if self.mode.get() == "konstanta":
            try:
                self.hasil = float(self.entry.get().strip())
            except ValueError:
                messagebox.showerror("Input tidak valid", "Konstanta harus berupa angka.", parent=self)
                return
        else:
            path = filedialog.askopenfilename(parent=self, title="Pilih citra kedua", filetypes=FILTER_CITRA)
            if not path:
                return
            try:
                self.hasil = ImageProcessingApp.muat_citra(path)
            except Exception as err:
                messagebox.showerror("Gagal membuka citra", str(err), parent=self)
                return
        self.destroy()


class DialogKernel(tk.Toplevel):
    """Dialog konvolusi: kernel diketik (baris = baris matriks, nilai dipisah spasi/koma) atau dipilih dari preset."""

    PRESET = {
        "Identitas 3x3": "0 0 0\n0 1 0\n0 0 0",
        "Blur (rata-rata) 3x3": "1 1 1\n1 1 1\n1 1 1",
        "Sharpen 3x3": "0 -1 0\n-1 5 -1\n0 -1 0",
        "Edge detection 3x3": "-1 -1 -1\n-1 8 -1\n-1 -1 -1",
        "Emboss 3x3": "-2 -1 0\n-1 1 1\n0 1 2",
        "Sobel horizontal": "-1 0 1\n-2 0 2\n-1 0 1",
    }

    def __init__(self, parent):
        super().__init__(parent)
        self.title("Convolution")
        self.transient(parent)
        self.resizable(False, False)
        self.hasil = None
        ttk.Label(self, text="Preset kernel :").grid(row=0, column=0, sticky="w", padx=12, pady=(12, 4))
        self.preset = ttk.Combobox(self, values=list(self.PRESET), state="readonly", width=24)
        self.preset.grid(row=0, column=1, padx=12, pady=(12, 4))
        self.preset.bind("<<ComboboxSelected>>", self._pilih_preset)
        ttk.Label(self, text="Matriks kernel (ukuran ganjil) :").grid(row=1, column=0, columnspan=2, sticky="w", padx=12)
        self.teks = tk.Text(self, width=34, height=7, font=("Courier", 11))
        self.teks.grid(row=2, column=0, columnspan=2, padx=12, pady=4)
        self.normal = tk.BooleanVar(value=False)
        ttk.Checkbutton(self, text="Normalisasi (bagi dengan jumlah elemen kernel)", variable=self.normal).grid(
            row=3, column=0, columnspan=2, sticky="w", padx=12)
        tombol = ttk.Frame(self)
        tombol.grid(row=4, column=0, columnspan=2, pady=10)
        ttk.Button(tombol, text="OK", command=self._ok).pack(side="left", padx=5)
        ttk.Button(tombol, text="Batal", command=self.destroy).pack(side="left", padx=5)
        self.preset.current(2)
        self._pilih_preset()
        self.wait_visibility()
        self.grab_set()
        self.wait_window(self)

    def _pilih_preset(self, _=None):
        self.teks.delete("1.0", "end")
        self.teks.insert("1.0", self.PRESET[self.preset.get()])
        self.normal.set(self.preset.get().startswith("Blur"))

    def _ok(self):
        try:
            baris = [b.replace(",", " ").split() for b in self.teks.get("1.0", "end").strip().splitlines() if b.strip()]
            matriks = [[float(v) for v in b] for b in baris]
            if len({len(b) for b in matriks}) != 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Kernel tidak valid", "Setiap baris harus memiliki jumlah angka yang sama.", parent=self)
            return
        self.hasil = (matriks, self.normal.get())
        self.destroy()


# APLIKASI UTAMA
class ImageProcessingApp:

    # Constructor 
    def __init__(self, root):
        self.root = root
        self.root.title(f"{NAMA_APLIKASI} - Copyright \u00a9 {NAMA_TIM} - ({TAHUN})")
        self.root.geometry("1150x700")
        self.root.minsize(780, 500)

        self.asli = None          
        self.sekarang = None      
        self.riwayat = []         
        self.path_simpan = None  
        self._foto = {}          
        self._jadwal = None

        self._buat_menu()
        self._buat_tampilan()
        self.root.bind_all("<Control-o>", lambda e: self.menuOpen_click())
        self.root.bind_all("<Control-s>", lambda e: self.menuSave_click())
        self.root.bind_all("<Control-z>", lambda e: self.undo())
        self._status("Silakan buka citra melalui menu File > Open...")

    # Struktur Menu 
    def _buat_menu(self):
        self.menuBar = tk.Menu(self.root, tearoff=False)
        self.root.config(menu=self.menuBar)

        def menu_baru(nama, induk):
            m = tk.Menu(induk, tearoff=False)
            induk.add_cascade(label=nama, menu=m)
            return m

        def op(menu, label, fungsi, params=None):
            """Item menu: jalankan fungsi operasi pada citra saat ini (dialog parameter bila ada)."""
            menu.add_command(label=label, command=lambda: self.jalankan(label, fungsi, params))

        def op_dua(menu, label, fungsi):
            """Item menu: operasi yang butuh citra kedua (dipilih dari file)."""
            menu.add_command(label=label, command=lambda: self.jalankan_dua_citra(label, fungsi))

        def op_aritmatika(menu, label, fungsi, awal):
            menu.add_command(label=label, command=lambda: self.jalankan_aritmatika(label, fungsi, awal))

        def op_warna(menu, model):
            menu.add_command(label=model, command=lambda: self.tampil_komponen(model))

        # File
        self.menuFile = menu_baru("File", self.menuBar)
        self.menuFile.add_command(label="Open...", accelerator="Ctrl+O", command=self.menuOpen_click)
        self.menuFile.add_command(label="Save", accelerator="Ctrl+S", command=self.menuSave_click)
        self.menuFile.add_command(label="Save As", command=self.menuSaveAs_click)
        self.menuFile.add_separator()
        self.menuFile.add_command(label="Exit", command=self.menuExit_click)

        # Basic Ops 
        self.menuBasicOps = menu_baru("Basic Ops", self.menuBar)
        op(self.menuBasicOps, "Negative", oc.negatif)

        self.menuArithmetic = menu_baru("Arithmetic", self.menuBasicOps)
        op_aritmatika(self.menuArithmetic, "Add (+)", oc.tambah, 50)
        op_aritmatika(self.menuArithmetic, "Subtract (-)", oc.kurang, 50)
        op_aritmatika(self.menuArithmetic, "Multiply (*)", oc.kali, 1.5)
        op_aritmatika(self.menuArithmetic, "Divide (/)", oc.bagi, 2)

        self.menuBoolean = menu_baru("Boolean", self.menuBasicOps)
        op(self.menuBoolean, "NOT", oc.bool_not)
        op_dua(self.menuBoolean, "AND", oc.bool_and)
        op_dua(self.menuBoolean, "OR", oc.bool_or)
        op_dua(self.menuBoolean, "XOR", oc.bool_xor)

        self.menuGeometrics = menu_baru("Geometrics", self.menuBasicOps)
        op(self.menuGeometrics, "Translation", oc.translasi,
           [("Geser X (piksel, + = kanan)", 50, int), ("Geser Y (piksel, + = bawah)", 30, int)])
        op(self.menuGeometrics, "Rotation", oc.rotasi, [("Sudut (derajat, + = berlawanan jarum jam)", 45.0, float)])
        op(self.menuGeometrics, "Zooming", oc.zoom, [("Skala X", 1.5, float), ("Skala Y", 1.5, float)])
        op(self.menuGeometrics, "Flipping", oc.flipping,
           [("Arah flipping", "Horizontal", ["Horizontal", "Vertikal", "Horizontal + Vertikal"])])
        op(self.menuGeometrics, "Cropping", oc.cropping, lambda img: [
            ("x1 (kiri)", int(0.2 * img.width), int), ("y1 (atas)", int(0.2 * img.height), int),
            ("x2 (kanan)", int(0.8 * img.width), int), ("y2 (bawah)", int(0.8 * img.height), int)])

        op(self.menuBasicOps, "Thresholding", oc.thresholding, [("Nilai threshold (0-255)", 127, int)])
        self.menuBasicOps.add_command(label="Convolution", command=self.jalankan_konvolusi)
        op(self.menuBasicOps, "Fourier Transform", oc.fourier_spektrum)

        self.menuColouring = menu_baru("Colouring", self.menuBasicOps)
        op(self.menuColouring, "Binary", oc.thresholding, [("Nilai threshold (0-255)", 127, int)])
        op(self.menuColouring, "Grayscale", oc.grayscale)
        for model in ("RGB", "HSV", "CMY", "YUV", "YIQ"):
            op_warna(self.menuColouring, model)
        op(self.menuColouring, "Pseudo", oc.pseudo_warna)

        # Enhancement
        self.menuEnhancement = menu_baru("Enhancement", self.menuBar)
        op(self.menuEnhancement, "Brightness", oc.brightness, [("Nilai (-255 s/d 255)", 50, int)])
        op(self.menuEnhancement, "Contrast", oc.contrast, [("L min (0-255)", 0, int), ("L max (0-255)", 255, int)])
        op(self.menuEnhancement, "Hist. Equalization", oc.hist_equalization)

        self.menuSmoothing = menu_baru("Smoothing", self.menuEnhancement)
        smSpatial = menu_baru("Spatial Domain", self.menuSmoothing)
        op(smSpatial, "Lowpass Filtering", oc.lowpass_filtering,
           [("Jenis", "Mean", ["Mean", "Gaussian"]), ("Ukuran kernel (ganjil)", 5, int), ("Sigma (khusus Gaussian)", 1.0, float)])
        op(smSpatial, "Median Filtering", oc.median_filtering, [("Ukuran kernel (ganjil)", 3, int)])
        smFreq = menu_baru("Frequency Domain", self.menuSmoothing)
        op(smFreq, "ILPF", oc.ilpf, [("Frekuensi cutoff D0", 40.0, float)])
        op(smFreq, "BLPF", oc.blpf, [("Frekuensi cutoff D0", 40.0, float), ("Orde n", 2, int)])

        self.menuSharpening = menu_baru("Sharpening", self.menuEnhancement)
        shSpatial = menu_baru("Spatial Domain", self.menuSharpening)
        op(shSpatial, "Highpass Filtering", oc.highpass_filtering)
        op(shSpatial, "Highboost Filtering", oc.highboost_filtering, [("Faktor penguatan A (>= 1)", 2.0, float)])
        shFreq = menu_baru("Frequency Domain", self.menuSharpening)
        op(shFreq, "IHPF", oc.ihpf, [("Frekuensi cutoff D0", 30.0, float)])
        op(shFreq, "BHPF", oc.bhpf, [("Frekuensi cutoff D0", 30.0, float), ("Orde n", 2, int)])

        op(self.menuEnhancement, "Geometrics correction", oc.koreksi_geometri,
           [("Jenis koreksi", "Radial (barrel/pincushion)", ["Radial (barrel/pincushion)", "Shear Horizontal", "Shear Vertikal"]),
            ("Besar koreksi k (contoh 0.2 / -0.2)", 0.2, float)])

        # Noise
        self.menuNoise = menu_baru("Noise", self.menuBar)
        op(self.menuNoise, "Gaussian Noise", oc.noise_gaussian, [("Mean", 0.0, float), ("Sigma", 20.0, float)])
        op(self.menuNoise, "Rayleigh Noise", oc.noise_rayleigh, [("Parameter a", 20.0, float)])
        op(self.menuNoise, "Erlang (Gamma) Noise", oc.noise_erlang, [("Bentuk k (bulat)", 2, int), ("Skala", 10.0, float)])
        op(self.menuNoise, "Exponential Noise", oc.noise_eksponensial, [("Skala (1/lambda)", 15.0, float)])
        op(self.menuNoise, "Uniform Noise", oc.noise_uniform, [("Batas bawah a", -30.0, float), ("Batas atas b", 30.0, float)])
        op(self.menuNoise, "Impulse Noise", oc.noise_impuls, [("Peluang salt (putih)", 0.03, float), ("Peluang pepper (hitam)", 0.03, float)])

        # Edge Detection
        self.menuEdge = menu_baru("Edge Detection", self.menuBar)
        d1 = menu_baru("1'st Differential Gradient", self.menuEdge)
        op(d1, "Sobel", oc.sobel)
        op(d1, "Prewitt", oc.prewitt)
        op(d1, "Robert", oc.robert)
        d2 = menu_baru("2'nd Differential Gradient", self.menuEdge)
        op(d2, "Laplacian", oc.laplacian)
        op(d2, "Laplacian of Gaussian (LoG)", oc.log_edge, [("Sigma", 1.5, float)])
        op(d2, "Canny", oc.canny, [("Sigma (Gaussian)", 1.0, float), ("Ambang rendah", 30.0, float), ("Ambang tinggi", 90.0, float)])
        op(self.menuEdge, "Compass", oc.compass)

        # Segmentation 
        self.menuSegmentation = menu_baru("Segmentation", self.menuBar)
        op(self.menuSegmentation, "Global Thresholding", oc.segmentasi_global, [("Nilai threshold (0-255)", 127, int)])
        op(self.menuSegmentation, "Otsu Thresholding", oc.segmentasi_otsu)
        op(self.menuSegmentation, "Adaptive Thresholding", oc.segmentasi_adaptif,
           [("Ukuran blok (ganjil)", 15, int), ("Konstanta C", 5.0, float)])
        op(self.menuSegmentation, "K-Means Clustering", oc.segmentasi_kmeans, [("Jumlah klaster k", 3, int), ("Iterasi", 10, int)])

        # About
        self.menuAbout = menu_baru("About", self.menuBar)
        self.menuAbout.add_command(label="Info Tim developer", command=self.menuInfoTim_click)
        self.menuAbout.add_separator()
        self.menuAbout.add_command(label="Tutorial :", state="disabled")
        self.menuAbout.add_command(label="\u2713 Link Github", command=lambda: self._buka_link("Github", LINK_GITHUB))
        self.menuAbout.add_command(label="\u2713 Link Youtube", command=lambda: self._buka_link("Youtube", LINK_YOUTUBE))

    # ---------------- tampilan ----------------
    def _buat_tampilan(self):
        # toolbar kecil: Undo, Reset, Histogram
        bar = ttk.Frame(self.root, padding=(8, 6, 8, 0))
        bar.pack(fill="x")
        ttk.Button(bar, text="Undo (Ctrl+Z)", command=self.undo).pack(side="left", padx=2)
        ttk.Button(bar, text="Reset ke Citra Asli", command=self.reset).pack(side="left", padx=2)
        ttk.Button(bar, text="Hasil jadi Citra Asli", command=self.jadikan_asli).pack(side="left", padx=2)
        ttk.Button(bar, text="Histogram", command=self.tampil_histogram).pack(side="left", padx=2)

        utama = ttk.Frame(self.root, padding=8)
        utama.pack(fill="both", expand=True)
        utama.columnconfigure((0, 1), weight=1, uniform="panel")
        utama.rowconfigure(0, weight=1)

        self.panel = {}
        for kolom, (kunci, judul) in enumerate((("asli", "Citra Asli"), ("hasil", "Citra Hasil"))):
            bingkai = ttk.LabelFrame(utama, text=judul)
            bingkai.grid(row=0, column=kolom, sticky="nsew", padx=4)
            bingkai.pack_propagate(False)
            label = ttk.Label(bingkai, anchor="center")
            label.pack(fill="both", expand=True)
            bingkai.bind("<Configure>", lambda e: self._jadwalkan_segar())
            self.panel[kunci] = (bingkai, label)

        self.status = tk.StringVar()
        ttk.Label(self.root, textvariable=self.status, relief="sunken", anchor="w", padding=(6, 2)).pack(fill="x", side="bottom")

    def _status(self, teks):
        self.status.set(teks)

    def _info_status(self, awal):
        if self.sekarang is not None:
            self._status(f"{awal}   |   Ukuran: {self.sekarang.width} x {self.sekarang.height}   |   Mode: "
                         f"{'Grayscale' if self.sekarang.mode == 'L' else 'RGB'}")

    def _jadwalkan_segar(self):
        if self._jadwal is None:
            self._jadwal = self.root.after(60, self._segarkan)

    def _segarkan(self):
        self._jadwal = None
        self._tampilkan("asli", self.asli)
        self._tampilkan("hasil", self.sekarang)

    def _tampilkan(self, kunci, img):
        bingkai, label = self.panel[kunci]
        if img is None:
            label.configure(image="")
            self._foto.pop(kunci, None)
            return
        lebar, tinggi = max(bingkai.winfo_width() - 16, 50), max(bingkai.winfo_height() - 28, 50)
        skala = min(lebar / img.width, tinggi / img.height, 1.0)
        ukuran = (max(1, int(img.width * skala)), max(1, int(img.height * skala)))
        tampil = img if ukuran == img.size else img.resize(ukuran, Image.LANCZOS)
        foto = ImageTk.PhotoImage(tampil)
        self._foto[kunci] = foto
        label.configure(image=foto)

    # ---------------- menu File ----------------
    @staticmethod
    def muat_citra(path):
        """Membaca file citra -> mode 'L' atau 'RGB'; diperkecil jika terlalu besar."""
        img = Image.open(path)
        img.load()
        img = img.convert("L" if img.mode in ("L", "1") else "RGB")
        if max(img.size) > MAX_SISI:
            img.thumbnail((MAX_SISI, MAX_SISI), Image.LANCZOS)
        return img

    def menuOpen_click(self):
        path = filedialog.askopenfilename(title="Open", filetypes=FILTER_CITRA)
        if not path:
            return
        try:
            img = self.muat_citra(path)
        except Exception as err:
            messagebox.showerror("Gagal membuka citra", str(err))
            return
        self.asli, self.sekarang, self.riwayat, self.path_simpan = img, img.copy(), [], None
        self._segarkan()
        self._info_status("Dibuka: " + path.replace("\\", "/").split("/")[-1])

    def menuSave_click(self):
        """Save: simpan ke file yang sama bila sudah pernah disimpan, jika belum -> Save As."""
        if self.sekarang is None:
            messagebox.showwarning("Belum ada citra", "Tidak ada citra hasil untuk disimpan.")
        elif self.path_simpan is None:
            self.menuSaveAs_click()
        else:
            self._simpan_ke(self.path_simpan)

    def menuSaveAs_click(self):
        if self.sekarang is None:
            messagebox.showwarning("Belum ada citra", "Tidak ada citra hasil untuk disimpan.")
            return
        path = filedialog.asksaveasfilename(title="Save As", defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")])
        if path:
            self._simpan_ke(path)

    def _simpan_ke(self, path):
        try:
            self.sekarang.save(path)
            self.path_simpan = path
            self._status("Hasil disimpan: " + path)
        except Exception as err:
            messagebox.showerror("Gagal menyimpan", str(err))

    def menuExit_click(self):
        self.root.destroy()

    # ---------------- toolbar: undo / reset ----------------
    def _simpan_riwayat(self):
        self.riwayat.append(self.sekarang.copy())
        if len(self.riwayat) > 20:
            self.riwayat.pop(0)

    def undo(self):
        if not self.riwayat:
            self._status("Tidak ada yang bisa di-undo.")
            return
        self.sekarang = self.riwayat.pop()
        self._segarkan()
        self._info_status("Undo")

    def reset(self):
        if self.asli is None:
            return
        self._simpan_riwayat()
        self.sekarang = self.asli.copy()
        self._segarkan()
        self._info_status("Dikembalikan ke citra asli")

    def jadikan_asli(self):
        if self.sekarang is None:
            return
        self.asli = self.sekarang.copy()
        self._segarkan()
        self._status("Hasil dijadikan citra asli yang baru.")

    # ---------------- menjalankan operasi ----------------
    def _butuh_citra(self):
        if self.sekarang is None:
            messagebox.showwarning("Belum ada citra", "Buka citra terlebih dahulu (File > Open...).")
            return False
        return True

    def _terapkan(self, label, fungsi, *argumen):
        try:
            hasil = fungsi(self.sekarang, *argumen)
        except ValueError as err:
            messagebox.showerror("Parameter tidak valid", str(err))
            return
        except Exception as err:
            messagebox.showerror("Terjadi kesalahan", f"{label}\n\n{err}")
            return
        self._simpan_riwayat()
        self.sekarang = hasil
        self._segarkan()
        self._info_status(label)

    def jalankan(self, label, fungsi, params=None):
        """Menjalankan fungsi operasi pada citra saat ini (dengan dialog parameter bila ada)."""
        if not self._butuh_citra():
            return
        nilai = []
        if params is not None:
            fields = params(self.sekarang) if callable(params) else params
            dlg = DialogParameter(self.root, label, fields)
            if dlg.hasil is None:
                return
            nilai = dlg.hasil
        self._terapkan(label, fungsi, *nilai)

    def jalankan_dua_citra(self, label, fungsi):
        """Operasi yang membutuhkan citra kedua (dipilih dari file)."""
        if not self._butuh_citra():
            return
        path = filedialog.askopenfilename(title=f"{label} - pilih citra kedua", filetypes=FILTER_CITRA)
        if not path:
            return
        try:
            kedua = self.muat_citra(path)
        except Exception as err:
            messagebox.showerror("Gagal membuka citra kedua", str(err))
            return
        self._terapkan(label, fungsi, kedua)

    def jalankan_aritmatika(self, label, fungsi, awal):
        """Operasi aritmatika dengan konstanta atau citra lain."""
        if not self._butuh_citra():
            return
        dlg = DialogOperand(self.root, label, awal)
        if dlg.hasil is None:
            return
        self._terapkan(label, fungsi, dlg.hasil)

    def jalankan_konvolusi(self):
        """Menu Convolution: kernel diketik / dipilih dari preset."""
        if not self._butuh_citra():
            return
        dlg = DialogKernel(self.root)
        if dlg.hasil is None:
            return
        self._terapkan("Convolution", oc.konvolusi_kernel, *dlg.hasil)

    # ---------------- jendela tambahan ----------------
    def tampil_komponen(self, model):
        """Menu Colouring (RGB/HSV/CMY/YUV/YIQ): tampilkan komponen model warna di jendela baru."""
        if not self._butuh_citra():
            return
        komponen = oc.komponen_warna(self.sekarang, model)
        jendela = tk.Toplevel(self.root)
        jendela.title(f"Komponen warna {model}")
        jendela._foto = []
        for kolom, (nama, arr) in enumerate(komponen):
            if model == "RGB":                       # beri warna pada kanal R/G/B
                rgb = np.zeros(arr.shape + (3,), np.uint8)
                rgb[:, :, kolom] = arr
                img = Image.fromarray(rgb, "RGB")
            else:
                img = Image.fromarray(arr, "L")
            img.thumbnail((300, 300))
            foto = ImageTk.PhotoImage(img)
            jendela._foto.append(foto)
            ttk.Label(jendela, image=foto).grid(row=0, column=kolom, padx=6, pady=(8, 2))
            ttk.Label(jendela, text=f"Kanal {nama}").grid(row=1, column=kolom, pady=(0, 8))
        self._status(f"Komponen warna {model} ditampilkan")

    def tampil_histogram(self):
        if not self._butuh_citra():
            return
        data = oc.hitung_histogram(self.sekarang)
        jendela = tk.Toplevel(self.root)
        jendela.title("Histogram Citra Hasil")
        jendela.resizable(False, False)
        W, H, M = 540, 300, 30
        kanvas = tk.Canvas(jendela, width=W, height=H, bg="white")
        kanvas.pack(padx=8, pady=8)
        puncak = max(int(v.max()) for v in data.values()) or 1
        kanvas.create_line(M, H - M, W - 10, H - M)
        kanvas.create_line(M, 10, M, H - M)
        for i in (0, 64, 128, 192, 255):
            x = M + i * (W - M - 10) / 255
            kanvas.create_line(x, H - M, x, H - M + 4)
            kanvas.create_text(x, H - M + 14, text=str(i), font=("Arial", 8))
        kanvas.create_text(M - 4, 12, text=str(puncak), anchor="e", font=("Arial", 8))
        kanvas.create_text(M - 4, H - M, text="0", anchor="e", font=("Arial", 8))
        warna = {"Gray": "#555555", "R": "#d62728", "G": "#2ca02c", "B": "#1f77b4"}
        for nama, hist in data.items():
            titik = []
            for i, v in enumerate(hist):
                titik += [M + i * (W - M - 10) / 255, (H - M) - int(v) / puncak * (H - M - 10)]
            kanvas.create_line(*titik, fill=warna[nama], width=1.5)
        ttk.Label(jendela, text=f"Kanal: {'  '.join(data)}   |   Sumbu x: intensitas 0-255, sumbu y: jumlah piksel").pack(pady=(0, 8))

    # ---------------- menu About ----------------
    def menuInfoTim_click(self):
        daftar = "\n".join(f"  {i}. {n} ({nim})" for i, (n, nim) in enumerate(ANGGOTA, 1))
        messagebox.showinfo("Info Tim developer",
                            f"{NAMA_APLIKASI}\nCopyright \u00a9 {NAMA_TIM} - ({TAHUN})\n\nAnggota tim:\n{daftar}\n\n"
                            "Mata kuliah Pengolahan Citra Digital\nDibuat dengan tkinter, Pillow, dan NumPy.")

    def _buka_link(self, nama, link):
        if not link:
            messagebox.showinfo(f"Link {nama}", f"Link {nama} belum diisi.\nIsi konstanta LINK_{nama.upper()} di bagian atas main.py.")
        else:
            webbrowser.open(link)


# Awal Program Utama
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageProcessingApp(root)
    root.mainloop()
# Akhir Program Utama
