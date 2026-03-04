"""
Heatmap Digitizer - Single file stable base

- Tabs 1..6
- Fixed zoom (no half black), consistent global state
- Tab3: sub-tabs (Colorbar / Manual anchors / Erase), click works
- Tab4: zoom shows ROI and masks rectangles
- Tab5: sub-tabs + draggable colorbar + "Fix white at center"
- Tab6: right sub-tabs (4 figs + per-figure), left sub-tabs (cuts + styling),
        add manual cut values (nearest or interp), draggable legend


"""

'''
Author: Pierrick Lample
'''


import os
import math
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from dataclasses import dataclass, field
from PIL import Image, ImageTk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm
from matplotlib import cm
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

try:
    from scipy.interpolate import PchipInterpolator
    _HAS_PCHIP = True
except Exception:
    PchipInterpolator = None
    _HAS_PCHIP = False





# =========================
# Small utils
# =========================

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def parse_float(s):
    try:
        return float(str(s).strip())
    except Exception:
        return None

def parse_scale(s):
    s = (s or "linear").strip().lower()
    return "log" if s == "log" else "linear"

def _try_float(s: str):
    s = (s or "").strip()
    if s == "":
        return None
    try:
        return float(s)
    except Exception:
        return None

def _nearest_index(arr, val):
    arr = np.asarray(arr, float)
    return int(np.argmin(np.abs(arr - float(val))))

def _edges(v):
    v = np.asarray(v, float)
    if v.size < 2:
        return np.array([v[0] - 0.5, v[0] + 0.5], float)
    dv = np.diff(v)
    e0 = v[0] - dv[0] / 2.0
    e1 = v[-1] + dv[-1] / 2.0
    return np.concatenate([[e0], (v[:-1] + v[1:]) / 2.0, [e1]])


def rgb_from_name(name: str):
    m = {
        "red": (255, 0, 0),
        "black": (0, 0, 0),
        "blue": (0, 0, 255),
        "cyan": (0, 255, 255),
        "magenta": (255, 0, 255),
        "yellow": (255, 255, 0),
        "white": (255, 255, 255),
        "green": (0, 200, 0),
        "orange": (255, 140, 0),
        "lime": (0, 255, 0),
    }
    return m.get((name or "red").lower(), (255, 0, 0))


def _interp_nan_1d(x, v):
    """Linear interpolation to fill NaNs in 1D array v (same length as x)."""
    x = np.asarray(x, float)
    v = np.asarray(v, float)
    if v.ndim != 1:
        raise ValueError("_interp_nan_1d expects 1D")
    m = np.isfinite(v)
    if m.sum() < 2:
        return v
    out = v.copy()
    out[~m] = np.interp(x[~m], x[m], v[m])
    return out




# =========================
# Less small utils
# =========================


def _rgb_to_bin_index(rgb_u8: np.ndarray, bits: int = 5) -> np.ndarray:
    """
    rgb_u8: (..., 3) uint8
    returns: (...) int32 indices in [0, 2^(3*bits)-1]
    """
    shift = 8 - bits
    r = (rgb_u8[..., 0] >> shift).astype(np.int32)
    g = (rgb_u8[..., 1] >> shift).astype(np.int32)
    b = (rgb_u8[..., 2] >> shift).astype(np.int32)
    return (r << (2 * bits)) + (g << bits) + b


def build_quantized_rgb_lut(lut_rgb_u8: np.ndarray, lut_z: np.ndarray, bits: int = 5, chunk: int = 2048) -> np.ndarray:
    """
    Build a fast lookup table: bin_index -> z
    bins: 2^(3*bits) entries

    lut_rgb_u8: (N,3) uint8
    lut_z: (N,) float

    Returns bin_lut: (2^(3*bits),) float32
    """
    lut_rgb = lut_rgb_u8.astype(np.int16)
    lut_z = np.asarray(lut_z, dtype=np.float32)

    nb = 1 << bits
    # Create all bin representative RGB values at bin centers
    # center value in [0..255] ~ (i + 0.5) / nb
    centers = (np.arange(nb, dtype=np.float32) + 0.5) * (256.0 / nb)
    centers = np.clip(centers, 0, 255).astype(np.uint8)

    rr, gg, bb = np.meshgrid(centers, centers, centers, indexing="ij")
    bins_rgb = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3).astype(np.int16)  # (M,3)
    M = bins_rgb.shape[0]
    N = lut_rgb.shape[0]

    out = np.empty((M,), dtype=np.float32)

    # Chunk over bins to limit memory
    for s in range(0, M, chunk):
        e = min(M, s + chunk)
        B = bins_rgb[s:e]  # (m,3)
        # compute d2 to all LUT points: (m,N)
        d2 = np.sum((B[:, None, :] - lut_rgb[None, :, :]) ** 2, axis=2).astype(np.int32)
        idx = np.argmin(d2, axis=1).astype(np.int32)
        out[s:e] = lut_z[idx]

    return out


def _fill_nan_along_axis_bracket(Z: np.ndarray, axis: int = 0, max_dist: int | None = None) -> np.ndarray:
    """
    Remplit les NaN en "bracketing":
    - pour chaque ligne/colonne 1D, on trouve chaque segment de NaN
      et on interpole linéairement entre le point valide avant et après.
    - Si un segment est au bord (pas de point valide d'un côté), on ne remplit pas.
    - max_dist (optionnel) limite la distance de recherche (en indices).
    """
    Z = np.asarray(Z, float)
    out = Z.copy()

    if axis == 1:
        # on travaille ligne par ligne => transpose pour réutiliser le code axis=0
        outT = _fill_nan_along_axis_bracket(out.T, axis=0, max_dist=max_dist)
        return outT.T

    # axis == 0 : on travaille colonne par colonne (dimension 0 = y, dim 1 = x)
    H, W = out.shape
    for j in range(W):
        col = out[:, j]
        isn = np.isnan(col)
        if not np.any(isn):
            continue

        # indices
        idx = np.arange(H)
        # positions valides
        valid = ~isn
        if np.sum(valid) < 2:
            # pas assez de points pour interpoler
            continue

        # repère les segments de NaN
        # start = transitions valid->nan, end = transitions nan->valid
        # on fait ça simplement via diff sur isn (cast int)
        d = np.diff(isn.astype(np.int8))
        starts = np.where(d == 1)[0] + 1
        ends   = np.where(d == -1)[0] + 1

        # cas si ça commence par NaN
        if isn[0]:
            starts = np.r_[0, starts]
        # cas si ça finit par NaN
        if isn[-1]:
            ends = np.r_[ends, H]

        # pour chaque segment [s:e[
        for s, e in zip(starts, ends):
            # il faut un point valide juste avant s (>=0) et juste après e-1 (<H)
            left = s - 1
            right = e
            if left < 0 or right >= H:
                continue
            if np.isnan(col[left]) or np.isnan(col[right]):
                continue

            if max_dist is not None:
                if (s - left) > max_dist or (right - (e - 1)) > max_dist:
                    continue

            v0 = col[left]
            v1 = col[right]
            n = (right - left)
            if n <= 1:
                continue

            # interpolation linéaire sur les indices left..right
            # fill positions s..e-1
            t = (idx[s:e] - left) / float(n)
            out[s:e, j] = v0 + (v1 - v0) * t

    return out


def fill_gaps_after_erase(Z: np.ndarray, along: str = "y", max_dist: int | None = None, passes: int = 1) -> np.ndarray:
    """
    C2: fill gaps "bracket" sur NaN (zones effacées).

    along:
      - "y"         : vertical bracket fill (au-dessus/au-dessous) pour chaque colonne x
      - "x"         : horizontal bracket fill (gauche/droite) pour chaque ligne y
      - "x_then_y"  : d'abord x puis y
      - "y_then_x"  : d'abord y puis x

    passes:
      - nombre de passes successives (utile si des NaN se propagent / trous complexes)
    """
    along = (along or "y").strip().lower()
    out = np.asarray(Z, float)

    passes = int(passes or 1)
    passes = max(1, min(50, passes))  # garde-fou

    for _ in range(passes):
        if along == "y":
            out = _fill_nan_along_axis_bracket(out, axis=0, max_dist=max_dist)
        elif along == "x":
            out = _fill_nan_along_axis_bracket(out, axis=1, max_dist=max_dist)
        elif along == "y_then_x":
            out = _fill_nan_along_axis_bracket(out, axis=0, max_dist=max_dist)
            out = _fill_nan_along_axis_bracket(out, axis=1, max_dist=max_dist)
        else:
            # default x_then_y
            out = _fill_nan_along_axis_bracket(out, axis=1, max_dist=max_dist)
            out = _fill_nan_along_axis_bracket(out, axis=0, max_dist=max_dist)

    return out


def _interp_1d_fill_nan(arr_1d: np.ndarray) -> np.ndarray:
    """
    Remplit les NaN dans un vecteur 1D par interpolation linéaire entre voisins valides.
    - Remplit les runs internes.
    - Les NaN en bord restent NaN (pas d'extrapolation).
    """
    a = np.asarray(arr_1d, float)
    out = a.copy()
    n = out.size
    if n < 2:
        return out

    isn = np.isnan(out)
    if not isn.any():
        return out

    idx = np.arange(n)
    valid = ~isn
    if valid.sum() < 2:
        return out  # pas assez de points pour interpoler

    # interpolation uniquement où NaN ET entre deux valides (np.interp extrapole,
    # donc on limite ensuite en remettant NaN aux bords si besoin)
    out[isn] = np.interp(idx[isn], idx[valid], out[valid])

    # annule l'extrapolation aux bords
    first = idx[valid][0]
    last  = idx[valid][-1]
    out[:first] = np.nan
    out[last+1:] = np.nan
    return out

def build_rgb_quant_table(lut_rgb: np.ndarray, lut_z: np.ndarray, qbits: int = 5):
    """
    Construit une table (2^q)^3 qui mappe RGB quantifié -> z (nearest LUT point).
    qbits=5 => 32^3 = 32768 bins (rapide et léger).
    """
    q = 2 ** qbits
    # quantize LUT rgb
    rgb = lut_rgb.astype(np.int16)
    rq = (rgb[:, 0] * (q-1) // 255).astype(np.int16)
    gq = (rgb[:, 1] * (q-1) // 255).astype(np.int16)
    bq = (rgb[:, 2] * (q-1) // 255).astype(np.int16)
    idx = (rq * q + gq) * q + bq  # [0..q^3-1]

    # pour chaque bin, on prend le LUT point le plus proche en RGB quantifié
    # on fait ça en "best so far"
    table = np.full(q**3, np.nan, dtype=float)
    best_d = np.full(q**3, np.inf, dtype=float)

    # distance en espace quantifié
    for k in range(rgb.shape[0]):
        bi = int(idx[k])
        # distance 0 pour ce bin, on priorise
        if 0.0 < best_d[bi]:
            best_d[bi] = 0.0
            table[bi] = float(lut_z[k])

    # bins non remplis: on fait un fallback simple en diffusant par voisinage (2 passes)
    # (ça évite des trous si LUT pas dense)
    q3 = q**3
    for _ in range(2):
        for bi in range(q3):
            if np.isfinite(table[bi]):
                continue
            b = bi % q
            g = (bi // q) % q
            r = (bi // (q*q)) % q
            neigh = []
            for dr,dg,db in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
                rr,gg,bb = r+dr, g+dg, b+db
                if 0 <= rr < q and 0 <= gg < q and 0 <= bb < q:
                    nbi = (rr*q + gg)*q + bb
                    if np.isfinite(table[nbi]):
                        neigh.append(table[nbi])
            if neigh:
                table[bi] = float(np.nanmean(neigh))
    return table, qbits


# =========================
# Data containers
# =========================
@dataclass
class AxisCalib:
    x1_pix: tuple[int, int] | None = None
    x1_val: float | None = None
    x2_pix: tuple[int, int] | None = None
    x2_val: float | None = None

    y1_pix: tuple[int, int] | None = None
    y1_val: float | None = None
    y2_pix: tuple[int, int] | None = None
    y2_val: float | None = None

    x_scale: str = "linear"
    y_scale: str = "linear"
    x_label: str = "x"
    y_label: str = "y"

    x1_pix: tuple[int,int] | None = None
    x2_pix: tuple[int,int] | None = None
    y1_pix: tuple[int,int] | None = None
    y2_pix: tuple[int,int] | None = None
    x1_val: float | None = None
    x2_val: float | None = None
    y1_val: float | None = None
    y2_val: float | None = None

    # --- NEW: advanced log ticks (optional)
    x_use_log_ticks: bool = False
    y_use_log_ticks: bool = False
    x_log_ticks_pix: list[float] = field(default_factory=list)  # pixel positions (x)
    x_log_ticks_val: list[float] = field(default_factory=list)  # physical values
    y_log_ticks_pix: list[float] = field(default_factory=list)  # pixel positions (y)
    y_log_ticks_val: list[float] = field(default_factory=list)  # physical values

    def clear_log_ticks(self, axis: str):
        if axis == "x":
            self.x_log_ticks_pix.clear()
            self.x_log_ticks_val.clear()
        else:
            self.y_log_ticks_pix.clear()
            self.y_log_ticks_val.clear()

    def ok(self):
        # ton ok() existant, garde-le
        return (self.x1_pix and self.x2_pix and self.y1_pix and self.y2_pix
                and self.x1_val is not None and self.x2_val is not None
                and self.y1_val is not None and self.y2_val is not None)

@dataclass
class ZCalibState:
    mode: str = "colorbar"  # "colorbar" or "manual_points"
    cb_roi: tuple[int,int,int,int] | None = None
    cb_top_val: float | None = None
    cb_bot_val: float | None = None
    cb_orientation: str = "vertical"
    cb_samples: int = 256
    
    # fast RGB->Z (quantized)
    bin_bits: int = 5
    bin_lut: np.ndarray | None = None  # (2^(3*bits),) float32

    # colorbar anchor points (t->z)
    cb_anchors: list[dict] = field(default_factory=list)  # [{"t":..., "z":...}]

    # final LUT used for mapping RGB->Z
    lut_rgb: np.ndarray | None = None  # (N,3) uint8
    lut_z: np.ndarray | None = None    # (N,) float

    # manual anchors (rgb->z)
    anchors: list[dict] = field(default_factory=list)  # [{"rgb":[r,g,b], "z":float}]

    # IDW params for manual LUT
    manual_k: int = 4
    manual_power: float = 2.0
    manual_samples: int = 256

    # erase-by-color
    erase_enabled: bool = False
    erase_tol: float = 30.0
    erase_colors: list[dict] = field(default_factory=list)  # [{"rgb":[..], "tol":.., "enabled":True}]
    
    # fill gaps after erase (Tab5 option)
    erase_fill_gaps: bool = False
    erase_fill_mode: str = "y"          # "x", "y", "x_then_y"
    erase_fill_passes: int = 2          # nombre d’itérations


    def ok(self):
        if self.mode == "colorbar":
            return (self.cb_roi is not None and self.cb_top_val is not None and self.cb_bot_val is not None
                    and self.lut_rgb is not None and self.lut_z is not None)
        else:
            return (len(self.anchors) >= 2 and self.lut_rgb is not None and self.lut_z is not None)




@dataclass
class HeatmapROI:
    roi: tuple[int,int,int,int] | None = None
    masks: list[tuple[int,int,int,int]] = field(default_factory=list)

    def ok(self):
        return self.roi is not None


# ============================================================
# ZoomWidget (FIXED: no half-black, always centered on canvas)
# ============================================================
class ZoomWidget(ttk.Frame):
    def __init__(self, parent, *, min_zoom=3, min_crop_side=15, title="Zoom"):
        super().__init__(parent)
        self.min_zoom = int(min_zoom)
        self.min_crop_side = int(min_crop_side)

        self.header = ttk.Label(self, text=title)
        self.header.pack(fill="x", pady=(0, 4))
        
        self._last_img = None
        self._last_cursor = None

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)

        self.cnv = tk.Canvas(body, bg="#000000", highlightthickness=1, highlightbackground="#333333")
        self.cnv.pack(side="left", fill="both", expand=True)

        self.zoom_var = tk.IntVar(value=max(self.min_zoom, 6))

        self.slider = ttk.Scale(body, from_=20, to=self.min_zoom, orient="vertical", command=self._on_slider)
        self.slider.set(self.zoom_var.get())
        self.slider.pack(side="left", padx=(10, 0), fill="y")

        self._photo = None
        self._last_img = None
        self._last_cursor = None
        self._overlay_pixels_global = []
        self._overlay_rects_global = []

        self.cnv.bind("<Configure>", lambda e: self.render())
        self.cnv.bind("<MouseWheel>", self._on_wheel)
        self.cnv.bind("<Button-4>", self._on_wheel_linux)
        self.cnv.bind("<Button-5>", self._on_wheel_linux)

    def set_zoom(self, z: int):
        z = int(z)
        z = max(self.min_zoom, min(40, z))
        self.zoom_var.set(z)
        self.slider.set(z)
        self.render()

    def get_zoom(self) -> int:
        return int(self.zoom_var.get())

    def set_data(self, img_rgb: np.ndarray, cursor_xy: tuple[int, int] | None,
                 overlay_pixels_global=None, overlay_rects_global=None):
        self._last_img = img_rgb
        self._last_cursor = cursor_xy
        self._overlay_pixels_global = overlay_pixels_global or []
        self._overlay_rects_global = overlay_rects_global or []
        self.render()

    def _on_slider(self, _val):
        try:
            v = int(round(float(self.slider.get())))
        except Exception:
            return
        self.zoom_var.set(v)
        self.render()

    def _on_wheel(self, event):
        z = self.get_zoom()
        z = z + 1 if event.delta > 0 else z - 1
        self.set_zoom(z)

    def _on_wheel_linux(self, event):
        z = self.get_zoom()
        if event.num == 4:
            z += 1
        elif event.num == 5:
            z -= 1
        self.set_zoom(z)

    def _compute_crop(self, img, cursor_xy, canvas_side):
        x, y = cursor_xy
        h, w = img.shape[:2]
        z = self.get_zoom()

        # crop side so that crop*z roughly fills canvas
        crop_side = max(self.min_crop_side, int(canvas_side // max(self.min_zoom, z)))
        crop_side = max(3, crop_side)
        if crop_side % 2 == 0:
            crop_side += 1
        r = crop_side // 2

        x0 = max(0, x - r)
        x1 = min(w, x + r + 1)
        y0 = max(0, y - r)
        y1 = min(h, y + r + 1)
        patch = img[y0:y1, x0:x1, :].copy()
        return patch, x0, y0

    def render(self):
        if not hasattr(self, "_last_img"):
            self._last_img = None
        if not hasattr(self, "_last_cursor"):
            self._last_cursor = None
        
                
        if self._last_img is None or self._last_cursor is None:
            self.cnv.delete("all")
            return

        img = self._last_img
        cursor = self._last_cursor

        cw = max(50, int(self.cnv.winfo_width()))
        ch = max(50, int(self.cnv.winfo_height()))
        canvas_side = min(cw, ch)

        patch, x0, y0 = self._compute_crop(img, cursor, canvas_side)
        if patch.size == 0:
            return

        # overlay pixels
        for (gx, gy, rgb) in self._overlay_pixels_global:
            lx = gx - x0
            ly = gy - y0
            if 0 <= ly < patch.shape[0] and 0 <= lx < patch.shape[1]:
                patch[ly, lx, :] = rgb

        # overlay rect borders
        for (rx0, ry0, rx1, ry1, rgb) in self._overlay_rects_global:
            xA = int(round(rx0 - x0)); xB = int(round(rx1 - x0))
            yA = int(round(ry0 - y0)); yB = int(round(ry1 - y0))
            xA, xB = sorted((xA, xB))
            yA, yB = sorted((yA, yB))
            xA = max(0, min(xA, patch.shape[1]-1))
            xB = max(0, min(xB, patch.shape[1]-1))
            yA = max(0, min(yA, patch.shape[0]-1))
            yB = max(0, min(yB, patch.shape[0]-1))
            patch[yA, xA:xB+1, :] = rgb
            patch[yB, xA:xB+1, :] = rgb
            patch[yA:yB+1, xA, :] = rgb
            patch[yA:yB+1, xB, :] = rgb

        # cursor highlight
        cx = cursor[0] - x0
        cy = cursor[1] - y0
        if 0 <= cy < patch.shape[0] and 0 <= cx < patch.shape[1]:
            patch[cy, cx, :] = [255, 255, 0]

        z = self.get_zoom()
        pil = Image.fromarray(patch)
        pil = pil.resize((patch.shape[1] * z, patch.shape[0] * z), Image.NEAREST)

        # --- FIX: paste centered onto a square background so no "half black" confusion
        bg = Image.new("RGB", (canvas_side, canvas_side), (0, 0, 0))
        iw, ih = pil.size
        ox = (canvas_side - iw) // 2
        oy = (canvas_side - ih) // 2
        bg.paste(pil, (ox, oy))

        self._photo = ImageTk.PhotoImage(bg)
        self.cnv.delete("all")
        self.cnv.create_image(0, 0, anchor="nw", image=self._photo)

        self.header.configure(
            text=f"Zoom: {z}x | Crop: {patch.shape[1]}×{patch.shape[0]} px | Cursor: ({cursor[0]}, {cursor[1]})"
        )


# =========================
# Base step viewer
# =========================

class StepBase(ttk.Frame):
    def __init__(self, app, title: str):
        super().__init__(app.nb)
        self.app = app

        self.columnconfigure(0, weight=0, minsize=560)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self.left = ttk.Frame(self, padding=10)
        self.right = ttk.Frame(self, padding=10)
        self.left.grid(row=0, column=0, sticky="nsew")
        self.right.grid(row=0, column=1, sticky="nsew")

        hdr = ttk.Frame(self.left)
        hdr.pack(fill="x", pady=(0, 10))
        self._status = tk.Label(hdr, text="✗", fg="#b00020", font=("Arial", 16, "bold"))
        self._status.pack(side="left")
        ttk.Label(hdr, text=title, font=("Arial", 14, "bold")).pack(side="left", padx=(10,0))

        self.fig = Figure(figsize=(6.6, 6.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_axis_off()
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill="both", expand=True)

        self._drag = False
        self._drag_start = None
        self._rect_patch = None

        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)

    def set_ok(self, ok: bool):
        self._status.configure(text="OK" if ok else "✗", fg="#0b7a0b" if ok else "#b00020")

    def show_image(self, img_rgb: np.ndarray | None):
        self.ax.clear()
        self.ax.set_axis_off()
        if img_rgb is None:
            self.ax.text(0.5, 0.5, "No image loaded", ha="center", va="center", fontsize=14)
        else:
            self.ax.imshow(img_rgb)
            self.ax.set_xlim([0, img_rgb.shape[1]])
            self.ax.set_ylim([img_rgb.shape[0], 0])
        self.canvas.draw_idle()

    def img_xy(self, event):
        if not self.app.has_image():
            return None
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return None
        x = int(round(event.xdata))
        y = int(round(event.ydata))
        if x < 0 or y < 0 or x >= self.app.W or y >= self.app.H:
            return None
        return x, y

    def _clear_rect(self):
        if self._rect_patch is not None:
            try:
                self._rect_patch.remove()
            except Exception:
                pass
            self._rect_patch = None

    def _on_press(self, event): pass
    def _on_motion(self, event): pass
    def _on_release(self, event): pass
    def refresh(self): pass

# -------------------------
# UI: Scrollable frame (for each tab)
# -------------------------
class ScrollableFrame(ttk.Frame):
    def __init__(self, master, height=520, *args, **kwargs):
        super().__init__(master, *args, **kwargs)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0, height=height)
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)

        self.inner = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.canvas.pack(side="left", fill="both", expand=True)
        self.vbar.pack(side="right", fill="y")

        self.inner.bind("<Configure>", self._on_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        # mouse wheel scrolling
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)        # Windows
        self.canvas.bind_all("<Button-4>", self._on_mousewheel_linux)    # Linux
        self.canvas.bind_all("<Button-5>", self._on_mousewheel_linux)    # Linux

    def _on_configure(self, _=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        # keep inner width matched to canvas width
        self.canvas.itemconfigure(self._win, width=event.width)

    def _on_mousewheel(self, event):
        # only scroll if mouse is over this widget subtree
        try:
            w = self.winfo_containing(event.x_root, event.y_root)
            if w is None:
                return
            # if the widget isn't within us, ignore
            p = w
            inside = False
            while p is not None:
                if p == self:
                    inside = True
                    break
                p = getattr(p, "master", None)
            if not inside:
                return
        except Exception:
            return
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _on_mousewheel_linux(self, event):
        try:
            w = self.winfo_containing(event.x_root, event.y_root)
            if w is None:
                return
        except Exception:
            return
        if event.num == 4:
            self.canvas.yview_scroll(-2, "units")
        elif event.num == 5:
            self.canvas.yview_scroll(2, "units")


# -------------------------
# UI: Color dropdown swatches (no color names)
# -------------------------
class ColorSwatchDropdown(ttk.Frame):
    """
    Simple color "dropdown": a swatch + ▼ button that opens a Tk menu
    with colored squares (no names).
    Stores a hex string in `var` (e.g., "#ff0000").
    """
    _PALETTE = [
        "#000000", "#444444", "#777777", "#bbbbbb", "#ffffff",
        "#ff0000", "#ff7f00", "#ffff00", "#00ff00", "#00ffff", "#0000ff", "#7f00ff", "#ff00ff",
        "#8b0000", "#b22222", "#cd5c5c", "#ffa07a",
        "#006400", "#228b22", "#2e8b57", "#66cdaa",
        "#00008b", "#1e90ff", "#4682b4", "#87cefa",
        "#4b0082", "#6a5acd", "#9370db",
        "#8b4513", "#a0522d", "#d2b48c",
    ]

    def __init__(self, master, var: tk.StringVar, sw=26, sh=14, *args, **kwargs):
        super().__init__(master, *args, **kwargs)
        self.var = var
        self.sw = sw
        self.sh = sh

        self.swatch = tk.Canvas(self, width=sw, height=sh, highlightthickness=1, highlightbackground="#888")
        self.swatch.pack(side="left", padx=(0, 4))
        self.btn = ttk.Button(self, text="▼", width=2, command=self._open_menu)
        self.btn.pack(side="left")

        self.menu = tk.Menu(self, tearoff=0)
        for c in self._PALETTE:
            # a colored square "■" + spaces. Foreground works on classic Tk menus.
            self.menu.add_command(
                label="■",
                command=lambda cc=c: self._set(cc),
                foreground=c
            )

        self.var.trace_add("write", lambda *_: self._redraw())
        self._redraw()

        self.swatch.bind("<Button-1>", lambda e: self._open_menu())

    def _set(self, c):
        self.var.set(c)

    def _open_menu(self):
        x = self.winfo_rootx()
        y = self.winfo_rooty() + self.winfo_height()
        self.menu.tk_popup(x, y)

    def _redraw(self):
        c = (self.var.get() or "#000000").strip()
        self.swatch.delete("all")
        self.swatch.create_rectangle(0, 0, self.sw, self.sh, fill=c, outline=c)


# =========================
# Colormap manipulator
# =========================

class CollapsibleSection(ttk.Frame):
    def __init__(self, master, title="Section", opened=True):
        super().__init__(master)
        self._opened = tk.BooleanVar(value=opened)

        self.header = ttk.Frame(self)
        self.header.pack(fill="x")

        self.btn = ttk.Button(self.header, text=("▼ " if opened else "▶ ") + title, command=self.toggle)
        self.btn.pack(side="left", anchor="w")

        self.body = ttk.Frame(self)
        if opened:
            self.body.pack(fill="x", pady=(6, 0))

    def toggle(self):
        opened = not self._opened.get()
        self._opened.set(opened)
        txt = self.btn.cget("text")
        if txt.startswith("▼ "):
            title = txt[2:]
        elif txt.startswith("▶ "):
            title = txt[2:]
        else:
            title = txt
        self.btn.configure(text=("▼ " if opened else "▶ ") + title)
        if opened:
            self.body.pack(fill="x", pady=(6, 0))
        else:
            self.body.pack_forget()


class ColorSwatchMenu(ttk.Frame):
    """
    Dropdown de couleurs avec aperçu (pas de nom).
    variable: tk.StringVar contenant un hex "#RRGGBB"
    """
    def __init__(self, master, variable: tk.StringVar, colors=None, width=26, height=14):
        super().__init__(master)
        self.var = variable
        self.colors = colors or [
            "#000000", "#444444", "#888888", "#BBBBBB", "#FFFFFF",
            "#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF", "#00FFFF",
            "#FFA500", "#800080", "#8B4513"
        ]

        self.btn = tk.Menubutton(self, relief="raised", borderwidth=1)
        self.btn.pack(side="left")

        self._sw = tk.Canvas(self.btn, width=width, height=height, highlightthickness=0)
        self._sw.pack(padx=2, pady=2)
        self._rect = self._sw.create_rectangle(0, 0, width, height, outline="#222", width=1)

        self.menu = tk.Menu(self.btn, tearoff=0)
        self.btn.configure(menu=self.menu)

        for c in self.colors:
            self.menu.add_command(
                label="   ",
                background=c,
                activebackground=c,
                command=lambda cc=c: self.var.set(cc)
            )

        self.var.trace_add("write", lambda *_: self._update())
        self._update()

    def _update(self):
        c = (self.var.get() or "#000000").strip()
        self._sw.itemconfigure(self._rect, fill=c)

class ColormapPreview(ttk.Frame):
    """
    Petit preview de colormap + 3 marqueurs (L,H,C) drag&drop.
    low_var/high_var/center_var dans [0,1]
    """
    def __init__(self, master, cmap_name_var, low_var, high_var, center_var, on_change=None,
                 width=440, height=28):
        super().__init__(master)
        self.cmap_name_var = cmap_name_var
        self.low_var = low_var
        self.high_var = high_var
        self.center_var = center_var
        self.on_change = on_change

        self.W = int(width)
        self.H = int(height)

        self.cv = tk.Canvas(self, width=self.W, height=self.H + 18, bg="white",
                            highlightthickness=1, highlightbackground="#aaa")
        self.cv.pack(fill="x")

        self._img = None
        self._photo = None
        self._drag = None  # "L"/"H"/"C"

        self._mk = {
            "L": None,
            "H": None,
            "C": None
        }
        self._lbl = {}

        # events
        self.cv.bind("<ButtonPress-1>", self._on_press)
        self.cv.bind("<B1-Motion>", self._on_motion)
        self.cv.bind("<ButtonRelease-1>", self._on_release)

        # traces
        self.cmap_name_var.trace_add("write", lambda *_: self.redraw())
        self.low_var.trace_add("write", lambda *_: self.redraw())
        self.high_var.trace_add("write", lambda *_: self.redraw())
        self.center_var.trace_add("write", lambda *_: self.redraw())

        self.redraw()

    def _x_from_u(self, u):
        u = float(u)
        u = max(0.0, min(1.0, u))
        return int(u * (self.W - 1))

    def _u_from_x(self, x):
        x = float(x)
        x = max(0.0, min(self.W - 1, x))
        return x / max(1, (self.W - 1))

    def _make_gradient_image(self, cmap_name):
        try:
            cmap = cm.get_cmap(cmap_name)
        except Exception:
            cmap = cm.get_cmap("viridis")
        arr = np.linspace(0, 1, self.W)[None, :]
        rgb = (cmap(arr)[..., :3] * 255).astype(np.uint8)  # (1,W,3)
        rgb = np.repeat(rgb, self.H, axis=0)               # (H,W,3)
        return Image.fromarray(rgb, mode="RGB")

    def redraw(self):
        cmap_name = (self.cmap_name_var.get() or "viridis").strip()
        self._img = self._make_gradient_image(cmap_name)
        self._photo = ImageTk.PhotoImage(self._img)
        self.cv.delete("grad")
        self.cv.create_image(0, 0, anchor="nw", image=self._photo, tags=("grad",))

        # markers
        lo = float(self.low_var.get())
        hi = float(self.high_var.get())
        ce = float(self.center_var.get())

        lo = max(0.0, min(0.99, lo))
        hi = max(lo + 0.01, min(1.0, hi))
        ce = max(lo + 0.005, min(hi - 0.005, ce))

        # ensure vars consistent (no infinite loops: only set if changed)
        if abs(lo - float(self.low_var.get())) > 1e-9:
            self.low_var.set(lo)
        if abs(hi - float(self.high_var.get())) > 1e-9:
            self.high_var.set(hi)
        if abs(ce - float(self.center_var.get())) > 1e-9:
            self.center_var.set(ce)

        self._draw_marker("L", lo, color="#4444aa")
        self._draw_marker("C", ce, color="#1f77b4")
        self._draw_marker("H", hi, color="#aa4444")

    def _draw_marker(self, key, u, color="#000"):
        x = self._x_from_u(u)
        y0 = 0
        y1 = self.H

        if self._mk[key] is not None:
            self.cv.delete(self._mk[key])
        if key in self._lbl:
            self.cv.delete(self._lbl[key])

        line = self.cv.create_line(x, y0, x, y1, fill=color, width=2)
        self._mk[key] = line

        # little label below
        lab = self.cv.create_text(x, self.H + 10, text=key, fill=color, font=("Arial", 9))
        self._lbl[key] = lab

    def _hit_test(self, x, y):
        # detect nearest marker line within 6 px
        for key in ("L", "C", "H"):
            item = self._mk.get(key)
            if not item:
                continue
            coords = self.cv.coords(item)  # x,y0,x,y1
            mx = coords[0]
            if abs(x - mx) <= 6 and 0 <= y <= self.H + 14:
                return key
        return None

    def _on_press(self, ev):
        k = self._hit_test(ev.x, ev.y)
        if k:
            self._drag = k

    def _on_motion(self, ev):
        if not self._drag:
            return
        u = self._u_from_x(ev.x)
        lo = float(self.low_var.get())
        hi = float(self.high_var.get())
        ce = float(self.center_var.get())

        if self._drag == "L":
            lo = max(0.0, min(u, hi - 0.01))
            self.low_var.set(lo)
            # keep center in range
            if ce <= lo:
                self.center_var.set(min(hi - 0.005, lo + 0.005))
        elif self._drag == "H":
            hi = min(1.0, max(u, lo + 0.01))
            self.high_var.set(hi)
            if ce >= hi:
                self.center_var.set(max(lo + 0.005, hi - 0.005))
        elif self._drag == "C":
            ce = max(lo + 0.005, min(u, hi - 0.005))
            self.center_var.set(ce)

        if callable(self.on_change):
            self.on_change()

    def _on_release(self, ev):
        self._drag = None


# =========================
# Step1 Load
# =========================

class Step1Load(StepBase):
    def __init__(self, app):
        super().__init__(app, "1) Charger la figure")
        box = ttk.LabelFrame(self.left, text="Figure", padding=10)
        box.pack(fill="x", pady=(0, 10))
        ttk.Button(box, text="Load figure...", command=self._load).pack(anchor="w")
        self.lbl = ttk.Label(box, text="No file loaded")
        self.lbl.pack(anchor="w", pady=(6,0))
        self.refresh()

    def _load(self):
        path = filedialog.askopenfilename(
            title="Select a figure",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp"), ("All files", "*.*")]
        )
        if not path:
            return
        self.app.load_image(path)
        self.lbl.configure(text=path)
        self.app.refresh_all()
        
    def detect_gpu_backend():
        try:
            import cupy  # noqa
            n = cupy.cuda.runtime.getDeviceCount()
            return n > 0
        except Exception:
            return False


    def refresh(self):
        self.show_image(self.app.img if self.app.has_image() else None)
        self.set_ok(self.app.has_image())


# =========================
# Step2 Axes
# =========================



class _Tooltip:
    def __init__(self, widget, text: str):
        self.widget = widget
        self.text = text
        self._top = None
        widget.bind("<Enter>", self._show, add=True)
        widget.bind("<Leave>", self._hide, add=True)

    def _show(self, _=None):
        if self._top is not None:
            return
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + 20
        self._top = tk.Toplevel(self.widget)
        self._top.wm_overrideredirect(True)
        self._top.wm_geometry(f"+{x}+{y}")
        lbl = tk.Label(self._top, text=self.text, justify="left",
                       background="#ffffe0", relief="solid", borderwidth=1,
                       font=("Segoe UI", 9))
        lbl.pack(ipadx=8, ipady=6)

    def _hide(self, _=None):
        if self._top is None:
            return
        try:
            self._top.destroy()
        except Exception:
            pass
        self._top = None


class Step2Axes(StepBase):
    def __init__(self, app):
        super().__init__(app, "2) Calibrer X / Y")

        self.active = tk.StringVar(value="")

        # --- guard anti-recursion refresh
        self._in_refresh = False

        # --- state machine for log-pick
        self._logpick_axis = None         # "x" or "y" or None
        self._logpick_stage = None        # "decade1" -> "decade2" -> "subticks"
        self._logpick_base = None         # base decade value (e.g. 1e5)
        self._logpick_next_sub = 2        # next subtick (2..9)
        self._logpick_stack = []          # undo stack: list of dict entries
        self._logpick_lines = []          # matplotlib artists (lines)
        self._logpick_hint_text = None    # bottom hint text artist

        # -------------------------
        # Calibration points
        # -------------------------
        box = ttk.LabelFrame(self.left, text="Points de calibration", padding=10)
        box.pack(fill="x", pady=(0, 10))

        self.ent = {}

        def row(title, key):
            r = ttk.Frame(box); r.pack(fill="x", pady=3)
            ttk.Radiobutton(r, variable=self.active, value=key).pack(side="left")
            ttk.Label(r, text=title, width=10).pack(side="left", padx=(6, 6))
            e = ttk.Entry(r, width=14)
            e.pack(side="left")
            self.ent[key] = e

        row("X1 value", "x1")
        row("X2 value", "x2")
        row("Y1 value", "y1")
        row("Y2 value", "y2")

        # -------------------------
        # Axes settings
        # -------------------------
        box2 = ttk.LabelFrame(self.left, text="Paramètres axes", padding=10)
        box2.pack(fill="x", pady=(0, 10))

        r = ttk.Frame(box2); r.pack(fill="x", pady=2)
        ttk.Label(r, text="X scale", width=10).pack(side="left")
        self.cb_xs = ttk.Combobox(r, values=["linear", "log"], state="readonly", width=8)
        self.cb_xs.set(getattr(self.app.axis, "x_scale", "linear"))
        self.cb_xs.pack(side="left", padx=(6, 0))
        ttk.Label(r, text="X label", width=8).pack(side="left", padx=(10, 0))
        self.en_xl = ttk.Entry(r)
        self.en_xl.insert(0, getattr(self.app.axis, "x_label", "x"))
        self.en_xl.pack(side="left", fill="x", expand=True, padx=(6, 0))

        r = ttk.Frame(box2); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Y scale", width=10).pack(side="left")
        self.cb_ys = ttk.Combobox(r, values=["linear", "log"], state="readonly", width=8)
        self.cb_ys.set(getattr(self.app.axis, "y_scale", "linear"))
        self.cb_ys.pack(side="left", padx=(6, 0))
        ttk.Label(r, text="Y label", width=8).pack(side="left", padx=(10, 0))
        self.en_yl = ttk.Entry(r)
        self.en_yl.insert(0, getattr(self.app.axis, "y_label", "y"))
        self.en_yl.pack(side="left", fill="x", expand=True, padx=(6, 0))

        ttk.Button(self.left, text="Apply labels/scales", command=self._apply_axes_meta).pack(anchor="w", pady=(0, 10))

        # -------------------------
        # Advanced log ticks (industrial-style)
        # -------------------------
        self.adv_box = ttk.LabelFrame(self.left, text="Log ticks by hand (scale=log)", padding=10)
        self.adv_box.pack(fill="x", pady=(0, 10))

        # X panel
        self.var_x_logpick = tk.BooleanVar(value=False)
        self.frm_adv_x = ttk.LabelFrame(self.adv_box, text="X log ticks", padding=8)

        r = ttk.Frame(self.frm_adv_x); r.pack(fill="x")
        ttk.Checkbutton(
            r,
            text="Specify X log ticks (right-click on axis ticks)",
            variable=self.var_x_logpick,
            command=lambda: self._toggle_logpick("x")
        ).pack(side="left")

        q = ttk.Label(r, text="  ?", foreground="#005bbb", cursor="question_arrow")
        q.pack(side="left", padx=(6, 0))
        _Tooltip(q,
            "Procédure (X log ticks):\n"
            "1) Clic DROIT sur un tick décade (10^n) -> saisir la valeur (ex: 1e5)\n"
            "2) Clic DROIT sur le tick décade suivant (10^(n+1))\n"
            "3) Puis placer les sous-ticks 2..9 (clic droit, dans l'ordre)\n"
            "ENTER: valider   |   ESC: annuler   |   clic gauche / Ctrl+Z: undo"
        )

        r = ttk.Frame(self.frm_adv_x); r.pack(fill="x", pady=(6, 0))
        ttk.Button(r, text="Clear X ticks", command=lambda: self._clear_log_ticks("x")).pack(side="left")
        ttk.Button(r, text="Undo X (Ctrl+Z)", command=lambda: self._undo_log_tick()).pack(side="left", padx=(6, 0))
        self.lbl_x_stat = ttk.Label(self.frm_adv_x, text="X ticks: 0")
        self.lbl_x_stat.pack(anchor="w", pady=(6, 0))

        # Y panel
        self.var_y_logpick = tk.BooleanVar(value=False)
        self.frm_adv_y = ttk.LabelFrame(self.adv_box, text="Y log ticks", padding=8)

        r = ttk.Frame(self.frm_adv_y); r.pack(fill="x")
        ttk.Checkbutton(
            r,
            text="Specify Y log ticks (right-click on axis ticks)",
            variable=self.var_y_logpick,
            command=lambda: self._toggle_logpick("y")
        ).pack(side="left")

        q = ttk.Label(r, text="  ?", foreground="#005bbb", cursor="question_arrow")
        q.pack(side="left", padx=(6, 0))
        _Tooltip(q,
            "Procédure (Y log ticks):\n"
            "1) Clic DROIT sur un tick décade (10^n) -> saisir la valeur\n"
            "2) Clic DROIT sur le tick décade suivant (10^(n+1))\n"
            "3) Puis placer les sous-ticks 2..9\n"
            "ENTER: valider   |   ESC: annuler   |   clic gauche / Ctrl+Z: undo"
        )

        r = ttk.Frame(self.frm_adv_y); r.pack(fill="x", pady=(6, 0))
        ttk.Button(r, text="Clear Y ticks", command=lambda: self._clear_log_ticks("y")).pack(side="left")
        ttk.Button(r, text="Undo Y (Ctrl+Z)", command=lambda: self._undo_log_tick()).pack(side="left", padx=(6, 0))
        self.lbl_y_stat = ttk.Label(self.frm_adv_y, text="Y ticks: 0")
        self.lbl_y_stat.pack(anchor="w", pady=(6, 0))

        # visibility hook
        self.cb_xs.bind("<<ComboboxSelected>>", lambda e: self._update_adv_visibility())
        self.cb_ys.bind("<<ComboboxSelected>>", lambda e: self._update_adv_visibility())

        # -------------------------
        # markers + zoom
        # -------------------------
        self._marker_patches = {}

        zoom_box = ttk.LabelFrame(self.left, text="Zoom (cursor)", padding=8)
        zoom_box.pack(fill="both", expand=True)
        self.zoom = ZoomWidget(zoom_box, min_zoom=3, min_crop_side=15, title="Zoom")
        self.zoom.pack(fill="both", expand=True)

        # events
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move_zoom)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("button_press_event", self._on_mouse_press_logpick)

        # keyboard (ENTER/ESC/Ctrl+Z)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.bind("<Return>", lambda e: self._finalize_logpick())
        self.canvas_widget.bind("<Escape>", lambda e: self._cancel_logpick())
        self.canvas_widget.bind("<Control-z>", lambda e: self._undo_log_tick())

        self.refresh()

    # -------------------------
    # UI helpers
    # -------------------------
    def _update_adv_visibility(self):
        xs = parse_scale(self.cb_xs.get())
        ys = parse_scale(self.cb_ys.get())

        # pack/unpack panels depending on scale
        if xs == "log":
            if not self.frm_adv_x.winfo_ismapped():
                self.frm_adv_x.pack(fill="x", pady=(0, 8))
        else:
            if self.frm_adv_x.winfo_ismapped():
                self.frm_adv_x.pack_forget()
            # if leaving log, stop mode + disable
            self.var_x_logpick.set(False)
            if self._logpick_axis == "x":
                self._cancel_logpick()

        if ys == "log":
            if not self.frm_adv_y.winfo_ismapped():
                self.frm_adv_y.pack(fill="x", pady=(0, 0))
        else:
            if self.frm_adv_y.winfo_ismapped():
                self.frm_adv_y.pack_forget()
            self.var_y_logpick.set(False)
            if self._logpick_axis == "y":
                self._cancel_logpick()

        self._update_adv_status()

    def _update_adv_status(self):
        a = self.app.axis
        self.lbl_x_stat.configure(text=f"X ticks: {len(getattr(a, 'x_log_ticks_pix', []))}")
        self.lbl_y_stat.configure(text=f"Y ticks: {len(getattr(a, 'y_log_ticks_pix', []))}")

    def _apply_axes_meta(self):
        self.app.axis.x_scale = parse_scale(self.cb_xs.get())
        self.app.axis.y_scale = parse_scale(self.cb_ys.get())
        self.app.axis.x_label = (self.en_xl.get() or "x").strip() or "x"
        self.app.axis.y_label = (self.en_yl.get() or "y").strip() or "y"

        # if switching away from log, disable using ticks on that axis
        if self.app.axis.x_scale != "log":
            self.app.axis.x_use_log_ticks = False
            self.app.axis.clear_log_ticks("x")
        if self.app.axis.y_scale != "log":
            self.app.axis.y_use_log_ticks = False
            self.app.axis.clear_log_ticks("y")

        self.app.mark_extraction_dirty()
        self.refresh()

    # -------------------------
    # calibration points placing
    # -------------------------
    def _set_point(self, which: str, xy: tuple[int, int], val: float):
        if which == "x1":
            self.app.axis.x1_pix = xy; self.app.axis.x1_val = val
        elif which == "x2":
            self.app.axis.x2_pix = xy; self.app.axis.x2_val = val
        elif which == "y1":
            self.app.axis.y1_pix = xy; self.app.axis.y1_val = val
        elif which == "y2":
            self.app.axis.y2_pix = xy; self.app.axis.y2_val = val

    def _draw_marker(self, key: str, xy: tuple[int, int], color="yellow"):
        if key in self._marker_patches:
            try:
                self._marker_patches[key].remove()
            except Exception:
                pass
        x, y = xy
        p = Rectangle((x - 5, y - 5), 10, 10, fill=False, linewidth=2.2, edgecolor=color)
        self.ax.add_patch(p)
        self._marker_patches[key] = p

    def _on_press(self, event):
        # left click for standard calibration points
        if not self.app.has_image():
            return
        if event.button != 1:
            return

        # if log-pick active: left click = undo
        if self._logpick_axis is not None:
            self._undo_log_tick()
            return

        key = (self.active.get() or "").strip()
        if key not in ("x1", "x2", "y1", "y2"):
            return
        xy = self.img_xy(event)
        if xy is None:
            return
        val = parse_float(self.ent[key].get())
        if val is None:
            messagebox.showwarning("Value missing", "Entre une valeur numérique pour ce point.")
            return
        self._set_point(key, xy, float(val))
        self.app.mark_extraction_dirty()
        self.refresh()

    # -------------------------
    # Log-pick mode (industrial workflow)
    # -------------------------
    def _toggle_logpick(self, axis: str):
        # enforce only one axis at a time
        if axis == "x":
            if self.var_x_logpick.get():
                self.var_y_logpick.set(False)
                self._start_logpick("x")
            else:
                if self._logpick_axis == "x":
                    self._cancel_logpick()
        else:
            if self.var_y_logpick.get():
                self.var_x_logpick.set(False)
                self._start_logpick("y")
            else:
                if self._logpick_axis == "y":
                    self._cancel_logpick()

    def _start_logpick(self, axis: str):
        # must be in log scale
        if axis == "x" and parse_scale(self.cb_xs.get()) != "log":
            self.var_x_logpick.set(False)
            return
        if axis == "y" and parse_scale(self.cb_ys.get()) != "log":
            self.var_y_logpick.set(False)
            return

        self._clear_logpick_overlay()
        self._logpick_axis = axis
        self._logpick_stage = "decade1"
        self._logpick_base = None
        self._logpick_next_sub = 2
        self._logpick_stack = []

        # show bottom hint inside axes
        self._logpick_hint_text = self.ax.text(
            0.01, -0.08,
            f"LOG PICK MODE ({axis.upper()}): right-click decade1, decade2, subticks; ENTER=ok, ESC=cancel; left click/Ctrl+Z=undo",
            transform=self.ax.transAxes,
            ha="left", va="top",
            fontsize=9,
            color="red",
            bbox=dict(facecolor="white", alpha=0.65, edgecolor="red")
        )
        self.canvas.draw_idle()

    def _cancel_logpick(self):
        # cancel mode, keep already stored ticks (do not clear axis state automatically)
        self._logpick_axis = None
        self._logpick_stage = None
        self._logpick_base = None
        self._logpick_next_sub = 2
        self._logpick_stack = []
        self._clear_logpick_overlay()
        self.canvas.draw_idle()

    def _finalize_logpick(self):
        if self._logpick_axis is None:
            return
        a = self.app.axis
        # enable use ticks if at least 2 ticks were provided
        if self._logpick_axis == "x":
            a.x_use_log_ticks = (len(a.x_log_ticks_pix) >= 2)
        else:
            a.y_use_log_ticks = (len(a.y_log_ticks_pix) >= 2)

        self.app.mark_extraction_dirty()
        # leave mode (overlay removed)
        if self._logpick_axis == "x":
            self.var_x_logpick.set(False)
        else:
            self.var_y_logpick.set(False)
        self._cancel_logpick()
        self._update_adv_status()
        self.refresh()

    def _clear_logpick_overlay(self):
        # remove artists drawn only for guidance
        for ln in self._logpick_lines:
            try:
                ln.remove()
            except Exception:
                pass
        self._logpick_lines = []
        if self._logpick_hint_text is not None:
            try:
                self._logpick_hint_text.remove()
            except Exception:
                pass
            self._logpick_hint_text = None

    def _clear_log_ticks(self, axis: str):
        a = self.app.axis
        if axis == "x":
            a.clear_log_ticks("x")
            a.x_use_log_ticks = False
            if self._logpick_axis == "x":
                self._start_logpick("x")
        else:
            a.clear_log_ticks("y")
            a.y_use_log_ticks = False
            if self._logpick_axis == "y":
                self._start_logpick("y")
        self.app.mark_extraction_dirty()
        self._update_adv_status()
        self.refresh()

    def _undo_log_tick(self):
        if self._logpick_axis is None:
            return
        if not self._logpick_stack:
            return

        last = self._logpick_stack.pop()

        # remove from axis lists
        a = self.app.axis
        if self._logpick_axis == "x":
            if a.x_log_ticks_pix:
                a.x_log_ticks_pix.pop()
            if a.x_log_ticks_val:
                a.x_log_ticks_val.pop()
        else:
            if a.y_log_ticks_pix:
                a.y_log_ticks_pix.pop()
            if a.y_log_ticks_val:
                a.y_log_ticks_val.pop()

        # remove last drawn line
        if self._logpick_lines:
            ln = self._logpick_lines.pop()
            try:
                ln.remove()
            except Exception:
                pass

        # restore stage machine
        self._logpick_stage = last["stage_before"]
        self._logpick_base = last["base_before"]
        self._logpick_next_sub = last["next_sub_before"]

        self._update_adv_status()
        self.canvas.draw_idle()

    def _on_mouse_press_logpick(self, event):
        if self._logpick_axis is None:
            return
        if event.button != 3:  # right click only
            return
        if not self.app.has_image():
            return
        xy = self.img_xy(event)
        if xy is None:
            return

        # only accept clicks for active axis
        axis = self._logpick_axis

        # x uses x pixel; y uses y pixel
        pix = float(xy[0] if axis == "x" else xy[1])

        # store undo snapshot
        snap = dict(
            stage_before=self._logpick_stage,
            base_before=self._logpick_base,
            next_sub_before=self._logpick_next_sub
        )

        if self._logpick_stage == "decade1":
            v = simpledialog.askstring(
                f"{axis.upper()} log tick",
                "Valeur du tick décade (10^n) (ex: 1, 0.1, 0.01, 10, 1e7):",
                parent=self
            )
            if v is None:
                return
            try:
                val = float(v)
            except Exception:
                messagebox.showwarning("Invalid", "Valeur invalide.")
                return
            if val <= 0:
                messagebox.showwarning("Invalid", "Pour log, la valeur doit être > 0.")
                return

            self._append_log_tick(axis, pix, val, is_decade=True)
            self._logpick_base = val
            self._logpick_stage = "decade2"

            self._logpick_stack.append(snap)
            self._update_adv_status()
            self.canvas.draw_idle()
            return

        if self._logpick_stage == "decade2":
            v = simpledialog.askstring(
                f"{axis.upper()} log tick",
                "Valeur du tick décade suivant (10^(n+1)) (ex: 10x la précédente):",
                parent=self
            )
            if v is None:
                return
            try:
                val = float(v)
            except Exception:
                messagebox.showwarning("Invalid", "Valeur invalide.")
                return
            if val <= 0:
                messagebox.showwarning("Invalid", "Pour log, la valeur doit être > 0.")
                return

            # basic sanity: should be about x10 of base (on tol)
            if self._logpick_base is not None:
                ratio = val / self._logpick_base
                if ratio < 5 or ratio > 20:
                    if not messagebox.askyesno("Warning", "Ce tick ne semble pas être la décade suivante (~x10). Continuer ?"):
                        return

            self._append_log_tick(axis, pix, val, is_decade=True)
            self._logpick_stage = "subticks"
            self._logpick_next_sub = 2

            self._logpick_stack.append(snap)
            self._update_adv_status()
            self.canvas.draw_idle()
            return

        # subticks stage
        if self._logpick_stage == "subticks":
            if self._logpick_base is None:
                # should not happen, but safety
                messagebox.showwarning("Missing", "Base decade manquante. Recommence.")
                self._start_logpick(axis)
                return

            k = int(self._logpick_next_sub)
            if k > 9:
                # already complete; allow further decades? simplest: stop.
                messagebox.showinfo("Done", "Sous-ticks 2..9 déjà placés. ENTER pour valider.")
                return

            val = float(self._logpick_base) * float(k)
            self._append_log_tick(axis, pix, val, is_decade=False)

            self._logpick_next_sub += 1
            self._logpick_stack.append(snap)

            self._update_adv_status()
            self.canvas.draw_idle()
            return

    def _append_log_tick(self, axis: str, pix: float, val: float, is_decade: bool):
        a = self.app.axis
        if axis == "x":
            a.x_log_ticks_pix.append(pix)
            a.x_log_ticks_val.append(val)
        else:
            a.y_log_ticks_pix.append(pix)
            a.y_log_ticks_val.append(val)

        # draw guide line (ONLY in tab2)
        if axis == "x":
            # vertical line at x=pix (data coords are image coords in StepBase)
            alpha = 0.55 if is_decade else 0.18
            lw = 1.6 if is_decade else 1.0
            ln = Line2D([pix, pix], [0, self.app.H], linestyle="--", linewidth=lw,
                        color="gray", alpha=alpha)
        else:
            # horizontal line at y=pix
            alpha = 0.55 if is_decade else 0.18
            lw = 1.6 if is_decade else 1.0
            ln = Line2D([0, self.app.W], [pix, pix], linestyle="--", linewidth=lw,
                        color="gray", alpha=alpha)

        self.ax.add_line(ln)
        self._logpick_lines.append(ln)

    # -------------------------
    # Zoom overlay
    # -------------------------
    def _on_mouse_move_zoom(self, event):
        xy = self.img_xy(event)
        if not self.app.has_image() or xy is None:
            return
        overlay_pixels = []
        a = self.app.axis
        if a.x1_pix: overlay_pixels.append((a.x1_pix[0], a.x1_pix[1], rgb_from_name("red")))
        if a.x2_pix: overlay_pixels.append((a.x2_pix[0], a.x2_pix[1], rgb_from_name("red")))
        if a.y1_pix: overlay_pixels.append((a.y1_pix[0], a.y1_pix[1], rgb_from_name("cyan")))
        if a.y2_pix: overlay_pixels.append((a.y2_pix[0], a.y2_pix[1], rgb_from_name("cyan")))
        self.zoom.set_data(self.app.img, xy, overlay_pixels_global=overlay_pixels, overlay_rects_global=[])

    # -------------------------
    # Refresh
    # -------------------------
    def refresh(self):
        if self._in_refresh:
            return
        self._in_refresh = True
        try:
            self.show_image(self.app.img if self.app.has_image() else None)

            # redraw calibration markers
            self._marker_patches = {}
            if self.app.has_image():
                a = self.app.axis
                if a.x1_pix: self._draw_marker("x1", a.x1_pix, "red")
                if a.x2_pix: self._draw_marker("x2", a.x2_pix, "red")
                if a.y1_pix: self._draw_marker("y1", a.y1_pix, "cyan")
                if a.y2_pix: self._draw_marker("y2", a.y2_pix, "cyan")

            # keep adv panels consistent
            self._update_adv_visibility()

            self.canvas.draw_idle()
            self.set_ok(self.app.has_image() and self.app.axis.ok())
        finally:
            self._in_refresh = False


# =========================
# Step3 Z (subtabs)
# =========================

class Step3Z(StepBase):
    def __init__(self, app):
        super().__init__(app, "3) Calibrer l’axe Z (couleurs)")

        self._arm_select_cb_roi = False
        self._arm_pick_manual_anchor = False
        self._arm_pick_cb_anchor = False
        self._arm_pick_erase = False

        mode_box = ttk.LabelFrame(self.left, text="Mode", padding=8)
        mode_box.pack(fill="x", pady=(0, 8))

        self.mode = tk.StringVar(value=self.app.zcal.mode)
        ttk.Radiobutton(mode_box, text="Colorbar (recommandé)", variable=self.mode, value="colorbar",
                        command=self._on_mode).pack(anchor="w")
        ttk.Radiobutton(mode_box, text="Points manuels (sans colorbar)", variable=self.mode, value="manual_points",
                        command=self._on_mode).pack(anchor="w")

        # subtabs in left
        self.nb = ttk.Notebook(self.left)
        self.nb.pack(fill="x", pady=(0, 8))

        self.tab_cb = ttk.Frame(self.nb, padding=8)
        self.tab_manual = ttk.Frame(self.nb, padding=8)
        self.tab_erase = ttk.Frame(self.nb, padding=8)
        self.nb.add(self.tab_cb, text="Colorbar")
        self.nb.add(self.tab_manual, text="Manual anchors")
        self.nb.add(self.tab_erase, text="Erase")

        # Zoom at bottom
        zoom_box = ttk.LabelFrame(self.left, text="Zoom (cursor)", padding=8)
        zoom_box.pack(fill="both", expand=True)
        self.zoom = ZoomWidget(zoom_box, min_zoom=3, min_crop_side=15, title="Zoom")
        self.zoom.pack(fill="both", expand=True)
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move_zoom)

        self._build_colorbar_tab()
        self._build_manual_tab()
        self._build_erase_tab()

        self.refresh()

    def _on_mode(self):
        self.app.zcal.mode = self.mode.get()
        self.app.mark_extraction_dirty()
        self.refresh()

    # -------- Colorbar tab
    def _build_colorbar_tab(self):
        zc = self.app.zcal
        r = ttk.Frame(self.tab_cb); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Orientation", width=12).pack(side="left")
        self.cb_orient = ttk.Combobox(r, values=["vertical","horizontal"], state="readonly", width=10)
        self.cb_orient.set(zc.cb_orientation)
        self.cb_orient.pack(side="left", padx=(6,0))

        r = ttk.Frame(self.tab_cb); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Top", width=12).pack(side="left")
        self.en_top = ttk.Entry(r, width=10); self.en_top.pack(side="left", padx=(6,0))
        ttk.Label(r, text="Bottom", width=12).pack(side="left", padx=(10,0))
        self.en_bot = ttk.Entry(r, width=10); self.en_bot.pack(side="left", padx=(6,0))

        r = ttk.Frame(self.tab_cb); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Samples", width=12).pack(side="left")
        self.sp_samples = ttk.Spinbox(r, from_=32, to=4096, increment=32, width=10)
        self.sp_samples.delete(0,"end"); self.sp_samples.insert(0, str(zc.cb_samples))
        self.sp_samples.pack(side="left", padx=(6,0))

        r = ttk.Frame(self.tab_cb); r.pack(fill="x", pady=(8,2))
        ttk.Button(r, text="Select colorbar ROI (right-drag)", command=self._arm_cb_select).pack(side="left")
        ttk.Button(r, text="Build LUT (overwrite)", command=self._build_lut_from_colorbar).pack(side="left", padx=(8,0))

        self.lbl_cb_roi = ttk.Label(self.tab_cb, text="ROI: none")
        self.lbl_cb_roi.pack(anchor="w", pady=(6,0))

        anch_box = ttk.LabelFrame(self.tab_cb, text="Anchors (t -> z)", padding=6)
        anch_box.pack(fill="x", pady=(8,0))
        r = ttk.Frame(anch_box); r.pack(fill="x")
        ttk.Button(r, text="Add anchor (click in ROI)", command=self._arm_pick_cb_anchor).pack(side="left")
        ttk.Button(r, text="Remove selected", command=self._remove_cb_anchor).pack(side="left", padx=(8,0))
        ttk.Button(r, text="Clear", command=self._clear_cb_anchors).pack(side="left", padx=(8,0))
        self.lst_cb = tk.Listbox(anch_box, height=4)
        self.lst_cb.pack(fill="x", pady=(6,0))

    def _arm_cb_select(self):
        self.app.zcal.cb_roi = None
        self._arm_select_cb_roi = True
        self._arm_pick_cb_anchor = False
        self._arm_pick_manual_anchor = False
        self._arm_pick_erase = False
        self.app.mark_extraction_dirty()
        self.refresh()

    def _arm_pick_cb_anchor(self):
        if self.app.zcal.cb_roi is None:
            messagebox.showwarning("ROI missing", "Sélectionne d'abord le rectangle de la colorbar.")
            return
        self._arm_pick_cb_anchor = True
        self._arm_select_cb_roi = False
        self._arm_pick_manual_anchor = False
        self._arm_pick_erase = False

    def _update_cb_list(self):
        self.lst_cb.delete(0,"end")
        for i,a in enumerate(self.app.zcal.cb_anchors):
            self.lst_cb.insert("end", f"{i:02d}  t={a['t']:.4f} -> z={a['z']:.6g}")

    def _remove_cb_anchor(self):
        sel = self.lst_cb.curselection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self.app.zcal.cb_anchors):
            self.app.zcal.cb_anchors.pop(idx)
            self.app.mark_extraction_dirty()
            self.refresh()

    def _clear_cb_anchors(self):
        self.app.zcal.cb_anchors = []
        self.app.mark_extraction_dirty()
        self.refresh()

    def _build_lut_from_colorbar(self):
        if not self.app.has_image():
            return

        topv = parse_float(self.en_top.get())
        botv = parse_float(self.en_bot.get())
        if topv is None or botv is None:
            messagebox.showwarning("Missing", "Renseigne Top et Bottom.")
            return

        zc = self.app.zcal
        zc.cb_top_val = float(topv)
        zc.cb_bot_val = float(botv)
        zc.cb_orientation = self.cb_orient.get()
        zc.cb_samples = int(parse_float(self.sp_samples.get()) or 256)

        roi = zc.cb_roi
        if roi is None:
            messagebox.showwarning("ROI missing", "Sélectionne le rectangle de la colorbar.")
            return

        x0,y0,x1,y1 = roi
        patch = self.app.img[y0:y1, x0:x1, :].copy()
        if patch.size == 0:
            messagebox.showwarning("ROI invalid", "ROI vide.")
            return

        N = clamp(int(zc.cb_samples), 32, 4096)

        if zc.cb_orientation == "vertical":
            prof = patch.mean(axis=1)  # (h,3)
        else:
            prof = patch.mean(axis=0)  # (w,3)

        t = np.linspace(0, 1, prof.shape[0])
        tt = np.linspace(0, 1, N)
        lut = np.vstack([np.interp(tt, t, prof[:,c]) for c in range(3)]).T
        lut = np.clip(lut, 0, 255).astype(np.uint8)

        anchors = [{"t": 0.0, "z": zc.cb_top_val}, {"t": 1.0, "z": zc.cb_bot_val}]
        for a in zc.cb_anchors:
            anchors.append({"t": float(clamp(a["t"], 0.0, 1.0)), "z": float(a["z"])})

        anchors.sort(key=lambda d: d["t"])
        tA = np.array([a["t"] for a in anchors], float)
        zA = np.array([a["z"] for a in anchors], float)
        z = np.interp(tt, tA, zA)

        zc.lut_rgb = lut
        zc.lut_z = z
        
        self.app.rebuild_fast_rgb_tables()


        self.app.mark_extraction_dirty()
        messagebox.showinfo("OK", f"LUT (colorbar) construite : {N} points.")
        self.refresh()

    # -------- Manual tab
    def _build_manual_tab(self):
        box = ttk.LabelFrame(self.tab_manual, text="Anchors (rgb -> z)", padding=6)
        box.pack(fill="x")

        r = ttk.Frame(box); r.pack(fill="x")
        ttk.Button(r, text="Pick anchor (left click)", command=self._arm_pick_anchor).pack(side="left")
        ttk.Button(r, text="Remove selected", command=self._remove_anchor).pack(side="left", padx=(8,0))
        ttk.Button(r, text="Clear", command=self._clear_anchors).pack(side="left", padx=(8,0))
        self.lst_manual = tk.Listbox(box, height=5)
        self.lst_manual.pack(fill="x", pady=(6,0))

        box2 = ttk.LabelFrame(self.tab_manual, text="Interpolation (IDW)", padding=6)
        box2.pack(fill="x", pady=(10,0))
        r = ttk.Frame(box2); r.pack(fill="x", pady=2)
        ttk.Label(r, text="k voisins", width=10).pack(side="left")
        self.sp_k = ttk.Spinbox(r, from_=2, to=24, increment=1, width=6)
        self.sp_k.delete(0,"end"); self.sp_k.insert(0, str(self.app.zcal.manual_k))
        self.sp_k.pack(side="left", padx=(6,0))

        ttk.Label(r, text="power", width=10).pack(side="left", padx=(10,0))
        self.sp_pow = ttk.Spinbox(r, from_=0.5, to=10.0, increment=0.5, width=6)
        self.sp_pow.delete(0,"end"); self.sp_pow.insert(0, str(self.app.zcal.manual_power))
        self.sp_pow.pack(side="left", padx=(6,0))

        r = ttk.Frame(box2); r.pack(fill="x", pady=2)
        ttk.Label(r, text="samples", width=10).pack(side="left")
        self.sp_mN = ttk.Spinbox(r, from_=32, to=4096, increment=32, width=6)
        self.sp_mN.delete(0,"end"); self.sp_mN.insert(0, str(self.app.zcal.manual_samples))
        self.sp_mN.pack(side="left", padx=(6,0))

        ttk.Button(box2, text="Build LUT from anchors (overwrite)", command=self._build_lut_from_manual).pack(anchor="w", pady=(6,0))

    def _arm_pick_anchor(self):
        self._arm_pick_manual_anchor = True
        self._arm_pick_cb_anchor = False
        self._arm_select_cb_roi = False
        self._arm_pick_erase = False

    def _update_manual_list(self):
        self.lst_manual.delete(0,"end")
        for i,a in enumerate(self.app.zcal.anchors):
            self.lst_manual.insert("end", f"{i:02d} rgb={tuple(a['rgb'])} -> z={a['z']:.6g}")

    def _remove_anchor(self):
        sel = self.lst_manual.curselection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self.app.zcal.anchors):
            self.app.zcal.anchors.pop(idx)
            self.app.mark_extraction_dirty()
            self.refresh()

    def _clear_anchors(self):
        self.app.zcal.anchors = []
        self.app.mark_extraction_dirty()
        self.refresh()

    def _build_lut_from_manual(self):
        zc = self.app.zcal
        if len(zc.anchors) < 2:
            messagebox.showwarning("Need anchors", "Il faut au moins 2 anchors.")
            return
        try:
            k = int(float(self.sp_k.get()))
            p = float(self.sp_pow.get())
            N = int(float(self.sp_mN.get()))
        except Exception:
            messagebox.showwarning("Invalid", "Paramètres invalides.")
            return
        k = clamp(k, 2, 24)
        p = max(0.1, min(10.0, p))
        N = clamp(N, 32, 4096)
        zc.manual_k, zc.manual_power, zc.manual_samples = k, p, N

        A = np.array([a["rgb"] for a in zc.anchors], float)  # (n,3)
        Az = np.array([a["z"] for a in zc.anchors], float)   # (n,)

        # sample RGB cube linearly (simple scheme):
        # we build a LUT by sorting anchors by brightness and interpolating with IDW on each sampled brightness
        # (pragmatic to create a 1D LUT usable by RGB->nearest mapping)
        # Create "r" samples along the line between min-brightness anchor and max-brightness anchor.
        br = A.mean(axis=1)
        i0 = int(np.argmin(br))
        i1 = int(np.argmax(br))
        r0 = A[i0]
        r1 = A[i1]
        r = np.linspace(r0, r1, N)  # (N,3)

        nA = A.shape[0]
        k2 = max(1, min(k, nA))  # IMPORTANT

        d2 = np.sum((r[:, None, :] - A[None, :, :])**2, axis=2)  # (N,n)
        idx = np.argpartition(d2, kth=k2-1, axis=1)[:, :k2]      # (N,k)
        d2k = np.take_along_axis(d2, idx, axis=1)                # (N,k)
        zk = Az[idx]                                             # (N,k)

        w = 1.0 / (d2k + 1e-12) ** float(p)
        z = np.sum(w * zk, axis=1) / np.sum(w, axis=1)

        zc.lut_rgb = np.clip(r, 0, 255).astype(np.uint8)
        zc.lut_z = z.astype(float)
        
        self.app.rebuild_fast_rgb_tables()


        self.app.mark_extraction_dirty()
        messagebox.showinfo("OK", f"LUT (manual) construite : {N} points (IDW).")
        self.refresh()

    # -------- Erase tab
    def _build_erase_tab(self):
        zc = self.app.zcal
        r = ttk.Frame(self.tab_erase); r.pack(fill="x", pady=2)
        self.var_erase_enable = tk.BooleanVar(value=bool(zc.erase_enabled))
        ttk.Checkbutton(r, text="Enable erase-by-color", variable=self.var_erase_enable,
                        command=self._toggle_erase).pack(side="left")
        ttk.Button(r, text="Pick erase color (click)", command=self._arm_pick_erase_color).pack(side="left", padx=(10,0))
        ttk.Button(r, text="Remove selected", command=self._remove_erase_color).pack(side="left", padx=(10,0))
        ttk.Button(r, text="Clear", command=self._clear_erase_colors).pack(side="left", padx=(10,0))

        r2 = ttk.Frame(self.tab_erase); r2.pack(fill="x", pady=(8,2))
        ttk.Label(r2, text="Tol (RGB dist)", width=14).pack(side="left")
        self.erase_tol = tk.DoubleVar(value=float(zc.erase_tol))
        self.scale_tol = ttk.Scale(r2, from_=0, to=200, variable=self.erase_tol, command=lambda _v: self._on_tol())
        self.scale_tol.pack(side="left", fill="x", expand=True)
        self.lbl_tol = ttk.Label(r2, text=f"{float(zc.erase_tol):.1f}")
        self.lbl_tol.pack(side="left", padx=(8,0))

        self.lst_erase = tk.Listbox(self.tab_erase, height=5)
        self.lst_erase.pack(fill="x", pady=(6,0))

    def _toggle_erase(self):
        self.app.zcal.erase_enabled = bool(self.var_erase_enable.get())
        self.app.mark_extraction_dirty()
        self.refresh()

    def _on_tol(self):
        v = float(self.erase_tol.get())
        self.lbl_tol.configure(text=f"{v:.1f}")
        self.app.zcal.erase_tol = v
        self.app.mark_extraction_dirty()

    def _arm_pick_erase_color(self):
        # FIX: This sets the correct flag that the click handler uses
        self._arm_pick_erase = True
        self._arm_pick_manual_anchor = False
        self._arm_pick_cb_anchor = False
        self._arm_select_cb_roi = False

    def _update_erase_list(self):
        self.lst_erase.delete(0,"end")
        for i,it in enumerate(self.app.zcal.erase_colors):
            rgb = tuple(it["rgb"])
            tol = float(it.get("tol", self.app.zcal.erase_tol))
            en = bool(it.get("enabled", True))
            self.lst_erase.insert("end", f"{i:02d} rgb={rgb} tol={tol:.1f} {'ON' if en else 'OFF'}")

    def _remove_erase_color(self):
        sel = self.lst_erase.curselection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self.app.zcal.erase_colors):
            self.app.zcal.erase_colors.pop(idx)
            self.app.mark_extraction_dirty()
            self.refresh()

    def _clear_erase_colors(self):
        self.app.zcal.erase_colors = []
        self.app.mark_extraction_dirty()
        self.refresh()

    # -------- Mouse handlers
    def _on_mouse_move_zoom(self, event):
        xy = self.img_xy(event)
        if not self.app.has_image() or xy is None:
            return
        overlay_rects = []
        if self.app.zcal.cb_roi is not None:
            x0,y0,x1,y1 = self.app.zcal.cb_roi
            overlay_rects.append((x0,y0,x1,y1, rgb_from_name("lime")))
        self.zoom.set_data(self.app.img, xy, overlay_pixels_global=[], overlay_rects_global=overlay_rects)

    def _on_press(self, event):
        if not self.app.has_image():
            return
        xy = self.img_xy(event)
        if xy is None:
            return

        # Manual anchor pick
        if self._arm_pick_manual_anchor and event.button == 1:
            x,y = xy
            rgb = [int(v) for v in self.app.img[y,x,:].tolist()]
            z = simpledialog.askfloat("Anchor Z", f"Valeur Z associée à rgb={tuple(rgb)} :", parent=self)
            if z is None:
                return
            self.app.zcal.anchors.append({"rgb": rgb, "z": float(z)})
            self._arm_pick_manual_anchor = False
            self.app.mark_extraction_dirty()
            self.refresh()
            return

        # Erase color pick (FIXED: now works)
        if self._arm_pick_erase and event.button == 1:
            x,y = xy
            rgb = [int(v) for v in self.app.img[y,x,:].tolist()]
            self.app.zcal.erase_colors.append({
                "rgb": rgb,
                "tol": float(self.erase_tol.get()),
                "enabled": True
            })
            self.app.zcal.erase_enabled = True
            self.var_erase_enable.set(True)
            self._arm_pick_erase = False
            self.app.mark_extraction_dirty()
            self.refresh()
            return

        # Colorbar anchor pick
        if self._arm_pick_cb_anchor and event.button == 1:
            if self.app.zcal.cb_roi is None:
                return
            x0,y0,x1,y1 = self.app.zcal.cb_roi
            x,y = xy
            if not (x0 <= x < x1 and y0 <= y < y1):
                messagebox.showinfo("Click in ROI", "Clique dans le rectangle de la colorbar.")
                return
            if self.app.zcal.cb_orientation == "vertical":
                t = (y - y0) / max(1, (y1 - y0 - 1))
            else:
                t = (x - x0) / max(1, (x1 - x0 - 1))
            t = float(clamp(t, 0.0, 1.0))
            z = simpledialog.askfloat("Colorbar anchor", f"Valeur Z au point (t={t:.4f}) :", parent=self)
            if z is None:
                return
            self.app.zcal.cb_anchors.append({"t": t, "z": float(z)})
            self._arm_pick_cb_anchor = False
            self.app.mark_extraction_dirty()
            self.refresh()
            return

        # Colorbar ROI selection (right drag)
        if self._arm_select_cb_roi and event.button == 3:
            self._drag = True
            self._drag_start = xy
            self._clear_rect()
            x0,y0 = xy
            self._rect_patch = Rectangle((x0,y0), 1,1, fill=False, linewidth=2.2, edgecolor="lime")
            self.ax.add_patch(self._rect_patch)
            self.canvas.draw_idle()

    def _on_motion(self, event):
        if not self._drag or self._drag_start is None or self._rect_patch is None:
            return
        xy = self.img_xy(event)
        if xy is None:
            return
        x0,y0 = self._drag_start
        x1,y1 = xy
        xa, xb = min(x0,x1), max(x0,x1)
        ya, yb = min(y0,y1), max(y0,y1)
        self._rect_patch.set_xy((xa,ya))
        self._rect_patch.set_width(max(1, xb-xa))
        self._rect_patch.set_height(max(1, yb-ya))
        self.canvas.draw_idle()

    def _on_release(self, event):
        if not self._drag:
            return
        self._drag = False
        xy = self.img_xy(event) or self._drag_start
        if xy is None or self._drag_start is None:
            return
        x0,y0 = self._drag_start
        x1,y1 = xy
        xa, xb = sorted((x0,x1))
        ya, yb = sorted((y0,y1))
        xb = min(self.app.W, xb+1)
        yb = min(self.app.H, yb+1)
        xa = clamp(xa, 0, self.app.W-1)
        ya = clamp(ya, 0, self.app.H-1)
        if xb-xa < 2 or yb-ya < 2:
            return
        self.app.zcal.cb_roi = (xa,ya,xb,yb)
        self._arm_select_cb_roi = False
        self.app.mark_extraction_dirty()
        self.refresh()

    def refresh(self):
        self.show_image(self.app.img if self.app.has_image() else None)

        if self.app.has_image() and self.app.zcal.cb_roi is not None:
            x0,y0,x1,y1 = self.app.zcal.cb_roi
            self.ax.add_patch(Rectangle((x0,y0), x1-x0, y1-y0, fill=False, linewidth=2.2, edgecolor="lime"))

        zc = self.app.zcal
        self.mode.set(zc.mode)

        self.cb_orient.set(zc.cb_orientation)
        self.lbl_cb_roi.configure(text=f"ROI: {zc.cb_roi}" if zc.cb_roi else "ROI: none")

        if zc.cb_top_val is not None:
            self.en_top.delete(0,"end"); self.en_top.insert(0, str(zc.cb_top_val))
        if zc.cb_bot_val is not None:
            self.en_bot.delete(0,"end"); self.en_bot.insert(0, str(zc.cb_bot_val))
        self.sp_samples.delete(0,"end"); self.sp_samples.insert(0, str(zc.cb_samples))

        self._update_cb_list()
        self._update_manual_list()
        self._update_erase_list()
        self.var_erase_enable.set(bool(zc.erase_enabled))
        self.erase_tol.set(float(zc.erase_tol))
        self.lbl_tol.configure(text=f"{float(zc.erase_tol):.1f}")

        ok = self.app.has_image() and zc.ok()
        self.set_ok(ok)
        self.canvas.draw_idle()


# =========================
# Step4 ROI & masks 
# =========================

class Step4ROI(StepBase):
    def __init__(self, app):
        super().__init__(app, "4) ROI & masks")

        box = ttk.LabelFrame(self.left, text="Heatmap ROI", padding=8)
        box.pack(fill="x", pady=(0,8))
        ttk.Button(box, text="Select ROI (right-drag)", command=self._arm_roi).pack(anchor="w")
        self.lbl_roi = ttk.Label(box, text="ROI: none")
        self.lbl_roi.pack(anchor="w", pady=(6,0))

        box2 = ttk.LabelFrame(self.left, text="Masks", padding=8)
        box2.pack(fill="x", pady=(0,8))
        ttk.Button(box2, text="Add mask (right-drag)", command=self._arm_mask).pack(anchor="w")
        ttk.Button(box2, text="Remove last mask", command=self._pop_mask).pack(anchor="w", pady=(6,0))
        ttk.Button(box2, text="Clear masks", command=self._clear_masks).pack(anchor="w", pady=(6,0))
        self.lbl_masks = ttk.Label(box2, text="Masks: 0")
        self.lbl_masks.pack(anchor="w", pady=(6,0))

        zoom_box = ttk.LabelFrame(self.left, text="Zoom (cursor)", padding=8)
        zoom_box.pack(fill="both", expand=True)
        self.zoom = ZoomWidget(zoom_box, min_zoom=3, min_crop_side=15, title="Zoom")
        self.zoom.pack(fill="both", expand=True)
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move_zoom)

        self._mode = None  # "roi" or "mask"
        self.refresh()

    def _arm_roi(self):
        self._mode = "roi"

    def _arm_mask(self):
        self._mode = "mask"

    def _pop_mask(self):
        if self.app.roi.masks:
            self.app.roi.masks.pop()
        self.app.mark_extraction_dirty()
        self.refresh()

    def _clear_masks(self):
        self.app.roi.masks = []
        self.app.mark_extraction_dirty()
        self.refresh()

    def _on_mouse_move_zoom(self, event):
        xy = self.img_xy(event)
        if not self.app.has_image() or xy is None:
            return

        overlay_rects = []
        if self.app.roi.roi is not None:
            x0,y0,x1,y1 = self.app.roi.roi
            overlay_rects.append((x0,y0,x1,y1, rgb_from_name("orange")))
        for m in self.app.roi.masks:
            x0,y0,x1,y1 = m
            overlay_rects.append((x0,y0,x1,y1, rgb_from_name("magenta")))

        self.zoom.set_data(self.app.img, xy, overlay_pixels_global=[], overlay_rects_global=overlay_rects)

    def _on_press(self, event):
        if not self.app.has_image():
            return
        if event.button != 3:
            return
        if self._mode not in ("roi","mask"):
            return
        xy = self.img_xy(event)
        if xy is None:
            return

        self._drag = True
        self._drag_start = xy
        self._clear_rect()
        x0,y0 = xy
        col = "orange" if self._mode == "roi" else "magenta"
        self._rect_patch = Rectangle((x0,y0), 1,1, fill=False, linewidth=2.2, edgecolor=col)
        self.ax.add_patch(self._rect_patch)
        self.canvas.draw_idle()

    def _on_motion(self, event):
        if not self._drag or self._drag_start is None or self._rect_patch is None:
            return
        xy = self.img_xy(event)
        if xy is None:
            return
        x0,y0 = self._drag_start
        x1,y1 = xy
        xa, xb = min(x0,x1), max(x0,x1)
        ya, yb = min(y0,y1), max(y0,y1)
        self._rect_patch.set_xy((xa,ya))
        self._rect_patch.set_width(max(1, xb-xa))
        self._rect_patch.set_height(max(1, yb-ya))
        self.canvas.draw_idle()

    def _on_release(self, event):
        if not self._drag:
            return
        self._drag = False
        xy = self.img_xy(event) or self._drag_start
        if xy is None or self._drag_start is None:
            return

        x0,y0 = self._drag_start
        x1,y1 = xy
        xa, xb = sorted((x0,x1))
        ya, yb = sorted((y0,y1))
        xb = min(self.app.W, xb+1)
        yb = min(self.app.H, yb+1)
        xa = clamp(xa, 0, self.app.W-1)
        ya = clamp(ya, 0, self.app.H-1)
        if xb-xa < 2 or yb-ya < 2:
            return

        if self._mode == "roi":
            self.app.roi.roi = (xa,ya,xb,yb)
        else:
            self.app.roi.masks.append((xa,ya,xb,yb))

        self._mode = None
        self.app.mark_extraction_dirty()
        self.refresh()

    def refresh(self):
        self.show_image(self.app.img if self.app.has_image() else None)

        if self.app.has_image():
            if self.app.roi.roi:
                x0,y0,x1,y1 = self.app.roi.roi
                self.ax.add_patch(Rectangle((x0,y0), x1-x0, y1-y0, fill=False, linewidth=2.2, edgecolor="orange"))
            for m in self.app.roi.masks:
                x0,y0,x1,y1 = m
                self.ax.add_patch(Rectangle((x0,y0), x1-x0, y1-y0, fill=False, linewidth=2.0, edgecolor="magenta"))

        self.lbl_roi.configure(text=f"ROI: {self.app.roi.roi}" if self.app.roi.roi else "ROI: none")
        self.lbl_masks.configure(text=f"Masks: {len(self.app.roi.masks)}")
        self.set_ok(self.app.has_image() and self.app.roi.ok())
        self.canvas.draw_idle()


# =========================
# Step5 Compare & save
# =========================

class Step5Compare(ttk.Frame):
    def __init__(self, app):
        super().__init__(app.nb)
        self.app = app

        # Guard flags (must exist before any refresh call during __init__)
        self._in_refresh = False
        self._ui_ready = False


        # Layout
        self.columnconfigure(0, weight=0, minsize=560)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self.left = ttk.Frame(self, padding=10)
        self.right = ttk.Frame(self, padding=10)
        self.left.grid(row=0, column=0, sticky="nsew")
        self.right.grid(row=0, column=1, sticky="nsew")

        self.left.rowconfigure(0, weight=0)
        self.left.rowconfigure(1, weight=1)
        self.left.rowconfigure(2, weight=0)
        self.left.columnconfigure(0, weight=1)

        # -------------------------
        # Top extraction control
        # -------------------------
        ext_box = ttk.LabelFrame(self.left, text="Extraction (Tab 5)", padding=8)
        ext_box.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        r = ttk.Frame(ext_box)
        r.pack(fill="x")
        ttk.Button(r, text="Compute extraction now", command=self._compute_here).pack(side="left")
        self.var_auto = tk.BooleanVar(value=True)
        ttk.Checkbutton(r, text="Auto-update", variable=self.var_auto, command=self.refresh).pack(side="left", padx=(10, 0))

        self.lbl_status = ttk.Label(ext_box, text="No extraction yet")
        self.lbl_status.pack(anchor="w", pady=(6, 0))

        # -------------------------
        # Controls notebook (left) — SCROLLABLE tabs
        # -------------------------
        self.ctrl_nb = ttk.Notebook(self.left)
        self.ctrl_nb.grid(row=1, column=0, sticky="nsew")

        self.tab_text_sf   = ScrollableFrame(self.ctrl_nb, height=520)
        self.tab_fonts_sf  = ScrollableFrame(self.ctrl_nb, height=520)
        self.tab_limits_sf = ScrollableFrame(self.ctrl_nb, height=520)
        self.tab_cbar_sf   = ScrollableFrame(self.ctrl_nb, height=520)
        self.tab_cont_sf   = ScrollableFrame(self.ctrl_nb, height=520)
        self.tab_export_sf = ScrollableFrame(self.ctrl_nb, height=520)

        self.tab_text   = self.tab_text_sf.inner
        self.tab_fonts  = self.tab_fonts_sf.inner
        self.tab_limits = self.tab_limits_sf.inner
        self.tab_cbar   = self.tab_cbar_sf.inner
        self.tab_cont   = self.tab_cont_sf.inner
        self.tab_export = self.tab_export_sf.inner

        self.ctrl_nb.add(self.tab_text_sf,   text="Text & labels")
        self.ctrl_nb.add(self.tab_fonts_sf,  text="Sizes & fontsizes")
        self.ctrl_nb.add(self.tab_limits_sf, text="Limits & scales")
        self.ctrl_nb.add(self.tab_cbar_sf,   text="Colorbar")
        self.ctrl_nb.add(self.tab_cont_sf,   text="Contours")
        self.ctrl_nb.add(self.tab_export_sf, text="Export")

        # -------------------------
        # Original preview (bottom-left)
        # -------------------------
        self.orig_box = ttk.LabelFrame(self.left, text="Original (preview)", padding=6)
        self.orig_box.grid(row=2, column=0, sticky="ew", pady=(10, 0))

        self.orig_canvas = tk.Canvas(self.orig_box, width=520, height=240, bg="black",
                                     highlightthickness=1, highlightbackground="#333")
        self.orig_canvas.pack(fill="x")
        self._orig_photo = None

        # -------------------------
        # Matplotlib right (SINGLE figure)
        # -------------------------
        # Matplotlib right (extracted)
        self.fig = Figure(figsize=(6.6, 5.0), dpi=150)
        self.ax = self.fig.add_subplot(111)
        
        # Persistent colorbar axis (create ONCE)
        self._cax = self.fig.add_axes([0.88, 0.12, 0.03, 0.78])
        self._cax.set_visible(True)
        
        self._cbar = None
        self._mesh = None
        
        # optional: keep references to contour/clabel so we can remove
        self._contour_set = None
        self._clabel_texts = []
        
        # guard re-entrant refresh
        self._in_render = False
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill="both", expand=True)

        # Figure border (grey) for "figure resizing by border"
        self._fig_border = Rectangle((0, 0), 1, 1, transform=self.fig.transFigure,
                                     fill=False, linewidth=1.0, edgecolor="0.7", zorder=10)
        self.fig.patches.append(self._fig_border)

        self._cont_artist = None
        self._cont_labels = None

        # persistent user-defined positions (updated by drag/resize)
        self._ax_pos_user = self.ax.get_position().frozen()
        self._cax_pos_user = self._cax.get_position().frozen()
        
        self._user_moved_ax = False
        self._user_moved_cax = False

        # -------------------------
        # Drag / resize state
        # -------------------------
        self._drag_artist = None        # matplotlib Text artist currently dragged
        self._drag_kind = None          # "title" | "cbar_label" | "annotation"
        self._drag_in_figcoords = False

        self._dragging_cbar = False
        self._cbar_press = None
        self._cbar_pos0 = None

        # resize selection & handles
        self._selected_target = None  # "fig" | "ax" | "cbar"
        self._handle_patches = []     # list[Rectangle] in fig coords
        self._active_handle = None    # handle index
        self._resize_press = None     # (x_pix, y_pix)
        self._resize_bbox0 = None     # (x0,y0,w,h) in fig fraction
        self._is_resizing = False

        # Connect events
        self.canvas.mpl_connect("button_press_event", self._on_press_any)
        self.canvas.mpl_connect("button_release_event", self._on_release_any)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion_any)

        # Guard flags (doivent exister avant tout refresh)
        self._in_refresh = False
        self._ui_ready = False


        # -------------------------
        # Vars (UI state)
        # -------------------------
        # titres
        self._titles = []
        self.var_title_sel = tk.IntVar(value=0)
        
        # éditeur "selected title" (doit exister avant _add_title)
        self.var_sel_text = tk.StringVar(value="")
        self.var_sel_fs   = tk.IntVar(value=14)
        self.var_sel_rot  = tk.DoubleVar(value=0.0)
        self.var_sel_box  = tk.BooleanVar(value=True)
        
        # style du titre
        self.var_sel_color  = tk.StringVar(value="#000000")
        self.var_sel_weight = tk.StringVar(value="normal")  # normal|bold
        self.var_sel_style  = tk.StringVar(value="normal")  # normal|italic
        
        # box style
        self.var_sel_box_alpha = tk.DoubleVar(value=0.85)
        self.var_sel_box_face  = tk.StringVar(value="#ffffff")
        self.var_sel_box_edge  = tk.StringVar(value="#000000")
        self.var_sel_box_ls    = tk.StringVar(value="-")
        self.var_sel_box_lw    = tk.DoubleVar(value=1.0)
        

        # axis labels
        self.var_xlabel = tk.StringVar(value="")
        self.var_ylabel = tk.StringVar(value="")
        self.var_fs_xlabel = tk.IntVar(value=12)
        self.var_fs_ylabel = tk.IntVar(value=12)
        self.var_fs_xticks = tk.IntVar(value=10)
        self.var_fs_yticks = tk.IntVar(value=10)

        # figure size
        self.var_fig_w = tk.DoubleVar(value=6.6)
        self.var_fig_h = tk.DoubleVar(value=4.8)
        
        # margins (figure fractions, like subplots_adjust)
        self.var_marg_left   = tk.DoubleVar(value=0.12)
        self.var_marg_right  = tk.DoubleVar(value=0.86)
        self.var_marg_bottom = tk.DoubleVar(value=0.12)
        self.var_marg_top    = tk.DoubleVar(value=0.92)

        # scales & limits
        self.var_xscale = tk.StringVar(value="linear")
        self.var_yscale = tk.StringVar(value="linear")
        self.var_xlim_min = tk.StringVar(value="")
        self.var_xlim_max = tk.StringVar(value="")
        self.var_ylim_min = tk.StringVar(value="")
        self.var_ylim_max = tk.StringVar(value="")

        # grid (independent X/Y)
        self.var_grid_x = tk.BooleanVar(value=False)
        self.var_grid_y = tk.BooleanVar(value=False)
        self.var_grid_color = tk.StringVar(value="#aaaaaa")
        self.var_grid_alpha = tk.DoubleVar(value=0.35)
        self.var_grid_ls = tk.StringVar(value="--")
        self.var_grid_lw = tk.DoubleVar(value=1.0)

        # colormap
        self.var_cmap_family = tk.StringVar(value="Sequential")
        self.var_cmap_name = tk.StringVar(value="Reds")
        self.var_show_colorbar = tk.BooleanVar(value=True)

        # Z range
        self.var_vmin = tk.StringVar(value="")
        self.var_vmax = tk.StringVar(value="")

        # truncate/center
        self.var_cmap_lo = tk.DoubleVar(value=0.0)
        self.var_cmap_hi = tk.DoubleVar(value=1.0)
        self.var_cmap_center = tk.DoubleVar(value=0.5)

        # colorbar label (draggable)
        self.var_cbar_label = tk.StringVar(value="")
        self.var_cbar_label_fs = tk.IntVar(value=12)
        self.var_cbar_label_rot = tk.DoubleVar(value=90.0)  # default vertical

        # annotation font (contour labels, etc.)
        self.var_fs_annot = tk.IntVar(value=10)

        # erase post-process (from your app.zcal)
        self.var_fill_gaps = tk.BooleanVar(value=bool(getattr(self.app.zcal, "erase_fill_gaps", False)))
        self.var_fill_mode = tk.StringVar(value=str(getattr(self.app.zcal, "erase_fill_mode", "y")))
        self.var_fill_passes = tk.IntVar(value=int(getattr(self.app.zcal, "erase_fill_passes", 2)))

        # contours
        self.var_cont_enable = tk.BooleanVar(value=False)
        self.var_cont_n = tk.IntVar(value=10)
        self.var_cont_use_levels = tk.BooleanVar(value=False)
        self.var_cont_min = tk.StringVar(value="")
        self.var_cont_max = tk.StringVar(value="")
        self.var_cont_levels = tk.StringVar(value="")  # comma-separated
        self.var_cont_color = tk.StringVar(value="#000000")
        self.var_cont_ls = tk.StringVar(value="--")
        self.var_cont_lw = tk.DoubleVar(value=1.2)
        self.var_cont_show_labels = tk.BooleanVar(value=False)
        self.var_cont_inline = tk.BooleanVar(value=True)
        self.var_cont_decimals = tk.IntVar(value=2)

        # export
        self.var_outname = tk.StringVar(value="heatmap_extracted.png")
        self.var_format = tk.StringVar(value="png")
        self.var_save_dpi = tk.IntVar(value=300)
        self.var_export_txt = tk.BooleanVar(value=False)
        
        # Create the first title now (safe)
        self._add_title(initial="")

        # -------------------------
        # Build tabs
        # -------------------------
        self._build_tab_text()
        self._build_tab_fonts()
        self._build_tab_limits()
        self._build_tab_cbar()
        self._build_tab_contours()
        self._build_tab_export()
        
        # -------------------------
        # Traces -> refresh
        # -------------------------
        def tr(v):
            v.trace_add("write", lambda *_: self.refresh())
        
        # connecte les vars titres
        for t in self._titles:
            tr(t["text"]); tr(t["fs"]); tr(t["rot"]); tr(t["box"])
            tr(t["color"]); tr(t["weight"]); tr(t["style"])
            tr(t["box_alpha"]); tr(t["box_face"]); tr(t["box_edge"]); tr(t["box_ls"]); tr(t["box_lw"])
        

        # rest
        for v in (
            self.var_xlabel, self.var_ylabel,
            self.var_fs_xlabel, self.var_fs_ylabel, self.var_fs_xticks, self.var_fs_yticks,
            self.var_fig_w, self.var_fig_h,
            self.var_marg_left, self.var_marg_right, self.var_marg_bottom, self.var_marg_top,
            self.var_xscale, self.var_yscale,
            self.var_xlim_min, self.var_xlim_max, self.var_ylim_min, self.var_ylim_max,
            self.var_grid_x, self.var_grid_y, self.var_grid_color, self.var_grid_alpha, self.var_grid_ls, self.var_grid_lw,
            self.var_cmap_family, self.var_cmap_name, self.var_show_colorbar,
            self.var_vmin, self.var_vmax,
            self.var_cmap_lo, self.var_cmap_hi, self.var_cmap_center,
            self.var_cbar_label, self.var_cbar_label_fs, self.var_cbar_label_rot,
            self.var_fs_annot,
            self.var_fill_gaps, self.var_fill_mode, self.var_fill_passes,
            self.var_cont_enable, self.var_cont_n, self.var_cont_use_levels,
            self.var_cont_min, self.var_cont_max, self.var_cont_levels,
            self.var_cont_color, self.var_cont_ls, self.var_cont_lw,
            self.var_cont_show_labels, self.var_cont_inline, self.var_cont_decimals,
        ):
            tr(v)
            
        # UI prête => maintenant refresh autorisé
        self._ui_ready = True
        self.refresh()


    # =========================================================
    # Tabs
    # =========================================================
    def _build_tab_text(self):
        box = ttk.LabelFrame(self.tab_text, text="Titles", padding=8)
        box.pack(fill="x", pady=(0, 10))

        # titles list + buttons
        top = ttk.Frame(box); top.pack(fill="x", pady=2)
        self.lb_titles = tk.Listbox(top, height=4, exportselection=False)
        self.lb_titles.pack(side="left", fill="x", expand=True)
        btns = ttk.Frame(top); btns.pack(side="left", padx=(8, 0))
        ttk.Button(btns, text="Add", command=lambda: self._add_title(initial="New title")).pack(fill="x", pady=2)
        ttk.Button(btns, text="Remove", command=self._remove_selected_title).pack(fill="x", pady=2)

        self._sync_titles_listbox()

        self.lb_titles.bind("<<ListboxSelect>>", lambda e: self._on_select_title())

        # editor
        ed = ttk.LabelFrame(box, text="Selected title", padding=8)
        ed.pack(fill="x", pady=(8, 0))

        r = ttk.Frame(ed); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Text", width=8).pack(side="left")
        ttk.Entry(r, textvariable=self.var_sel_text).pack(side="left", fill="x", expand=True)

        r = ttk.Frame(ed); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Font", width=8).pack(side="left")
        ttk.Spinbox(r, from_=6, to=80, textvariable=self.var_sel_fs, width=6).pack(side="left")
        ttk.Label(r, text="Rot", width=6).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=-180, to=180, increment=1, textvariable=self.var_sel_rot, width=6).pack(side="left")
        ttk.Checkbutton(r, text="Box", variable=self.var_sel_box).pack(side="left", padx=(12, 0))

        ttk.Label(ed, text="Tip: click-and-drag titles on the plot.", justify="left").pack(fill="x", pady=(6, 0))

        # link editor vars to the selected title vars
        for v in (self.var_sel_text, self.var_sel_fs, self.var_sel_rot, self.var_sel_box):
            v.trace_add("write", lambda *_: self._apply_selected_title_vars())

        # axis labels
        box2 = ttk.LabelFrame(self.tab_text, text="Axis labels", padding=8)
        box2.pack(fill="x")

        r = ttk.Frame(box2); r.pack(fill="x", pady=2)
        ttk.Label(r, text="X label", width=10).pack(side="left")
        ttk.Entry(r, textvariable=self.var_xlabel).pack(side="left", fill="x", expand=True)

        r = ttk.Frame(box2); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Y label", width=10).pack(side="left")
        ttk.Entry(r, textvariable=self.var_ylabel).pack(side="left", fill="x", expand=True)

        # colorbar label
        box3 = ttk.LabelFrame(self.tab_text, text="Colorbar label", padding=8)
        box3.pack(fill="x", pady=(10, 0))

        r = ttk.Frame(box3); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Text", width=10).pack(side="left")
        ttk.Entry(r, textvariable=self.var_cbar_label).pack(side="left", fill="x", expand=True)

        r = ttk.Frame(box3); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Font", width=10).pack(side="left")
        ttk.Spinbox(r, from_=6, to=60, textvariable=self.var_cbar_label_fs, width=6).pack(side="left")
        ttk.Label(r, text="Rot", width=6).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=-180, to=180, increment=1, textvariable=self.var_cbar_label_rot, width=6).pack(side="left")
        
        # --- Style (color / weight / italic)
        sty = ttk.LabelFrame(ed, text="Style", padding=8)
        sty.pack(fill="x", pady=(8, 0))
        
        r = ttk.Frame(sty); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Color", width=8).pack(side="left")
        ColorSwatchDropdown(r, self.var_sel_color).pack(side="left")
        
        ttk.Label(r, text="Weight", width=8).pack(side="left", padx=(10, 0))
        ttk.Combobox(r, values=["normal", "bold"], state="readonly",
                     textvariable=self.var_sel_weight, width=8).pack(side="left")
        
        ttk.Label(r, text="Style", width=8).pack(side="left", padx=(10, 0))
        ttk.Combobox(r, values=["normal", "italic"], state="readonly",
                     textvariable=self.var_sel_style, width=8).pack(side="left")
        
        # --- Box style
        bx = ttk.LabelFrame(ed, text="Box style", padding=8)
        bx.pack(fill="x", pady=(8, 0))
        
        r = ttk.Frame(bx); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Alpha", width=8).pack(side="left")
        ttk.Spinbox(r, from_=0.0, to=1.0, increment=0.05,
                    textvariable=self.var_sel_box_alpha, width=6).pack(side="left")
        
        ttk.Label(r, text="Face", width=6).pack(side="left", padx=(10, 0))
        ColorSwatchDropdown(r, self.var_sel_box_face).pack(side="left")
        
        ttk.Label(r, text="Edge", width=6).pack(side="left", padx=(10, 0))
        ColorSwatchDropdown(r, self.var_sel_box_edge).pack(side="left")
        
        r = ttk.Frame(bx); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Linestyle", width=8).pack(side="left")
        ttk.Combobox(r, values=["-", "--", "-.", ":"], state="readonly",
                     textvariable=self.var_sel_box_ls, width=8).pack(side="left")
        
        ttk.Label(r, text="Linewidth", width=8).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=0.2, to=6.0, increment=0.1,
                    textvariable=self.var_sel_box_lw, width=6).pack(side="left")
        
        for v in (self.var_sel_color, self.var_sel_weight, self.var_sel_style,
              self.var_sel_box_alpha, self.var_sel_box_face, self.var_sel_box_edge,
              self.var_sel_box_ls, self.var_sel_box_lw):
            v.trace_add("write", lambda *_: self._apply_selected_title_vars())



        ttk.Label(box3, text="Tip: click-and-drag the colorbar label (it’s independent).").pack(anchor="w", pady=(6, 0))

    def _build_tab_fonts(self):
        # ---- Sizes first
        boxS = ttk.LabelFrame(self.tab_fonts, text="Sizes", padding=8)
        boxS.pack(fill="x")
    
        r = ttk.Frame(boxS); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Fig width (in)", width=14).pack(side="left")
        ttk.Spinbox(r, from_=2.0, to=40.0, increment=0.1, textvariable=self.var_fig_w, width=7).pack(side="left")
        ttk.Label(r, text="Fig height (in)", width=14).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=2.0, to=40.0, increment=0.1, textvariable=self.var_fig_h, width=7).pack(side="left")
    
        # ---- Margins
        boxM = ttk.LabelFrame(self.tab_fonts, text="Margins (figure fractions)", padding=8)
        boxM.pack(fill="x", pady=(10, 0))
    
        r = ttk.Frame(boxM); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Left", width=10).pack(side="left")
        ttk.Spinbox(r, from_=0.0, to=0.9, increment=0.01, textvariable=self.var_marg_left, width=7).pack(side="left")
        ttk.Label(r, text="Right", width=10).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=0.1, to=1.0, increment=0.01, textvariable=self.var_marg_right, width=7).pack(side="left")
    
        r = ttk.Frame(boxM); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Bottom", width=10).pack(side="left")
        ttk.Spinbox(r, from_=0.0, to=0.9, increment=0.01, textvariable=self.var_marg_bottom, width=7).pack(side="left")
        ttk.Label(r, text="Top", width=10).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=0.1, to=1.0, increment=0.01, textvariable=self.var_marg_top, width=7).pack(side="left")
    
        ttk.Label(
            boxM,
            text="Note: margins affect default layout; you can still resize ax/colorbar with handles.",
            justify="left"
        ).pack(anchor="w", pady=(6, 0))
    
        # ---- Fontsizes after
        boxF = ttk.LabelFrame(self.tab_fonts, text="Fontsizes", padding=8)
        boxF.pack(fill="x", pady=(10, 0))
    
        r = ttk.Frame(boxF); r.pack(fill="x", pady=2)
        ttk.Label(r, text="X label fs", width=12).pack(side="left")
        ttk.Spinbox(r, from_=6, to=60, textvariable=self.var_fs_xlabel, width=6).pack(side="left")
        ttk.Label(r, text="Y label fs", width=12).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=6, to=60, textvariable=self.var_fs_ylabel, width=6).pack(side="left")
    
        r = ttk.Frame(boxF); r.pack(fill="x", pady=2)
        ttk.Label(r, text="X ticks fs", width=12).pack(side="left")
        ttk.Spinbox(r, from_=6, to=60, textvariable=self.var_fs_xticks, width=6).pack(side="left")
        ttk.Label(r, text="Y ticks fs", width=12).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=6, to=60, textvariable=self.var_fs_yticks, width=6).pack(side="left")
    
        r = ttk.Frame(boxF); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Annot fs", width=12).pack(side="left")
        ttk.Spinbox(r, from_=6, to=60, textvariable=self.var_fs_annot, width=6).pack(side="left")
        ttk.Label(r, text="Cbar label fs", width=12).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=6, to=60, textvariable=self.var_cbar_label_fs, width=6).pack(side="left")
    


    def _build_tab_limits(self):
        box = ttk.LabelFrame(self.tab_limits, text="Scales", padding=8)
        box.pack(fill="x", pady=(0, 10))

        r = ttk.Frame(box); r.pack(fill="x", pady=2)
        ttk.Label(r, text="X scale", width=10).pack(side="left")
        ttk.Combobox(r, values=["linear", "log"], state="readonly",
                     textvariable=self.var_xscale, width=10).pack(side="left")
        ttk.Label(r, text="Y scale", width=10).pack(side="left", padx=(10, 0))
        ttk.Combobox(r, values=["linear", "log"], state="readonly",
                     textvariable=self.var_yscale, width=10).pack(side="left")

        box2 = ttk.LabelFrame(self.tab_limits, text="Limits", padding=8)
        box2.pack(fill="x")

        r = ttk.Frame(box2); r.pack(fill="x", pady=2)
        ttk.Label(r, text="X min", width=10).pack(side="left")
        ttk.Entry(r, textvariable=self.var_xlim_min, width=12).pack(side="left")
        ttk.Label(r, text="X max", width=10).pack(side="left", padx=(10, 0))
        ttk.Entry(r, textvariable=self.var_xlim_max, width=12).pack(side="left")

        r = ttk.Frame(box2); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Y min", width=10).pack(side="left")
        ttk.Entry(r, textvariable=self.var_ylim_min, width=12).pack(side="left")
        ttk.Label(r, text="Y max", width=10).pack(side="left", padx=(10, 0))
        ttk.Entry(r, textvariable=self.var_ylim_max, width=12).pack(side="left")

        # Grid controls
        box3 = ttk.LabelFrame(self.tab_limits, text="Grid", padding=8)
        box3.pack(fill="x", pady=(10, 0))

        r = ttk.Frame(box3); r.pack(fill="x", pady=2)
        ttk.Checkbutton(r, text="X grid", variable=self.var_grid_x).pack(side="left")
        ttk.Checkbutton(r, text="Y grid", variable=self.var_grid_y).pack(side="left", padx=(10, 0))

        r = ttk.Frame(box3); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Color", width=10).pack(side="left")
        ColorSwatchDropdown(r, self.var_grid_color).pack(side="left")
        ttk.Label(r, text="Alpha", width=8).pack(side="left", padx=(12, 0))
        ttk.Spinbox(r, from_=0.0, to=1.0, increment=0.05, textvariable=self.var_grid_alpha, width=6).pack(side="left")

        r = ttk.Frame(box3); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Linestyle", width=10).pack(side="left")
        ttk.Combobox(r, values=["-", "--", "-.", ":", (0, (1, 1)), (0, (3, 2))],
                     state="readonly", textvariable=self.var_grid_ls, width=10).pack(side="left")
        ttk.Label(r, text="Linewidth", width=10).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=0.2, to=6.0, increment=0.1, textvariable=self.var_grid_lw, width=6).pack(side="left")

    def _build_tab_cbar(self):
        # Matplotlib families
        self._CMAP_FAMILIES = {
            "Sequential": [
                "viridis","plasma","inferno","magma","cividis",
                "Greys","Purples","Blues","Greens","Oranges","Reds",
                "YlOrBr","YlOrRd","OrRd","PuRd","RdPu","BuPu",
                "GnBu","PuBu","YlGnBu","PuBuGn","BuGn","YlGn",
            ],
            "Diverging": [
                "seismic","bwr","coolwarm","RdBu_r","RdBu",
                "RdYlBu","RdYlBu_r","RdYlGn","RdYlGn_r",
                "Spectral","Spectral_r","PiYG","PiYG_r","PRGn","PRGn_r",
                "BrBG","BrBG_r","PuOr","PuOr_r",
            ],
            "Cyclic": [
                "twilight","twilight_shifted","hsv"
            ],
            "Miscellaneous": [
                "ocean","gist_earth","terrain","gist_stern","gnuplot","gnuplot2",
                "CMRmap","brg","gist_rainbow","rainbow","jet","turbo","nipy_spectral","gist_ncar"
            ]
        }

        box = ttk.LabelFrame(self.tab_cbar, text="Colormap", padding=8)
        box.pack(fill="x", pady=(0, 10))

        r = ttk.Frame(box); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Family", width=10).pack(side="left")
        fam = ttk.Combobox(r, values=list(self._CMAP_FAMILIES.keys()),
                           state="readonly", textvariable=self.var_cmap_family, width=14)
        fam.pack(side="left", padx=(6, 10))
        fam.bind("<<ComboboxSelected>>", lambda e: self._on_cmap_family())

        ttk.Label(r, text="Cmap", width=6).pack(side="left")
        self.cb_cmap = ttk.Combobox(
            r,
            values=self._CMAP_FAMILIES.get(self.var_cmap_family.get(), []),
            state="readonly",
            textvariable=self.var_cmap_name,
            width=18
        )
        self.cb_cmap.pack(side="left", padx=(6, 10))
        ttk.Checkbutton(r, text="Show colorbar", variable=self.var_show_colorbar).pack(side="left")

        # Preview / truncate / center (keep aligned)
        box2 = ttk.LabelFrame(self.tab_cbar, text="Preview / truncate / center", padding=8)
        box2.pack(fill="x", pady=(0, 10))

        # IMPORTANT: reuse YOUR ColormapPreview if you already have it.
        # If not, comment these lines and keep your previous widget.
        try:
            self.cmap_preview = ColormapPreview(
                box2,
                cmap_name_var=self.var_cmap_name,
                low_var=self.var_cmap_lo,
                high_var=self.var_cmap_hi,
                center_var=self.var_cmap_center,
                on_change=self.refresh,
                width=500,   # slightly wider and aligned
                height=28
            )
            self.cmap_preview.pack(fill="x")
            ttk.Label(box2, text="Drag markers: L=low, H=high, C=center").pack(anchor="w", pady=(6, 0))
        except Exception:
            ttk.Label(box2, text="(ColormapPreview widget not found in this file.)").pack(anchor="w")

        # Z range
        box3 = ttk.LabelFrame(self.tab_cbar, text="Z range", padding=8)
        box3.pack(fill="x", pady=(0, 10))

        r = ttk.Frame(box3); r.pack(fill="x", pady=2)
        ttk.Label(r, text="vmin", width=10).pack(side="left")
        ttk.Entry(r, textvariable=self.var_vmin, width=12).pack(side="left")
        ttk.Label(r, text="vmax", width=10).pack(side="left", padx=(10, 0))
        ttk.Entry(r, textvariable=self.var_vmax, width=12).pack(side="left")

        # Erase post-process
        box4 = ttk.LabelFrame(self.tab_cbar, text="Erase post-process", padding=8)
        box4.pack(fill="x", pady=(0, 10))

        ttk.Checkbutton(
            box4,
            text="Fill gaps after erase (interp between nearest valid points)",
            variable=self.var_fill_gaps
        ).pack(anchor="w")

        r = ttk.Frame(box4); r.pack(fill="x", pady=4)
        ttk.Label(r, text="Mode", width=10).pack(side="left")
        ttk.Combobox(
            r,
            values=["x", "y", "x_then_y", "y_then_x"],
            state="readonly",
            textvariable=self.var_fill_mode,
            width=12
        ).pack(side="left")

        r = ttk.Frame(box4); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Passes", width=10).pack(side="left")
        ttk.Spinbox(r, from_=1, to=20, textvariable=self.var_fill_passes, width=6).pack(side="left")

        # Colorbar positioning info
        ttk.Label(self.tab_cbar,
                  text="Tip: double-click on the colorbar to select it,\n"
                       "then drag the handles to resize. Drag inside it to move.",
                  justify="left").pack(anchor="w", pady=(6, 0))

    def _build_tab_contours(self):
        box = ttk.LabelFrame(self.tab_cont, text="Contours overlay", padding=8)
        box.pack(fill="x", pady=(0, 10))

        r = ttk.Frame(box); r.pack(fill="x", pady=2)
        ttk.Checkbutton(r, text="Enable contours", variable=self.var_cont_enable).pack(side="left")

        r = ttk.Frame(box); r.pack(fill="x", pady=2)
        ttk.Label(r, text="N levels", width=10).pack(side="left")
        ttk.Spinbox(r, from_=1, to=200, textvariable=self.var_cont_n, width=6).pack(side="left")
        ttk.Checkbutton(r, text="Use only explicit levels", variable=self.var_cont_use_levels).pack(side="left", padx=(12, 0))

        r = ttk.Frame(box); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Min", width=10).pack(side="left")
        ttk.Entry(r, textvariable=self.var_cont_min, width=10).pack(side="left")
        ttk.Label(r, text="Max", width=6).pack(side="left", padx=(10, 0))
        ttk.Entry(r, textvariable=self.var_cont_max, width=10).pack(side="left")

        r = ttk.Frame(box); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Levels", width=10).pack(side="left")
        ttk.Entry(r, textvariable=self.var_cont_levels).pack(side="left", fill="x", expand=True)
        ttk.Label(box, text="Levels: comma-separated (e.g. 0.2,0.3,0.5).").pack(anchor="w", pady=(6, 0))

        box2 = ttk.LabelFrame(self.tab_cont, text="Style", padding=8)
        box2.pack(fill="x", pady=(0, 10))

        r = ttk.Frame(box2); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Color", width=10).pack(side="left")
        ColorSwatchDropdown(r, self.var_cont_color).pack(side="left")
        ttk.Label(r, text="Linestyle", width=10).pack(side="left", padx=(10, 0))
        ttk.Combobox(r, values=["-", "--", "-.", ":", (0, (1, 1)), (0, (3, 2))],
                     state="readonly", textvariable=self.var_cont_ls, width=10).pack(side="left")

        r = ttk.Frame(box2); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Linewidth", width=10).pack(side="left")
        ttk.Spinbox(r, from_=0.2, to=6.0, increment=0.1, textvariable=self.var_cont_lw, width=6).pack(side="left")

        box3 = ttk.LabelFrame(self.tab_cont, text="Labels (clabel)", padding=8)
        box3.pack(fill="x")

        r = ttk.Frame(box3); r.pack(fill="x", pady=2)
        ttk.Checkbutton(r, text="Show labels", variable=self.var_cont_show_labels).pack(side="left")
        ttk.Checkbutton(r, text="Inline", variable=self.var_cont_inline).pack(side="left", padx=(10, 0))
        ttk.Label(r, text="Decimals", width=8).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=0, to=10, textvariable=self.var_cont_decimals, width=6).pack(side="left")

    def _build_tab_export(self):
        box = ttk.LabelFrame(self.tab_export, text="Export", padding=8)
        box.pack(fill="x", pady=(0, 10))

        r = ttk.Frame(box); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Output", width=10).pack(side="left")
        ttk.Entry(r, textvariable=self.var_outname).pack(side="left", fill="x", expand=True)
        ttk.Label(r, text="Fmt", width=4).pack(side="left", padx=(8, 0))
        ttk.Combobox(r, values=["png", "jpg", "pdf"], state="readonly",
                     textvariable=self.var_format, width=6).pack(side="left")

        r = ttk.Frame(box); r.pack(fill="x", pady=2)
        ttk.Label(r, text="DPI", width=10).pack(side="left")
        ttk.Spinbox(r, from_=72, to=1200, increment=10,
                    textvariable=self.var_save_dpi, width=8).pack(side="left")

        ttk.Checkbutton(box, text="Also export .txt (x_axis.txt / y_axis.txt / z_grid.txt)",
                        variable=self.var_export_txt).pack(anchor="w", pady=(6, 0))

        r = ttk.Frame(box); r.pack(fill="x", pady=(10, 2))
        ttk.Button(r, text="Save figure", command=self._save_figure).pack(side="left")
        ttk.Button(r, text="Save data (.npz)", command=self._save_data_npz).pack(side="left", padx=(10, 0))

    # =========================================================
    # Titles management
    # =========================================================
    def _add_title(self, initial=""):
        d = {
            "text": tk.StringVar(value=initial),
            "fs": tk.IntVar(value=18),
            "rot": tk.DoubleVar(value=0.0),
    
            # style
            "color": tk.StringVar(value="#000000"),
            "weight": tk.StringVar(value="normal"),  # normal|bold
            "style": tk.StringVar(value="normal"),   # normal|italic
    
            # box
            "box": tk.BooleanVar(value=True),
            "box_alpha": tk.DoubleVar(value=0.85),
            "box_face": tk.StringVar(value="#ffffff"),
            "box_edge": tk.StringVar(value="#000000"),
            "box_ls": tk.StringVar(value="-"),
            "box_lw": tk.DoubleVar(value=1.0),
    
            # runtime
            "artist": None,
            "pos": (0.5, 1.02),  # axes coords
        }
    
        self._titles.append(d)
    
        # si la listbox existe déjà, la synchroniser
        if hasattr(self, "lb_titles"):
            self._sync_titles_listbox()
            try:
                self.lb_titles.selection_clear(0, "end")
                self.lb_titles.selection_set(len(self._titles) - 1)
                self.lb_titles.activate(len(self._titles) - 1)
            except Exception:
                pass
    
        # si l’éditeur existe déjà, appliquer la sélection
        if hasattr(self, "var_sel_text"):
            try:
                self._on_select_title()
            except Exception:
                pass
    
        # IMPORTANT : pas de refresh tant que l’UI n’est pas prête
        if getattr(self, "_ui_ready", False):
            self.refresh()



    def _remove_selected_title(self):
        idx = self._get_title_index()
        if idx is None:
            return
        if len(self._titles) <= 1:
            messagebox.showinfo("Info", "Keep at least one title entry (can be empty).")
            return
        self._titles.pop(idx)
        self._sync_titles_listbox()
        # reselect
        ni = max(0, min(len(self._titles) - 1, idx))
        self.lb_titles.selection_clear(0, "end")
        self.lb_titles.selection_set(ni)
        self.lb_titles.activate(ni)
        self._on_select_title()
        self.refresh()
        
    def _draw_contours_if_needed(self, Z, x, y):
        # Ensure storage exists
        if not hasattr(self, "_contour_set"):
            self._contour_set = None
        if not hasattr(self, "_clabel_texts"):
            self._clabel_texts = []
    
        # Remove previous (avoid stacking)
        if self._contour_set is not None:
            try:
                for coll in self._contour_set.collections:
                    coll.remove()
            except Exception:
                pass
            self._contour_set = None
    
        if self._clabel_texts:
            for tx in self._clabel_texts:
                try:
                    tx.remove()
                except Exception:
                    pass
            self._clabel_texts = []
    
        if not bool(self.var_cont_enable.get()):
            return
    
        # Mask NaNs for contouring (very important)
        Zm = np.ma.masked_invalid(np.asarray(Z, float))
    
        # choose contour levels
        use_levels = bool(self.var_cont_use_levels.get())
        levels = None
    
        if use_levels:
            raw = (self.var_cont_levels.get() or "").strip()
            if raw:
                try:
                    parts = [p.strip() for p in raw.split(",")]
                    levels = [float(p) for p in parts if p != ""]
                except Exception:
                    levels = None
        else:
            mn = _try_float(self.var_cont_min.get())
            mx = _try_float(self.var_cont_max.get())
    
            # robust min/max from finite values
            try:
                zmin = float(np.nanmin(Zm))
                zmax = float(np.nanmax(Zm))
            except Exception:
                return
    
            if mn is None:
                mn = zmin
            if mx is None:
                mx = zmax
    
            try:
                n = int(self.var_cont_n.get() or 10)
            except Exception:
                n = 10
            n = max(1, min(500, n))
    
            if not (np.isfinite(mn) and np.isfinite(mx)) or mx <= mn:
                return
    
            levels = np.linspace(mn, mx, n)
    
        if levels is None or len(levels) == 0:
            return
    
        color = (self.var_cont_color.get() or "#000000").strip()
        ls = self.var_cont_ls.get()
        try:
            lw = float(self.var_cont_lw.get())
        except Exception:
            lw = 1.2
    
        # Matplotlib contour prefers x,y as 1D for Z(H,W)
        try:
            self._contour_set = self.ax.contour(
                np.asarray(x, float),
                np.asarray(y, float),
                Zm,
                levels=levels,
                colors=[color],
                linewidths=lw,
                linestyles=ls,
                alpha=0.95,
                zorder=8
            )
        except Exception:
            self._contour_set = None
            return
    
        if bool(self.var_cont_show_labels.get()):
            try:
                dec = int(self.var_cont_decimals.get() or 2)
            except Exception:
                dec = 2
            fmt = f"%.{dec}f"
    
            try:
                lbls = self.ax.clabel(
                    self._contour_set,
                    inline=bool(self.var_cont_inline.get()),
                    fontsize=int(self.var_fs_annot.get() or 10),
                    fmt=fmt
                )
                # keep references so we can remove them next render
                self._clabel_texts = list(lbls) if lbls is not None else []
            except Exception:
                self._clabel_texts = []




    def _sync_titles_listbox(self):
        if not hasattr(self, "lb_titles"):
            return
        self.lb_titles.delete(0, "end")
        for i, t in enumerate(self._titles):
            txt = (t["text"].get() or "").strip()
            if txt == "":
                txt = f"(Title {i+1})"
            self.lb_titles.insert("end", txt)

    def _get_title_index(self):
        try:
            sel = self.lb_titles.curselection()
            if not sel:
                return 0
            return int(sel[0])
        except Exception:
            return 0

    def _on_select_title(self):
        idx = self._get_title_index()
        if idx is None or idx < 0 or idx >= len(self._titles):
            return
        t = self._titles[idx]
    
        self.var_sel_text.set(t["text"].get())
        self.var_sel_fs.set(int(t["fs"].get()))
        self.var_sel_rot.set(float(t["rot"].get()))
    
        self.var_sel_color.set(t["color"].get())
        self.var_sel_weight.set(t["weight"].get())
        self.var_sel_style.set(t["style"].get())
    
        self.var_sel_box.set(bool(t["box"].get()))
        self.var_sel_box_alpha.set(float(t["box_alpha"].get()))
        self.var_sel_box_face.set(t["box_face"].get())
        self.var_sel_box_edge.set(t["box_edge"].get())
        self.var_sel_box_ls.set(t["box_ls"].get())
        self.var_sel_box_lw.set(float(t["box_lw"].get()))
    
    
    def _apply_selected_title_vars(self):
        idx = self._get_title_index()
        if idx is None or idx < 0 or idx >= len(self._titles):
            return
        t = self._titles[idx]
    
        t["text"].set(self.var_sel_text.get())
        t["fs"].set(int(self.var_sel_fs.get()))
        t["rot"].set(float(self.var_sel_rot.get()))
    
        t["color"].set(self.var_sel_color.get())
        t["weight"].set(self.var_sel_weight.get())
        t["style"].set(self.var_sel_style.get())
    
        t["box"].set(bool(self.var_sel_box.get()))
        t["box_alpha"].set(float(self.var_sel_box_alpha.get()))
        t["box_face"].set(self.var_sel_box_face.get())
        t["box_edge"].set(self.var_sel_box_edge.get())
        t["box_ls"].set(self.var_sel_box_ls.get())
        t["box_lw"].set(float(self.var_sel_box_lw.get()))
    
        self._sync_titles_listbox()


    # =========================================================
    # Colormap family selection
    # =========================================================
    def _on_cmap_family(self):
        fam = self.var_cmap_family.get()
        lst = self._CMAP_FAMILIES.get(fam, ["seismic"])
        self.cb_cmap.configure(values=lst)
        if self.var_cmap_name.get() not in lst:
            self.var_cmap_name.set(lst[0])
        self.refresh()

    # =========================================================
    # Extraction + refresh
    # =========================================================
    def _sync_fill_to_app(self):
        """Sync UI -> app.zcal, but only mark dirty if something changed."""
        zc = self.app.zcal
    
        new_enabled = bool(self.var_fill_gaps.get())
        mode = (self.var_fill_mode.get() or "x_then_y").strip()
        if mode not in ("x", "y", "x_then_y", "y_then_x"):
            mode = "x_then_y"
        try:
            new_passes = int(self.var_fill_passes.get() or 2)
        except Exception:
            new_passes = 2
    
        old_enabled = bool(getattr(zc, "erase_fill_gaps", False))
        old_mode = str(getattr(zc, "erase_fill_mode", "x_then_y"))
        old_passes = int(getattr(zc, "erase_fill_passes", 2))
    
        changed = (new_enabled != old_enabled) or (mode != old_mode) or (new_passes != old_passes)
    
        zc.erase_fill_gaps = new_enabled
        zc.erase_fill_mode = mode
        zc.erase_fill_passes = new_passes
    
        if changed:
            self.app.mark_extraction_dirty()


    def _update_original_preview(self):
        img = getattr(self.app, "img", None)
        if img is None:
            self.orig_canvas.delete("all")
            self._orig_photo = None
            return
        pil = Image.fromarray(img)
        pil.thumbnail((520, 240))
        self._orig_photo = ImageTk.PhotoImage(pil)
        self.orig_canvas.delete("all")
        self.orig_canvas.create_image(0, 0, anchor="nw", image=self._orig_photo)

    def _compute_here(self):
        if not self.app.can_extract():
            messagebox.showwarning("Not ready", "Il faut: image + axes (tab2) + Z (tab3) + ROI (tab4).")
            return
        try:
            self._sync_fill_to_app()
            self.app.compute_extraction()
        except Exception as e:
            messagebox.showerror("Extraction error", str(e))
            return
        self.app.refresh_all()

    def refresh(self):
        if self._in_refresh:
            return
        self._in_refresh = True
        try:
            # defaults from axis calib if empty
            if self.var_xlabel.get().strip() == "":
                self.var_xlabel.set(getattr(self.app.axis, "x_label", "x"))
            if self.var_ylabel.get().strip() == "":
                self.var_ylabel.set(getattr(self.app.axis, "y_label", "y"))
    
            if self.var_xscale.get() not in ("linear", "log"):
                self.var_xscale.set(getattr(self.app.axis, "x_scale", "linear"))
            if self.var_yscale.get() not in ("linear", "log"):
                self.var_yscale.set(getattr(self.app.axis, "y_scale", "linear"))
    
            # keep app.zcal in sync
            self._sync_fill_to_app()
            self._update_original_preview()
    
            # auto compute (only if dirty)
            if self.var_auto.get() and getattr(self.app, "extract_dirty", True) and self.app.can_extract():
                try:
                    self.app.compute_extraction()
                except Exception:
                    pass
    
            # IMPORTANT: clear resize handles on any refresh/re-render
            # otherwise they accumulate visually
            self._clear_handles()
            self._selected_target = None
    
            self._render()
        finally:
            self._in_refresh = False



    # =========================================================
    # Rendering
    # =========================================================
    def _build_adjusted_cmap(self):
        cmap_name = (self.var_cmap_name.get() or "seismic").strip()
        try:
            base = cm.get_cmap(cmap_name)
        except Exception:
            base = cm.get_cmap("seismic")

        lo = float(self.var_cmap_lo.get())
        hi = float(self.var_cmap_hi.get())
        ce = float(self.var_cmap_center.get())

        lo = max(0.0, min(0.99, lo))
        hi = max(lo + 0.01, min(1.0, hi))
        ce = max(lo + 0.005, min(hi - 0.005, ce))

        def recenter_map(u, center01):
            u = np.asarray(u, float)
            v = np.empty_like(u)
            c = float(center01)
            c = max(1e-9, min(1.0 - 1e-9, c))
            m = u <= c
            v[m] = 0.5 * (u[m] / c)
            v[~m] = 0.5 + 0.5 * ((u[~m] - c) / (1.0 - c))
            return v

        N = 256
        u = np.linspace(0, 1, N)
        center01 = (ce - lo) / max(1e-12, (hi - lo))
        v = recenter_map(u, center01)
        t = lo + (hi - lo) * v
        colors = base(t)
        return ListedColormap(colors, name=f"{cmap_name}_adj")

    def _render(self):
        # size
        try:
            self.fig.set_size_inches(float(self.var_fig_w.get()), float(self.var_fig_h.get()), forward=False)
        except Exception:
            pass
    
        # keep current user positions
        self.ax.set_position(self._ax_pos_user)
        self._cax.set_position(self._cax_pos_user)
    
        # ---------- CLEAR PREVIOUS OVERLAYS CLEANLY ----------
        # Remove previous contour collections + contour labels (if any)
        if getattr(self, "_contour_set", None) is not None:
            try:
                for coll in self._contour_set.collections:
                    coll.remove()
            except Exception:
                pass
            self._contour_set = None
    
        if getattr(self, "_clabel_texts", None):
            for tx in self._clabel_texts:
                try:
                    tx.remove()
                except Exception:
                    pass
            self._clabel_texts = []
    
        # Remove previous titles and colorbar label artists (otherwise they stack)
        for t in getattr(self, "_titles", []):
            a = t.get("artist", None)
            if a is not None:
                try:
                    a.remove()
                except Exception:
                    pass
            t["artist"] = None
    
        if getattr(self, "_cbar_label_artist", None) is not None:
            try:
                self._cbar_label_artist.remove()
            except Exception:
                pass
            self._cbar_label_artist = None
    
        # Clear axes content (OK, but we re-apply everything after)
        self.ax.clear()
        self._cax.clear()
    
        data = self.app.get_extracted()
        if data is None:
            self.ax.set_axis_off()
            self.ax.text(0.5, 0.5, "No extracted heatmap data.\n(Compute extraction in Tab 5.)",
                         ha="center", va="center", fontsize=12)
            self.lbl_status.configure(text="No extraction yet")
            self._clear_handles()
            self.canvas.draw_idle()
            return
    
        x, y, Z = data
        self.lbl_status.configure(text=f"Extracted grid: {Z.shape[1]} (X) × {Z.shape[0]} (Y)")
    
        # colormap
        adj = self._build_adjusted_cmap()
    
        vmin = _try_float(self.var_vmin.get())
        vmax = _try_float(self.var_vmax.get())
    
        xe = _edges(x)
        ye = _edges(y)
    
        self._mesh = self.ax.pcolormesh(
            xe, ye, Z,
            shading="auto",
            cmap=adj,
            vmin=vmin,
            vmax=vmax
        )
    
        # labels/ticks/scales/limits
        self.ax.set_xlabel(self.var_xlabel.get().strip() or "x", fontsize=int(self.var_fs_xlabel.get()))
        self.ax.set_ylabel(self.var_ylabel.get().strip() or "y", fontsize=int(self.var_fs_ylabel.get()))
        self.ax.tick_params(axis="x", labelsize=int(self.var_fs_xticks.get()))
        self.ax.tick_params(axis="y", labelsize=int(self.var_fs_yticks.get()))
    
        xs = self.var_xscale.get()
        ys = self.var_yscale.get()
        if xs in ("linear", "log"):
            self.ax.set_xscale(xs)
        if ys in ("linear", "log"):
            self.ax.set_yscale(ys)
    
        xmin = _try_float(self.var_xlim_min.get())
        xmax = _try_float(self.var_xlim_max.get())
        ymin = _try_float(self.var_ylim_min.get())
        ymax = _try_float(self.var_ylim_max.get())
        try:
            if xmin is not None or xmax is not None:
                self.ax.set_xlim(left=xmin, right=xmax)
            if ymin is not None or ymax is not None:
                self.ax.set_ylim(bottom=ymin, top=ymax)
        except Exception:
            pass
    
        # -------------------------
        # GRID (independent X/Y) — HARD RESET
        # -------------------------
        grid_color = (self.var_grid_color.get() or "#aaaaaa").strip()
        try:
            alpha = float(self.var_grid_alpha.get())
        except Exception:
            alpha = 0.35
        ls = self.var_grid_ls.get()
        try:
            lw = float(self.var_grid_lw.get())
        except Exception:
            lw = 1.0
    
        # Force disable everything first (matplotlib sometimes keeps state)
        self.ax.grid(False, which="both", axis="both")
        # Additionally hard-hide existing gridline artists
        for gl in (self.ax.get_xgridlines() + self.ax.get_ygridlines()):
            try:
                gl.set_visible(False)
            except Exception:
                pass
    
        gx = bool(self.var_grid_x.get())
        gy = bool(self.var_grid_y.get())
        if gx:
            self.ax.grid(True, which="major", axis="x", color=grid_color, alpha=alpha, linestyle=ls, linewidth=lw)
        if gy:
            self.ax.grid(True, which="major", axis="y", color=grid_color, alpha=alpha, linestyle=ls, linewidth=lw)
    
        # -------------------------
        # COLORBAR
        # -------------------------
        if bool(self.var_show_colorbar.get()):
            self._cax.set_visible(True)
            try:
                # recreate on our persistent cax (no new axes stacking)
                self._cbar = self.fig.colorbar(self._mesh, cax=self._cax)
            except Exception:
                self._cax.clear()
                self._cbar = self.fig.colorbar(self._mesh, cax=self._cax)
        else:
            # IMPORTANT: hide cax but do NOT disturb main ax
            self._cax.clear()
            self._cax.set_visible(False)
            self._cbar = None
    
        # -------------------------
        # COLORBAR LABEL (draggable) — figure coords
        # -------------------------
        label = (self.var_cbar_label.get() or "").strip()
        if label and self._cax.get_visible():
            # default position if none
            pos = getattr(self, "_cbar_label_pos", None)
            if pos is None:
                # place near the middle-right of the colorbar axis in figure coords
                p = self._cax.get_position()
                fx = p.x1 + 0.01
                fy = p.y0 + 0.5 * p.height
                pos = (fx, fy)
                self._cbar_label_pos = pos
    
            bbox = dict(facecolor="white", alpha=0.0, edgecolor="none")
            self._cbar_label_artist = self.fig.text(
                pos[0], pos[1], label,
                transform=self.fig.transFigure,
                ha="left", va="center",
                rotation=float(self.var_cbar_label_rot.get() or 90.0),
                fontsize=int(self.var_cbar_label_fs.get() or 12),
                bbox=bbox,
                picker=True
            )
    
        # -------------------------
        # TITLES (multiple)
        # -------------------------
        for t in self._titles:
            txt = (t["text"].get() or "").strip()
            if txt == "":
                t["artist"] = None
                continue
    
            fs = int(t["fs"].get() or 18)
            rot = float(t["rot"].get() or 0.0)
    
            color = (t["color"].get() or "#000000").strip()
            weight = (t["weight"].get() or "normal").strip()
            style = (t["style"].get() or "normal").strip()
    
            do_box = bool(t["box"].get())
            if do_box:
                bbox = dict(
                    facecolor=(t["box_face"].get() or "#ffffff"),
                    edgecolor=(t["box_edge"].get() or "#000000"),
                    alpha=float(t["box_alpha"].get() or 0.85),
                    linewidth=float(t["box_lw"].get() or 1.0),
                    linestyle=(t["box_ls"].get() or "-"),
                )
            else:
                bbox = None
    
            xax, yax = t.get("pos", (0.5, 1.02))
            a = self.ax.text(
                xax, yax, txt,
                transform=self.ax.transAxes,
                ha="center", va="bottom",
                fontsize=fs,
                rotation=rot,
                color=color,
                fontweight=weight,
                fontstyle=style,
                bbox=bbox,
                picker=True
            )
            t["artist"] = a
    
        # -------------------------
        # CONTOURS
        # -------------------------
        self._draw_contours_if_needed(Z, x, y)
    
        # handles: keep them consistent with current selection only
        if getattr(self, "_selected_target", None) is None:
            self._clear_handles()
    
        self.canvas.draw_idle()
    
    
        

    

    # =========================================================
    # Drag + resize interactions
    # =========================================================
    def _on_press_any(self, event):
        if event.button != 1:
            return
    
        # If not resizing and user single-clicks elsewhere, clear selection/handles
        if not getattr(event, "dblclick", False):
            hi = self._hit_handle(event)
            if hi is None:
                # click not on handle -> if click on empty space (not on ax/cbar/text), clear handles
                if event.inaxes not in (self.ax, self._cax) and self._hit_text_artist(event) is None:
                    self._selected_target = None
                    self._clear_handles()
                    self.canvas.draw_idle()
    
        # double-click => select target + show handles (clean)
        if getattr(event, "dblclick", False):
            self._selected_target = None
            self._clear_handles()
            self._select_target_from_event(event)
            self._rebuild_handles()
            self.canvas.draw_idle()
            return
    
        # if handles exist, check if we pressed on a handle
        hi = self._hit_handle(event)
        if hi is not None and self._selected_target is not None:
            self._is_resizing = True
            self._active_handle = hi
            self._resize_press = (event.x, event.y)
            self._resize_bbox0 = self._get_target_bbox(self._selected_target)
            return
    
        # drag titles / cbar label
        art = self._hit_text_artist(event)
        if art is not None:
            self._drag_artist = art
            self._drag_in_figcoords = (art == getattr(self, "_cbar_label_artist", None))
            return
    
        # drag cbar (move) if click inside cbar axis
        if self._cbar is not None and event.inaxes == self._cax:
            self._dragging_cbar = True
            self._cbar_press = (event.x, event.y)
            self._cbar_pos0 = self._cax_pos_user
            return

    def _on_release_any(self, event):
        self._drag_artist = None
        self._drag_in_figcoords = False
    
        self._dragging_cbar = False
        self._cbar_press = None
        self._cbar_pos0 = None
    
        self._is_resizing = False
        self._active_handle = None
        self._resize_press = None
        self._resize_bbox0 = None
    
        # redraw once at end
        try:
            self.canvas.draw_idle()
        except Exception:
            pass

    def _on_motion_any(self, event):
        # resize in progress
        if self._is_resizing and self._selected_target and self._active_handle is not None and self._resize_press and self._resize_bbox0:
            self._resize_target(event)
            self._rebuild_handles()
            self.canvas.draw_idle()
            return
    
        # drag text artist
        if self._drag_artist is not None:
            self._drag_text_artist(event)
            self.canvas.draw_idle()
            return
    
        # drag cbar move
        if self._dragging_cbar and self._cbar_press and self._cbar_pos0:
            dx = (event.x - self._cbar_press[0]) / max(1, self.canvas_widget.winfo_width())
            dy = (event.y - self._cbar_press[1]) / max(1, self.canvas_widget.winfo_height())
            x0 = self._cbar_pos0.x0 + dx
            y0 = self._cbar_pos0.y0 + dy
            w = self._cbar_pos0.width
            h = self._cbar_pos0.height
            x0 = max(0.0, min(1.0 - w, x0))
            y0 = max(0.0, min(1.0 - h, y0))
    
            self._cax_pos_user = self._cax_pos_user.from_bounds(x0, y0, w, h)
            self._cax.set_position(self._cax_pos_user)
    
            # IMPORTANT: margins should no longer auto-move cbar once user moved it
            self._user_moved_cax = True
            
            # If user never dragged the cbar label explicitly, keep it near the cbar
            if getattr(self, "_cbar_label_pos", None) is None and getattr(self, "_cbar_label_artist", None) is not None:
                p = self._cax.get_position().frozen()
                self._cbar_label_pos = (min(0.98, p.x1 + 0.02), p.y0 + 0.5 * p.height)
                self._cbar_label_artist.set_position(self._cbar_label_pos)

    
            self.canvas.draw_idle()



    def _hit_text_artist(self, event):
        # titles
        for t in self._titles:
            a = t.get("artist", None)
            if a is None:
                continue
            try:
                hit, _ = a.contains(event)
                if hit:
                    return a
            except Exception:
                pass

        # cbar label
        a = getattr(self, "_cbar_label_artist", None)
        if a is not None:
            try:
                hit, _ = a.contains(event)
                if hit:
                    return a
            except Exception:
                pass
        return None

    def _drag_text_artist(self, event):
        art = self._drag_artist
        if art is None or event.x is None or event.y is None:
            return
    
        # colorbar label: FIGURE coords
        if art == getattr(self, "_cbar_label_artist", None):
            inv = self.fig.transFigure.inverted()
            fx, fy = inv.transform((event.x, event.y))
            fx = max(0.0, min(1.0, fx))
            fy = max(0.0, min(1.0, fy))
            art.set_position((fx, fy))
            self._cbar_label_pos = (fx, fy)
            return
    
        # titles: AXES coords
        inv = self.ax.transAxes.inverted()
        x_ax, y_ax = inv.transform((event.x, event.y))
        x_ax = max(0.0, min(1.0, x_ax))
        y_ax = max(0.0, min(1.4, y_ax))
        art.set_position((x_ax, y_ax))
    
        for t in self._titles:
            if t.get("artist", None) == art:
                t["pos"] = (x_ax, y_ax)
                break

            
    def _update_colorbar_label_artist(self):
        """
        Create/update a draggable colorbar label (independent text).
        Default position is next to the colorbar axis.
        """
        txt = (self.var_cbar_label.get() or "").strip()
    
        # If no colorbar visible => remove label
        if (self._cbar is None) or (not bool(self.var_show_colorbar.get())) or (not self._cax.get_visible()):
            if getattr(self, "_cbar_label_artist", None) is not None:
                try:
                    self._cbar_label_artist.remove()
                except Exception:
                    pass
                self._cbar_label_artist = None
            return
    
        # Empty text => remove label
        if txt == "":
            if getattr(self, "_cbar_label_artist", None) is not None:
                try:
                    self._cbar_label_artist.remove()
                except Exception:
                    pass
                self._cbar_label_artist = None
            # allow default placement again next time user types something
            self._cbar_label_pos = None
            return
    
        # Default position (if user never dragged it):
        # slightly to the right of cbar, vertically centered
        p = self._cax.get_position().frozen()
        if not hasattr(self, "_cbar_label_pos") or self._cbar_label_pos is None:
            self._cbar_label_pos = (min(0.985, p.x1 + 0.02), p.y0 + 0.5 * p.height)
    
        x, y = self._cbar_label_pos
        fs = int(self.var_cbar_label_fs.get() or 12)
        rot = float(self.var_cbar_label_rot.get() or 90.0)
    
        if getattr(self, "_cbar_label_artist", None) is None:
            self._cbar_label_artist = self.fig.text(
                x, y, txt,
                transform=self.fig.transFigure,
                ha="center", va="center",
                fontsize=fs,
                rotation=rot,
                color="black",
                picker=True,
                zorder=30
            )
        else:
            a = self._cbar_label_artist
            a.set_text(txt)
            a.set_position((x, y))
            a.set_fontsize(fs)
            a.set_rotation(rot)



    # -------------------------
    # Resize selection & handles
    # -------------------------
    def _select_target_from_event(self, event):
        # 1) if click near figure border => figure
        if self._near_figure_border(event, tol_px=8):
            self._selected_target = "fig"
            return

        # 2) inside cbar axes => cbar
        if self._cbar is not None and event.inaxes == self._cax:
            self._selected_target = "cbar"
            return

        # 3) inside main ax => ax
        if event.inaxes == self.ax:
            self._selected_target = "ax"
            return

        self._selected_target = None

    def _near_figure_border(self, event, tol_px=8):
        # check proximity to border in display coords
        # border corners in display coords
        tr = self.fig.transFigure
        pts = np.array([[0,0],[1,0],[1,1],[0,1]])
        disp = tr.transform(pts)
        x0, y0 = disp[:,0].min(), disp[:,1].min()
        x1, y1 = disp[:,0].max(), disp[:,1].max()
        x, y = event.x, event.y
        if x is None or y is None:
            return False
        near_left = abs(x - x0) <= tol_px and (y0 - tol_px) <= y <= (y1 + tol_px)
        near_right = abs(x - x1) <= tol_px and (y0 - tol_px) <= y <= (y1 + tol_px)
        near_bot = abs(y - y0) <= tol_px and (x0 - tol_px) <= x <= (x1 + tol_px)
        near_top = abs(y - y1) <= tol_px and (x0 - tol_px) <= x <= (x1 + tol_px)
        return near_left or near_right or near_bot or near_top

    def _get_target_bbox(self, target):
        # returns (x0,y0,w,h) in figure fraction
        if target == "ax":
            p = self._ax_pos_user
            return (p.x0, p.y0, p.width, p.height)
        if target == "cbar":
            p = self._cax_pos_user
            return (p.x0, p.y0, p.width, p.height)
        # figure = full
        return (0.0, 0.0, 1.0, 1.0)

    def _clear_handles(self):
        # remove artists from figure
        for p in getattr(self, "_handle_patches", []):
            try:
                p.remove()
            except Exception:
                pass
        self._handle_patches = []
    
        # IMPORTANT: also purge any leftover handle-like rectangles that might have
        # lost references (in case of previous bugs)
        try:
            new_patches = []
            for p in list(self.fig.patches):
                if p is self._fig_border:
                    new_patches.append(p)
                    continue
                # our handles are small rectangles with zorder 20
                if isinstance(p, Rectangle) and getattr(p, "zorder", None) == 20:
                    # drop it
                    continue
                new_patches.append(p)
            self.fig.patches = new_patches
        except Exception:
            pass


    def _rebuild_handles(self):
        # remove old
        self._clear_handles()
        if self._selected_target is None:
            return

        x0, y0, w, h = self._get_target_bbox(self._selected_target)

        # 8 handles: corners + mid-sides in FIGURE coords
        hs = 0.012  # handle size in figure fraction
        pts = [
            (x0, y0), (x0 + w/2, y0), (x0 + w, y0),
            (x0, y0 + h/2),           (x0 + w, y0 + h/2),
            (x0, y0 + h), (x0 + w/2, y0 + h), (x0 + w, y0 + h),
        ]

        for (cx, cy) in pts:
            p = Rectangle((cx - hs/2, cy - hs/2), hs, hs,
                          transform=self.fig.transFigure,
                          facecolor="white",
                          edgecolor="black",
                          linewidth=1.0,
                          zorder=20)
            self.fig.patches.append(p)
            self._handle_patches.append(p)

    def _hit_handle(self, event, tol_px=8):
        if not self._handle_patches:
            return None
        x, y = event.x, event.y
        if x is None or y is None:
            return None
        # compare to each handle center in display coords
        for i, p in enumerate(self._handle_patches):
            bb = p.get_bbox()
            cx = bb.x0 + bb.width/2
            cy = bb.y0 + bb.height/2
            # convert fig->display
            disp = self.fig.transFigure.transform((cx, cy))
            if abs(x - disp[0]) <= tol_px and abs(y - disp[1]) <= tol_px:
                return i
        return None

    def _resize_target(self, event):
        target = self._selected_target
        if target is None:
            return
        if event.x is None or event.y is None:
            return
    
        x0, y0, w0, h0 = self._resize_bbox0
        xpress, ypress = self._resize_press
    
        dx_pix = (event.x - xpress)
        dy_pix = (event.y - ypress)
    
        i = self._active_handle  # 0..7 handles
    
        # --- FIG resize (inch change with correct direction depending on handle)
        if target == "fig":
            dpi = float(self.fig.dpi or 100.0)
    
            if i in (2, 4, 7):        # right side
                dw_in = dx_pix / dpi
            elif i in (0, 3, 5):      # left side
                dw_in = -dx_pix / dpi
            else:
                dw_in = 0.0
    
            if i in (0, 1, 2):        # bottom side
                dh_in = dy_pix / dpi
            elif i in (5, 6, 7):      # top side
                dh_in = -dy_pix / dpi
            else:
                dh_in = 0.0
    
            try:
                cur_w = float(self.var_fig_w.get())
                cur_h = float(self.var_fig_h.get())
            except Exception:
                cur_w, cur_h = 6.6, 4.8
    
            self.var_fig_w.set(round(max(2.0, cur_w + dw_in), 2))
            self.var_fig_h.set(round(max(2.0, cur_h + dh_in), 2))
            return
    
        # --- AX / CBAR resize in figure fraction
        dxp = dx_pix / max(1, self.canvas_widget.winfo_width())
        dyp = dy_pix / max(1, self.canvas_widget.winfo_height())
    
        x1 = x0 + w0
        y1 = y0 + h0
    
        if i in (0, 3, 5):  # left
            x0 = x0 + dxp
        if i in (2, 4, 7):  # right
            x1 = x1 + dxp
        if i in (0, 1, 2):  # bottom
            y0 = y0 + dyp
        if i in (5, 6, 7):  # top
            y1 = y1 + dyp
    
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
    
        minw = 0.05 if target != "cbar" else 0.02
        minh = 0.08 if target != "cbar" else 0.10
        w = max(minw, x1 - x0)
        h = max(minh, y1 - y0)
    
        x0 = max(0.0, min(1.0 - w, x0))
        y0 = max(0.0, min(1.0 - h, y0))
    
        if target == "ax":
            self._ax_pos_user = self._ax_pos_user.from_bounds(x0, y0, w, h)
            self.ax.set_position(self._ax_pos_user)
            self._user_moved_ax = True
            return
    
        if target == "cbar":
            self._cax_pos_user = self._cax_pos_user.from_bounds(x0, y0, w, h)
            self._cax.set_position(self._cax_pos_user)
            self._user_moved_cax = True
            return



    # =========================================================
    # Export
    # =========================================================
    def _save_figure(self):
        fmt = (self.var_format.get().strip().lower() or "png")
        if fmt not in ("png", "jpg", "pdf"):
            fmt = "png"
        outname = self.var_outname.get().strip() or f"heatmap_extracted.{fmt}"
        base, ext = os.path.splitext(outname)
        if ext.lower() != f".{fmt}":
            outname = f"{base}.{fmt}"

        path = filedialog.asksaveasfilename(
            title="Save figure",
            defaultextension=f".{fmt}",
            initialfile=outname,
            filetypes=[(fmt.upper(), f"*.{fmt}"), ("All files", "*.*")]
        )
        if not path:
            return
        dpi = int(self.var_save_dpi.get() or 300)
        # NOTE: don't use bbox_inches="tight" if you want exact geometry
        self.fig.savefig(path, dpi=dpi)

    def _save_data_npz(self):
        data = self.app.get_extracted()
        if data is None:
            messagebox.showwarning("No data", "No extracted heatmap data to save.")
            return
        x, y, Z = data

        path = filedialog.asksaveasfilename(
            title="Save extracted data (.npz)",
            defaultextension=".npz",
            filetypes=[("NumPy archive", "*.npz"), ("All files", "*.*")]
        )
        if not path:
            return

        np.savez_compressed(path, x=x, y=y, Z=Z)

        if bool(self.var_export_txt.get()):
            folder = os.path.dirname(path)
            np.savetxt(os.path.join(folder, "x_axis.txt"), x, fmt="%.10g")
            np.savetxt(os.path.join(folder, "y_axis.txt"), y, fmt="%.10g")
            np.savetxt(os.path.join(folder, "z_grid.txt"), Z, fmt="%.10g", delimiter="\t")

        messagebox.showinfo("Saved", "Data saved successfully.")


# =========================
# Step6 Profiles
# =========================
from dataclasses import dataclass, field

@dataclass
class CurveSpec:
    group: str                 # "ycuts" or "xcuts"
    value: float               # cut value (y or x depending group)
    label_prefix: str = ""     # e.g. "mesure "
    label_suffix: str = ""     # e.g. " fs"
    color: str | None = None   # matplotlib color (None => auto)
    lw: float = 1.6
    ls: str = "-"              # "-", "--", ":", "-."
    alpha: float = 1.0

    # fill below curve
    fill: bool = False
    fill_color: str | None = None
    fill_alpha: float = 0.25
    fill_ymin: float = 0.0
    fill_ranges: list[tuple[float, float]] = field(default_factory=list)  # x-ranges (or y-ranges for xcuts-plot)

@dataclass
class FigStyle:
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    fs_title: int = 16
    fs_label: int = 12
    fs_ticks: int = 10
    xscale: str = "linear"
    yscale: str = "linear"
    xlim: tuple[float | None, float | None] = (None, None)
    ylim: tuple[float | None, float | None] = (None, None)
    grid: bool = False



class Step6Profiles(ttk.Frame):
    """
    Tab 6:
    - Left: Notebook with (Cuts, Curve manager, Figure settings, 3D settings)
    - Right: Notebook with 6 tabs: "4 figs" + each fig + "3D"
    """
    def __init__(self, app):
        super().__init__(app.nb)
        self.app = app

        self.columnconfigure(0, weight=0, minsize=540)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self.left = ttk.Frame(self, padding=10)
        self.right = ttk.Frame(self, padding=10)
        self.left.grid(row=0, column=0, sticky="nsew")
        self.right.grid(row=0, column=1, sticky="nsew")

        # state
        self.use_interp = tk.BooleanVar(value=False)

        self.curves_ycuts: list[CurveSpec] = []  # curves for "Z(x) at Y"
        self.curves_xcuts: list[CurveSpec] = []  # curves for "Z(y) at X"

        # per-figure styling
        self.figstyle = {
            1: FigStyle(title="avg over y: Z(x)", xlabel="x", ylabel="Z"),
            2: FigStyle(title="avg over x: Z(y)", xlabel="y", ylabel="Z"),
            3: FigStyle(title="Cuts: Z(x) at Y", xlabel="x", ylabel="Z"),
            4: FigStyle(title="Cuts: Z(y) at X", xlabel="y", ylabel="Z"),
        }

        # ---------- 3D settings ----------
        # colormap families (same spirit as tab 5)
        self._CMAP_FAMILIES_3D = {
            "Sequential": [
                "viridis","plasma","inferno","magma","cividis",
                "Greys","Purples","Blues","Greens","Oranges","Reds",
                "YlOrBr","YlOrRd","OrRd","PuRd","RdPu","BuPu",
                "GnBu","PuBu","YlGnBu","PuBuGn","BuGn","YlGn",
            ],
            "Diverging": [
                "seismic","bwr","coolwarm","RdBu_r","RdBu",
                "RdYlBu","RdYlBu_r","RdYlGn","RdYlGn_r",
                "Spectral","Spectral_r","PiYG","PiYG_r","PRGn","PRGn_r",
                "BrBG","BrBG_r","PuOr","PuOr_r",
            ],
            "Cyclic": ["twilight","twilight_shifted","hsv"],
            "Miscellaneous": [
                "ocean","gist_earth","terrain","gist_stern","gnuplot","gnuplot2",
                "CMRmap","brg","gist_rainbow","rainbow","jet","turbo","nipy_spectral","gist_ncar"
            ],
        }

        self.var3d_cmap_family = tk.StringVar(value="Diverging")
        self.var3d_cmap_name = tk.StringVar(value="seismic")
        self.var3d_cmap_lo = tk.DoubleVar(value=0.0)
        self.var3d_cmap_hi = tk.DoubleVar(value=1.0)
        self.var3d_cmap_center = tk.DoubleVar(value=0.5)

        self.var3d_vmin = tk.StringVar(value="")
        self.var3d_vmax = tk.StringVar(value="")

        self.var3d_elev = tk.DoubleVar(value=25.0)
        self.var3d_azim = tk.DoubleVar(value=-60.0)
        self.var3d_zscale = tk.StringVar(value="linear")  # linear / log

        self.var3d_wire = tk.BooleanVar(value=False)
        self.var3d_show_contours = tk.BooleanVar(value=True)

        # perf / quality knobs
        self.var3d_downsample = tk.IntVar(value=2)  # 1=no downsample
        self.var3d_rstride = tk.IntVar(value=2)
        self.var3d_cstride = tk.IntVar(value=2)

        # ---------- LEFT NOTEBOOK ----------
        self.left_nb = ttk.Notebook(self.left)
        self.left_nb.pack(fill="both", expand=True)

        self.tab_cuts = ttk.Frame(self.left_nb, padding=8)
        self.tab_mgr = ttk.Frame(self.left_nb, padding=8)
        self.tab_fig = ttk.Frame(self.left_nb, padding=8)
        self.tab_3d = ttk.Frame(self.left_nb, padding=8)

        self.left_nb.add(self.tab_cuts, text="Cuts")
        self.left_nb.add(self.tab_mgr, text="Curve manager")
        self.left_nb.add(self.tab_fig, text="Figure settings")
        self.left_nb.add(self.tab_3d, text="3D settings")

        self._build_left_cuts()
        self._build_left_manager()
        self._build_left_figure_settings()
        self._build_left_3d_settings()

        # ---------- RIGHT NOTEBOOK ----------
        self.right_nb = ttk.Notebook(self.right)
        self.right_nb.pack(fill="both", expand=True)

        self.tab_all = ttk.Frame(self.right_nb, padding=6)
        self.tab_f1  = ttk.Frame(self.right_nb, padding=6)
        self.tab_f2  = ttk.Frame(self.right_nb, padding=6)
        self.tab_f3  = ttk.Frame(self.right_nb, padding=6)
        self.tab_f4  = ttk.Frame(self.right_nb, padding=6)
        self.tab_3dview = ttk.Frame(self.right_nb, padding=6)

        self.right_nb.add(self.tab_all, text="4 figs")
        self.right_nb.add(self.tab_f1,  text="avg over y: Z(x)")
        self.right_nb.add(self.tab_f2,  text="avg over x: Z(y)")
        self.right_nb.add(self.tab_f3,  text="Cuts: Z(x) at Y")
        self.right_nb.add(self.tab_f4,  text="Cuts: Z(y) at X")
        self.right_nb.add(self.tab_3dview, text="3D view")

        self._build_right_figures()
        self._build_right_3d()

        # refresh
        self.refresh()

    # ----------------------------
    # LEFT: 3D settings
    # ----------------------------
    def _build_left_3d_settings(self):
        info = ttk.Label(
            self.tab_3d,
            text="3D view: rotate with mouse (drag), zoom with wheel.\nUse the toolbar for pan/zoom/reset.",
            justify="left"
        )
        info.pack(anchor="w", pady=(0, 8))

        box_cmap = ttk.LabelFrame(self.tab_3d, text="Colormap", padding=8)
        box_cmap.pack(fill="x", pady=(0, 10))

        r = ttk.Frame(box_cmap); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Family", width=10).pack(side="left")
        cb_f = ttk.Combobox(
            r, values=list(self._CMAP_FAMILIES_3D.keys()),
            state="readonly", textvariable=self.var3d_cmap_family, width=14
        )
        cb_f.pack(side="left", padx=(6, 10))
        cb_f.bind("<<ComboboxSelected>>", lambda e: self._on_3d_cmap_family())

        ttk.Label(r, text="Cmap", width=6).pack(side="left")
        self.cb3d_cmap = ttk.Combobox(
            r,
            values=self._CMAP_FAMILIES_3D.get(self.var3d_cmap_family.get(), []),
            state="readonly",
            textvariable=self.var3d_cmap_name,
            width=18
        )
        self.cb3d_cmap.pack(side="left", padx=(6, 0))

        prev = ttk.LabelFrame(self.tab_3d, text="Preview / truncate / center", padding=8)
        prev.pack(fill="x", pady=(0, 10))

        self.cmap_preview_3d = ColormapPreview(
            prev,
            cmap_name_var=self.var3d_cmap_name,
            low_var=self.var3d_cmap_lo,
            high_var=self.var3d_cmap_hi,
            center_var=self.var3d_cmap_center,
            on_change=self.refresh,
            width=440,
            height=28
        )
        self.cmap_preview_3d.pack(fill="x")
        ttk.Label(prev, text="Drag markers: L=low, H=high, C=center").pack(anchor="w", pady=(6, 0))

        box_clim = ttk.LabelFrame(self.tab_3d, text="Z range (color limits)", padding=8)
        box_clim.pack(fill="x", pady=(0, 10))

        r = ttk.Frame(box_clim); r.pack(fill="x", pady=2)
        ttk.Label(r, text="vmin", width=10).pack(side="left")
        ttk.Entry(r, textvariable=self.var3d_vmin, width=12).pack(side="left")
        ttk.Label(r, text="vmax", width=10).pack(side="left", padx=(10, 0))
        ttk.Entry(r, textvariable=self.var3d_vmax, width=12).pack(side="left")

        box_view = ttk.LabelFrame(self.tab_3d, text="View / interaction", padding=8)
        box_view.pack(fill="x", pady=(0, 10))

        r = ttk.Frame(box_view); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Elev", width=10).pack(side="left")
        ttk.Spinbox(r, from_=-90, to=90, increment=1.0, textvariable=self.var3d_elev, width=8).pack(side="left")
        ttk.Label(r, text="Azim", width=10).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=-180, to=180, increment=1.0, textvariable=self.var3d_azim, width=8).pack(side="left")

        r = ttk.Frame(box_view); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Z scale", width=10).pack(side="left")
        ttk.Combobox(r, values=["linear","log"], state="readonly", textvariable=self.var3d_zscale, width=10).pack(side="left")
        ttk.Checkbutton(r, text="Wireframe", variable=self.var3d_wire, command=self.refresh).pack(side="left", padx=(12, 0))
        ttk.Checkbutton(r, text="Contours", variable=self.var3d_show_contours, command=self.refresh).pack(side="left", padx=(12, 0))

        box_perf = ttk.LabelFrame(self.tab_3d, text="Performance", padding=8)
        box_perf.pack(fill="x")

        r = ttk.Frame(box_perf); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Downsample", width=12).pack(side="left")
        ttk.Spinbox(r, from_=1, to=10, increment=1, textvariable=self.var3d_downsample, width=6).pack(side="left")
        ttk.Label(r, text="rstride", width=8).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=1, to=20, increment=1, textvariable=self.var3d_rstride, width=6).pack(side="left")
        ttk.Label(r, text="cstride", width=8).pack(side="left", padx=(10, 0))
        ttk.Spinbox(r, from_=1, to=20, increment=1, textvariable=self.var3d_cstride, width=6).pack(side="left")

        bb = ttk.Frame(self.tab_3d)
        bb.pack(fill="x", pady=(10, 0))
        ttk.Button(bb, text="Reset view", command=self._reset_3d_view).pack(side="left")
        ttk.Button(bb, text="Apply + refresh", command=self.refresh).pack(side="left", padx=(10, 0))

        # traces => refresh 3D
        for v in (
            self.var3d_cmap_family, self.var3d_cmap_name,
            self.var3d_cmap_lo, self.var3d_cmap_hi, self.var3d_cmap_center,
            self.var3d_vmin, self.var3d_vmax,
            self.var3d_elev, self.var3d_azim, self.var3d_zscale,
            self.var3d_downsample, self.var3d_rstride, self.var3d_cstride,
        ):
            v.trace_add("write", lambda *_: self.refresh())

    def _on_3d_cmap_family(self):
        fam = self.var3d_cmap_family.get()
        lst = self._CMAP_FAMILIES_3D.get(fam, ["seismic"])
        self.cb3d_cmap.configure(values=lst)
        if self.var3d_cmap_name.get() not in lst:
            self.var3d_cmap_name.set(lst[0])
        self.refresh()

    def _reset_3d_view(self):
        self.var3d_elev.set(25.0)
        self.var3d_azim.set(-60.0)
        self.refresh()

    # ----------------------------
    # RIGHT: 3D build
    # ----------------------------
    def _build_right_3d(self):
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        top = ttk.Frame(self.tab_3dview)
        top.pack(fill="both", expand=True)

        # Figure 3D
        self.fig3d = Figure(figsize=(8.0, 6.0), dpi=100)
        self.ax3d = self.fig3d.add_subplot(111, projection="3d")

        self.can3d = FigureCanvasTkAgg(self.fig3d, master=top)
        self.can3d.get_tk_widget().pack(fill="both", expand=True)

        # Toolbar (very useful / “industrial” feel)
        tb = NavigationToolbar2Tk(self.can3d, top, pack_toolbar=False)
        tb.update()
        tb.pack(fill="x", side="bottom")

        # (Optionnel) meilleure sensation interaction
        try:
            self.ax3d.set_box_aspect((1, 1, 0.5))
        except Exception:
            pass

    # ----------------------------
    # LEFT: Cuts
    # ----------------------------
    def _build_left_cuts(self):
        info = ttk.Label(self.tab_cuts, text="Compute extraction in Tab 5, then choose cuts here.")
        info.pack(anchor="w", pady=(0, 6))

        add = ttk.LabelFrame(self.tab_cuts, text="Add cut value (manual)", padding=6)
        add.pack(fill="x", pady=(0, 6))

        r = ttk.Frame(add); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Add X cut:", width=12).pack(side="left")
        self.en_add_x = ttk.Entry(r, width=12); self.en_add_x.pack(side="left")
        ttk.Button(r, text="Add", command=self._add_x_cut).pack(side="left", padx=(6, 0))

        r = ttk.Frame(add); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Add Y cut:", width=12).pack(side="left")
        self.en_add_y = ttk.Entry(r, width=12); self.en_add_y.pack(side="left")
        ttk.Button(r, text="Add", command=self._add_y_cut).pack(side="left", padx=(6, 0))

        ttk.Checkbutton(
            add,
            text="Interpolate between nearest cuts (instead of nearest only)",
            variable=self.use_interp,
            command=self.refresh
        ).pack(anchor="w", pady=(6, 0))

        panes = ttk.PanedWindow(self.tab_cuts, orient="horizontal")
        panes.pack(fill="both", expand=True)

        boxY = ttk.LabelFrame(panes, text="Select Y cuts (Z(x) at Y)", padding=6)
        boxX = ttk.LabelFrame(panes, text="Select X cuts (Z(y) at X)", padding=6)
        panes.add(boxY, weight=1)
        panes.add(boxX, weight=1)

        # Y list
        self.list_y = tk.Listbox(boxY, selectmode="extended", height=10)
        sy = ttk.Scrollbar(boxY, orient="vertical", command=self.list_y.yview)
        self.list_y.configure(yscrollcommand=sy.set)
        self.list_y.pack(side="left", fill="both", expand=True)
        sy.pack(side="left", fill="y")
        ttk.Button(boxY, text="Apply selection", command=self._apply_y_sel).pack(fill="x", pady=(6, 0))

        # X list
        self.list_x = tk.Listbox(boxX, selectmode="extended", height=10)
        sx = ttk.Scrollbar(boxX, orient="vertical", command=self.list_x.yview)
        self.list_x.configure(yscrollcommand=sx.set)
        self.list_x.pack(side="left", fill="both", expand=True)
        sx.pack(side="left", fill="y")
        ttk.Button(boxX, text="Apply selection", command=self._apply_x_sel).pack(fill="x", pady=(6, 0))

        tip = ttk.LabelFrame(self.tab_cuts, text="Legend", padding=6)
        tip.pack(fill="x", pady=(6, 0))
        ttk.Label(tip, text="Tip: legends are draggable on plots (click + hold on legend).").pack(anchor="w")

    def _populate_axis_lists(self):
        data = self.app.get_extracted()
        self.list_x.delete(0, "end")
        self.list_y.delete(0, "end")
        if data is None:
            return
        x, y, _Z = data
        fmt = "{:.6g}"
        for v in y:
            self.list_y.insert("end", fmt.format(float(v)))
        for v in x:
            self.list_x.insert("end", fmt.format(float(v)))

    def _apply_y_sel(self):
        data = self.app.get_extracted()
        if data is None:
            return
        _x, y, _Z = data
        sel = list(self.list_y.curselection())
        if not sel:
            return
        chosen = []
        for i in sel:
            try:
                v = float(self.list_y.get(i))
            except Exception:
                continue
            chosen.append(v)
        self._set_curves_from_values(group="ycuts", values=chosen)
        self._refresh_curve_manager_lists()
        self.refresh()

    def _apply_x_sel(self):
        data = self.app.get_extracted()
        if data is None:
            return
        x, _y, _Z = data
        sel = list(self.list_x.curselection())
        if not sel:
            return
        chosen = []
        for i in sel:
            try:
                v = float(self.list_x.get(i))
            except Exception:
                continue
            chosen.append(v)
        self._set_curves_from_values(group="xcuts", values=chosen)
        self._refresh_curve_manager_lists()
        self.refresh()

    def _add_x_cut(self):
        data = self.app.get_extracted()
        if data is None:
            messagebox.showwarning("No data", "Compute extraction in Tab 5 first.")
            return
        v = _try_float(self.en_add_x.get())
        if v is None:
            return
        self._add_or_keep_curve("xcuts", float(v))
        self._refresh_curve_manager_lists()
        self.refresh()

    def _add_y_cut(self):
        data = self.app.get_extracted()
        if data is None:
            messagebox.showwarning("No data", "Compute extraction in Tab 5 first.")
            return
        v = _try_float(self.en_add_y.get())
        if v is None:
            return
        self._add_or_keep_curve("ycuts", float(v))
        self._refresh_curve_manager_lists()
        self.refresh()

    # ----------------------------
    # LEFT: Curve manager
    # ----------------------------
    def _build_left_manager(self):
        panes = ttk.PanedWindow(self.tab_mgr, orient="horizontal")
        panes.pack(fill="both", expand=True)

        boxY = ttk.LabelFrame(panes, text="Curves: Z(x) at Y", padding=6)
        boxX = ttk.LabelFrame(panes, text="Curves: Z(y) at X", padding=6)
        panes.add(boxY, weight=1)
        panes.add(boxX, weight=1)

        self.lb_ycuts = tk.Listbox(boxY, height=10)
        self.lb_ycuts.pack(fill="both", expand=True)

        self.lb_xcuts = tk.Listbox(boxX, height=10)
        self.lb_xcuts.pack(fill="both", expand=True)

        self._drag_src = None
        self.lb_ycuts.bind("<ButtonPress-1>", lambda e: self._lb_drag_start(e, "ycuts"))
        self.lb_ycuts.bind("<B1-Motion>",     lambda e: self._lb_drag_motion(e, "ycuts"))
        self.lb_ycuts.bind("<ButtonRelease-1>", lambda e: self._lb_drag_drop(e, "ycuts"))

        self.lb_xcuts.bind("<ButtonPress-1>", lambda e: self._lb_drag_start(e, "xcuts"))
        self.lb_xcuts.bind("<B1-Motion>",     lambda e: self._lb_drag_motion(e, "xcuts"))
        self.lb_xcuts.bind("<ButtonRelease-1>", lambda e: self._lb_drag_drop(e, "xcuts"))

        ed = ttk.LabelFrame(self.tab_mgr, text="Selected curve editor", padding=8)
        ed.pack(fill="x", pady=(10, 0))

        r = ttk.Frame(ed); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Label prefix", width=12).pack(side="left")
        self.en_prefix = ttk.Entry(r); self.en_prefix.pack(side="left", fill="x", expand=True)
        ttk.Label(r, text="suffix", width=6).pack(side="left", padx=(8, 0))
        self.en_suffix = ttk.Entry(r, width=12); self.en_suffix.pack(side="left")

        r = ttk.Frame(ed); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Color", width=12).pack(side="left")
        self.en_color = ttk.Entry(r, width=12); self.en_color.pack(side="left")
        ttk.Label(r, text="lw", width=3).pack(side="left", padx=(8, 0))
        self.sp_lw = ttk.Spinbox(r, from_=0.2, to=8.0, increment=0.1, width=6); self.sp_lw.pack(side="left")
        ttk.Label(r, text="ls", width=3).pack(side="left", padx=(8, 0))
        self.cb_ls = ttk.Combobox(r, values=["-","--",":","-."], state="readonly", width=5)
        self.cb_ls.set("-")
        self.cb_ls.pack(side="left")
        ttk.Label(r, text="α", width=2).pack(side="left", padx=(8, 0))
        self.sp_alpha = ttk.Spinbox(r, from_=0.1, to=1.0, increment=0.05, width=6); self.sp_alpha.pack(side="left")

        fill = ttk.LabelFrame(self.tab_mgr, text="Fill options (below curve)", padding=8)
        fill.pack(fill="x", pady=(10, 0))

        r = ttk.Frame(fill); r.pack(fill="x", pady=2)
        self.var_fill = tk.BooleanVar(value=False)
        ttk.Checkbutton(r, text="Enable fill below curve", variable=self.var_fill).pack(side="left")
        ttk.Label(r, text="fill color", width=10).pack(side="left", padx=(10, 0))
        self.en_fill_color = ttk.Entry(r, width=12); self.en_fill_color.pack(side="left")
        ttk.Label(r, text="α", width=2).pack(side="left", padx=(10, 0))
        self.sp_fill_alpha = ttk.Spinbox(r, from_=0.05, to=1.0, increment=0.05, width=6); self.sp_fill_alpha.pack(side="left")
        ttk.Label(r, text="ymin", width=5).pack(side="left", padx=(10, 0))
        self.en_fill_ymin = ttk.Entry(r, width=10); self.en_fill_ymin.pack(side="left")

        r = ttk.Frame(fill); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Ranges (e.g. 0.2:0.5,0.8:1.0)", width=32).pack(side="left")
        self.en_ranges = ttk.Entry(r)
        self.en_ranges.pack(side="left", fill="x", expand=True)

        between = ttk.LabelFrame(self.tab_mgr, text="Fill between two curves", padding=8)
        between.pack(fill="x", pady=(10, 0))

        r = ttk.Frame(between); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Group", width=8).pack(side="left")
        self.cb_between_group = ttk.Combobox(r, values=["ycuts", "xcuts"], state="readonly", width=8)
        self.cb_between_group.set("ycuts")
        self.cb_between_group.pack(side="left")

        ttk.Label(r, text="i", width=2).pack(side="left", padx=(10, 0))
        self.sp_between_i = ttk.Spinbox(r, from_=0, to=999, increment=1, width=6)
        self.sp_between_i.pack(side="left")

        ttk.Label(r, text="j", width=2).pack(side="left", padx=(10, 0))
        self.sp_between_j = ttk.Spinbox(r, from_=0, to=999, increment=1, width=6)
        self.sp_between_j.pack(side="left")

        ttk.Label(r, text="color", width=5).pack(side="left", padx=(10, 0))
        self.en_between_color = ttk.Entry(r, width=12); self.en_between_color.pack(side="left")
        ttk.Label(r, text="α", width=2).pack(side="left", padx=(10, 0))
        self.sp_between_alpha = ttk.Spinbox(r, from_=0.05, to=1.0, increment=0.05, width=6)
        self.sp_between_alpha.pack(side="left")

        r = ttk.Frame(between); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Ranges (optional)", width=12).pack(side="left")
        self.en_between_ranges = ttk.Entry(r)
        self.en_between_ranges.pack(side="left", fill="x", expand=True)

        b = ttk.Frame(self.tab_mgr)
        b.pack(fill="x", pady=(10, 0))

        ttk.Button(b, text="Apply to selected", command=self._apply_curve_editor).pack(side="left")
        ttk.Button(b, text="Delete selected", command=self._delete_selected_curve).pack(side="left", padx=(10, 0))
        ttk.Button(b, text="Fill-between now", command=self._apply_fill_between).pack(side="left", padx=(10, 0))
        ttk.Button(b, text="Refresh plots", command=self.refresh).pack(side="right")

        self.lb_ycuts.bind("<<ListboxSelect>>", lambda e: self._load_selected_into_editor("ycuts"))
        self.lb_xcuts.bind("<<ListboxSelect>>", lambda e: self._load_selected_into_editor("xcuts"))

    def _refresh_curve_manager_lists(self):
        self.lb_ycuts.delete(0, "end")
        self.lb_xcuts.delete(0, "end")
        for i, c in enumerate(self.curves_ycuts):
            self.lb_ycuts.insert("end", f"{i:02d}  y={c.value:.6g}  label='{self._curve_label(c)}'")
        for i, c in enumerate(self.curves_xcuts):
            self.lb_xcuts.insert("end", f"{i:02d}  x={c.value:.6g}  label='{self._curve_label(c)}'")

    def _curve_label(self, spec: CurveSpec) -> str:
        v = f"{spec.value:.6g}"
        return f"{spec.label_prefix}{v}{spec.label_suffix}"

    def _get_selected_curve(self, group: str) -> tuple[int | None, CurveSpec | None]:
        if group == "ycuts":
            sel = self.lb_ycuts.curselection()
            if not sel:
                return None, None
            idx = int(sel[0])
            if 0 <= idx < len(self.curves_ycuts):
                return idx, self.curves_ycuts[idx]
        else:
            sel = self.lb_xcuts.curselection()
            if not sel:
                return None, None
            idx = int(sel[0])
            if 0 <= idx < len(self.curves_xcuts):
                return idx, self.curves_xcuts[idx]
        return None, None

    def _load_selected_into_editor(self, group: str):
        idx, spec = self._get_selected_curve(group)
        if spec is None:
            return
        self.en_prefix.delete(0, "end"); self.en_prefix.insert(0, spec.label_prefix)
        self.en_suffix.delete(0, "end"); self.en_suffix.insert(0, spec.label_suffix)
        self.en_color.delete(0, "end");  self.en_color.insert(0, "" if spec.color is None else str(spec.color))
        self.sp_lw.delete(0, "end");     self.sp_lw.insert(0, str(spec.lw))
        self.cb_ls.set(spec.ls if spec.ls in ("-","--",":","-.") else "-")
        self.sp_alpha.delete(0, "end");  self.sp_alpha.insert(0, str(spec.alpha))

        self.var_fill.set(bool(spec.fill))
        self.en_fill_color.delete(0, "end"); self.en_fill_color.insert(0, "" if spec.fill_color is None else str(spec.fill_color))
        self.sp_fill_alpha.delete(0, "end"); self.sp_fill_alpha.insert(0, str(spec.fill_alpha))
        self.en_fill_ymin.delete(0, "end");  self.en_fill_ymin.insert(0, str(spec.fill_ymin))
        self.en_ranges.delete(0, "end");     self.en_ranges.insert(0, self._ranges_to_str(spec.fill_ranges))

    def _apply_curve_editor(self):
        group = "ycuts" if self.lb_ycuts.curselection() else ("xcuts" if self.lb_xcuts.curselection() else None)
        if group is None:
            return
        idx, spec = self._get_selected_curve(group)
        if spec is None:
            return

        spec.label_prefix = self.en_prefix.get() or ""
        spec.label_suffix = self.en_suffix.get() or ""
        col = (self.en_color.get() or "").strip()
        spec.color = col if col != "" else None

        try:
            spec.lw = float(self.sp_lw.get())
        except Exception:
            pass
        spec.ls = self.cb_ls.get() if self.cb_ls.get() in ("-","--",":","-.") else "-"
        try:
            spec.alpha = float(self.sp_alpha.get())
        except Exception:
            pass

        spec.fill = bool(self.var_fill.get())
        fc = (self.en_fill_color.get() or "").strip()
        spec.fill_color = fc if fc != "" else None
        try:
            spec.fill_alpha = float(self.sp_fill_alpha.get())
        except Exception:
            pass
        fy = _try_float(self.en_fill_ymin.get())
        if fy is not None:
            spec.fill_ymin = float(fy)
        spec.fill_ranges = self._parse_ranges(self.en_ranges.get())

        self._refresh_curve_manager_lists()
        self.refresh()

    def _delete_selected_curve(self):
        if self.lb_ycuts.curselection():
            idx = int(self.lb_ycuts.curselection()[0])
            if 0 <= idx < len(self.curves_ycuts):
                self.curves_ycuts.pop(idx)
        elif self.lb_xcuts.curselection():
            idx = int(self.lb_xcuts.curselection()[0])
            if 0 <= idx < len(self.curves_xcuts):
                self.curves_xcuts.pop(idx)
        self._refresh_curve_manager_lists()
        self.refresh()

    def _lb_drag_start(self, event, group: str):
        lb = self.lb_ycuts if group == "ycuts" else self.lb_xcuts
        idx = lb.nearest(event.y)
        self._drag_src = (group, idx)

    def _lb_drag_motion(self, event, group: str):
        lb = self.lb_ycuts if group == "ycuts" else self.lb_xcuts
        idx = lb.nearest(event.y)
        lb.selection_clear(0, "end")
        lb.selection_set(idx)

    def _lb_drag_drop(self, event, group: str):
        if self._drag_src is None:
            return
        g0, i0 = self._drag_src
        if g0 != group:
            self._drag_src = None
            return

        lb = self.lb_ycuts if group == "ycuts" else self.lb_xcuts
        i1 = lb.nearest(event.y)
        self._drag_src = None
        if i1 == i0:
            return

        arr = self.curves_ycuts if group == "ycuts" else self.curves_xcuts
        if not (0 <= i0 < len(arr) and 0 <= i1 < len(arr)):
            return
        item = arr.pop(i0)
        arr.insert(i1, item)

        self._refresh_curve_manager_lists()
        lb.selection_clear(0, "end")
        lb.selection_set(i1)
        self.refresh()

    def _apply_fill_between(self):
        g = self.cb_between_group.get()
        try:
            i = int(float(self.sp_between_i.get()))
            j = int(float(self.sp_between_j.get()))
        except Exception:
            return
        color = (self.en_between_color.get() or "").strip() or None
        try:
            alpha = float(self.sp_between_alpha.get())
        except Exception:
            alpha = 0.2
        ranges = self._parse_ranges(self.en_between_ranges.get())

        self._between_request = {
            "group": g, "i": i, "j": j,
            "color": color, "alpha": alpha,
            "ranges": ranges,
        }
        self.refresh()

    # ----------------------------
    # LEFT: Figure settings
    # ----------------------------
    def _build_left_figure_settings(self):
        self.fig_nb = ttk.Notebook(self.tab_fig)
        self.fig_nb.pack(fill="both", expand=True)

        self._fig_tabs = {}
        for k in (1, 2, 3, 4):
            fr = ttk.Frame(self.fig_nb, padding=6)
            self.fig_nb.add(fr, text=f"Fig {k}")
            self._fig_tabs[k] = fr
            self._build_one_fig_settings(k, fr)

        ttk.Button(self.tab_fig, text="Apply + refresh", command=self.refresh).pack(anchor="w", pady=(8, 0))

    def _build_one_fig_settings(self, fig_id: int, parent):
        nb = ttk.Notebook(parent)
        nb.pack(fill="both", expand=True)

        t_text  = ttk.Frame(nb, padding=8)
        t_fonts = ttk.Frame(nb, padding=8)
        t_axes  = ttk.Frame(nb, padding=8)

        nb.add(t_text,  text="Text")
        nb.add(t_fonts, text="Fonts")
        nb.add(t_axes,  text="Axes")

        st = self.figstyle[fig_id]

        r = ttk.Frame(t_text); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Title", width=10).pack(side="left")
        en_t = ttk.Entry(r); en_t.insert(0, st.title); en_t.pack(side="left", fill="x", expand=True)

        r = ttk.Frame(t_text); r.pack(fill="x", pady=2)
        ttk.Label(r, text="X label", width=10).pack(side="left")
        en_x = ttk.Entry(r); en_x.insert(0, st.xlabel); en_x.pack(side="left", fill="x", expand=True)

        r = ttk.Frame(t_text); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Y label", width=10).pack(side="left")
        en_y = ttk.Entry(r); en_y.insert(0, st.ylabel); en_y.pack(side="left", fill="x", expand=True)

        r = ttk.Frame(t_fonts); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Title fs", width=10).pack(side="left")
        sp_t = ttk.Spinbox(r, from_=8, to=40, increment=1, width=6)
        sp_t.delete(0, "end"); sp_t.insert(0, str(st.fs_title)); sp_t.pack(side="left")

        ttk.Label(r, text="Label fs", width=10).pack(side="left", padx=(10, 0))
        sp_l = ttk.Spinbox(r, from_=8, to=30, increment=1, width=6)
        sp_l.delete(0, "end"); sp_l.insert(0, str(st.fs_label)); sp_l.pack(side="left")

        ttk.Label(r, text="Ticks fs", width=10).pack(side="left", padx=(10, 0))
        sp_k = ttk.Spinbox(r, from_=6, to=30, increment=1, width=6)
        sp_k.delete(0, "end"); sp_k.insert(0, str(st.fs_ticks)); sp_k.pack(side="left")

        r = ttk.Frame(t_axes); r.pack(fill="x", pady=2)
        ttk.Label(r, text="X scale", width=10).pack(side="left")
        cb_xs = ttk.Combobox(r, values=["linear", "log"], state="readonly", width=10)
        cb_xs.set(st.xscale); cb_xs.pack(side="left")

        ttk.Label(r, text="Y scale", width=10).pack(side="left", padx=(10, 0))
        cb_ys = ttk.Combobox(r, values=["linear", "log"], state="readonly", width=10)
        cb_ys.set(st.yscale); cb_ys.pack(side="left")

        r = ttk.Frame(t_axes); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Xlim", width=10).pack(side="left")
        en_xmin = ttk.Entry(r, width=10); en_xmin.pack(side="left")
        en_xmax = ttk.Entry(r, width=10); en_xmax.pack(side="left", padx=(6, 0))

        r = ttk.Frame(t_axes); r.pack(fill="x", pady=2)
        ttk.Label(r, text="Ylim", width=10).pack(side="left")
        en_ymin = ttk.Entry(r, width=10); en_ymin.pack(side="left")
        en_ymax = ttk.Entry(r, width=10); en_ymax.pack(side="left", padx=(6, 0))

        r = ttk.Frame(t_axes); r.pack(fill="x", pady=2)
        var_grid = tk.BooleanVar(value=bool(st.grid))
        ttk.Checkbutton(r, text="Grid", variable=var_grid).pack(side="left")

        if not hasattr(self, "_fig_widgets"):
            self._fig_widgets = {}
        self._fig_widgets[fig_id] = dict(
            en_title=en_t, en_xlabel=en_x, en_ylabel=en_y,
            sp_fs_title=sp_t, sp_fs_label=sp_l, sp_fs_ticks=sp_k,
            cb_xscale=cb_xs, cb_yscale=cb_ys,
            en_xmin=en_xmin, en_xmax=en_xmax, en_ymin=en_ymin, en_ymax=en_ymax,
            var_grid=var_grid
        )

    def _pull_fig_settings_from_widgets(self):
        if not hasattr(self, "_fig_widgets"):
            return
        for k, w in self._fig_widgets.items():
            st = self.figstyle[k]
            st.title = (w["en_title"].get() or "").strip()
            st.xlabel = (w["en_xlabel"].get() or "").strip()
            st.ylabel = (w["en_ylabel"].get() or "").strip()
            try: st.fs_title = int(float(w["sp_fs_title"].get()))
            except Exception: pass
            try: st.fs_label = int(float(w["sp_fs_label"].get()))
            except Exception: pass
            try: st.fs_ticks = int(float(w["sp_fs_ticks"].get()))
            except Exception: pass
            st.xscale = w["cb_xscale"].get() if w["cb_xscale"].get() in ("linear", "log") else "linear"
            st.yscale = w["cb_yscale"].get() if w["cb_yscale"].get() in ("linear", "log") else "linear"
            st.grid = bool(w["var_grid"].get())

            xmin = _try_float(w["en_xmin"].get()); xmax = _try_float(w["en_xmax"].get())
            ymin = _try_float(w["en_ymin"].get()); ymax = _try_float(w["en_ymax"].get())
            st.xlim = (xmin, xmax)
            st.ylim = (ymin, ymax)

    # ----------------------------
    # RIGHT: Figures (2D)
    # ----------------------------
    def _build_right_figures(self):
        self.fig_all = Figure(figsize=(8.0, 6.0), dpi=100)
        self.ax_all1 = self.fig_all.add_subplot(221)
        self.ax_all2 = self.fig_all.add_subplot(222)
        self.ax_all3 = self.fig_all.add_subplot(223)
        self.ax_all4 = self.fig_all.add_subplot(224)
        self.can_all = FigureCanvasTkAgg(self.fig_all, master=self.tab_all)
        self.can_all.get_tk_widget().pack(fill="both", expand=True)

        self.fig1 = Figure(figsize=(7.5, 6.0), dpi=100); self.ax1 = self.fig1.add_subplot(111)
        self.fig2 = Figure(figsize=(7.5, 6.0), dpi=100); self.ax2 = self.fig2.add_subplot(111)
        self.fig3 = Figure(figsize=(7.5, 6.0), dpi=100); self.ax3 = self.fig3.add_subplot(111)
        self.fig4 = Figure(figsize=(7.5, 6.0), dpi=100); self.ax4 = self.fig4.add_subplot(111)

        self.can1 = FigureCanvasTkAgg(self.fig1, master=self.tab_f1); self.can1.get_tk_widget().pack(fill="both", expand=True)
        self.can2 = FigureCanvasTkAgg(self.fig2, master=self.tab_f2); self.can2.get_tk_widget().pack(fill="both", expand=True)
        self.can3 = FigureCanvasTkAgg(self.fig3, master=self.tab_f3); self.can3.get_tk_widget().pack(fill="both", expand=True)
        self.can4 = FigureCanvasTkAgg(self.fig4, master=self.tab_f4); self.can4.get_tk_widget().pack(fill="both", expand=True)

    # ----------------------------
    # Core logic helpers
    # ----------------------------
    def _add_or_keep_curve(self, group: str, value: float):
        arr = self.curves_ycuts if group == "ycuts" else self.curves_xcuts
        for c in arr:
            if abs(float(c.value) - float(value)) < 1e-12:
                return
        arr.append(CurveSpec(group=group, value=float(value)))

    def _set_curves_from_values(self, group: str, values: list[float]):
        arr = self.curves_ycuts if group == "ycuts" else self.curves_xcuts
        old = {float(c.value): c for c in arr}
        new_arr = []
        for v in values:
            vv = float(v)
            if vv in old:
                new_arr.append(old[vv])
            else:
                new_arr.append(CurveSpec(group=group, value=vv))
        if group == "ycuts":
            self.curves_ycuts = new_arr
        else:
            self.curves_xcuts = new_arr

    def _parse_ranges(self, s: str) -> list[tuple[float, float]]:
        s = (s or "").strip()
        if not s:
            return []
        out = []
        parts = [p.strip() for p in s.split(",") if p.strip()]
        for p in parts:
            if ":" in p:
                a, b = p.split(":", 1)
                fa = _try_float(a); fb = _try_float(b)
                if fa is None or fb is None:
                    continue
                out.append((float(fa), float(fb)))
        return out

    def _ranges_to_str(self, rr: list[tuple[float,float]]) -> str:
        if not rr:
            return ""
        return ",".join([f"{a:.6g}:{b:.6g}" for a,b in rr])

    # ----------------------------
    # Plot computations
    # ----------------------------
    def _get_cut_curve_y(self, x, y, Z, yv: float) -> np.ndarray:
        if self.use_interp.get():
            iy = int(np.searchsorted(y, yv))
            iy = max(1, min(len(y)-1, iy))
            y0, y1 = float(y[iy-1]), float(y[iy])
            t = 0.0 if abs(y1-y0) < 1e-12 else (yv - y0) / (y1 - y0)
            return (1.0 - t) * Z[iy-1, :] + t * Z[iy, :]
        else:
            iy = _nearest_index(y, yv)
            return Z[iy, :]

    def _get_cut_curve_x(self, x, y, Z, xv: float) -> np.ndarray:
        if self.use_interp.get():
            ix = int(np.searchsorted(x, xv))
            ix = max(1, min(len(x)-1, ix))
            x0, x1 = float(x[ix-1]), float(x[ix])
            t = 0.0 if abs(x1-x0) < 1e-12 else (xv - x0) / (x1 - x0)
            return (1.0 - t) * Z[:, ix-1] + t * Z[:, ix]
        else:
            ix = _nearest_index(x, xv)
            return Z[:, ix]

    # ----------------------------
    # Styling apply
    # ----------------------------
    def _apply_ax_style(self, ax, fig_id: int):
        st = self.figstyle[fig_id]
        ax.set_title(st.title, fontsize=st.fs_title)
        ax.set_xlabel(st.xlabel, fontsize=st.fs_label)
        ax.set_ylabel(st.ylabel, fontsize=st.fs_label)
        ax.tick_params(axis="both", labelsize=st.fs_ticks)
        ax.set_xscale(st.xscale)
        ax.set_yscale(st.yscale)
        ax.grid(bool(st.grid))

        xmin, xmax = st.xlim
        ymin, ymax = st.ylim
        try:
            if xmin is not None or xmax is not None:
                ax.set_xlim(left=xmin, right=xmax)
            if ymin is not None or ymax is not None:
                ax.set_ylim(bottom=ymin, top=ymax)
        except Exception:
            pass

    # ----------------------------
    # 3D colormap builder (truncate + recenter)
    # ----------------------------
    def _build_adjusted_cmap_3d(self):
        from matplotlib import cm
        from matplotlib.colors import ListedColormap

        name = (self.var3d_cmap_name.get() or "seismic").strip()
        try:
            base = cm.get_cmap(name)
        except Exception:
            base = cm.get_cmap("seismic")

        lo = float(self.var3d_cmap_lo.get())
        hi = float(self.var3d_cmap_hi.get())
        ce = float(self.var3d_cmap_center.get())

        lo = max(0.0, min(0.99, lo))
        hi = max(lo + 0.01, min(1.0, hi))
        ce = max(lo + 0.005, min(hi - 0.005, ce))

        def recenter(u, center01):
            u = np.asarray(u, float)
            v = np.empty_like(u)
            c = float(center01)
            c = max(1e-9, min(1.0 - 1e-9, c))
            m = u <= c
            v[m] = 0.5 * (u[m] / c)
            v[~m] = 0.5 + 0.5 * ((u[~m] - c) / (1.0 - c))
            return v

        N = 256
        u = np.linspace(0, 1, N)
        center01 = (ce - lo) / max(1e-12, (hi - lo))
        v = recenter(u, center01)
        t = lo + (hi - lo) * v
        return ListedColormap(base(t), name=f"{name}_adj")

    # ----------------------------
    # Refresh / render
    # ----------------------------
    def refresh(self):
        self._pull_fig_settings_from_widgets()
        self._populate_axis_lists()
        self._refresh_curve_manager_lists()

        data = self.app.get_extracted()
        if data is None:
            for ax in (self.ax_all1, self.ax_all2, self.ax_all3, self.ax_all4, self.ax1, self.ax2, self.ax3, self.ax4):
                ax.clear()
                ax.text(0.5, 0.5, "No extracted data.\n(Compute extraction in Tab 5.)", ha="center", va="center")
            self.can_all.draw_idle()
            self.can1.draw_idle(); self.can2.draw_idle(); self.can3.draw_idle(); self.can4.draw_idle()

            # 3D
            if hasattr(self, "ax3d"):
                self.ax3d.clear()
                self.ax3d.text2D(0.5, 0.5, "No data.\nCompute extraction in Tab 5.", transform=self.ax3d.transAxes,
                                 ha="center", va="center")
                self.can3d.draw_idle()
            return

        x, y, Z = data

        # Render 2D
        self._render_fig1(self.ax_all1, x, y, Z)
        self._render_fig2(self.ax_all2, x, y, Z)
        self._render_fig3(self.ax_all3, x, y, Z)
        self._render_fig4(self.ax_all4, x, y, Z)

        self._render_fig1(self.ax1, x, y, Z)
        self._render_fig2(self.ax2, x, y, Z)
        self._render_fig3(self.ax3, x, y, Z)
        self._render_fig4(self.ax4, x, y, Z)

        try:
            self.fig_all.tight_layout()
            self.fig1.tight_layout()
            self.fig2.tight_layout()
            self.fig3.tight_layout()
            self.fig4.tight_layout()
        except Exception:
            pass

        self.can_all.draw_idle()
        self.can1.draw_idle(); self.can2.draw_idle(); self.can3.draw_idle(); self.can4.draw_idle()

        # Render 3D
        self._render_3d(x, y, Z)

    def _render_3d(self, x, y, Z):
        if not hasattr(self, "ax3d"):
            return

        # prepare
        self.ax3d.clear()

        ds = int(self.var3d_downsample.get() or 1)
        ds = max(1, min(20, ds))
        rstride = int(self.var3d_rstride.get() or 1)
        cstride = int(self.var3d_cstride.get() or 1)
        rstride = max(1, min(50, rstride))
        cstride = max(1, min(50, cstride))

        X = x[::ds]
        Y = y[::ds]
        Zs = Z[::ds, ::ds]

        # log z option (safe-ish)
        zscale = (self.var3d_zscale.get() or "linear").strip().lower()
        Zplot = np.array(Zs, float)
        if zscale == "log":
            # keep only positive values for log, others -> nan
            Zplot[Zplot <= 0] = np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                Zplot = np.log10(Zplot)

        # meshgrid for surface
        XX, YY = np.meshgrid(X, Y)

        # colormap
        cmap = self._build_adjusted_cmap_3d()
        vmin = _try_float(self.var3d_vmin.get())
        vmax = _try_float(self.var3d_vmax.get())

        elev = float(self.var3d_elev.get() or 25.0)
        azim = float(self.var3d_azim.get() or -60.0)

        wire = bool(self.var3d_wire.get())
        show_cont = bool(self.var3d_show_contours.get())

        # plot
        if wire:
            surf = self.ax3d.plot_wireframe(
                XX, YY, Zplot,
                rstride=rstride, cstride=cstride,
                linewidth=0.5
            )
            # colorbar for wireframe: we fake it by creating a mappable from a surface-like object
            mappable = None
        else:
            surf = self.ax3d.plot_surface(
                XX, YY, Zplot,
                rstride=rstride, cstride=cstride,
                cmap=cmap,
                vmin=vmin, vmax=vmax,
                linewidth=0,
                antialiased=True
            )
            mappable = surf

        # contours projected (nice + informative)
        if show_cont and not wire:
            try:
                # place them below surface (offset)
                zmin = np.nanmin(Zplot)
                self.ax3d.contour(XX, YY, Zplot, zdir="z", offset=zmin, cmap=cmap, linewidths=0.7)
            except Exception:
                pass

        self.ax3d.set_xlabel(self.app.axis.x_label if getattr(self.app.axis, "x_label", "") else "x")
        self.ax3d.set_ylabel(self.app.axis.y_label if getattr(self.app.axis, "y_label", "") else "y")
        self.ax3d.set_zlabel("Z" if zscale == "linear" else "log10(Z)")

        self.ax3d.view_init(elev=elev, azim=azim)

        # colorbar for surface
        # IMPORTANT: don't keep adding axes; make one cbar axis once
        if not hasattr(self, "_cax3d") or self._cax3d is None:
            self._cax3d = self.fig3d.add_axes([0.90, 0.12, 0.03, 0.78])  # fixed
        self._cax3d.clear()

        if mappable is not None:
            self.fig3d.colorbar(mappable, cax=self._cax3d)

        self.can3d.draw_idle()

    # ----------------------------
    # 2D renders
    # ----------------------------
    def _render_fig1(self, ax, x, y, Z):
        ax.clear()
        zx = np.nanmean(Z, axis=0)
        ax.plot(x, zx, lw=2.0)
        self._apply_ax_style(ax, 1)
        leg = ax.legend(["avg"], loc="best")
        leg.set_draggable(True)

    def _render_fig2(self, ax, x, y, Z):
        ax.clear()
        zy = np.nanmean(Z, axis=1)
        ax.plot(y, zy, lw=2.0)
        self._apply_ax_style(ax, 2)
        leg = ax.legend(["avg"], loc="best")
        leg.set_draggable(True)

    def _render_fig3(self, ax, x, y, Z):
        ax.clear()
        lines = []
        for spec in self.curves_ycuts:
            yv = float(spec.value)
            zx = self._get_cut_curve_y(x, y, Z, yv)
            ln, = ax.plot(
                x, zx,
                label=self._curve_label(spec),
                linewidth=float(spec.lw),
                linestyle=str(spec.ls),
                alpha=float(spec.alpha),
                color=spec.color if spec.color else None
            )
            lines.append(ln)

            if spec.fill:
                fc = spec.fill_color or ln.get_color()
                ymin = float(spec.fill_ymin)
                if spec.fill_ranges:
                    for (a, b) in spec.fill_ranges:
                        lo, hi = (min(a, b), max(a, b))
                        m = (x >= lo) & (x <= hi)
                        if np.any(m):
                            ax.fill_between(x[m], ymin, zx[m], color=fc, alpha=float(spec.fill_alpha))
                else:
                    ax.fill_between(x, ymin, zx, color=fc, alpha=float(spec.fill_alpha))

        self._draw_fill_between_request(ax, x, y, Z, which="ycuts")

        self._apply_ax_style(ax, 3)
        if lines:
            leg = ax.legend(loc="best")
            leg.set_draggable(True)

    def _render_fig4(self, ax, x, y, Z):
        ax.clear()
        lines = []
        for spec in self.curves_xcuts:
            xv = float(spec.value)
            zy = self._get_cut_curve_x(x, y, Z, xv)
            ln, = ax.plot(
                y, zy,
                label=self._curve_label(spec),
                linewidth=float(spec.lw),
                linestyle=str(spec.ls),
                alpha=float(spec.alpha),
                color=spec.color if spec.color else None
            )
            lines.append(ln)

            if spec.fill:
                fc = spec.fill_color or ln.get_color()
                ymin = float(spec.fill_ymin)
                if spec.fill_ranges:
                    for (a, b) in spec.fill_ranges:
                        lo, hi = (min(a, b), max(a, b))
                        m = (y >= lo) & (y <= hi)
                        if np.any(m):
                            ax.fill_between(y[m], ymin, zy[m], color=fc, alpha=float(spec.fill_alpha))
                else:
                    ax.fill_between(y, ymin, zy, color=fc, alpha=float(spec.fill_alpha))

        self._draw_fill_between_request(ax, x, y, Z, which="xcuts")

        self._apply_ax_style(ax, 4)
        if lines:
            leg = ax.legend(loc="best")
            leg.set_draggable(True)

    def _draw_fill_between_request(self, ax, x, y, Z, which: str):
        req = getattr(self, "_between_request", None)
        if not req:
            return
        if req.get("group") != which:
            return

        arr = self.curves_ycuts if which == "ycuts" else self.curves_xcuts
        i = int(req.get("i", -1)); j = int(req.get("j", -1))
        if not (0 <= i < len(arr) and 0 <= j < len(arr)) or i == j:
            return

        c1 = arr[i]
        c2 = arr[j]
        color = req.get("color") or "k"
        alpha = float(req.get("alpha", 0.2))
        ranges = req.get("ranges") or []

        if which == "ycuts":
            yv1 = float(c1.value); yv2 = float(c2.value)
            z1 = self._get_cut_curve_y(x, y, Z, yv1)
            z2 = self._get_cut_curve_y(x, y, Z, yv2)
            if ranges:
                for (a, b) in ranges:
                    lo, hi = (min(a, b), max(a, b))
                    m = (x >= lo) & (x <= hi)
                    if np.any(m):
                        ax.fill_between(x[m], z1[m], z2[m], color=color, alpha=alpha)
            else:
                ax.fill_between(x, z1, z2, color=color, alpha=alpha)
        else:
            xv1 = float(c1.value); xv2 = float(c2.value)
            z1 = self._get_cut_curve_x(x, y, Z, xv1)
            z2 = self._get_cut_curve_x(x, y, Z, xv2)
            if ranges:
                for (a, b) in ranges:
                    lo, hi = (min(a, b), max(a, b))
                    m = (y >= lo) & (y <= hi)
                    if np.any(m):
                        ax.fill_between(y[m], z1[m], z2[m], color=color, alpha=alpha)
            else:
                ax.fill_between(y, z1, z2, color=color, alpha=alpha)

        self._between_request = None




# ============================================================
# App: global state + extraction + wiring tabs
# ============================================================



class HeatmapDigitizerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Heatmap Digitizer - Wizard")
        self.geometry("1400x820")

        self._rgb_table = None
        self._rgb_qbits = 5

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)

        # global state
        self.img_path = None
        self.img = None  # np.uint8 (H,W,3)
        self.H = 0
        self.W = 0

        self.axis = AxisCalib()
        self.zcal = ZCalibState()
        self.roi = HeatmapROI()

        self.extract_dirty = True
        self._extracted_cache = None  # (x, y, Z)

        # NEW: cache for axis mapping arrays (xpix->xval and ypix->yval)
        self._axis_map_cache = {"sig": None, "x": None, "y": None, "x_range": None, "y_range": None}

        # steps
        self.step1 = Step1Load(self)
        self.step2 = Step2Axes(self)
        self.step3 = Step3Z(self)
        self.step4 = Step4ROI(self)
        self.step5 = Step5Compare(self)
        self.step6 = Step6Profiles(self)

        self.nb.add(self.step1, text="1. Load")
        self.nb.add(self.step2, text="2. Axes")
        self.nb.add(self.step3, text="3. Z (colors)")
        self.nb.add(self.step4, text="4. ROI & masks")
        self.nb.add(self.step5, text="5. Compare & save")
        self.nb.add(self.step6, text="6. Profiles")

    # ------------- helpers
    def has_image(self):
        return self.img is not None

    def load_image(self, path: str):
        pil = Image.open(path).convert("RGB")
        self.img = np.array(pil, dtype=np.uint8)
        self.H, self.W = self.img.shape[0], self.img.shape[1]
        self.img_path = path
        self.mark_extraction_dirty()

    def mark_extraction_dirty(self):
        self._rgb_table = None
        self.extract_dirty = True
        self._extracted_cache = None

        # invalidate axis mapping cache
        if hasattr(self, "_axis_map_cache"):
            self._axis_map_cache["sig"] = None
            self._axis_map_cache["x"] = None
            self._axis_map_cache["y"] = None
            self._axis_map_cache["x_range"] = None
            self._axis_map_cache["y_range"] = None

    def can_extract(self):
        return self.has_image() and self.axis.ok() and self.zcal.ok() and self.roi.ok()

    def refresh_all(self):
        for s in (self.step1, self.step2, self.step3, self.step4):
            try:
                s.refresh()
            except Exception:
                pass
        try:
            self.step5.refresh()
        except Exception:
            pass
        try:
            self.step6.refresh()
        except Exception:
            pass

    def get_extracted(self):
        return self._extracted_cache

    # =========================================================
    # Pixel -> axis mapping (FAST + robust log ticks PCHIP)
    # =========================================================
    @staticmethod
    def _pchip_log_mapper(pix: np.ndarray, val: np.ndarray):
        """
        Returns function f(pix_query) that maps pixels -> values using
        monotone PCHIP in log10(value) space.
        Requires SciPy.
        """
        pix = np.asarray(pix, float).ravel()
        val = np.asarray(val, float).ravel()
        order = np.argsort(pix)
        pix = pix[order]
        val = val[order]
        y = np.log10(val)
        pchip = PchipInterpolator(pix, y, extrapolate=True)
        return lambda p: 10 ** pchip(np.asarray(p, float))

    def _axis_mapping_signature(self):
        """
        Hashable signature of current axis calibration + advanced ticks.
        Any change => invalidate cached x/y mapping arrays.
        """
        A = self.axis

        def tup_xy(xy):
            if not xy:
                return None
            return (float(xy[0]), float(xy[1]))

        sig = (
            tup_xy(getattr(A, "x1_pix", None)), float(getattr(A, "x1_val", 0.0)),
            tup_xy(getattr(A, "x2_pix", None)), float(getattr(A, "x2_val", 0.0)),
            tup_xy(getattr(A, "y1_pix", None)), float(getattr(A, "y1_val", 0.0)),
            tup_xy(getattr(A, "y2_pix", None)), float(getattr(A, "y2_val", 0.0)),
            str(getattr(A, "x_scale", "linear")),
            str(getattr(A, "y_scale", "linear")),

            bool(getattr(A, "x_use_log_ticks", False)),
            tuple(np.asarray(getattr(A, "x_log_ticks_pix", []), float).tolist()),
            tuple(np.asarray(getattr(A, "x_log_ticks_val", []), float).tolist()),

            bool(getattr(A, "y_use_log_ticks", False)),
            tuple(np.asarray(getattr(A, "y_log_ticks_pix", []), float).tolist()),
            tuple(np.asarray(getattr(A, "y_log_ticks_val", []), float).tolist()),
        )
        return sig

    def _map_xpix_array(self, xpix: np.ndarray) -> np.ndarray:
        A = self.axis
        xpix = np.asarray(xpix, float)

        # Advanced ticks (PCHIP) if available and valid
        if (
            str(getattr(A, "x_scale", "linear")) == "log"
            and bool(getattr(A, "x_use_log_ticks", False))
            and _HAS_PCHIP
        ):
            pix = np.asarray(getattr(A, "x_log_ticks_pix", []), float)
            val = np.asarray(getattr(A, "x_log_ticks_val", []), float)
            if pix.size >= 2 and val.size >= 2 and np.all(val > 0) and np.all(np.isfinite(pix)) and np.all(np.isfinite(val)):
                try:
                    return self._pchip_log_mapper(pix, val)(xpix)
                except Exception:
                    pass  # fallback below

        # Fallback: 2-point mapping (linear or log-affine)
        x1_pix = float(A.x1_pix[0]); x2_pix = float(A.x2_pix[0])
        x1_val = float(A.x1_val);    x2_val = float(A.x2_val)

        if abs(x2_pix - x1_pix) < 1e-12:
            return np.full_like(xpix, x1_val, dtype=float)

        t = (xpix - x1_pix) / (x2_pix - x1_pix)

        if str(getattr(A, "x_scale", "linear")) == "log":
            if x1_val <= 0 or x2_val <= 0:
                return np.full_like(xpix, np.nan, dtype=float)
            lx1 = math.log10(x1_val)
            lx2 = math.log10(x2_val)
            return 10 ** (lx1 + t * (lx2 - lx1))

        return x1_val + t * (x2_val - x1_val)

    def _map_ypix_array(self, ypix: np.ndarray) -> np.ndarray:
        A = self.axis
        ypix = np.asarray(ypix, float)

        # Advanced ticks (PCHIP) if available and valid
        if (
            str(getattr(A, "y_scale", "linear")) == "log"
            and bool(getattr(A, "y_use_log_ticks", False))
            and _HAS_PCHIP
        ):
            pix = np.asarray(getattr(A, "y_log_ticks_pix", []), float)
            val = np.asarray(getattr(A, "y_log_ticks_val", []), float)
            if pix.size >= 2 and val.size >= 2 and np.all(val > 0) and np.all(np.isfinite(pix)) and np.all(np.isfinite(val)):
                try:
                    return self._pchip_log_mapper(pix, val)(ypix)
                except Exception:
                    pass  # fallback below

        # Fallback: 2-point mapping
        y1_pix = float(A.y1_pix[1]); y2_pix = float(A.y2_pix[1])
        y1_val = float(A.y1_val);    y2_val = float(A.y2_val)

        if abs(y2_pix - y1_pix) < 1e-12:
            return np.full_like(ypix, y1_val, dtype=float)

        t = (ypix - y1_pix) / (y2_pix - y1_pix)

        if str(getattr(A, "y_scale", "linear")) == "log":
            if y1_val <= 0 or y2_val <= 0:
                return np.full_like(ypix, np.nan, dtype=float)
            ly1 = math.log10(y1_val)
            ly2 = math.log10(y2_val)
            return 10 ** (ly1 + t * (ly2 - ly1))

        return y1_val + t * (y2_val - y1_val)

    # =========================================================
    # RGB LUT helpers (as you already have)
    # =========================================================
    def rebuild_fast_rgb_tables(self):
        """Build/refresh quantized RGB->Z lookup table (fast path)."""
        zc = self.zcal
        if zc.lut_rgb is None or zc.lut_z is None:
            zc.bin_lut = None
            return
        bits = int(getattr(zc, "bin_bits", 5) or 5)
        bits = max(3, min(6, bits))  # 3..6 (512..262k bins)
        zc.bin_bits = bits
        try:
            zc.bin_lut = build_quantized_rgb_lut(zc.lut_rgb, zc.lut_z, bits=bits, chunk=2048)
        except Exception:
            zc.bin_lut = None

    # =========================================================
    # Extraction
    # =========================================================
    def compute_extraction(self):
        if not self.can_extract():
            self._extracted_cache = None
            self.extract_dirty = True
            return None

        x0, y0, x1, y1 = self.roi.roi
        x0 = int(clamp(x0, 0, self.W - 1))
        x1 = int(clamp(x1, 1, self.W))
        y0 = int(clamp(y0, 0, self.H - 1))
        y1 = int(clamp(y1, 1, self.H))

        roi_img = self.img[y0:y1, x0:x1, :]  # (Hh,Ww,3) uint8
        Hh, Ww = roi_img.shape[:2]

        # ---------- mask from user rectangles (vectorized)
        mask = np.zeros((Hh, Ww), dtype=bool)
        for (mx0, my0, mx1, my1) in self.roi.masks:
            ax0 = int(clamp(mx0, x0, x1 - 1)) - x0
            ax1 = int(clamp(mx1, x0 + 1, x1)) - x0
            ay0 = int(clamp(my0, y0, y1 - 1)) - y0
            ay1 = int(clamp(my1, y0 + 1, y1)) - y0
            if ax1 > ax0 and ay1 > ay0:
                mask[ay0:ay1, ax0:ax1] = True

        # ---------- axis calibration arrays (FAST, vectorized + cached)
        sig = self._axis_mapping_signature()
        x_range = (int(x0), int(x1))
        y_range = (int(y0), int(y1))

        use_cache = (
            self._axis_map_cache.get("sig", None) == sig
            and self._axis_map_cache.get("x", None) is not None
            and self._axis_map_cache.get("y", None) is not None
            and self._axis_map_cache.get("x_range", None) == x_range
            and self._axis_map_cache.get("y_range", None) == y_range
        )

        if use_cache:
            xvals = self._axis_map_cache["x"]
            yvals = self._axis_map_cache["y"]
        else:
            xs = np.arange(x0, x1, dtype=float)
            ys = np.arange(y0, y1, dtype=float)

            xvals = self._map_xpix_array(xs)
            yvals = self._map_ypix_array(ys)

            self._axis_map_cache["sig"] = sig
            self._axis_map_cache["x_range"] = x_range
            self._axis_map_cache["y_range"] = y_range
            self._axis_map_cache["x"] = xvals
            self._axis_map_cache["y"] = yvals

        # ---------- fast RGB -> Z
        zc = self.zcal
        if zc.bin_lut is None:
            self.rebuild_fast_rgb_tables()

        if zc.bin_lut is not None:
            idx = _rgb_to_bin_index(roi_img, bits=zc.bin_bits)  # (Hh,Ww)
            Z = zc.bin_lut[idx].astype(float)  # (Hh,Ww)
        else:
            # fallback slower (debug)
            lut_rgb = zc.lut_rgb.astype(np.int16)
            lut_z = np.asarray(zc.lut_z, dtype=float)
            flat = roi_img.reshape(-1, 3).astype(np.int16)
            out = np.empty((flat.shape[0],), dtype=float)
            chunk = 20000
            for s in range(0, flat.shape[0], chunk):
                e = min(flat.shape[0], s + chunk)
                B = flat[s:e]  # (m,3)
                d2 = np.sum((B[:, None, :] - lut_rgb[None, :, :]) ** 2, axis=2)
                j = np.argmin(d2, axis=1)
                out[s:e] = lut_z[j]
            Z = out.reshape(Hh, Ww)

        # ---------- erase-by-color mask (vectorized)
        if zc.erase_enabled and zc.erase_colors:
            flat_rgb = roi_img.astype(np.int16)
            erase_mask = np.zeros((Hh, Ww), dtype=bool)
            tol_default = float(zc.erase_tol)
            for it in zc.erase_colors:
                if not bool(it.get("enabled", True)):
                    continue
                c = np.array(it["rgb"], dtype=np.int16).reshape(1, 1, 3)
                tol = float(it.get("tol", tol_default))
                d2 = np.sum((flat_rgb - c) ** 2, axis=2).astype(np.int32)
                erase_mask |= (d2 <= int(tol * tol))
        else:
            erase_mask = None

        # ---------- apply masks
        Z = Z.astype(float)
        Z[mask] = np.nan
        if erase_mask is not None:
            Z[erase_mask] = np.nan

        # ---------- Fill gaps after erase (optional)  <-- IMPORTANT: NO "passes=" kwarg
        if getattr(self.zcal, "erase_fill_gaps", False):
            mode = getattr(self.zcal, "erase_fill_mode", "y")
            passes = int(getattr(self.zcal, "erase_fill_passes", 2))
            passes = max(1, min(20, passes))
            Z = np.asarray(Z, float)
            for _ in range(passes):
                Z = fill_gaps_after_erase(Z, along=mode, max_dist=None)

        self._extracted_cache = (xvals, yvals, Z)
        self.extract_dirty = False
        return self._extracted_cache



def main():
    app = HeatmapDigitizerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
