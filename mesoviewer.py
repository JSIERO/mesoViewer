"""mesoViewer - a light viewer for high-resolution (mesoscopic) MRI data.

* Loads NIfTI (.nii / .nii.gz), shown in the closest anatomical orientation
  (radiological convention, like ITK-SNAP): axial, sagittal, coronal + 3D render.
* Grey scale, nearest-neighbour display (no smoothing), auto contrast
  (0.5-99.5th percentile, the same as ITK-SNAP's "Auto"), window/level with the mouse.
* Minimum / maximum / mean intensity projection over a slab of N mm, per view.
* 3D: GPU volume render (composite / max / min intensity), optional 1/I (reciprocal,
  makes veins bright), optional mask, view presets, screenshot.

Mouse (2D views)
  left click / drag    set the cursor (all views follow)
  right drag           window / level (left-right = window width, up-down = level)
  Ctrl + left drag     window / level (same, for touchpads)
  middle drag          pan
  Shift + left drag    pan
  wheel                next / previous slice     (also Up/Down, PageUp/PageDown)
  Ctrl + wheel         zoom                      (double-click: zoom to fit)

Usage
  python mesoviewer.py [image.nii.gz] [--mask mask.nii.gz] [--label N]
"""
import os
import re
import sys
import argparse

import numpy as np
import nibabel as nb

os.environ.setdefault("QT_API", "pyside6")
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402
import pyqtgraph as pg  # noqa: E402

pg.setConfigOptions(imageAxisOrder="row-major", antialias=False)
Qt = QtCore.Qt

# view name -> (normal axis, horizontal axis, vertical axis) in RAS voxel axes
VIEWS = {"axial": (2, 0, 1), "sagittal": (0, 1, 2), "coronal": (1, 0, 2)}
# orientation letters (left, right, top, bottom) of the displayed image
LETTERS = {"axial": ("R", "L", "A", "P"), "sagittal": ("A", "P", "S", "I"), "coronal": ("R", "L", "S", "I")}
MASK2D_MODES = ["Off", "Outline", "Tint", "Hide outside"]
PROJ_MODES = ["Slice", "MinIP", "MaxIP", "Mean"]


EXACT = "mesoVein (exact)"

# ======================================================================= data
def load_canonical(img, path, dtype=np.float32, slab_mb=64):
    """First 3D volume of a NIfTI image in closest-canonical (RAS+) orientation, C-contiguous.

    Same result as np.asarray(nb.as_closest_canonical(img).dataobj, dtype)[..., 0], ~15x faster
    for large .nii.gz: decompresses on all cores with rapidgzip (if installed; else ISA-L, package
    isal, ~2x zlib; else gzip) slab by
    slab, and reorders each slab in a thread pool while the next one is decompressed (nibabel's
    single-threaded column- to row-major copy of a 2.4 GB volume alone takes ~50 s)."""
    import gzip
    from concurrent.futures import ThreadPoolExecutor
    try:
        from isal import igzip as gz
    except ImportError:
        gz = gzip
    hdr = img.header
    shp = img.shape[:3]
    dt = hdr.get_data_dtype()
    off = int(img.dataobj.offset)
    slope = 1.0 if img.dataobj.slope is None else float(img.dataobj.slope)
    inter = 0.0 if img.dataobj.inter is None else float(img.dataobj.inter)
    ornt = nb.io_orientation(img.affine)
    out = np.empty(tuple(int(shp[int(ax)]) for ax in np.argsort(ornt[:, 0])), dtype)
    oz, flip = int(ornt[2, 0]), ornt[2, 1] < 0         # output axis of file axis 2, reversed?
    nz, plane = shp[2], shp[0] * shp[1]
    step = max(1, int(slab_mb * 2 ** 20 // (plane * dt.itemsize)))

    def put(k0, raw):
        a = nb.orientations.apply_orientation(raw.view(dt).reshape((shp[0], shp[1], -1), order="F"), ornt)
        k1 = k0 + a.shape[oz]
        sl = [slice(None)] * 3
        sl[oz] = slice(nz - k1, nz - k0) if flip else slice(k0, k1)
        if slope != 1.0 or inter != 0.0:
            a = a * np.float32(slope) + np.float32(inter)
        out[tuple(sl)] = a

    if not path.lower().endswith(".gz"):
        opener = lambda: open(path, "rb")
    else:
        opener = lambda: gz.open(path, "rb")
        try:                                           # rapidgzip: decompresses on all cores
            import rapidgzip
            if os.path.getsize(path) > 32 * 2 ** 20:
                opener = lambda: rapidgzip.open(path, parallelization=0)
        except ImportError:
            pass
    with opener() as fh, ThreadPoolExecutor(max(2, (os.cpu_count() or 2) - 1)) as ex:
        fh.seek(off)
        futs = []
        for k0 in range(0, nz, step):
            raw = np.empty(min(step, nz - k0) * plane * dt.itemsize, np.uint8)
            got = 0
            while got < raw.size:
                n = fh.readinto(memoryview(raw)[got:])
                if not n:
                    raise IOError("the file is shorter than its header says")
                got += n
            futs.append(ex.submit(put, k0, raw))
            if len(futs) > 8:                          # bound memory: wait for the oldest slab
                futs.pop(0).result()
        for f in futs:
            f.result()
    return out


class Volume:
    def __init__(self, path):
        img = nb.load(path)
        try:
            if not isinstance(img, (nb.Nifti1Image, nb.Nifti2Image)) or img.header.get_data_dtype().fields:
                raise NotImplementedError
            d = load_canonical(img, path)
            # what nb.as_closest_canonical gives, without it reading the data a second time
            ornt = nb.io_orientation(img.affine)
            aff = img.affine @ nb.orientations.inv_ornt_aff(ornt, img.shape[:3])
            spacing = np.sqrt((aff[:3, :3] ** 2).sum(0))
        except Exception:                             # anything unusual: nibabel's (slower) reader
            can = nb.as_closest_canonical(img)
            d = np.asarray(can.dataobj, dtype=np.float32)
            if d.ndim > 3:
                d = d.reshape(d.shape[:3] + (-1,))[..., 0]
            d = np.ascontiguousarray(d)
            aff, spacing = can.affine, can.header.get_zooms()[:3]
        self.data = d
        self.path = path
        self.name = os.path.basename(path)
        self.shape = np.array(self.data.shape)
        self.spacing = np.array(spacing, float)
        self.affine = aff
        self.to_file = np.linalg.inv(img.affine) @ aff             # canonical index -> file index
        st = max(1, int(round((self.data.size / 2e7) ** (1 / 3))))
        self.sample = self.data[::st, ::st, ::st].ravel()
        self.vmin, self.vmax = float(self.sample.min()), float(self.sample.max())

    def auto_window(self, values=None, lo=0.5, hi=99.5):
        v = self.sample if values is None else values
        return tuple(float(x) for x in np.percentile(v, [lo, hi]))

    def plane(self, view, idx, mode="Slice", thick_mm=3.0):
        """2-D image for a view: rows = top->bottom, cols = left->right on screen."""
        n, h, v = VIEWS[view]
        if mode == "Slice":
            sl = [slice(None)] * 3
            sl[n] = int(idx)
            red = self.data[tuple(sl)]
        else:
            half = max(int(round(thick_mm / self.spacing[n])), 1) // 2
            lo, hi = max(idx - half, 0), min(idx + half + 1, self.shape[n])
            sl = [slice(None)] * 3
            sl[n] = slice(lo, hi)
            blk = self.data[tuple(sl)]
            red = {"MinIP": blk.min, "MaxIP": blk.max, "Mean": blk.mean}[mode](axis=n)
        # remaining axes are (h, v) in increasing order -> transpose to (v, h), flip both
        return red.T[::-1, ::-1]

    def slab_slices(self, view, thick_mm):
        n = VIEWS[view][0]
        return 2 * (max(int(round(thick_mm / self.spacing[n])), 1) // 2) + 1


def shape_text(vol, f):
    return "x".join(str(n // f) for n in vol.shape) + f" voxels, {vol.spacing.min() * f:.2f} mm"


def f_ravel(a):
    """a.ravel(order="F") (VTK order, x fastest), copied chunk by chunk on all cores"""
    out = np.empty(a.size, a.dtype)
    out_t = out.reshape(a.shape[::-1]).T

    def work(i0, i1):
        out_t[i0:i1] = a[i0:i1]

    par_chunks(a.shape[0], work)
    return out


def par_chunks(n, fn, parts=None):
    """run fn(i0, i1) over 0..n in chunks on all cores (numpy / scipy.ndimage release the GIL)"""
    from concurrent.futures import ThreadPoolExecutor
    k = os.cpu_count() or 2
    step = max(1, n // (parts or 2 * k))
    with ThreadPoolExecutor(k) as ex:
        list(ex.map(lambda i: fn(i, min(i + step, n)), range(0, n, step)))


def gaussian_par(a, sigma):
    """ndi.gaussian_filter(a, sigma) as float32, in overlapping chunks along axis 0 on all cores (identical)."""
    from scipy import ndimage as ndi
    out = np.empty(a.shape, np.float32)
    r = int(4.0 * sigma + 0.5)                    # scipy's kernel radius (truncate = 4)
    n = a.shape[0]

    def work(i0, i1):
        lo, hi = max(i0 - r, 0), min(i1 + r, n)
        out[i0:i1] = ndi.gaussian_filter(a[lo:hi], sigma, output=np.float32)[i0 - lo:i1 - lo]

    par_chunks(n, work)
    return out


def block_mean(a, f, how="mean"):
    """Downsample by an integer factor: block mean (float32) / min / max.

    One axis at a time (contiguous last axis first) on all cores: ~3-7x faster than one 6-D reduction."""
    if f <= 1:
        return a
    from concurrent.futures import ThreadPoolExecutor
    s = [n // f * f for n in a.shape]
    o = (s[0] // f, s[1] // f, s[2] // f)
    red = {"mean": np.add, "min": np.minimum, "max": np.maximum}[how]
    acc = np.float32 if how == "mean" else a.dtype
    out = np.empty(o, acc)

    def work(i0, i1):
        b = a[i0 * f:i1 * f, :s[1], :s[2]]
        b = red.reduce(b.reshape(b.shape[0], b.shape[1], o[2], f), axis=3, dtype=acc)
        b = red.reduce(b.reshape(b.shape[0], o[1], f, o[2]), axis=2)
        b = red.reduce(b.reshape(i1 - i0, f, o[1], o[2]), axis=1)
        if how == "mean":
            b /= f ** 3
        out[i0:i1] = b

    n = o[0]
    step = max(1, n // ((os.cpu_count() or 2) * 2))
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        list(ex.map(lambda i: work(i, min(i + step, n)), range(0, n, step)))
    return out


# ======================================================================= UI theme ("Sunset" palette)
SUNSET = dict(bg="#2B384E", deep="#1E2738", field="#233044", blue="#355C7D", plum="#725A7A",
              rose="#C56C86", coral="#FF7582", text="#E9E6EE", muted="#A9B3C6")
STYLE = """
QWidget {{ background:{bg}; color:{text}; font-size:9pt; }}
QMainWindow::separator {{ background:{deep}; width:4px; height:4px; }}
QToolTip {{ background:{field}; color:{text}; border:1px solid {rose}; padding:3px; }}
QMenuBar {{ background:{deep}; }}
QMenuBar::item {{ background:transparent; padding:4px 10px; }}
QMenuBar::item:selected, QMenu::item:selected {{ background:{plum}; }}
QMenu {{ background:{field}; border:1px solid {blue}; }}
QMenu::item {{ padding:4px 22px; }}
QMenu::separator {{ height:1px; background:{blue}; margin:3px 6px; }}
QDockWidget {{ titlebar-close-icon:none; }}
QDockWidget::title {{ background:{deep}; padding:5px; font-weight:bold; }}
QGroupBox {{ border:1px solid {blue}; border-radius:6px; margin-top:14px; padding:8px 6px 6px 6px; }}
QGroupBox::title {{ subcontrol-origin:margin; left:10px; padding:0 4px; color:{coral}; font-weight:bold; }}
QPushButton, QToolButton {{ background:{blue}; border:none; border-radius:4px; padding:5px 10px; }}
QPushButton:hover, QToolButton:hover {{ background:{plum}; }}
QPushButton:pressed, QToolButton:pressed {{ background:{rose}; }}
QPushButton#primary {{ background:{coral}; color:{deep}; font-weight:bold; }}
QPushButton#primary:hover {{ background:{rose}; color:{text}; }}
QAbstractSpinBox, QComboBox, QLineEdit {{ background:{field}; border:1px solid {blue}; border-radius:4px;
    padding:3px 5px; selection-background-color:{rose}; }}
QAbstractSpinBox:focus, QComboBox:focus, QLineEdit:focus {{ border:1px solid {coral}; }}
QComboBox QAbstractItemView {{ background:{field}; border:1px solid {blue}; selection-background-color:{plum}; }}
QCheckBox::indicator {{ width:14px; height:14px; border:1px solid {muted}; border-radius:3px; background:{field}; }}
QCheckBox::indicator:checked {{ background:{coral}; border:1px solid {coral}; }}
QTabWidget::pane {{ border:1px solid {blue}; border-radius:4px; }}
QTabBar::tab {{ background:{field}; padding:6px 14px; border-top-left-radius:4px; border-top-right-radius:4px; }}
QTabBar::tab:selected {{ background:{blue}; color:{text}; border-bottom:2px solid {coral}; }}
QStatusBar {{ background:{deep}; color:{muted}; }}
QScrollArea {{ border:none; }}
QScrollBar:vertical {{ background:{deep}; width:10px; }}
QScrollBar::handle:vertical {{ background:{blue}; border-radius:4px; min-height:24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height:0; }}
QLabel {{ background:transparent; }}
QDialog {{ background:{bg}; }}
""".format(**SUNSET)


def arrow_style():
    """Spin-box arrows: a stylesheet removes the native arrows, so draw small ones in the palette colour."""
    import tempfile
    d = os.path.join(tempfile.gettempdir(), "mesoViewer_ui")
    os.makedirs(d, exist_ok=True)
    out = {}
    for name, pts in [("up", [(1, 7), (5, 2), (9, 7)]), ("down", [(1, 3), (5, 8), (9, 3)])]:
        pm = QtGui.QPixmap(10, 10)
        pm.fill(Qt.transparent)
        pt = QtGui.QPainter(pm)
        pt.setRenderHint(QtGui.QPainter.Antialiasing)
        pt.setPen(Qt.NoPen)
        pt.setBrush(QtGui.QColor(SUNSET["text"]))
        pt.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in pts]))
        pt.end()
        fn = os.path.join(d, f"arrow_{name}.png")
        pm.save(fn)
        out[name] = fn.replace("\\", "/")
    return f"""
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin:border; width:16px;
    background:{SUNSET['blue']}; border:none; }}
QAbstractSpinBox::up-button {{ subcontrol-position:top right; border-top-right-radius:4px; }}
QAbstractSpinBox::down-button {{ subcontrol-position:bottom right; border-bottom-right-radius:4px; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background:{SUNSET['plum']}; }}
QAbstractSpinBox::up-arrow {{ image:url({out['up']}); width:8px; height:8px; }}
QAbstractSpinBox::down-arrow {{ image:url({out['down']}); width:8px; height:8px; }}
QComboBox::drop-down {{ border:none; width:18px; background:{SUNSET['blue']}; border-top-right-radius:4px;
    border-bottom-right-radius:4px; }}
QComboBox::down-arrow {{ image:url({out['down']}); width:8px; height:8px; }}
"""


# ======================================================================= colour maps
CMAP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "colormaps")
# MATLAB parula, approximated from 8 anchor colours (parula is not in matplotlib)
_PARULA = np.array([[0.208, 0.166, 0.529], [0.012, 0.388, 0.882], [0.078, 0.522, 0.828], [0.024, 0.637, 0.762],
                    [0.218, 0.725, 0.609], [0.590, 0.749, 0.383], [0.927, 0.729, 0.190], [0.976, 0.983, 0.054]])


def _interp(points, n=256):
    """points: list of (position 0..1, (r, g, b) 0..1) -> (n, 3) table."""
    pos = np.array([q[0] for q in points], float)
    col = np.array([q[1] for q in points], float)
    x = np.linspace(0, 1, n)
    return np.stack([np.interp(x, pos, col[:, i]) for i in range(3)], 1)


def _itksnap_xml(path):
    """ITK-SNAP colour map preset (.xml registry): control points with Left/Right RGBA."""
    import xml.etree.ElementTree as ET
    pts = {}
    for cp in ET.parse(path).getroot().findall("folder"):
        e = {x.get("key"): x.get("value") for x in cp.findall("entry")}
        side = {f.get("key"): {x.get("key"): float(x.get("value")) for x in f.findall("entry")} for f in cp.findall("folder")}
        if "Index" not in e or not side:
            continue
        L, R = side.get("Left", {}), side.get("Right", {})
        c = L if (L and L.get("A", 255) > 0) else (R or L)
        pts[float(e["Index"])] = (c["R"] / 255, c["G"] / 255, c["B"] / 255)   # later points win at equal index
    return _interp(sorted(pts.items()))


def load_colormaps():
    """Ordered {name: (256, 3) float table}: ITK-SNAP-like set + ScientificColourMaps8 (Crameri)."""
    maps = {"Grayscale": np.repeat(np.linspace(0, 1, 256)[:, None], 3, 1)}
    try:
        from matplotlib import colormaps as mcm
        for name, key in [("Jet", "jet"), ("Hot", "hot"), ("Cool", "cool"), ("Viridis", "viridis")]:
            maps[name] = mcm[key](np.linspace(0, 1, 256))[:, :3]
    except Exception:  # noqa: BLE001
        pass
    maps["Parula"] = _interp(list(zip(np.linspace(0, 1, len(_PARULA)), _PARULA)))
    maps["Black to red"] = _interp([(0, (0, 0, 0)), (1, (1, 0, 0))])
    maps["Black to green"] = _interp([(0, (0, 0, 0)), (1, (0, 1, 0))])
    maps["Black to blue"] = _interp([(0, (0, 0, 0)), (1, (0, 0, 1))])
    dirs = [CMAP_DIR] + [d for d in os.environ.get("MESOVIEWER_CMAPS", "").split(os.pathsep) if d]
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.endswith("itksnap.xml"):
                try:
                    maps[fn.split("_")[0] + " (ITK-SNAP)"] = _itksnap_xml(os.path.join(d, fn))
                except Exception:  # noqa: BLE001
                    pass
        for sub in (d, os.path.join(d, "ScientificColourMaps8")):
            if not os.path.isdir(sub):
                continue
            for root, _dirs, files in os.walk(sub):
                for fn in sorted(files):
                    name = fn[:-4]
                    if fn.endswith(".txt") and (root == sub or os.path.basename(root) == name):
                        try:
                            t = np.loadtxt(os.path.join(root, fn))
                            if t.ndim == 2 and t.shape[1] >= 3 and len(t) >= 16:
                                t = t[:, :3] / (255.0 if t.max() > 1.5 else 1.0)
                                maps.setdefault(name, _interp(list(zip(np.linspace(0, 1, len(t)), t))))
                        except Exception:  # noqa: BLE001
                            pass
    return maps


COLORMAPS = load_colormaps()


def cmap_table(name, invert=False):
    t = COLORMAPS.get(name, COLORMAPS["Grayscale"])
    return t[::-1] if invert else t


def mpl_cmap(name, invert=False):
    from matplotlib.colors import ListedColormap
    return ListedColormap(cmap_table(name, invert))


class Loader(QtCore.QThread):
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, path):
        super().__init__()
        self.path = path

    def run(self):
        try:
            self.done.emit(Volume(self.path))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


# ======================================================================= 2-D view
class SliceViewBox(pg.ViewBox):
    def __init__(self, view):
        super().__init__(lockAspect=True, invertY=True, enableMenu=False)
        self.view = view

    def mouseClickEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            ev.accept()
            if ev.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier):
                return                                  # Shift/Ctrl click: pan / window, no cursor jump
            if ev.double():
                self.autoRange(padding=0.02)
            else:
                self.view.pick(ev.scenePos())
        else:
            ev.accept()

    def mouseDragEvent(self, ev, axis=None):
        b = ev.button()
        mods = ev.modifiers()
        ev.accept()
        if b == Qt.LeftButton and mods & Qt.ShiftModifier:          # Shift + left drag: pan
            b = Qt.MiddleButton
        elif b == Qt.LeftButton and mods & Qt.ControlModifier:      # Ctrl + left drag: window / level
            b = Qt.RightButton
        if b == Qt.LeftButton:
            self.view.pick(ev.scenePos())
        elif b == Qt.RightButton:
            d = ev.screenPos() - ev.lastScreenPos()
            self.view.main.drag_window(d.x(), d.y())
        elif b == Qt.MiddleButton:
            p0, p1 = self.mapToView(ev.lastPos()), self.mapToView(ev.pos())
            self.translateBy(x=p0.x() - p1.x(), y=p0.y() - p1.y())

    def wheelEvent(self, ev, axis=None):
        ev.accept()
        up = ev.delta() > 0
        if ev.modifiers() & Qt.ControlModifier:
            s = 0.85 if up else 1 / 0.85
            self.scaleBy((s, s), self.mapToView(ev.pos()))
        else:
            self.view.main.step(self.view.name, 1 if up else -1)


class SliceView(pg.GraphicsLayoutWidget):
    def __init__(self, name, main):
        super().__init__()
        self.name, self.main = name, main
        self.setBackground("k")
        # repaint the whole view on every change: with Qt's default partial updates, moved
        # crosshair lines left trails in the black margins beside the image
        self.setViewportUpdateMode(QtWidgets.QGraphicsView.FullViewportUpdate)
        self.setFocusPolicy(Qt.ClickFocus)
        self.vb = SliceViewBox(self)
        self.addItem(self.vb)
        self.img = pg.ImageItem()
        self.vb.addItem(self.img)
        self.ovl = pg.ImageItem()                       # mask overlay (RGBA)
        self.ovl.setZValue(5)
        self.vb.addItem(self.ovl)
        self.ero = pg.PlotCurveItem(connect="finite")    # eroded mask border (dotted)
        self.ero.setZValue(6)
        self.vb.addItem(self.ero, ignoreBounds=True)
        pen = pg.mkPen((60, 160, 255, 170), width=1)
        self.vline = pg.InfiniteLine(angle=90, movable=False, pen=pen)
        self.hline = pg.InfiniteLine(angle=0, movable=False, pen=pen)
        self.vb.addItem(self.vline, ignoreBounds=True)
        self.vb.addItem(self.hline, ignoreBounds=True)
        self.shape = None
        style = "color:#ffd24a; font-weight:bold; font-size:13px; background:transparent"
        self.letters = [QtWidgets.QLabel(t, self) for t in LETTERS[name]]
        for lab in self.letters:
            lab.setStyleSheet(style)
            lab.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.info = QtWidgets.QLabel(self)
        self.info.setStyleSheet("color:#9fd0ff; font-size:12px; background:transparent")
        self.info.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.geom = QtWidgets.QLabel(self)               # image details (top-left view only)
        self.geom.setStyleSheet("color:#8fa6c4; font-size:11px; background:transparent")
        self.geom.setAttribute(Qt.WA_TransparentForMouseEvents)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if not hasattr(self, "info"):
            return
        w, h = self.width(), self.height()
        L, R, T, B = self.letters
        for lab in self.letters:
            lab.adjustSize()
        L.move(4, h // 2 - 8)
        R.move(w - R.width() - 4, h // 2 - 8)
        T.move(w // 2 - 5, 2)
        B.move(w // 2 - 5, h - 20)
        self.info.move(6, 4)
        self.geom.move(6, 22)

    def keyPressEvent(self, ev):
        k = ev.key()
        if k in (Qt.Key_Up, Qt.Key_PageUp):
            self.main.step(self.name, 1 if k == Qt.Key_Up else 10)
        elif k in (Qt.Key_Down, Qt.Key_PageDown):
            self.main.step(self.name, -1 if k == Qt.Key_Down else -10)
        else:
            super().keyPressEvent(ev)

    def set_image(self, arr, spacing_hv, levels, fit=False):
        first = self.shape is None or self.shape != arr.shape
        self.shape = arr.shape
        self.sp = spacing_hv
        self.img.setImage(arr, levels=levels, autoLevels=False)
        self.img.setRect(QtCore.QRectF(0, 0, arr.shape[1] * spacing_hv[0], arr.shape[0] * spacing_hv[1]))
        if first or fit:
            self.vb.autoRange(padding=0.02)

    def set_overlay(self, rgba):
        if rgba is None:
            self.ovl.setVisible(False)
            return
        self.ovl.setImage(rgba, autoLevels=False, levels=(0, 255))
        self.ovl.setRect(QtCore.QRectF(0, 0, rgba.shape[1] * self.sp[0], rgba.shape[0] * self.sp[1]))
        self.ovl.setVisible(True)

    def set_eroded(self, lines, rgb):
        """dotted line along the eroded mask border; lines = list of (n, 2) arrays (col, row) or None"""
        if not lines:
            self.ero.setVisible(False)
            return
        xy = np.concatenate([np.vstack([ln, [np.nan, np.nan]]) for ln in lines])
        self.ero.setData((xy[:, 0] + 0.5) * self.sp[0], (xy[:, 1] + 0.5) * self.sp[1])
        self.ero.setPen(pg.mkPen(rgb, width=1.5, style=Qt.DotLine))
        self.ero.setVisible(True)

    def set_cross(self, col, row):
        self.vline.setPos((col + 0.5) * self.sp[0])
        self.hline.setPos((row + 0.5) * self.sp[1])

    def pick(self, scene_pos):
        if self.shape is None:
            return
        p = self.img.mapFromScene(scene_pos)
        c = int(np.clip(np.floor(p.x()), 0, self.shape[1] - 1))
        r = int(np.clip(np.floor(p.y()), 0, self.shape[0] - 1))
        self.main.pick(self.name, r, c)


# ======================================================================= 3-D view
class ExactImage(QtWidgets.QWidget):
    """Shows the mesoVein exact render (a 2-D image), scaled to fit, on black."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image = None
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(QtGui.QPalette.Window, QtGui.QColor("black"))
        self.setPalette(pal)

    def set_image(self, img):
        self.image = img
        self.update()

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("black"))
        if self.image is not None:
            sz = self.image.size().scaled(self.size() * 0.96, Qt.KeepAspectRatio)
            r = QtCore.QRect(QtCore.QPoint(0, 0), sz)
            r.moveCenter(self.rect().center())
            p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
            p.drawImage(r, self.image)
        p.end()


class Render3D(QtWidgets.QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.plotter = None
        self.actor = None
        self.rendered = False
        self.mapper = os.environ.get("MESOVIEWER_MAPPER", "smart")
        try:
            import pyvista as pv
            from pyvistaqt import QtInteractor
            self.pv = pv
            self.stack = QtWidgets.QStackedWidget(self)
            self.plotter = QtInteractor(self.stack)
            self.plotter.set_background("black")
            self.plotter.enable_parallel_projection()
            self.stack.addWidget(self.plotter.interactor)
            self.exact = ExactImage(self.stack)
            self.stack.addWidget(self.exact)
            lay.addWidget(self.stack)
        except Exception as e:  # noqa: BLE001
            lab = QtWidgets.QLabel(f"3D view not available:\n{e}")
            lab.setStyleSheet(f"color:{SUNSET['muted']}; background:black")
            lab.setAlignment(Qt.AlignCenter)
            lay.addWidget(lab)
        self.msg = QtWidgets.QLabel("3D: press 'Render' in the 3D panel", self)
        self.msg.setStyleSheet("color:#9fd0ff; font-size:12px; background:transparent")
        self.msg.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.msg.move(6, 4)
        self.msg.adjustSize()

    def render(self, vol, mask, opts):
        if self.plotter is None or vol is None:
            return
        if opts.get("mode") == "Surface":
            self.stack.setCurrentIndex(0)
            return self.render_surface(vol, mask, opts)
        if opts.get("mode") == EXACT:
            return self.render_exact(vol, mask, opts)
        self.stack.setCurrentIndex(0)
        pv = self.pv
        from scipy import ndimage as ndi
        f = self._factor(vol, opts)
        # keep thin dark veins when downsampling: block minimum for 1/I and MinIP, maximum for MaxIP
        how = "min" if (opts["recip"] or opts["blend"] == "MinIP") else ("max" if opts["blend"] == "MaxIP" else "mean")
        if opts["recip"] and opts["blend"] == "MinIP":
            how = "max"
        blend = {"Composite": "composite", "MaxIP": "maximum", "MinIP": "minimum"}[opts["blend"]]
        minip = blend == "minimum"
        use_mask = mask is not None and opts["use_mask"]

        def prep():                                      # numpy part: runs in a worker thread
            key = (id(vol), f, how)
            if getattr(self, "_down_key", None) != key:   # cache: re-rendering with other settings skips this
                self._down_key, self._down = None, None
                self._down, self._down_key = block_mean(vol.data, f, how), key
            d = self._down
            if opts.get("vol_sigma", 0) > 0:
                d = gaussian_par(d, opts["vol_sigma"])
            w = gaussian_par(self._mask_down(vol, mask, opts, f), 1.0) if use_mask else None   # soft edge
            # contrast range from the voxels inside the mask (a regular subsample of large volumes)
            st = max(1, int(round((d.size / 2e7) ** (1 / 3)))) if d.size > 5e7 else 1
            ds = d[::st, ::st, ::st]
            if opts["recip"]:
                ds = np.divide(1.0, ds, out=np.zeros(ds.shape, np.float32), where=ds > 0)
            inside = (w[::st, ::st, ::st] > 0.5) if w is not None else (ds != 0)
            vals = ds[inside] if inside.any() else ds.ravel()
            if vals.size > 4e6:
                vals = vals[:: int(vals.size // 4e6) + 1]
            lo, hi = np.percentile(vals, [opts["plo"], opts["phi"]])
            # 0..255, written straight into VTK order (x fastest), chunk by chunk on all cores
            flat = np.empty(d.size, np.uint8)
            out_t = flat.reshape(d.shape[::-1]).T

            def work(i0, i1):
                dc = d[i0:i1]
                if opts["recip"]:
                    dc = np.divide(1.0, dc, out=np.zeros(dc.shape, np.float32), where=dc > 0)
                u = np.clip((dc - lo) / max(hi - lo, 1e-12), 0, 1) * 255
                if w is not None:
                    wc = np.clip((w[i0:i1] - 0.35) / 0.3, 0, 1)
                    u = 255 - (255 - u) * wc if minip else u * wc
                if minip:
                    u = 255 - u
                out_t[i0:i1] = u.astype(np.uint8)

            par_chunks(d.shape[0], work)
            return flat, d.shape

        flat, shape = self._run_bg(prep, f"3D: preparing the volume ({shape_text(vol, f)})")
        cmap, clim = mpl_cmap(opts.get("cmap", "Grayscale")), (0, opts["lutmax"])
        if minip:
            # MinIP as a MaxIP of the inverted values with a reversed colour map: looks the same, but rays
            # that miss the brain (or only pass voxels outside the mask) stay black instead of white
            blend = "maximum"
            cmap, clim = cmap.reversed(), (255 - opts["lutmax"], 255)
        # "transparent below": no opacity under this point of the colour map; the curve starts from 0 there
        thr = clim[0] + opts.get("hide", 0.0) * (clim[1] - clim[0]) if opts.get("hide", 0.0) > 0 else 0.0
        i = np.arange(256, dtype=np.float64)
        if blend == "composite":
            x = np.clip((i - thr) / max(255.0 - thr, 1e-6), 0, 1)
            op = np.clip(opts["alpha"] * x ** opts["gamma"], 0, 1)
            op[0] = 0
        else:
            op = np.ones(256)
            op[0] = 0                     # empty space / outside the mask: transparent (black background)
            op[i < thr] = 0
        self.msg.setText("3D: sending the volume to the graphics card ...")
        self.msg.adjustSize()
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)
        grid = pv.ImageData(dimensions=shape, spacing=tuple(vol.spacing * f), origin=self._origin(vol, f))
        grid.point_data["v"] = flat                      # no copy
        grid.active_scalars_name = "v"
        # what plotter.add_volume does, minus its full copy of the data (~40 s at full resolution)
        from pyvista.plotting import mapper as pvm
        from pyvista.plotting.volume import Volume
        from pyvista.plotting.volume_property import VolumeProperty
        Mapper = {"smart": pvm.SmartVolumeMapper, "gpu": pvm.GPUVolumeRayCastMapper,
                  "open_gl": pvm.OpenGLGPUVolumeRayCastMapper,
                  "fixed_point": pvm.FixedPointVolumeRayCastMapper}[self.mapper]
        self.plotter.clear()
        self.plotter.clear_plane_widgets()
        mp = Mapper(theme=self.plotter._theme)
        mp.scalar_map_mode = "point"
        mp.scalar_range = clim
        mp.lookup_table.apply_cmap(cmap, 256)
        mp.lookup_table.apply_opacity("linear")
        mp.lookup_table.scalar_range = clim
        mp.dataset = grid
        mp.blend_mode = blend
        mp.update()
        actor = Volume()
        actor.mapper = mp
        actor.prop = VolumeProperty(lookup_table=mp.lookup_table, shade=False, specular=0.2, specular_power=10.0,
                                    diffuse=0.7)
        self.plotter.add_actor(actor, reset_camera=None, name="volume")
        self.actor = actor
        # opacity curve set directly on VTK (pyvista's array form is not applied reliably)
        from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
        pwf = vtkPiecewiseFunction()
        for i in range(256):
            pwf.AddPoint(float(i), float(op[i]))
        self.actor.prop.SetScalarOpacity(pwf)
        # opacity per native voxel step (independent of the render resolution)
        self.actor.prop.SetScalarOpacityUnitDistance(float(vol.spacing.min()))
        self.actor.prop.SetInterpolationTypeToLinear()
        try:   # finer, jittered ray sampling: removes wood-grain / terrace patterns
            mp.SetAutoAdjustSampleDistances(False)
            mp.SetSampleDistance(float(vol.spacing.min() * f) * 0.5)
            mp.SetUseJittering(True)
        except AttributeError:
            pass
        self._finish(opts, f"3D volume: {shape[0]}x{shape[1]}x{shape[2]} ({vol.spacing.min() * f:.2f} mm), "
                           f"{opts['blend']}{', 1/I' if opts['recip'] else ''}"
                           f"{', mask' if use_mask else ''}")

    # ------------------------------------------------------------------ helpers
    def _run_bg(self, fn, text):
        """run fn() in a worker thread while the window keeps repainting (no 'Not responding')"""
        from concurrent.futures import ThreadPoolExecutor, wait
        self.msg.setText(text + " ...")
        self.msg.adjustSize()
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(fn)
            while not wait([fut], timeout=0.05).done:
                QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)
            return fut.result()

    def _mask_down(self, vol, mask, opts, f):
        """block mean of the (eroded) mask at render resolution, float32 0..1. Cached."""
        sel = self._mask_sel(vol, mask, opts)
        key = (self._sel_key, f)
        if getattr(self, "_mdown_key", None) != key:
            self._mdown_key, self._mdown = None, None
            m = block_mean(sel.view(np.uint8), f) if f > 1 else sel.view(np.uint8)   # 0/1
            self._mdown, self._mdown_key = m, key
        return self._mdown

    def _mask_sel(self, vol, mask, opts):
        """Full-resolution boolean mask (label 0 = all labels), eroded by opts["erode"] voxels. Cached."""
        from scipy import ndimage as ndi
        erode = int(opts.get("erode", 0))
        key = (id(vol), id(mask), opts["label"], erode)
        if getattr(self, "_sel_key", None) == key:
            return self._sel
        self._sel_key, self._sel = None, None
        sel = (mask == opts["label"]) if opts["label"] else (mask != 0)
        if erode:                                       # erode inside the bounding box only (faster)
            st = 8
            idx = np.argwhere(sel[::st, ::st, ::st]) * st
            if len(idx):
                lo = np.maximum(idx.min(0) - st, 0)
                hi = np.minimum(idx.max(0) + st + 1, sel.shape)
                sl = tuple(slice(a, b) for a, b in zip(lo, hi))
                sel[sl] = ndi.binary_erosion(sel[sl], iterations=erode)
        self._sel_key, self._sel = key, sel
        return sel

    @staticmethod
    def _factor(vol, opts):
        return 1 if opts["res"] == 0 else max(1, int(np.ceil(vol.shape.max() / opts["res"])))

    @staticmethod
    def _origin(vol, f):
        # block centres in native-voxel world units (native voxel i sits at i*spacing)
        return tuple(vol.spacing * (f - 1) / 2.0)

    def _finish(self, opts, text):
        if not self.rendered or opts.get("reset"):
            self.view("L")
        self.rendered = True
        self.plotter.render()
        self.msg.setText(text)
        self.msg.adjustSize()

    # ------------------------------------------------------------------ surface mode
    def render_surface(self, vol, mask, opts):
        """ITK-SNAP-style mesh: Gaussian smoothing -> marching cubes -> decimation -> Laplacian smoothing,
        coloured with a projection of the image along the surface normal (from d_out outside to d_in inside)."""
        pv = self.pv
        from scipy import ndimage as ndi
        from vtkmodules.vtkFiltersCore import vtkDecimatePro, vtkSmoothPolyDataFilter
        def compute():                                   # runs in a worker thread
            f = self._factor(vol, opts)
            if mask is not None and opts["use_mask"]:
                s = self._mask_down(vol, mask, opts, f).astype(np.float32, copy=False)
                level = 0.5
                src = "mask"
            else:
                s = block_mean(vol.data, f)
                level = float(opts["iso"])
                src = f"iso {level:.4g}"
            if opts["gauss"] and opts["sigma"] > 0:
                s = gaussian_par(s, opts["sigma"])
            grid = pv.ImageData(dimensions=s.shape, spacing=tuple(vol.spacing * f), origin=self._origin(vol, f))
            grid.point_data["s"] = f_ravel(s)
            surf = grid.contour([level], scalars="s", method="flying_edges")
            if surf.n_points == 0:
                raise ValueError("empty surface (check the mask / iso value)")
            surf = surf.triangulate().clean()
            n0 = surf.n_cells
            if opts["decimate"]:
                dp = vtkDecimatePro()
                dp.SetInputData(surf)
                dp.SetTargetReduction(opts["target"])
                dp.SetFeatureAngle(opts["dec_angle"])
                dp.SetMaximumError(opts["max_error"])
                dp.SetPreserveTopology(opts["preserve"])
                dp.Update()
                surf = pv.wrap(dp.GetOutput())
            if opts["laplace"]:
                sm = vtkSmoothPolyDataFilter()
                sm.SetInputData(surf)
                sm.SetNumberOfIterations(int(opts["iterations"]))
                sm.SetRelaxationFactor(opts["relax"])
                sm.SetConvergence(opts["convergence"])
                sm.SetFeatureAngle(opts["lap_angle"])
                sm.SetFeatureEdgeSmoothing(opts["edge_smooth"])
                sm.SetBoundarySmoothing(opts["boundary_smooth"])
                sm.Update()
                surf = pv.wrap(sm.GetOutput())
            surf = surf.compute_normals(cell_normals=False, consistent_normals=True, auto_orient_normals=False,
                                        split_vertices=False)
            pts = np.asarray(surf.points)
            nrm = np.asarray(surf.point_data["Normals"])
            # orient normals inward (towards higher values of the smoothed field)
            idx = np.random.default_rng(0).choice(len(pts), min(len(pts), 20000), replace=False)
            org = np.array(self._origin(vol, f))
            step = float(vol.spacing.min() * f)
            probe = ndi.map_coordinates(s, ((pts[idx] + step * nrm[idx] - org) / (vol.spacing * f)).T, order=1, mode="nearest")
            if np.mean(probe > level) < 0.5:
                nrm = -nrm
            text = (f"3D surface ({src}): {surf.n_points} vertices, {surf.n_cells} triangles (from {n0}), "
                    f"grid {vol.spacing.min() * f:.2f} mm")
            kw = dict(smooth_shading=True, ambient=0.35, diffuse=0.65, specular=0.0, show_scalar_bar=False)
            if opts["colour"]:
                d0, d1 = -opts["d_out"], opts["d_in"]          # negative = outside the surface
                ds = float(vol.spacing.min())
                offs = np.arange(d0, d1 + 1e-6, ds) if d1 > d0 else np.array([d0])
                red = opts["reduce"]                           # "Min I" | "Max I" | "Mean"
                vals = None
                for o in offs:
                    p = pts + o * nrm
                    v = ndi.map_coordinates(vol.data, (p / vol.spacing).T, order=1, mode="nearest").astype(np.float32)
                    if vals is None:
                        vals = v.copy()
                    elif red == "Min I":
                        np.minimum(vals, v, out=vals)
                    elif red == "Max I":
                        np.maximum(vals, v, out=vals)
                    else:
                        vals += v
                if red == "Mean":
                    vals /= len(offs)
                if opts["recip"]:
                    vals = np.divide(1.0, vals, out=np.zeros_like(vals), where=vals > 0)
                surf.point_data["c"] = vals
                lo, hi = np.percentile(vals, [opts["plo"], opts["phi"]])
                hi = lo + (hi - lo) * opts["lutmax"] / 255.0
                kw.update(scalars="c", cmap=mpl_cmap(opts.get("cmap", "Grayscale")), clim=(lo, max(hi, lo + 1e-9)))
                text += (f", colour = {red}{' -> 1/I' if opts['recip'] else ''} from {opts['d_out']:.2f} mm out "
                         f"to {opts['d_in']:.2f} mm in")
            else:
                kw.update(color="white")
            return surf, kw, text

        surf, kw, text = self._run_bg(compute, f"3D: building the surface ({shape_text(vol, self._factor(vol, opts))})")
        self.plotter.clear()
        self.plotter.clear_plane_widgets()
        self.actor = self.plotter.add_mesh(surf, **kw)
        self.surface = surf
        self._finish(opts, text)

    def view(self, key):
        if self.plotter is None:
            return
        vec = {"L": (-1, 0, 0), "R": (1, 0, 0), "A": (0, 1, 0), "P": (0, -1, 0), "S": (0, 0, 1), "I": (0, 0, -1)}[key]
        up = (0, 1, 0) if key in "SI" else (0, 0, 1)
        self.plotter.view_vector(vec, viewup=up)
        self.plotter.reset_camera()
        self.plotter.render()

    def screenshot(self, path):
        if self.plotter is None:
            return
        if self.stack.currentIndex() == 1 and self.exact.image is not None:
            self.exact.image.save(path)                 # full-resolution exact render
        else:
            self.plotter.screenshot(path)

    # ------------------------------------------------------------------ mesoVein exact (Fig. 5) mode
    def _exact_volume(self, vol, mask, opts, progress):
        """uint8 1/I volume inside the mask (soft edge), resampled to scanner (RAS) axes. Cached."""
        from scipy import ndimage as ndi
        use = mask is not None and opts["use_mask"]
        erode = int(opts.get("erode", 3)) if use else 0          # mask erosion, voxels (Fig. 5: 3 = 0.5 mm)
        key = (id(vol), id(mask) if use else None, opts["label"] if use else None, opts["recip"],
               opts["plo"], opts["phi"], erode)
        if getattr(self, "_exact_key", None) == key:
            return self._exact_vol
        self._exact_key, self._exact_vol = None, None
        progress("preparing volume (1/3): mask and crop")
        if use:
            sel_full = (mask == opts["label"]) if opts["label"] else (mask != 0)
        else:
            sel_full = vol.data > 0
        st = 8
        idx = np.argwhere(sel_full[::st, ::st, ::st]) * st
        if not len(idx):
            raise ValueError("empty mask / label")
        lo = np.maximum(idx.min(0) - st, 0)
        hi = np.minimum(idx.max(0) + st + 1, vol.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        sel = sel_full[sl]
        del sel_full
        if erode:                                            # trim the dura / CSF rim at the mask edge
            progress(f"preparing volume (1/3): eroding the mask by {erode} voxels")
            sel = ndi.binary_erosion(sel, iterations=erode)
        d = np.array(vol.data[sl], dtype=np.float32)
        if opts["recip"]:
            np.divide(1.0, d, out=d, where=d > 0)
        vals = d[sel]
        if vals.size > 4e6:
            vals = vals[:: int(vals.size // 4e6) + 1]
        p1, p99 = np.percentile(vals, [opts["plo"], opts["phi"]])
        del vals
        sigma = 0.7 / float(vol.spacing.min())               # soft mask edge, ~0.7 mm (removes terraces)
        w = ndi.gaussian_filter(sel.astype(np.float32), sigma)
        v = np.empty(d.shape, np.uint8)
        for i in range(0, d.shape[0], 32):                  # chunks: limit temporaries
            c = slice(i, i + 32)
            wc = np.clip((w[c] - 0.35) / 0.3, 0, 1) * (w[c] > 0.5)
            v[c] = (np.clip((d[c] - p1) / max(p99 - p1, 1e-12), 0, 1) * 255 * wc).astype(np.uint8)
        del d, w, sel
        progress("preparing volume (2/3): scanner orientation")
        # scanner orientation (undo the slab tilt): output axes x = R, y = A, z = S, isotropic voxels
        A3 = vol.affine[:3, :3]
        s_out = float(vol.spacing.min())
        M = np.linalg.inv(A3) * s_out                          # output index -> input index (crop frame)
        corners = np.array(np.meshgrid(*[[0, n - 1] for n in v.shape], indexing="ij")).reshape(3, -1)
        oc = np.linalg.inv(M) @ corners
        olo = oc.min(1)
        oshape = tuple(np.ceil(oc.max(1) - olo).astype(int) + 1)
        if np.allclose(M, np.diag(np.diag(M))) and np.all(np.diag(M) > 0) and np.allclose(np.diag(M), 1):
            out = v                                            # already scanner-aligned
        else:
            out = ndi.affine_transform(v, M, offset=M @ olo, output_shape=oshape, order=1)
        progress("preparing volume (3/3): done")
        self._exact_key, self._exact_vol = key, out
        return out

    def render_exact(self, vol, mask, opts, view=None):
        view = view or getattr(self, "exact_view", "R")
        self.exact_view = view

        def progress(t):
            self.msg.setText(f"mesoVein exact: {t} ...")
            self.msg.adjustSize()
            QtWidgets.QApplication.processEvents()

        self.stack.setCurrentIndex(1)
        v = self._exact_volume(vol, mask, opts, progress)
        progress(f"compositing view {view}")
        lut = np.clip(np.arange(256) / max(opts["lutmax"], 1), 0, 1).astype(np.float32)
        t = opts.get("hide", 0.0)                         # transparent below this fraction of the colour map
        x = np.clip((lut - t) / (1 - t), 0, 1) if t > 0 else lut
        op = np.clip(opts["alpha"] * x ** opts["gamma"], 0, 0.999).astype(np.float32)
        op[0] = 0
        axis, rev = {"R": (0, True), "L": (0, False), "A": (1, True), "P": (1, False),
                     "S": (2, True), "I": (2, False)}[view]
        vv = v if axis == 0 else np.moveaxis(v, axis, 0)
        C = np.zeros(vv.shape[1:], np.float32)
        T = np.ones(vv.shape[1:], np.float32)
        order = range(vv.shape[0] - 1, -1, -1) if rev else range(vv.shape[0])
        for i in order:
            sl_ = np.ascontiguousarray(vv[i])
            al = op[sl_]
            C += T * al * lut[sl_]
            T *= 1 - al
        # to screen: R/L/A/P: superior up; S/I: anterior up
        im = C.T[::-1]
        if view in ("L", "A", "I"):
            im = im[:, ::-1]
        rows = np.where(im.max(1) > 1e-3)[0]
        cols = np.where(im.max(0) > 1e-3)[0]
        if len(rows) and len(cols):
            im = im[max(rows[0] - 8, 0):rows[-1] + 9, max(cols[0] - 8, 0):cols[-1] + 9]
        pos = im[im > 1e-3]
        vmax = np.percentile(pos, 99.7) if pos.size else 1.0
        g = np.clip(im / max(vmax, 1e-6), 0, 1)
        rgb = (mpl_cmap(opts.get("cmap", "Grayscale"))(g)[..., :3] * 255).astype(np.uint8)
        rgb = np.ascontiguousarray(rgb)
        h, w_ = g.shape
        self.exact.set_image(QtGui.QImage(rgb.data, w_, h, 3 * w_, QtGui.QImage.Format_RGB888).copy())
        names = {"R": "right", "L": "left", "A": "anterior", "P": "posterior", "S": "superior", "I": "inferior"}
        self.msg.setText(f"mesoVein exact: view from {names[view]}, {vol.spacing.min():.3f} mm, scanner "
                         f"orientation{', mask' if mask is not None and opts['use_mask'] else ''}"
                         f"{' (label ' + str(opts['label']) + ')' if opts['use_mask'] and opts['label'] else ''}"
                         "  -  L/R/A/P/S/I for other views")
        self.msg.adjustSize()
        self.msg.raise_()


# ======================================================================= 3-D options dialog
class Options3D(QtWidgets.QDialog):
    """ITK-SNAP-like '3D Rendering' dialog: Smoothing / Decimation / Surface colour tabs."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("3D Rendering")
        self.resize(560, 420)
        lay = QtWidgets.QVBoxLayout(self)
        tabs = QtWidgets.QTabWidget()
        lay.addWidget(tabs)

        def dspin(lo, hi, val, dec=2, step=None):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setValue(val)
            s.setSingleStep(step if step else 10 ** -dec * 10)
            return s

        # --- smoothing
        t = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(t)
        self.ck_gauss = QtWidgets.QCheckBox("Gaussian image smoothing (surface: smooths the mask/image before the mesh)")
        self.ck_gauss.setChecked(True)
        g = QtWidgets.QGroupBox()
        fl = QtWidgets.QFormLayout(g)
        self.sp_sigma = dspin(0, 10, 0.8)
        self.sp_sigma.setToolTip("in render-grid voxels")
        fl.addRow("Standard deviation (voxels)", self.sp_sigma)
        v.addWidget(self.ck_gauss)
        v.addWidget(g)
        self.ck_laplace = QtWidgets.QCheckBox("Laplacian mesh smoothing (improves mesh quality)")
        self.ck_laplace.setChecked(True)
        g = QtWidgets.QGroupBox()
        gl = QtWidgets.QGridLayout(g)
        self.sp_conv = dspin(0, 1, 0.0, 4)
        self.sp_iter = QtWidgets.QSpinBox()
        self.sp_iter.setRange(0, 5000)
        self.sp_iter.setValue(20)
        self.sp_lang = dspin(0, 180, 45.0, 1, 5)
        self.sp_relax = dspin(0, 1, 0.01, 4, 0.01)
        self.ck_edge = QtWidgets.QCheckBox("Feature edge smoothing")
        self.ck_edge.setChecked(True)
        self.ck_bound = QtWidgets.QCheckBox("Boundary smoothing")
        self.ck_bound.setChecked(True)
        for i, (lab, w) in enumerate([("Convergence", self.sp_conv), ("Iterations", self.sp_iter)]):
            gl.addWidget(QtWidgets.QLabel(lab), i, 0)
            gl.addWidget(w, i, 1)
        for i, (lab, w) in enumerate([("Feature angle", self.sp_lang), ("Relaxation", self.sp_relax)]):
            gl.addWidget(QtWidgets.QLabel(lab), i, 2)
            gl.addWidget(w, i, 3)
        gl.addWidget(self.ck_edge, 2, 2)
        gl.addWidget(self.ck_bound, 2, 3)
        v.addWidget(self.ck_laplace)
        v.addWidget(g)
        g = QtWidgets.QGroupBox("Volume render")
        fl = QtWidgets.QFormLayout(g)
        self.sp_vsigma = dspin(0, 5, 0.0)
        self.sp_vsigma.setToolTip("Gaussian smoothing of the volume before ray casting (0 = off); "
                                  "0.5 removes grain, larger values blur small veins")
        fl.addRow("Image smoothing sigma (voxels, 0 = off)", self.sp_vsigma)
        v.addWidget(g)
        v.addStretch(1)
        tabs.addTab(t, "Smoothing")

        # --- decimation
        t = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(t)
        self.ck_dec = QtWidgets.QCheckBox("Decimate mesh (reduces number of polygons)")
        self.ck_dec.setChecked(False)
        self.ck_dec.setToolTip("fewer vertices = faster, but less detail in the image colouring of the surface")
        g = QtWidgets.QGroupBox()
        gl = QtWidgets.QGridLayout(g)
        self.sp_target = dspin(0, 0.99, 0.5, 4, 0.05)
        self.sp_maxerr = dspin(0, 1, 0.002, 4, 0.001)
        self.sp_dang = dspin(0, 180, 45.0, 1, 5)
        self.ck_topo = QtWidgets.QCheckBox("Preserve topology")
        self.ck_topo.setChecked(True)
        gl.addWidget(QtWidgets.QLabel("Target reduction"), 0, 0)
        gl.addWidget(self.sp_target, 0, 1)
        gl.addWidget(QtWidgets.QLabel("Maximum error"), 1, 0)
        gl.addWidget(self.sp_maxerr, 1, 1)
        gl.addWidget(QtWidgets.QLabel("Feature angle"), 0, 2)
        gl.addWidget(self.sp_dang, 0, 3)
        gl.addWidget(self.ck_topo, 2, 3)
        v.addWidget(self.ck_dec)
        v.addWidget(g)
        v.addStretch(1)
        tabs.addTab(t, "Decimation")

        # --- surface colour
        t = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(t)
        self.ck_colour = QtWidgets.QCheckBox("Colour the surface with the image (grey)")
        self.ck_colour.setChecked(True)
        g = QtWidgets.QGroupBox()
        fl = QtWidgets.QFormLayout(g)
        self.sp_dout = dspin(0, 10, 0.5, 2, 0.1)
        self.sp_dout.setSuffix(" mm")
        self.sp_dout.setToolTip("sample this far OUTSIDE the surface (pial veins lying on the brain)")
        self.sp_depth = dspin(0, 10, 0.5, 2, 0.1)
        self.sp_depth.setSuffix(" mm")
        self.sp_depth.setToolTip("sample this far INSIDE the surface")
        self.cb_reduce = QtWidgets.QComboBox()
        self.cb_reduce.addItems(["Min I", "Mean", "Max I"])
        self.cb_reduce.setToolTip("projection along the surface normal. Min I = minIP: veins (dark in T2*-w) win; "
                                  "with 1/I on, the result is shown as 1/I (veins bright)")
        fl.addRow("Sample outside", self.sp_dout)
        fl.addRow("Sample inside", self.sp_depth)
        fl.addRow("Projection along normal", self.cb_reduce)
        self.sp_iso = QtWidgets.QDoubleSpinBox()
        self.sp_iso.setRange(-1e12, 1e12)
        self.sp_iso.setDecimals(3)
        self.sp_iso.setToolTip("iso value used when no mask is active (default: level of the 2D window)")
        self.ck_iso_auto = QtWidgets.QCheckBox("use the current 2D level")
        self.ck_iso_auto.setChecked(True)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(self.sp_iso)
        hb.addWidget(self.ck_iso_auto)
        fl.addRow("Iso value (no mask)", hb)
        v.addWidget(self.ck_colour)
        v.addWidget(g)
        v.addWidget(QtWidgets.QLabel("<small>Surface mode: the mesh is the mask boundary (selected label), "
                                     "or an iso-surface of the image if no mask is active.<br>"
                                     "Brightness, percentile range and 1/I from the side panel also apply.</small>"))
        v.addStretch(1)
        tabs.addTab(t, "Surface colour")

        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel |
                                        QtWidgets.QDialogButtonBox.Apply)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        bb.button(QtWidgets.QDialogButtonBox.Apply).clicked.connect(lambda: self.main.render3d())
        lay.addWidget(bb)

    def _ok(self):
        self.accept()
        self.main.render3d()

    def values(self):
        lev = (self.main.window[0] + self.main.window[1]) / 2
        return dict(gauss=self.ck_gauss.isChecked(), sigma=self.sp_sigma.value(),
                    laplace=self.ck_laplace.isChecked(), convergence=self.sp_conv.value(),
                    iterations=self.sp_iter.value(), lap_angle=self.sp_lang.value(), relax=self.sp_relax.value(),
                    edge_smooth=self.ck_edge.isChecked(), boundary_smooth=self.ck_bound.isChecked(),
                    vol_sigma=self.sp_vsigma.value(),
                    decimate=self.ck_dec.isChecked(), target=self.sp_target.value(), max_error=self.sp_maxerr.value(),
                    dec_angle=self.sp_dang.value(), preserve=self.ck_topo.isChecked(),
                    colour=self.ck_colour.isChecked(), d_in=self.sp_depth.value(), d_out=self.sp_dout.value(), reduce=self.cb_reduce.currentText(),
                    iso=lev if self.ck_iso_auto.isChecked() else self.sp_iso.value())


# ======================================================================= main window
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("mesoViewer")
        self.resize(1500, 1000)
        self.setAcceptDrops(True)
        self.vol = None
        self.mask = None
        self.cursor = np.zeros(3, int)
        self.window = (0.0, 1.0)

        # --- views (ITK-SNAP layout: axial | sagittal / coronal | 3D)
        self.views = {n: SliceView(n, self) for n in VIEWS}
        self.r3d = Render3D(self)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(3)
        self.frames = {}
        for key, w, title, (r, c) in [("axial", self.views["axial"], "Axial", (0, 0)),
                                      ("sagittal", self.views["sagittal"], "Sagittal", (0, 1)),
                                      ("coronal", self.views["coronal"], "Coronal", (1, 0)),
                                      ("3d", self.r3d, "3D", (1, 1))]:
            self.frames[key] = self._frame(w, title, key)
            grid.addWidget(self.frames[key], r, c)
        self.solo = None
        central = QtWidgets.QWidget()
        central.setLayout(grid)
        central.setStyleSheet(f"background:{SUNSET['deep']}")
        self.setCentralWidget(central)

        self.opts3d = Options3D(self)
        self._build_panel()
        self._build_menu()
        self.status = self.statusBar()
        self.status.showMessage("Open a NIfTI file (File > Open, or drag it onto the window)")

    def _frame(self, w, title, key):
        box = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = QtWidgets.QWidget()
        bar.setStyleSheet(f"background:{SUNSET['blue']}")
        hb = QtWidgets.QHBoxLayout(bar)
        hb.setContentsMargins(4, 0, 2, 0)
        lab = QtWidgets.QLabel(title)
        lab.setStyleSheet(f"color:{SUNSET['text']}; font-weight:bold; background:transparent")
        btn = QtWidgets.QToolButton()
        btn.setText("1x1")
        btn.setToolTip("show this view alone / back to 2x2 (also double-click the title bar)")
        btn.setStyleSheet(f"QToolButton {{ color:{SUNSET['text']}; background:{SUNSET['bg']}; border:none; padding:1px 8px; }}"
                          f"QToolButton:hover {{ background:{SUNSET['coral']}; color:{SUNSET['deep']}; }}")
        btn.clicked.connect(lambda: self.toggle_solo(key))
        hb.addWidget(lab)
        hb.addStretch(1)
        hb.addWidget(btn)
        bar.mouseDoubleClickEvent = lambda ev: self.toggle_solo(key)
        box.solo_btn = btn
        lay.addWidget(bar)
        lay.addWidget(w, 1)
        return box

    def set_layout(self, key=None):
        """key = 'axial' | 'sagittal' | 'coronal' | '3d' for a single (1x1) view, None for 2x2."""
        self.solo = key
        for k, fr in self.frames.items():
            fr.setVisible(key is None or k == key)
            fr.solo_btn.setText("2x2" if key == k else "1x1")
        if key in self.views:
            QtCore.QTimer.singleShot(0, lambda: self.views[key].vb.autoRange(padding=0.02))

    def toggle_solo(self, key):
        self.set_layout(None if self.solo == key else key)

    # ------------------------------------------------------------------ side panel
    def _build_panel(self):
        dock = QtWidgets.QDockWidget("Controls", self)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)

        # contrast
        g = QtWidgets.QGroupBox("Contrast")
        f = QtWidgets.QFormLayout(g)
        self.sp_min = QtWidgets.QDoubleSpinBox()
        self.sp_max = QtWidgets.QDoubleSpinBox()
        for s in (self.sp_min, self.sp_max):
            s.setRange(-1e12, 1e12)
            s.setDecimals(3)
            s.setKeyboardTracking(False)
            s.valueChanged.connect(self._window_from_spins)
        f.addRow("Minimum", self.sp_min)
        f.addRow("Maximum", self.sp_max)
        self.lab_wl = QtWidgets.QLabel("")
        f.addRow("Level / Window", self.lab_wl)
        hb = QtWidgets.QHBoxLayout()
        b_auto = QtWidgets.QPushButton("Auto")
        b_auto.setToolTip("0.5-99.5th percentile of the images shown (same rule as ITK-SNAP Auto)")
        b_auto.clicked.connect(self.auto_contrast)
        b_reset = QtWidgets.QPushButton("Full range")
        b_reset.clicked.connect(self.reset_contrast)
        hb.addWidget(b_auto)
        hb.addWidget(b_reset)
        self.ck_inv2d = QtWidgets.QCheckBox("Invert")
        self.ck_inv2d.setToolTip("invert the grey scale of the 2D views (dark becomes white)")
        self.ck_inv2d.toggled.connect(lambda _: self.apply_lut2d())
        hb.addWidget(self.ck_inv2d)
        f.addRow(hb)
        self.cb_cmap2d = QtWidgets.QComboBox()
        self._fill_cmaps(self.cb_cmap2d)
        self.cb_cmap2d.currentTextChanged.connect(lambda _: self.apply_lut2d())
        f.addRow("Colour map", self.cb_cmap2d)
        f.addRow(QtWidgets.QLabel("<small>Right-drag (or Ctrl+drag) in a view: left/right = window, up/down = level.<br>"
                                     "Shift+drag or middle-drag: pan.  Ctrl+wheel: zoom</small>"))
        v.addWidget(g)

        # projection
        g = QtWidgets.QGroupBox("Intensity projection (2D views)")
        f = QtWidgets.QFormLayout(g)
        self.cb_proj = QtWidgets.QComboBox()
        self.cb_proj.addItems(PROJ_MODES)
        self.cb_proj.currentTextChanged.connect(lambda _: self.update_views())
        self.sp_thick = QtWidgets.QDoubleSpinBox()
        self.sp_thick.setRange(0.0, 200.0)
        self.sp_thick.setSingleStep(0.5)
        self.sp_thick.setValue(3.0)
        self.sp_thick.setSuffix(" mm")
        self.sp_thick.setKeyboardTracking(False)
        self.sp_thick.valueChanged.connect(lambda _: self.update_views())
        f.addRow("Mode", self.cb_proj)
        f.addRow("Slab thickness", self.sp_thick)
        self.lab_slab = QtWidgets.QLabel("")
        self.lab_slab.setWordWrap(True)
        self.lab_slab.setVisible(False)
        f.addRow(self.lab_slab)
        v.addWidget(g)

        # mask
        g = QtWidgets.QGroupBox("Mask")
        f = QtWidgets.QFormLayout(g)
        hb = QtWidgets.QHBoxLayout()
        b_mask = QtWidgets.QPushButton("Load mask...")
        b_mask.clicked.connect(lambda: self.open_mask())
        b_clear = QtWidgets.QPushButton("Clear")
        b_clear.clicked.connect(self.clear_mask)
        hb.addWidget(b_mask, 1)
        hb.addWidget(b_clear)
        f.addRow(hb)
        self.lab_mask = QtWidgets.QLabel("<small>no mask</small>")
        self.lab_mask.setWordWrap(True)
        f.addRow(self.lab_mask)
        self.cb_mask2d = QtWidgets.QComboBox()
        self.cb_mask2d.addItems(MASK2D_MODES)
        self.cb_mask2d.setToolTip("Outline: mask border.  Tint: coloured mask.  Hide outside: black outside the mask")
        self.cb_mask2d.currentTextChanged.connect(lambda _: self.update_views())
        f.addRow("2D views", self.cb_mask2d)
        self.cb_mask3d = QtWidgets.QComboBox()
        for t, val in [("whole mask", 0), ("right hemisphere (label 1)", 1), ("left hemisphere (label 2)", 2),
                       ("off (no mask)", -1)]:
            self.cb_mask3d.addItem(t, val)
        self.cb_mask3d.setToolTip("Part of the mask used for the 3D render (and shown in the 2D views). "
                                  "One hemisphere gives clean lateral/medial views like Fig. 5")
        self.cb_mask3d.currentIndexChanged.connect(lambda _: self.update_views())
        f.addRow("3D render", self.cb_mask3d)
        self.sp_erode = QtWidgets.QSpinBox()
        self.sp_erode.setRange(0, 20)
        self.sp_erode.setValue(3)
        self.sp_erode.setSuffix(" vox")
        self.sp_erode.setToolTip("3D render (all modes): shrink the mask by this many voxels first, to drop "
                                 "the bright dura / CSF rim at the mask edge. Fig. 5: 3 voxels (0.5 mm at "
                                 "0.175 mm). 0 = mask as is")
        # redraw the dotted eroded-mask line only once the value has settled (not on every arrow click)
        self.sp_erode.setKeyboardTracking(False)
        self._erode_timer = QtCore.QTimer(self)
        self._erode_timer.setSingleShot(True)
        self._erode_timer.setInterval(500)
        self._erode_timer.timeout.connect(self.update_views)
        self.sp_erode.valueChanged.connect(lambda _: self._erode_timer.start())
        f.addRow("Erode (3D)", self.sp_erode)
        self.lab_erode = QtWidgets.QLabel()                # legend for the 2D mask lines
        self.lab_erode.setWordWrap(True)
        self.lab_erode.setVisible(False)
        f.addRow(self.lab_erode)
        v.addWidget(g)

        # 3D
        g = QtWidgets.QGroupBox("3D render")
        f = QtWidgets.QFormLayout(g)
        self.cb_mode = QtWidgets.QComboBox()
        self.cb_mode.addItems(["Volume", "Surface", EXACT])
        self.cb_mode.setToolTip("Volume: ray casting of the image (rotate with the mouse).  Surface: mesh of the "
                                "mask, coloured with the image.  mesoVein (exact): the Gulban et al. Fig. 5 render - "
                                "full resolution, scanner orientation, views L/R/A/P/S/I only")
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(self.cb_mode, 1)
        b_opt = QtWidgets.QPushButton("Options...")
        b_opt.clicked.connect(lambda: (self.opts3d.show(), self.opts3d.raise_()))
        hb.addWidget(b_opt)
        f.addRow("Mode", hb)
        self.cb_blend = QtWidgets.QComboBox()
        self.cb_blend.addItems(["Composite", "MaxIP", "MinIP"])
        self.ck_recip = QtWidgets.QCheckBox("Invert: 1/I (dark veins become bright)")
        self.ck_recip.setToolTip("render the reciprocal 1/I, as in Gulban et al. Fig. 5 (1/T2*-w): dark veins bright, "
                                 "CSF dark. Downsampling keeps thin dark veins (block minimum before 1/I).")
        self.cb_res = QtWidgets.QComboBox()
        for t, val in [("256 voxels", 256), ("384 voxels", 384), ("512 voxels", 512), ("768 voxels", 768), ("full", 0)]:
            self.cb_res.addItem(t, val)
        self.cb_res.setCurrentIndex(1)
        self.sp_plo = QtWidgets.QDoubleSpinBox()
        self.sp_plo.setRange(0, 100)
        self.sp_plo.setValue(1.0)
        self.sp_phi = QtWidgets.QDoubleSpinBox()
        self.sp_phi.setRange(0, 100)
        self.sp_phi.setValue(99.0)
        self.sp_alpha = QtWidgets.QDoubleSpinBox()
        self.sp_alpha.setRange(0.001, 1.0)
        self.sp_alpha.setDecimals(3)
        self.sp_alpha.setSingleStep(0.05)
        self.sp_alpha.setValue(0.3)
        self.sp_gamma = QtWidgets.QDoubleSpinBox()
        self.sp_gamma.setRange(0.1, 8)
        self.sp_gamma.setValue(2.0)
        f.addRow("Blending", self.cb_blend)
        f.addRow(self.ck_recip)
        self.cb_cmap3d = QtWidgets.QComboBox()
        self._fill_cmaps(self.cb_cmap3d)
        f.addRow("Colour map", self.cb_cmap3d)
        f.addRow("Resolution (max)", self.cb_res)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(self.sp_plo)
        hb.addWidget(QtWidgets.QLabel("-"))
        hb.addWidget(self.sp_phi)
        f.addRow("Range (percentile)", hb)
        f.addRow("Opacity / voxel", self.sp_alpha)
        f.addRow("Opacity curve (gamma)", self.sp_gamma)
        self.sp_hide = QtWidgets.QSpinBox()
        self.sp_hide.setRange(0, 95)
        self.sp_hide.setSingleStep(5)
        self.sp_hide.setValue(0)
        self.sp_hide.setSuffix(" % of colour map")
        self.sp_hide.setToolTip("Fully transparent below this fraction of the colour map; the opacity curve starts "
                                "from 0 there. E.g. 50 with 1/I: tissue disappears, the (bright) pial and "
                                "intracortical veins stay. MinIP: hides the brightest part instead. 0 = off")
        f.addRow("Transparent below", self.sp_hide)
        self.sp_lut = QtWidgets.QSpinBox()
        self.sp_lut.setRange(20, 255)
        self.sp_lut.setValue(225)
        self.sp_lut.setToolTip("grey-scale maximum (values above are white); lower = brighter")
        f.addRow("Brightness (LUT max)", self.sp_lut)
        b_fig5 = QtWidgets.QPushButton("mesoVein preset")
        b_fig5.setToolTip("Gulban et al. 2026 Fig. 5 render: mesoVein (exact) mode, 1/I, range 1-99, "
                          "opacity 0.02, gamma 2, LUT max 225, right hemisphere of the mask; renders the view "
                          "from the right (lateral). Then press L/R/A/P/S/I for other views")
        b_fig5.clicked.connect(self.fig5_preset)
        b_render = QtWidgets.QPushButton("Render")
        b_render.setObjectName("primary")
        b_render.clicked.connect(lambda: self.render3d())
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(b_fig5)
        hb.addWidget(b_render, 1)
        f.addRow(hb)
        hb = QtWidgets.QHBoxLayout()
        for k in "LRAPSI":
            b = QtWidgets.QPushButton(k)
            b.setFixedWidth(28)
            b.setToolTip({"L": "from left", "R": "from right", "A": "from anterior", "P": "from posterior",
                          "S": "from superior", "I": "from inferior"}[k])
            b.clicked.connect(lambda _=False, kk=k: self.view3d(kk))
            hb.addWidget(b)
        f.addRow("View", hb)
        b_solo = QtWidgets.QPushButton("3D only (1x1)  /  2x2")
        b_solo.clicked.connect(lambda: self.toggle_solo("3d"))
        f.addRow(b_solo)
        b_shot = QtWidgets.QPushButton("Save 3D screenshot...")
        b_shot.clicked.connect(self.save_shot)
        f.addRow(b_shot)
        v.addWidget(g)
        v.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(w)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)   # no stray bar at the bottom
        scroll.setMinimumWidth(300)
        dock.setWidget(scroll)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

    def _build_menu(self):
        self.brand = QtWidgets.QLabel("mesoViewer  ", self.menuBar())
        self.brand.setStyleSheet(f"font-weight:bold; font-size:14px; color:{SUNSET['coral']}; background:transparent")
        self.brand.setContentsMargins(0, 2, 10, 2)
        self.brand.adjustSize()
        self.brand.setMinimumWidth(self.brand.sizeHint().width())
        self.menuBar().setCornerWidget(self.brand, Qt.TopRightCorner)
        m = self.menuBar().addMenu("&File")
        a = m.addAction("&Open image...")
        a.setShortcut("Ctrl+O")
        a.triggered.connect(self.open_dialog)
        a = m.addAction("Load &mask...")
        a.triggered.connect(self.open_mask)
        a = m.addAction("Save &view as PNG...")
        a.triggered.connect(self.save_view)
        m.addSeparator()
        a = m.addAction("&Quit")
        a.setShortcut("Ctrl+Q")
        a.triggered.connect(self.close)
        m = self.menuBar().addMenu("&View")
        a = m.addAction("Zoom to fit")
        a.setShortcut("Ctrl+F")
        a.triggered.connect(lambda: [vw.vb.autoRange(padding=0.02) for vw in self.views.values()])
        a = m.addAction("Auto contrast")
        a.setShortcut("Ctrl+A")
        a.triggered.connect(self.auto_contrast)
        m.addSeparator()
        for key, txt, sc in [(None, "Layout 2x2", "Ctrl+0"), ("axial", "Axial only (1x1)", "Ctrl+1"),
                             ("sagittal", "Sagittal only (1x1)", "Ctrl+2"), ("coronal", "Coronal only (1x1)", "Ctrl+3"),
                             ("3d", "3D only (1x1)", "Ctrl+4")]:
            a = m.addAction(txt)
            a.setShortcut(sc)
            a.triggered.connect(lambda _=False, k=key: self.set_layout(k))
        m.addSeparator()
        a = m.addAction("3D rendering options...")
        a.triggered.connect(lambda: (self.opts3d.show(), self.opts3d.raise_()))

    # ------------------------------------------------------------------ loading
    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        paths = [u.toLocalFile() for u in ev.mimeData().urls()]
        if paths:
            self.load(paths[0])

    def open_dialog(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open image", "", "NIfTI (*.nii *.nii.gz);;All files (*)")
        if p:
            self.load(p)

    def load(self, path, then=None):
        self.status.showMessage(f"Loading {os.path.basename(path)} ...")
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        self._loader = Loader(path)
        self._loader.done.connect(lambda vol: self._loaded(vol, then))
        self._loader.failed.connect(self._load_failed)
        self._loader.start()

    def _load_failed(self, msg):
        QtWidgets.QApplication.restoreOverrideCursor()
        QtWidgets.QMessageBox.critical(self, "mesoViewer", f"Could not load the image:\n{msg}")
        self.status.showMessage("Load failed")

    def _loaded(self, vol, then=None):
        QtWidgets.QApplication.restoreOverrideCursor()
        self.vol = vol
        self.mask = None
        self.lab_mask.setText("<small>no mask</small>")
        self.cursor = vol.shape // 2
        self.window = vol.auto_window()
        self.setWindowTitle(f"mesoViewer - {vol.name}")
        for vw in self.views.values():
            vw.shape = None
        self._sync_spins()
        sh, sp = vol.shape, vol.spacing
        fov = sh * sp
        g = self.views["axial"].geom
        g.setText(f"matrix  {sh[0]} \u00d7 {sh[1]} \u00d7 {sh[2]}\n"
                  f"voxel   {sp[0]:.3f} \u00d7 {sp[1]:.3f} \u00d7 {sp[2]:.3f} mm\n"
                  f"FOV     {fov[0]:.1f} \u00d7 {fov[1]:.1f} \u00d7 {fov[2]:.1f} mm")
        g.adjustSize()
        self.update_views()
        self.status.showMessage(
            f"{vol.name}: {vol.shape[0]}x{vol.shape[1]}x{vol.shape[2]} voxels, "
            f"{vol.spacing[0]:.3f}x{vol.spacing[1]:.3f}x{vol.spacing[2]:.3f} mm", 8000)
        if then:
            then()

    def open_mask(self, path=None):
        if self.vol is None:
            return
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open mask", os.path.dirname(self.vol.path),
                                                            "NIfTI (*.nii *.nii.gz)")
        if not path:
            return
        try:
            QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
            img = nb.load(path)
            if tuple(img.shape[:3]) != tuple(self.vol.shape):
                raise ValueError(f"mask {img.shape[:3]} does not match the image {tuple(self.vol.shape)}")
            try:                                        # fast loader (rapidgzip / ISA-L): ~10x nibabel
                if not isinstance(img, (nb.Nifti1Image, nb.Nifti2Image)) or img.header.get_data_dtype().fields:
                    raise NotImplementedError
                integer = (img.get_data_dtype().kind in "iub" and img.dataobj.slope in (None, 1.0)
                           and img.dataobj.inter in (None, 0.0))
                m = load_canonical(img, path, dtype=np.int16 if integer else np.float32)
            except Exception:  # noqa: BLE001
                m = np.asarray(nb.as_closest_canonical(img).dataobj)
                if m.ndim > 3:
                    m = m[..., 0]
            self.mask = np.ascontiguousarray(m if m.dtype == np.int16 else np.round(m).astype(np.int16))
            self.lab_mask.setText(f"<small>{os.path.basename(path)}</small>")
            if self.cb_mask3d.currentData() == -1:
                self.cb_mask3d.setCurrentIndex(0)
            if self.cb_mask2d.currentText() == "Off":
                self.cb_mask2d.setCurrentText("Outline")
            self.update_views()
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "mesoViewer", f"Could not load the mask:\n{e}")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def clear_mask(self):
        self.mask = None
        self.lab_mask.setText("<small>no mask</small>")
        self.update_views()

    def label_value(self):
        """mask label in use: 0 = every non-zero voxel (only --label on the command line changes it)"""
        return max(int(self.cb_mask3d.currentData()), 0)

    def mask_overlay(self, name):
        """RGBA overlay of the mask on the current slice of a view (None = nothing to draw)."""
        from scipy import ndimage as ndi
        mode = self.cb_mask2d.currentText()
        if self.mask is None or mode == "Off":
            return None
        n = VIEWS[name][0]
        sl = [slice(None)] * 3
        sl[n] = int(self.cursor[n])
        m = self.mask[tuple(sl)].T[::-1, ::-1]
        lv = self.label_value()
        sel = (m == lv) if lv else (m != 0)
        out = np.zeros(m.shape + (4,), np.uint8)
        if mode == "Hide outside":
            out[~sel] = (0, 0, 0, 255)
            return out
        if mode == "Outline":
            # border of each label region (so the line between two labels is drawn too)
            edge = np.zeros_like(sel)
            for k in (np.unique(m[sel]) if not lv else [lv]):
                r = m == k
                edge |= r & ~ndi.binary_erosion(r)
            sel = edge
            alpha = 255
        else:
            alpha = 90
        pal = [(255, 117, 130), (110, 170, 230), (255, 210, 74), (130, 220, 150), (200, 140, 230)]
        for k in np.unique(m[sel]):
            if k:
                out[sel & (m == k)] = (*pal[(int(k) - 1) % len(pal)], alpha)
        return out

    def eroded_lines(self, name):
        """Border of the 3D-eroded mask (as used by the 3D render) on the current slice of a view.

        3D erosion by e voxels (6-connected, iterated) = all voxels within city-block distance e are
        inside, so its slice is the AND over neighbouring slices z+d (|d| <= e) of each slice eroded
        in 2D by e - |d|: exact, and needs only 2e+1 slices instead of the whole volume."""
        from scipy import ndimage as ndi
        import contourpy
        e = self.sp_erode.value()
        if self.mask is None or e == 0 or self.cb_mask2d.currentText() not in ("Outline", "Tint"):
            return None
        n = VIEWS[name][0]
        k, nz, lv = int(self.cursor[n]), self.mask.shape[n], self.label_value()
        key = (id(self.mask), k, e, lv)
        cache = self.__dict__.setdefault("_ero_cache", {})
        if cache.get(name, (None,))[0] == key:            # unchanged slice (e.g. scrolling another view)
            return cache[name][1]
        lines = self._eroded_lines(n, k, e, lv)
        cache[name] = (key, lines)
        return lines

    def _eroded_lines(self, n, k, e, lv):
        from scipy import ndimage as ndi
        import contourpy
        nz = self.mask.shape[n]
        if not (0 <= k - e and k + e < nz):               # outside the volume counts as outside the mask
            return []
        # work in the file's own slice orientation, cropped to the mask on the centre slice
        c = np.moveaxis(self.mask, n, 0)[k]
        c = (c == lv) if lv else (c != 0)
        rows, cols = np.flatnonzero(c.any(1)), np.flatnonzero(c.any(0))
        if not len(rows):
            return []
        a0, a1, b0, b1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        slab = np.moveaxis(self.mask, n, 0)[k - e:k + e + 1, a0:a1, b0:b1]
        sel = np.ones((a1 - a0, b1 - b0), bool)
        for d in sorted(range(-e, e + 1), key=abs):       # centre slice first (most likely to empty it)
            r = (slab[d + e] == lv) if lv else (slab[d + e] != 0)
            j = e - abs(d)
            if j:                                         # 2D erosion by j (4-connected) = city-block distance > j
                r = ndi.distance_transform_cdt(np.pad(r, 1), metric="taxicab")[1:-1, 1:-1] > j
            sel &= r
            if not sel.any():
                return []
        # contour (x = column b, y = row a) -> displayed image (transposed and flipped both ways)
        A, B = c.shape
        out = []
        for ln in contourpy.contour_generator(z=sel.astype(np.float32)).lines(0.5):
            a, b = ln[:, 1] + a0, ln[:, 0] + b0
            out.append(np.column_stack([A - 1 - a, B - 1 - b]))
        return out

    def eroded_colour(self):
        """colour of the dotted eroded-mask line: the label's colour, amber for the whole mask"""
        lv = self.label_value()
        pal = [(255, 117, 130), (110, 170, 230), (255, 210, 74), (130, 220, 150), (200, 140, 230)]
        return pal[(lv - 1) % len(pal)] if lv else (255, 190, 40)

    def update_erode_legend(self):
        e = self.sp_erode.value()
        show = self.mask is not None and e > 0 and self.cb_mask2d.currentText() in ("Outline", "Tint")
        self.lab_erode.setVisible(show)
        if show:
            col = "#%02x%02x%02x" % self.eroded_colour()
            mm = e * float(self.vol.spacing.min()) if self.vol is not None else 0
            self.lab_erode.setText(f"<small><span style='color:{col}; font-weight:bold'>&middot;&middot;&middot;&middot;&middot;&middot;</span>"
                                   f"&nbsp; dotted line in 2D: mask eroded by {e} vox ({mm:.2f} mm), "
                                   f"as used for the 3D render</small>")

    # ------------------------------------------------------------------ display
    def update_views(self, fit=False):
        if self.vol is None:
            return
        self.update_erode_legend()
        mode, mm = self.cb_proj.currentText(), self.sp_thick.value()
        sp = self.vol.spacing
        for name, vw in self.views.items():
            n, h, v = VIEWS[name]
            arr = self.vol.plane(name, self.cursor[n], mode, mm)
            vw.set_image(arr, (sp[h], sp[v]), self.window, fit)
            vw.set_overlay(self.mask_overlay(name))
            vw.set_eroded(self.eroded_lines(name), self.eroded_colour())
            vw.set_cross(self.vol.shape[h] - 1 - self.cursor[h], self.vol.shape[v] - 1 - self.cursor[v])
            txt = f"{name} {self.cursor[n] + 1}/{self.vol.shape[n]}"
            if mode != "Slice":
                ns = self.vol.slab_slices(name, mm)
                txt += f"   {mode} {ns} sl = {ns * sp[n]:.2f} mm"
            vw.info.setText(txt)
            vw.info.adjustSize()
        if mode != "Slice":
            self.lab_slab.setText("<small>" + ", ".join(
                f"{k}: {self.vol.slab_slices(k, mm)} slices" for k in VIEWS) + "</small>")
        else:
            self.lab_slab.setText("")
        self.lab_slab.setVisible(mode != "Slice")
        self._status_cursor()

    def _status_cursor(self):
        c = self.cursor
        val = self.vol.data[tuple(c)]
        fi = (self.vol.to_file @ np.r_[c, 1])[:3]
        w = (self.vol.affine @ np.r_[c, 1])[:3]
        self.status.showMessage(
            f"voxel (file) [{fi[0]:.0f}, {fi[1]:.0f}, {fi[2]:.0f}]   world (RAS mm) "
            f"[{w[0]:.2f}, {w[1]:.2f}, {w[2]:.2f}]   value {val:.4g}")

    def pick(self, view, r, c):
        n, h, v = VIEWS[view]
        cur = self.cursor.copy()
        cur[h] = self.vol.shape[h] - 1 - c
        cur[v] = self.vol.shape[v] - 1 - r
        self.cursor = cur
        self.update_views()

    def step(self, view, d):
        if self.vol is None:
            return
        n = VIEWS[view][0]
        self.cursor[n] = int(np.clip(self.cursor[n] + d, 0, self.vol.shape[n] - 1))
        self.update_views()

    # ------------------------------------------------------------------ contrast
    def set_window(self, lo, hi):
        if hi <= lo:
            hi = lo + 1e-6
        self.window = (float(lo), float(hi))
        for vw in self.views.values():
            vw.img.setLevels(self.window)
        self._sync_spins()

    def apply_lut2d(self):
        t = cmap_table(self.cb_cmap2d.currentText(), self.ck_inv2d.isChecked())
        lut = np.ascontiguousarray(np.round(t * 255).astype(np.uint8))
        for vw in self.views.values():
            vw.img.setLookupTable(lut)

    @staticmethod
    def _fill_cmaps(cb):
        for name, t in COLORMAPS.items():
            img = QtGui.QImage(np.ascontiguousarray(np.repeat((t[None, ::4] * 255).astype(np.uint8), 12, 0)).data,
                               64, 12, 64 * 3, QtGui.QImage.Format_RGB888).copy()
            cb.addItem(QtGui.QIcon(QtGui.QPixmap.fromImage(img)), name)
        cb.setIconSize(QtCore.QSize(64, 12))
        cb.setMaxVisibleItems(30)

    def _sync_spins(self):
        lo, hi = self.window
        for s, val in ((self.sp_min, lo), (self.sp_max, hi)):
            s.blockSignals(True)
            s.setValue(val)
            s.blockSignals(False)
        step = max((hi - lo) / 100, 1e-6)
        self.sp_min.setSingleStep(step)
        self.sp_max.setSingleStep(step)
        self.lab_wl.setText(f"{(lo + hi) / 2:.4g} / {hi - lo:.4g}")

    def _window_from_spins(self):
        self.set_window(self.sp_min.value(), self.sp_max.value())

    def drag_window(self, dx, dy):
        lo, hi = self.window
        w, lev = hi - lo, (hi + lo) / 2
        w = max(w * np.exp(dx * 0.01), 1e-6)
        lev = lev + dy * w * 0.004
        self.set_window(lev - w / 2, lev + w / 2)

    def auto_contrast(self):
        if self.vol is None:
            return
        vals = np.concatenate([vw.img.image.ravel() for vw in self.views.values() if vw.img.image is not None])
        if vals.size > 3e6:
            vals = vals[:: int(vals.size // 3e6) + 1]
        self.set_window(*self.vol.auto_window(vals))

    def reset_contrast(self):
        if self.vol is not None:
            self.set_window(self.vol.vmin, self.vol.vmax)

    # ------------------------------------------------------------------ 3D
    def view3d(self, key):
        if self.cb_mode.currentText() == EXACT:
            self.render3d(view=key)
        else:
            self.r3d.view(key)

    def render3d(self, reset=False, view=None):
        if self.vol is None:
            return
        opts = dict(blend=self.cb_blend.currentText(), recip=self.ck_recip.isChecked(), 
                    cmap=self.cb_cmap3d.currentText(),
                    res=self.cb_res.currentData(), plo=self.sp_plo.value(), phi=self.sp_phi.value(),
                    alpha=self.sp_alpha.value(), gamma=self.sp_gamma.value(), lutmax=self.sp_lut.value(),
                    hide=self.sp_hide.value() / 100.0,
                    use_mask=self.cb_mask3d.currentData() >= 0, label=self.label_value(),
                    erode=self.sp_erode.value(), reset=reset, mode=self.cb_mode.currentText())
        opts.update(self.opts3d.values())
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if opts["mode"] == EXACT:
                self.r3d.render_exact(self.vol, self.mask, opts, view)
            else:
                self.r3d.render(self.vol, self.mask, opts)
        except MemoryError:
            QtWidgets.QMessageBox.critical(self, "mesoViewer", "Not enough memory for this 3D render.")
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "mesoViewer", f"3D render failed:\n{e}")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def fig5_preset(self):
        """Gulban et al. 2026 Fig. 5: emission-absorption render of 1/T2*-w inside the brain mask."""
        if self.vol is None:
            QtWidgets.QMessageBox.information(self, "mesoVein preset", "Open an image first (File > Open).")
            return
        if self.mask is None:
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle("mesoVein preset")
            box.setIcon(QtWidgets.QMessageBox.Question)
            box.setText("No mask loaded.")
            box.setInformativeText("The mesoVein render needs a brain (cerebrum) mask: without it the skull, "
                                   "dura and sinuses hide the pial veins.\n\nLoad a mask now?")
            b_load = box.addButton("Load mask...", QtWidgets.QMessageBox.AcceptRole)
            b_go = box.addButton("Render without mask", QtWidgets.QMessageBox.DestructiveRole)
            box.addButton(QtWidgets.QMessageBox.Cancel)
            box.setDefaultButton(b_load)
            box.exec()
            if box.clickedButton() == b_load:
                self.open_mask()
                if self.mask is None:
                    return
            elif box.clickedButton() != b_go:
                return
        self.cb_mode.setCurrentText(EXACT)
        self.cb_blend.setCurrentText("Composite")
        self.ck_recip.setChecked(True)
        self.cb_cmap3d.setCurrentText("Grayscale")
        self.cb_res.setCurrentIndex(max(self.cb_res.findData(512), 0))
        self.sp_plo.setValue(1.0)
        self.sp_phi.setValue(99.0)
        self.sp_alpha.setValue(0.3)                         # as run for Fig. 5 (with the mask eroded 0.5 mm)
        self.sp_erode.setValue(3)
        self.sp_gamma.setValue(2.0)
        self.sp_hide.setValue(0)
        self.sp_lut.setValue(225)
        if self.mask is not None:
            labels = set(np.unique(self.mask[::8, ::8, ::8]).tolist())
            want = 1 if {1, 2} <= labels else 0                # hemisphere mask: right hemisphere, as Fig. 5
            self.cb_mask3d.setCurrentIndex(max(self.cb_mask3d.findData(want), 0))
        else:
            self.cb_mask3d.setCurrentIndex(self.cb_mask3d.findData(-1))
        self.render3d(view="R")

    def save_shot(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save 3D screenshot", "render3d.png", "PNG (*.png)")
        if p:
            self.r3d.screenshot(p)

    def save_view(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save window", "mesoviewer.png", "PNG (*.png)")
        if p:
            self.grab().save(p)


# ======================================================================= main
def main():
    ap = argparse.ArgumentParser(description="mesoViewer")
    ap.add_argument("image", nargs="?")
    ap.add_argument("--mask")
    ap.add_argument("--label", type=int, default=0)
    ap.add_argument("--proj", choices=PROJ_MODES, default=None)
    ap.add_argument("--thick", type=float, default=None)
    ap.add_argument("--render", action="store_true", help="render 3D after loading")
    ap.add_argument("--cmap", default=None, help="colour map for the 2D views (e.g. Hot, batlow)")
    ap.add_argument("--cmap3d", default=None, help="colour map for the 3D render")
    ap.add_argument("--invert", "--recip", dest="invert", action="store_true",
                    help="invert: 2D grey scale flipped, 3D rendered as 1/I")
    ap.add_argument("--view3d", choices=list("LRAPSI"), default="L", help="3D view direction")
    ap.add_argument("--res3d", type=int, default=None, help="3D resolution (max voxels, 0 = full)")
    ap.add_argument("--cursor", type=int, nargs=3, metavar=("I", "J", "K"), help="cursor in file voxel indices")
    ap.add_argument("--mode3d", choices=["Volume", "Surface", EXACT], default="Volume", help="3D render mode")
    ap.add_argument("--depth", type=float, default=None, help="surface mode: sample depth inside, mm")
    ap.add_argument("--dout", type=float, default=None, help="surface mode: sample distance outside, mm")
    ap.add_argument("--layout", choices=["2x2", "axial", "sagittal", "coronal", "3d"], default="2x2")
    ap.add_argument("--snapshot", help="(testing) save the window as PNG after loading and quit")
    a = ap.parse_args()

    if sys.platform == "win32":   # own taskbar entry/name instead of "Python"
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("mesoViewer")
        except Exception:  # noqa: BLE001
            pass
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("mesoViewer")
    icon = QtGui.QIcon()
    icon_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons")
    for fn in ("mesoViewer.ico", "mesoViewer_256.png", "mesoViewer_512.png"):
        if os.path.exists(os.path.join(icon_dir, fn)):
            icon.addFile(os.path.join(icon_dir, fn))
    if icon.isNull():   # fallback: "mV" in the palette colours
        pm = QtGui.QPixmap(64, 64)
        pm.fill(QtGui.QColor(SUNSET["bg"]))
        pt = QtGui.QPainter(pm)
        pt.setPen(QtGui.QColor(SUNSET["coral"]))
        pt.setFont(QtGui.QFont("Segoe UI", 26, QtGui.QFont.Bold))
        pt.drawText(pm.rect(), Qt.AlignCenter, "mV")
        pt.end()
        icon = QtGui.QIcon(pm)
    app.setWindowIcon(icon)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE + arrow_style())
    win = MainWindow()
    scr = app.primaryScreen().availableGeometry()      # start maximized on the main display
    win.move(scr.center() - win.rect().center())
    win.showMaximized()

    def after_load():
        if a.proj:
            win.cb_proj.setCurrentText(a.proj)
        if a.thick is not None:
            win.sp_thick.setValue(a.thick)
        if a.cursor:
            inv = np.linalg.inv(win.vol.to_file)
            c = np.round((inv @ np.r_[a.cursor, 1])[:3]).astype(int)
            win.cursor = np.clip(c, 0, win.vol.shape - 1)
        if a.mask:
            win.open_mask(a.mask)
            win.cb_mask3d.setCurrentIndex(max(win.cb_mask3d.findData(a.label), 0))
            win.update_views()
        win.ck_recip.setChecked(a.invert)
        win.ck_inv2d.setChecked(a.invert)
        if a.cmap:
            win.cb_cmap2d.setCurrentText(a.cmap)
        if a.cmap3d:
            win.cb_cmap3d.setCurrentText(a.cmap3d)
        win.update_views()
        win.auto_contrast()
        if a.res3d is not None:
            i = win.cb_res.findData(a.res3d)
            if i >= 0:
                win.cb_res.setCurrentIndex(i)
        win.cb_mode.setCurrentText(a.mode3d)
        if a.depth is not None:
            win.opts3d.sp_depth.setValue(a.depth)
        if a.dout is not None:
            win.opts3d.sp_dout.setValue(a.dout)
        win.set_layout(None if a.layout == "2x2" else a.layout)
        if a.render or a.snapshot:
            win.render3d(reset=True)
            win.r3d.view(a.view3d)
        if a.snapshot:
            def shoot():
                win.grab().save(a.snapshot)
                win.r3d.screenshot(os.path.splitext(a.snapshot)[0] + "_3d.png")
                app.quit()
            QtCore.QTimer.singleShot(1500, shoot)

    if a.image:
        QtCore.QTimer.singleShot(0, lambda: win.load(a.image, then=after_load))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
