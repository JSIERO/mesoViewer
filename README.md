# mesoViewer

A lightweight viewer for high-resolution (mesoscopic) MRI NIfTI data, in the style of ITK-SNAP:
three orthogonal views, thick-slab MinIP/MaxIP/Mean projections, mouse window/level, and a 3D volume renderer.

![mesoViewer: 3 mm minimum-intensity projections of a 0.175 mm T2*-weighted scan with the brain mask outline, and the mesoVein 3D render of the right hemisphere](docs/screenshot.png)

## Install (once)

Double-click `install_mesoViewer.bat`. It creates a Python environment in `%USERPROFILE%\mesoViewer-env`
and installs the packages from `requirements.txt` (numpy, scipy, nibabel, rapidgzip and isal (fast .nii.gz decompression), PySide6, pyqtgraph, vtk, pyvista, pyvistaqt).
You need Python 3.10 or newer on the PATH.

It also puts a **mesoViewer** shortcut with the mesoViewer icon on your desktop (also when the desktop is in OneDrive). If you move the mesoViewer folder later, run `make_shortcut.ps1` (right-click > Run with PowerShell) to update the shortcut.

## Start

- Double-click the desktop shortcut (or `mesoViewer.bat`), then File > Open (Ctrl+O), or drag a `.nii` / `.nii.gz` onto the window.
- Or drag a `.nii.gz` file onto the desktop shortcut or `mesoViewer.bat`.
- From a terminal:

```
%USERPROFILE%\mesoViewer-env\Scripts\python mesoviewer.py image.nii.gz [options]
```

| Option | Meaning |
|---|---|
| `--mask m.nii.gz --label N` | mask for the 2D overlay and 3D render (label N; 0 = any non-zero) |
| `--proj Slice\|MinIP\|MaxIP\|Mean` | 2D projection mode |
| `--thick MM` | projection thickness in mm (default 3) |
| `--render` | render 3D right after loading |
| `--invert` (or `--recip`) | invert: 2D grey scale flipped, 3D rendered as 1/I (veins bright) |
| `--cmap NAME`, `--cmap3d NAME` | colour map for the 2D views / the 3D render (e.g. Hot, batlow, "devon (ITK-SNAP)") |
| `--view3d L\|R\|A\|P\|S\|I` | 3D camera direction |
| `--res3d N` | 3D render resolution: largest matrix dimension, e.g. 384 or 512 (0 = full) |
| `--mode3d Volume\|Surface` | 3D render mode |
| `--layout 2x2\|axial\|sagittal\|coronal\|3d` | start layout (single view = 1x1) |
| `--dout MM --depth MM` | surface mode: sample distance outside / inside the surface |
| `--cursor I J K` | start cursor in file voxel indices |
| `--snapshot out.png` | save a screenshot of the window (and `out_3d.png`) and quit |

Loading a 2.3 GB volume (0.175 mm, 780x1000x740) takes about 20-40 s; the data are held in memory as float32.

## Look

Dark "Sunset" theme (#2B384E, #355C7D, #725A7A, #C56C86, #FF7582); colours are in `SUNSET` at the top of
`mesoviewer.py`. The image views stay black, orientation letters yellow.

## Layout

2x2 grid: axial | sagittal / coronal | 3D, with a control panel on the left.
Any view can be shown alone (1x1): the **1x1** button in its title bar (or double-click the title bar),
View menu, or Ctrl+1 axial, Ctrl+2 sagittal, Ctrl+3 coronal, Ctrl+4 3D, Ctrl+0 back to 2x2.
The 3D panel also has a "3D only (1x1) / 2x2" button.
Display is radiological (R on the left), as in ITK-SNAP; orientation letters are shown on each view.
The status bar shows the file voxel index, world (RAS) mm coordinate and the voxel value under the cursor.

## Mouse and keys (2D views)

| Action | Effect |
|---|---|
| Left click / drag | move the cursor (all views follow) |
| Right drag | window/level: horizontal = window width, vertical = level |
| Ctrl + left drag | window/level (same as right drag; handy on a touchpad) |
| Middle drag or Shift + left drag | pan |
| Wheel | next/previous slice |
| Ctrl + wheel | zoom |
| Double-click | zoom to fit |
| Up/Down, PgUp/PgDn | step 1 / 10 slices |
| Ctrl+A | auto contrast |
| Ctrl+F | zoom to fit |

Images are shown with nearest-neighbour pixels (sharp at high zoom).

## Contrast

**Colour map**: Grayscale, Jet, Hot, Cool, Viridis, Parula (approximation; parula is a MATLAB map), black to
red/green/blue, the ITK-SNAP presets devon/vik/viridis, and all 40 Scientific Colour Maps 8 (F. Crameri:
batlow, devon, vik, roma, ...). They are bundled in `colormaps/`; add more folders with `MESOVIEWER_CMAPS`
(256-row RGB .txt files or ITK-SNAP colour map .xml presets). **Auto** sets the window to the 0.5-99.5th percentile of the displayed images (the same rule as
ITK-SNAP's auto-adjust). **Full range** uses min-max. **Invert** flips the colour map (dark becomes white). Min/max can also be typed in.

## Projection (MinIP / MaxIP)

Choose Slice, MinIP, MaxIP or Mean and set the thickness in mm. The slab is centred on the cursor slice and applies
to all three views (number of slices = thickness / voxel size, rounded to an odd number). MinIP over 3 mm on the
echo-mean ME-3D-EPI reproduces the Fig. 3 style of Gulban et al.

## 3D render

Emission-absorption ray casting (VTK GPU/smart mapper, no shading), like the BrainVoyager renders in Fig. 5.

- **Blend**: composite (default), MaxIP, MinIP.
- **Invert: 1/I**: render the reciprocal 1/I, as in Fig. 5 (1/T2*-w): dark veins become bright, CSF dark.
  Downsampling keeps thin veins (block minimum before the reciprocal). (A linear inversion was tried and dropped:
  with matched brightness it gives the same picture as 1/I.)
- **Colour map**: colour map for the 3D render (default Grayscale).
- **Resolution**: the volume is block-reduced to this matrix size before rendering; 384-512 is interactive on most GPUs, `full` needs a lot of GPU memory.
- **Percentile range** (default 1-99, inside the mask): intensity scaling to 8 bit.
- **Opacity / gamma**: opacity = alpha * (v/LUTmax)^gamma per voxel step.
- **Transparent below** (0-95 % of the colour map): fully transparent under this point, the opacity curve starts from 0 there. With 1/I, 40-60 % removes the tissue and leaves the pial and intracortical veins (MinIP: hides the brightest part instead). 0 = off.
- **LUT max** (default 225): brightness; lower = brighter.
- **Mask** (own panel): load a mask (every non-zero voxel counts) and choose how it shows in the 2D views (Off / Outline / Tint / Hide outside); "3D: render inside mask only" applies it to the 3D render (the edge is smoothed to avoid voxel terraces). "Erode (3D)" shrinks the mask by N voxels before the 3D render (Volume, Surface and mesoVein; the 2D views show the shrunk border as a dotted line), to drop the bright dura / CSF rim at its edge (default 3 = 0.5 mm at 0.175 mm, as Fig. 5; 0 = mask as is). Only one region of a multi-label mask: `--label N`.
- Press **Render** after changing settings. L/R/A/P/S/I set the camera; the mouse rotates (left), pans (middle/Shift) and zooms (right/wheel).
- **Screenshot** saves the 3D view as PNG.

### Surface mode and the 3D Rendering options (ITK-SNAP style)

Mode **Surface** builds a mesh of the mask boundary (selected label), or an iso-surface of the image when no mask is
active, and colours it with the image. **Options...** (or View > 3D rendering options) opens a dialog like ITK-SNAP's:

- *Smoothing*: Gaussian image smoothing before the mesh (sigma in render voxels, default 0.8);
  Laplacian mesh smoothing (convergence, iterations 20, feature angle 45, relaxation 0.01, feature edge / boundary
  smoothing); and, for Volume mode, an optional image smoothing sigma (0 = off; ~0.5 reduces grain).
- *Decimation*: target reduction, maximum error, feature angle, preserve topology (off by default, because fewer
  vertices means less detail in the surface colouring).
- *Surface colour*: the image is projected along the surface normal from "Sample outside" to "Sample inside" (mm)
  with Min I (minIP, veins win), Mean or Max I; with 1/I on the result is shown as 1/I. Iso value when no mask is used.

Apply / OK re-render. A 512 surface of one hemisphere has about 0.5 M vertices.

**mesoVein preset** (button next to Render): one click sets mesoVein (exact), Composite, Invert 1/I, range 1-99, opacity 0.3, gamma 2, LUT max 225, full resolution, inside the mask (eroded by 3 voxels = 0.5 mm to drop the dura / CSF rim), and renders the lateral view (R) - the Gulban et al. Fig. 5 look. Load the brain mask first.

Tip: for leptomeningeal veins, use Invert: 1/I, composite, a hemisphere mask (e.g. `sub-XX_brain-mask_1R_2L.nii.gz` next to the images, label 1 = right, 2 = left), resolution 512.

## Environment variables

`MESOVIEWER_MAPPER=gpu|smart|fixed_point` chooses the VTK volume mapper (default `smart`); use `fixed_point` if the GPU render is black or crashes.

## Licence

MIT (see `LICENSE`). The colour maps in `colormaps/ScientificColourMaps8` are by Fabio Crameri
(Scientific colour maps, Zenodo, doi:10.5281/zenodo.1243862) under their own licence, included there.
