# ARPES Chip Flake Detection & CIF Export Pipeline

Automates finding candidate 2D-material flakes in chip microscope images and
exporting their geometry as CIF polygons, placed into a master chip template
for fabrication (electron-beam lithography).

**Paper**: O. Berman and I. Mangel, *FlakeForge: automated lithography-ready
device layout from optical images of exfoliated van der Waals flakes*,
arXiv:2611.29509 (2026) — https://arxiv.org/abs/2611.29509

**Materials** (trained model and a toy dataset of optical images for trying
the pipeline):
https://drive.google.com/drive/folders/1PFAKjvdyGy75H3g4cxbodw90LaiyOWCD?usp=drive_link

**Versions**: this is the `dev` branch, with features added after the paper
(a graphical interface, Josephson junction devices and more). The code used
in the paper is release
[v1.0](https://github.com/ARPESTechnion/chip_design/releases/tag/v1.0) on
`main`.

**License**: MIT (see [LICENSE](LICENSE)).

**Citation**: if you use this code in published work, please cite the
paper (GitHub's "Cite this repository" button gives this in BibTeX and APA,
from [CITATION.cff](CITATION.cff)):

> O. Berman and I. Mangel, *FlakeForge: automated lithography-ready device
> layout from optical images of exfoliated van der Waals flakes*,
> arXiv:2611.29509 (2026).

## Contents

- [What it produces](#what-it-produces)
- [Setup](#setup)
- [Using the GUI](#using-the-gui)
  - [Run](#run) · [Stage tabs](#stage-tabs) · [Flake detection](#flake-detection-tab) · [Grid preparation](#grid-preparation-tab) · [Contact placement](#contact-placement-tab) · [Results](#results) · [History](#history)
- [Configuration](#configuration)
  - [Top-level pipeline config](#configpipeline_configjson-top-level)
  - [`flake_detection`'s config](#flake_detections-config-eg-flake_detectionconfigorange_flakes_tunedjson)
  - [`grid_preperation`'s config](#grid_preperations-config-eg-grid_preperationconfigexample_configjson)
  - [`contact_placement`'s config](#contact_placements-config-eg-contact_placementconfigexample_configjson)
- [Running the full pipeline](#running-the-full-pipeline)
  - [Rerunning from a later stage](#rerunning-from-a-later-stage)
- [Running `flake_detection` alone](#running-flake_detection-alone)
  - [Interactive review](#interactive-review)
- [Running `grid_preperation` alone](#running-grid_preperation-alone)
  - [Interactive alignment](#interactive-alignment)
- [Running `contact_placement` alone](#running-contact_placement-alone)
- [`channels_model`](#channels_model)
- [Tests](#tests)
- [Repo layout](#repo-layout)

## What it produces

From optical images of a chip, the pipeline finds usable flakes, fits a device
to each one and routes its contacts to bond pads, writing a lithography-ready
layout. The images below are exported layouts, viewed in mask layout software.
Blue: etch mask; red: contacts (fine e-beam exposure); green: traces and bond
pads (coarse exposure); the flake shows through underneath.

<table>
  <tr>
    <td align="center"><img src="docs/images/hall_bar.png" height="300"><br><b>Hall bar</b>: two current and six voltage contacts, fitted to the flake</td>
    <td align="center"><img src="docs/images/lp_ring.png" height="300"><br><b>Little-Parks ring</b>: two current and two voltage contacts</td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/images/chip_layout.png" width="800"><br><b>Chip scale</b>: devices on different flakes, each routed to its own bond pads without collisions</td>
  </tr>
</table>

The pipeline has four parts, each independently runnable:

1. **`flake_detection`** — scans a folder of raw chip images and scores/flags
   the ones with candidate flakes worth reviewing.
2. **`grid_preperation`** — for each flagged image: reconstructs a cleaned-up
   image (via `channels_model`, see below), finds the two calibration
   crosshair markers, calibrates pixel↔micron, extracts polygons, and
   writes/places CIF files.
3. **`contact_placement`** — for the placed flakes: designs electrical
   contacts (Hall bar or Ring), their cutting mask, and the external bond
   pads with straight connecting arms, then splices them into the same chip
   CIF. By default flakes get contacts in one pass in score order; an
   optional search that maximises the number of contacted flakes is an
   advanced setting (see the `contact_placement` config below).
4. **`channels_model`** — a small trained model, used internally by
   `grid_preperation`, that imitates the manual "which color layers are real
   content" decision an expert used to make by hand. You don't
   normally interact with it directly — see the bottom of this README.

`all_code.py` runs all of this end to end. Each stage can also be run on its
own (e.g. to re-export CIFs without re-running detection). A desktop GUI
runs, configures and inspects the same pipeline (see
[Using the GUI](#using-the-gui)); everything still works headless without it.

## Setup

```
.\setup.ps1
```

**Python 3.13 (64-bit) is required.** The pinned packages leave no other
choice: `torch 2.6.0+cu124` and `matlabengine` for MATLAB R2026a support
Python up to 3.13, `numpy 2.5.1` needs 3.12 or newer. A venv built from any
other Python (e.g. a newer 3.14 that is first on PATH) fails to install.
`setup.ps1` takes care of this: it finds Python 3.13 (the `py` launcher,
PATH, or the default install folder), installs it with `winget` (per user,
no admin) if it is missing, and builds the venv from it; an existing venv
made with another Python version is rebuilt.

Creates `.\venv` (reused if it already exists) and installs everything from
the one `requirements.txt` — including the `torch`/`onnxruntime` ML stack
`channels_model` needs, which is required even if you only run
`grid_preperation`, not just `channels_model` training (see below).
`.\setup.ps1 -Force` deletes and recreates an existing venv.

Equivalent by hand (with Python 3.13 installed):

```
py -3.13 -m venv venv
venv\Scripts\activate                      # Windows
pip install -r requirements.txt
pip install "matlabengine==26.1.*"         # for MATLAB R2026a, see below
```

`requirements.txt` pins CUDA-specific `torch`/`torchvision` wheels via
`--extra-index-url` — edit that line first if you're not on CUDA 12.4, or
just accept CPU-only wheels.

`requirements.txt` also installs `PySide6`, which only the GUI uses. The
pipeline never imports it, so headless runs work without it.

**MATLAB**: `grid_preperation` calls MATLAB's real `rgb2ind` (via the
`matlabengine` package) to compute color clusters — a from-scratch Python
reimplementation wasn't reliable enough. You need a local MATLAB install
with the **Image Processing Toolbox**. Results are disk-cached per image, so
MATLAB is only actually invoked the first time a given image is processed.

`matlabengine` is version-locked 1:1 to a specific MATLAB release (e.g. a
local R2026a needs `matlabengine==26.1.*` -- PyPI has only the update
versions such as 26.1.12, so an exact `==26.1` finds nothing), so `requirements.txt`
deliberately does **not** pin it — `setup.ps1` detects your local MATLAB
release (scanning `Program Files\MATLAB\R*`) and installs the matching
`matlabengine` version itself. `setup.ps1` cannot install MATLAB itself (a
licensed product) or confirm the Image Processing Toolbox is actually
licensed (only that its files are present on disk); if it can't find a local
MATLAB, or the version it installs doesn't match, install it by hand:
`venv\Scripts\python.exe -m pip install "matlabengine==<version>.*"` — release
`R20YYa` → `YY.1`, `R20YYb` → `YY.2` (e.g. `R2026a` → `26.1.*`); or install
the engine MATLAB ships: `venv\Scripts\python.exe -m pip install
"C:\Program Files\MATLAB\R2026a\extern\engines\python"` (setup.ps1 falls
back to this itself).

**Trained model**: download it from the materials folder
**https://drive.google.com/drive/folders/1PFAKjvdyGy75H3g4cxbodw90LaiyOWCD?usp=drive_link**
and place the files at `channels_model/model/` (you should end up with
`channels_model/model/channels_model.onnx`). It's not in git — see
`.gitignore`. Every grid preparation config points there
(`channels_model_onnx_path`). (`channels_model/outputs/` holds the previous,
two-branch model, which this code no longer supports; older branches still
use it.)

**Master template CIF**: `grid_preperation/BaseGrid.cif` is also not
tracked in git. Make sure you have your own copy at that path (or point
`template_cif_path` at wherever yours lives — see Configuration below)
before running placement.

## Using the GUI

```
python -m gui                                  # opens the last profile used
python all_code.py --gui -c config/TS34001.json  # opens with this profile selected
```

The GUI is a front end only. It runs `all_code.py` as a separate process and
edits the same config files, so a run from the GUI and the same run from the
command line give the same output. The review windows (flake review, marker
alignment) still open from the pipeline as described below.

A **profile** is one top-level pipeline config (`config/<dataset>.json`)
together with the three stage configs it points to. You pick it in the Run
tab, and every other tab follows it.

The tabs follow the pipeline: **Run**, then one tab per stage (**Flake
detection**, **Grid preparation**, **Contact placement**) with that stage's
config form on the left and the tool that works on it on the right, then
**Results** and **History**. Each config file is edited in exactly one place.

### Run

![Run tab](docs/images/gui_run.png)

- **Pre-flight checks** run before anything else and turn Run off while one
  fails. They check that the Python environment imports `matlab.engine` and
  `onnxruntime`, that the input folder exists, and that every image name is a
  grid ID. Names like `AR1.png` are flagged because they always fail
  calibration. They also check that the stage configs load, that the
  `channels_model` model and the template CIF exist, and that the output
  folder is writable. A folder that already holds results gives a warning.
- **Run full pipeline**, **Rerun from grid prep** (reuses the detection
  results) and **Rerun contacts only** (reuses grid prep, which is most of the
  runtime). See [Rerunning from a later stage](#rerunning-from-a-later-stage).
- **Stop** ends the run cleanly after the current image, so MATLAB shuts down
  normally. If the run hasn't stopped after 60 s, it is killed.
- Progress bars per stage, a status table per image (detection, markers,
  calibration; alerts in red with their reason) and the live log, which can
  be filtered to alerts only.
- **Open in CleWin** opens the output layout with the `.cif` file
  association; **Open output folder** opens the folder.
- Profile files: **Open…** next to *Profile* uses a profile file from
  anywhere (such as an exported one). **Save as new profile…** copies the
  profile's four config files under a new name, with any unsaved edits from
  the stage tabs (the original files stay as they were). **Export profile…**
  writes the whole profile (`<name>.json` plus `<name>_detection.json`,
  `<name>_grid.json`, `<name>_contacts.json`, with the values on screen) into
  a folder; the top-level file points at the stage files by absolute path.

### Stage tabs

The left side of each stage tab is a form for that stage's config, generated
from the config class, so a new config field appears without any GUI change
(under a menu called *Other* until it is given a place in
`gui/form_menus.py`). The settings are in drop-down menus, all closed at
first: click a menu (for Contact placement: General, Little-Parks rings, Hall
bars, Josephson junctions) to see its categories (layers, sizes, pads, ...),
click a category to see its settings, and click again to close. **Open all**, on
the right of a menu, opens all its categories at once (then **Close all**). The filter
box opens the menus that hold a match, and puts them back when cleared.

Hovering a field shows its description, unit and default. Values that differ
from the default are highlighted and get a **↺ default** button right after
the field, which puts the default value back (as an unsaved edit). Fields that only
matter when tuning are hidden until you tick **Show advanced** (every Hall
bar and Ring field is always shown); the placement search settings are among
them, and are greyed out unless `strategy` is `search`. Each colour range
(target flake colour, substrate, markers) has a mode field, `rgb` or `hsv`,
and only the ranges of the chosen mode are shown: `rgb` hides the HSV range
(and the extra HSV ranges), `hsv` hides the RGB ones. Switching the mode
shows them again, with their values kept. HSV ranges use the common
scale (H 0–360, S/V 0–100). The flake colour can have several ranges:
**+ Add range…** under the main one picks another colour from an image and
adds it (✕ removes one); a pixel matches if it is inside any of them.

An edited value is marked with •, and so are the menus it is in and the tab's
name until you save.
**Save** writes only the values you edited into the existing JSON file,
keeping its `_comment` keys, order and layout; **Revert** drops the edits. If
a stage config is shared by several profiles, the form says so. Switching
profile or quitting with unsaved edits asks first.

- **Import…** loads another config file of that stage (e.g. a colleague's
  detection config) into the form as unsaved edits; **Save** then writes them
  into the profile's own file.
- **Export…** writes the stage, with every value on screen (saved or not), to
  a new JSON file.

**Pick from image…** opens the colour picker, on the image shown in the
detection test if there is one. Drag a rectangle over the colour you want; a
click takes a 5 × 5 px spot, and **Shift**+drag adds more regions. For each
channel the range is the 2nd–98th percentile of all selected pixels, so a few
stray pixels don't stretch it. The wheel zooms (at the cursor) and right-drag
pans. Big swatches show the range's min, max and the selection's mean colour,
and **Show matching pixels** highlights everything the range catches in the
image. **Show markers** shades the pixels flake detection treats as grid
markers, with the detection settings on screen: the marker pixels themselves
in magenta (alpha 0.5), and the ring around them (`marker_dilation_px`) more
faintly — the same shading as the flake review window. **Use this range** (or
Enter) puts the range into the field.

![Colour picker: two regions of substrate selected, matching pixels shown in cyan](docs/images/gui_color_picker.png)

### Flake detection tab

![Flake detection tab: the detection form beside the detection test](docs/images/gui_flake_detection.png)

Beside the detection form is the **detection test**: flake detection on one
image, inside the GUI (no MATLAB, no output folder), in under a second. Every
change in the form reruns it, so you can watch what a threshold does before
saving it. The annotated image uses the colours of
[Running `flake_detection` alone](#running-flake_detection-alone), and the
table lists every size-passing candidate with its scores; click a row to box
that flake on the image. ◀ / ▶ (or Page Up / Page Down, or ← / → over the
image) step through the input folder; **Browse…** tests any other image.
**Show markers** (or **M**) shades the marker pixels on the test image, as in
the colour picker.

### Grid preparation tab

![Grid preparation tab: the grid-prep form with the small chip view beside it](docs/images/gui_grid_preparation.png)

Beside the grid-prep form is a small **chip & grid view** (details below it).
**⤢ Enlarge** opens it in its own resizable window, with the details beside
it; close that window (or **Back to the tab**) to bring it back.

![The chip & grid view in its own window](docs/images/gui_chip_grid_window.png)

The view shows the marker grid that
calibration and placement assume, drawn from the profile's configs. It shows
the 25 × 25 grid IDs where the grid formula puts them (`grid_origin_um` and
the column / row steps, or the classic `grid_pitch_um` with column/row A at
`placement_x_offset_um` / `placement_y_offset_um`), the chip edges read from
the template CIF and the contact keep-out (`chip_border_margin_um`, from the
contacts config). Hovering shows a grid ID and its chip coordinate, which is
where an image with that name is placed. Also shown: the crosshair template
with its measured core, and warnings for the rightmost column (no right-hand
marker, so images named there fail calibration) and for a grid that extends
past the chip. It redraws as you edit the form (unsaved values included).

The template CIF (`template_cif_path`) is drawn under the grid in its CleWin
layer colours; each layer can be hidden, and **Grid IDs** hides the ID
labels. Its own marker labels should sit on the computed grid IDs.

- **Load template CIF…** shows any other CIF instead. **Use as profile
  template** saves it as `template_cif_path` in the grid-prep config (only
  that value changes; if the form has unsaved edits it becomes one more of
  them); **Back to profile's template** returns.
- **Make marker template…** makes a new crosshair template for marker
  detection, for a grid whose markers look different from
  `crosshair_template.png` (see below).

#### Making a marker template

Grid prep finds the two crosshair markers in each image partly by
correlating a template image of one marker with a binary mask of the image
(the marker bright, the substrate dark). The template is a single-channel PNG
in `grid_preperation/`, marker white on black, like `crosshair_template.png`
and `TaS2005_marker_template.png`; `marker_template_path` names it (relative
to `grid_preperation/`). The correlation is **not scale-invariant**: the
template is compared pixel for pixel, so its marker must have the size, in
pixels, that markers have in the dataset's images.

The dialog walks through four steps (**Back** / **Next**; a step opens once
the one before it is done):

1. **Load the image.** The full image with the marker in it. Best: one of
   the dataset's own flake images (the same camera, objective, binning and
   image size the pipeline will see). Then the template is already at the
   right pixel size and step 4 needs no scaling. Use an image where the
   marker is whole, in focus and not covered by a flake.
2. **Select the marker.** Drag a rectangle around **one** marker on the full
   image: the whole cross, all arms included, with a small margin (drag
   again to redo it).

   ![Step 2: the marker selected on the full image](docs/images/gui_marker_template_select.png)

3. **Threshold the selection.** Only the selected pixels are thresholded:
   the automatic threshold (Otsu on brightness, the kind of split the
   pipeline makes) is computed from their values alone, so bright or dark
   areas elsewhere in the image don't shift it. The view shows the
   selection alone; the marker must be green (white in the template) and
   the substrate not. A manual threshold, **Invert** (dark markers),
   **Blur** and **Remove specks** are there for odd images. **Drop regions
   the rectangle cuts** (on by default) removes letters and neighbouring
   dots that cross the edge, and keeps arms that are separate from the core.
   A region that is not part of the marker but lies inside the rectangle
   (a letter between two arms, dust) is removed by **clicking** it: it turns
   red; a second click brings it back. A template that is only a core
   matches every grid dot, so if an arm is missing go Back and widen the
   rectangle.

   ![Step 3: the selection thresholded on its own, the letter clicked away (red)](docs/images/gui_marker_template.png)

4. **Scale, test and save.**
   - **Scale**, only for an image taken at another magnification or with
     another camera. Adjacent markers (AA → AB) are always `grid_pitch_um`
     apart, so the factor is

     *factor = marker spacing in the dataset's images (px) ÷ marker spacing
     in this image (px)*

     **Measure here** and **Measure in a dataset image…** take each spacing
     from two clicks on the centres of horizontally adjacent markers. The
     template is resized by the factor and made binary again. Only the
     pixel size matters, not the image's size or aspect ratio: a 4:3 photo
     and a 16:9 screenshot are fine as long as the factor is right. For
     non-square pixels (a stretched screenshot), untick **square pixels**
     and give the Y factor separately: the vertical spacing ratio, from
     vertically adjacent markers. The image must be upright like the
     dataset's images (no rotation is applied).
   - **Check.** The template preview (steps 3 and 4) shows the core the
     pipeline will measure in it (red +; it is reported as the marker
     position) and the template centre (grey +). If no core is found, the
     core is too small after scaling (it has to survive a 9 px erosion) or
     the mask is wrong. **Test on a dataset image…** runs grid prep's marker
     detection with the new template on an image you choose and shows both
     markers, their spacing and the best whole-template correlation (it has
     to reach `crosshair_whole_match_threshold`).
   - **Save template…** writes the PNG (by default
     `grid_preperation/<profile>_marker_template.png`); the GUI then asks to
     set `marker_template_path` to it in the profile's grid-prep config.

On TS34001, a template cut from `BB.png` this way (the letter B clicked away)
finds the markers on the same 46 of 47 images as `crosshair_template.png`,
at the same positions on 45; on `AR.png` it picks the right left-hand marker
where the shipped template picks a wrong blob. The same crop cut from a
half-size copy of the image and rescaled ×2 finds 45: on `BB.png` its
candidates rank too closely (gap 0.057, limit 0.06), so prefer a source
image at the dataset's own magnification when you have one.

### Contact placement tab

![Contact placement tab: the contacts form beside the device preview](docs/images/gui_contact_placement.png)

Beside the contacts form is the **device preview**: the Hall bar, Ring or JJ
device (**Device** drop-down) the pipeline would place, using the values in
the form (saved or not). It is redrawn a moment after every change, so you
can see what each Hall bar, Ring and JJ setting does. The flake is a test rectangle you size and rotate (**⟲ 15°** /
**⟳ 15°** turn it counter-clockwise / clockwise in 15° steps, as do the
Rotation box's arrows; any angle can be typed), or a real flake from a run (**Flakes from a run…** reads
`<output>/cif_export_results/flakes/<image>.json`). The device is placed
alone on an empty chip, using the same `place_hall` / `place_ring` /
`place_jj` code as the pipeline. A legend over the drawing names each CIF layer
in its colour; **Device** zooms to the flake and its contacts, **Pads**
to the bond pads. For a JJ device the inner and outer rectangles the rules
refer to are drawn as dashed outlines (not exported), and the status line
says which design was used and how far the flake is turned from its zero.

If the device doesn't fit, the preview says why and names the settings
involved. It also warns when the flake is below the Hall size gate
(`min_flake_length_for_hall` / `min_flake_width_for_hall`), where the
pipeline would not try a Hall bar at all:

![Device preview when the Hall bar does not fit](docs/images/gui_device_preview_fail.png)

### Results

![Results tab](docs/images/gui_results.png)

Opens an output folder (the last run's is loaded automatically): the summary
counts and stage times, then one row per image with flakes chosen, best
score, grid-prep status and reason, and contacts placed. Selecting an image
shows its annotated detection image, input image, marker centres, Otsu mask
or reconstruction (zoom with the wheel, double-click to fit) and its
`scores/<stem>.txt`. **Rerun from grid prep with alignment review** reruns
grid prep and contacts on this folder with the alignment window open, to
place markers that were missed by hand.

### History

![History tab](docs/images/gui_history.png)

Every run started from the GUI is recorded: profile, a copy of the four
config files as they were when the run started, the command, the outcome,
the stage times and the summary counts. The record is written to
`<output>/run_info.json` and added to `run_history.jsonl` in the user's
application data folder (`%LOCALAPPDATA%\FlakeForge\` on Windows). Runs made
from the command line are not recorded.

Select two runs and **Compare…** to see their counts side by side and every
config value that differs between them:

![Comparing two runs](docs/images/gui_compare.png)

## Configuration

Every stage has its own JSON config (a serialized dataclass — see the
`_comment*` keys in each file for inline docs) — this section covers the
parameters you'll actually need to touch, not every field.

### `config/pipeline_config.json` (top level)

Only holds **paths to each stage's config**, plus where to find your
images — it doesn't itself contain any detection/export tuning:

```json
{
  "flake_detection_config_path": "flake_detection/config/orange_flakes_tuned.json",
  "grid_preperation_config_path": "grid_preperation/config/example_config.json",
  "contact_placement_config_path": "contact_placement/config/example_config.json",
  "input_folder": "flakes/all",
  "interactive": false
}
```

Each dataset has its own pipeline config in `config/` (e.g.
`config/TaS2011.json`) pointing at that dataset's own stage configs and
input folder — run it with `python all_code.py -c config/<dataset>.json`.

**`interactive`** — master switch for every stage's own interactive UI
(`flake_detection`'s review window, `grid_preperation`'s alignment review
window). `False` forces them all off for this run regardless of what any
individual stage's own config file says. `True` doesn't force any of them
*on* by itself — each stage's own flag (`flake_detection`'s
`interactive_review`, `grid_preperation`'s `interactive_alignment`) still
decides whether that specific stage pops one. See **Interactive review**
and **Interactive alignment** below.

### `flake_detection`'s config (e.g. `flake_detection/config/orange_flakes_tuned.json`)

- **`substrate_color_mode`** (`'hsv'`, default, or `'rgb'`) +
  **`substrate_hsv_range`**/**`substrate_rgb_range`** — the bare-chip
  background color. Everything *outside* this range is treated as potential
  flake material. Tune this first if detection is missing real flakes or
  flagging substrate as one.
- **`marker_color_mode`** (`'rgb'`, default, or `'hsv'`) +
  **`marker_rgb_range`**/**`marker_hsv_range`** — the grid-marker color.
- **`marker_removal_enabled`** (default `True`), **`marker_bright_threshold`**,
  **`marker_dilation_px`** (25) — marker pixels are those in the marker
  colour range, or bright in every channel. With removal on, these pixels
  are cut out of the flake mask, and a ring `marker_dilation_px` wide around
  them is treated as "not empty substrate" when scoring isolation, so a
  flake right next to a marker scores lower. The ring only affects
  isolation: it never cuts a flake's outline, so turning removal on or off
  doesn't change which candidates are found or their shapes, only their
  isolation scores.
- **`color_mode`** (`'hsv'` or `'rgb'`) + **`hsv_range`**/**`rgb_range`** — the
  target flake color used for scoring (not for the substrate mask above).
- **`extra_hsv_ranges`**/**`extra_rgb_ranges`** (default `[]`) — more target
  colours for the same `color_mode`, e.g. flakes of two thicknesses: a pixel
  counts as flake-coloured if it is inside the main range or any extra one.
  Configs without these keys behave as before.
- **`color_fraction_mode`** (`'single'`, default, or `'combined'`) — how
  several target ranges make a flake's colour fraction. `single`: the largest
  share of the flake inside any **one** range, so the flake must be mostly one
  colour (one thickness); a patchwork of different flake colours doesn't add
  up to a pass. `combined`: the share inside any of the ranges together, for
  flakes of mixed colours. With one range they are the same.
- **`min_color_fraction`** — hard cutoff: a candidate region is discarded
  outright if less than this fraction of its pixels match the target color
  (per `color_fraction_mode`).
- **`min_flake_area`** / **`max_flake_area`** — pixel-area bounds for a
  candidate to be considered at all (filters out dust and grid markers).
- **`reject_border_touching`** — if `True` (default), a candidate whose
  bounding box touches any image edge is rejected outright — it's clipped by
  the frame, so its true area/shape/color can't be measured, and it may well
  continue beyond the captured image.
- **`min_solidity`** / **`min_solidity_strict`** / **`solidity_relief_area_lo`**
  / **`solidity_relief_area_hi`** — a candidate is rejected if `contour area /
  convex-hull area` (`1.0` = perfectly convex; lower = a more concave/irregular
  outline — star-shaped debris, several touching fragments merged into one
  contour, jagged noise) falls below a **size-dependent** threshold: candidates
  at/below `solidity_relief_area_lo` px must clear `min_solidity_strict`
  (default `0.72`); candidates at/above `solidity_relief_area_hi` px only need
  to clear `min_solidity` (default `0.4`); anything in between is linearly
  interpolated. **Why size-dependent, not one flat number**: a real,
  single-piece flake can legitimately be *more* concave the bigger it is — a
  long, thin, gently curved strip produces one big concave region purely from
  being bent, even though it's completely legitimate, not junk; bigger flakes
  are also just more likely to have real bends or multiple domains. A flat
  `0.85`, then a flat `0.7`, were each tried first and both rejected real,
  visually-verified flakes (including one scoring `0.93` on every other
  metric) before landing on this size-relief scheme — the defaults above are
  verified safe (comfortable margin) against every known-good flake across
  this project's labeled datasets. Adjust only after inspecting `solidity`
  and `area_px` together in `results.json` for your own known good/bad flakes
  — a threshold safe for one dataset's typical flake shape/size isn't
  guaranteed safe for another.
- **`min_final_score`** — minimum combined color/texture/isolation score
  [0-1] for a flake to appear in results. Start at `0.0`, inspect
  `results.json`'s score distribution, then raise to cut false positives.
- **`top_n`** — if set, only the top N images by best flake score are kept.
- **`interactive_review`** — if `True`, pops an interactive review window
  right after detection finishes, letting you manually correct its
  automatic chosen/rejected calls before anything downstream reads them.
  See **Interactive review** below. Default `False`.

### `grid_preperation`'s config (e.g. `grid_preperation/config/example_config.json`)

**`template_cif_path`** — the master chip CIF that exported polygons get
placed into. **This is the one most people need to change first**: point it
at your own master template (e.g. a copy of `BaseGrid.cif`), or set it to
`null` to only ever write standalone per-image CIFs and skip placement
entirely (same effect as `--no-placement` on the CLI). The original file at
this path is never modified — a working copy is made once in the output
folder and every run's placements are spliced into that copy.

- **`detection_config_path`** — which `flake_detection` config to reuse for
  color ranges and marker detection, so the two stages never disagree about
  what counts as "flake color". Keep this in sync with whatever config you
  actually ran `flake_detection` with.
- **`grid_pitch_um`**, **`placement_x_offset_um`**, **`placement_y_offset_um`**
  — the real-world spacing between adjacent grid markers (e.g. AA to AB) and
  where grid column/row 'A' sits on your master template. These must match
  your actual chip layout, not a printed scale-bar overlay on the images —
  wrong values here silently misplace every flake. They describe the classic
  grid: columns go right, rows go **down**, the same pitch both ways.
- **`grid_origin_um`**, **`grid_column_step_um`**, **`grid_row_step_um`** — the
  general grid, for any chip the classic one does not fit. Each is an `[x, y]`
  pair in µm, or `null` to use the classic values above:

  ```
  marker(row, col) = grid_origin_um + col × grid_column_step_um + row × grid_row_step_um
  ```

  where a grid ID is *row letter, column letter* (A = 0), `grid_origin_um` is
  marker AA, `grid_column_step_um` goes from AA to AB and `grid_row_step_um`
  from AA to BA. The classic grid is `[placement_x_offset_um,
  placement_y_offset_um]`, `[grid_pitch_um, 0]`, `[0, -grid_pitch_um]`. Rows
  that go **up** (row A at the bottom, as on JJ0001) are `grid_row_step_um:
  [0, 200]`; different pitches along the two axes, or a grid rotated on the
  chip, are just other vectors. Calibration takes scale and rotation from the
  two markers' positions given by this formula, so nothing else changes. The
  images must not be mirrored relative to the chip (two markers cannot tell).
  Example, JJ0001's lower-left grid (AA at x = y = 1100 µm, rows going up):

  ```json
  "grid_origin_um": [1100, 1100],
  "grid_column_step_um": [200, 0],
  "grid_row_step_um": [0, 200]
  ```
- **`crosshair_match_threshold`** — how confidently a shape must match the
  crosshair template to count as a marker. Lower it if real markers are
  being missed; raise it if noise is being picked up as a marker.
- **`channels_model_onnx_path`**, **`channels_n_clusters`**,
  **`channels_cluster_median_win`** — which trained model to use and what it
  was trained with. The cluster/median-window values must match how that
  specific `.onnx` file was actually trained (see its `effective_config.json`)
  or you'll silently feed it the wrong kind of input.
- **`gds_min_area`** — minimum contour area (px) to export as a polygon at
  all; raise if tiny specks are showing up in the CIF.
- **`min_flake_score`** — like `flake_detection`'s `min_final_score`, but
  applied per-region within an already-selected image, not per-image.
  Defaults to `0.0` (export everything past `gds_min_area`).
- **`max_vertex_n`** — CIF polygon vertex cap; larger contours are split
  automatically. Don't raise this casually — it exists because very-high-
  vertex-count polygons can break downstream CAD tooling.
- **`output_dir`** — defaults to `<input_folder>/cif_export_results/` if unset.
- **`place_images_without_flakes`** (default `False`) — `all_code.py` normally
  passes only images with at least one chosen flake to grid preparation.
  With `True` every input image is staged, so images with no (usable) flakes
  are also exported and placed on the chip. (`grid_preperation.run` on its
  own always processes every image in its input folder.) In the GUI it is
  the tick in the grid preparation form.
- **`interactive_alignment`** — if `True`, pauses between marker detection
  and everything downstream to let you manually drag-correct each image's
  two calibration crosshairs. See **Interactive alignment** below. Default
  `False`.

After changing any of these, check `<output>/cif_export_results.json` — every
image is reported `ok` or `alert` with a concrete reason, so you can see
exactly what a parameter change affected.

### `contact_placement`'s config (e.g. `contact_placement/config/example_config.json`)

One file per dataset (`contact_placement/config/<dataset>.json`). Every
field has a `"_comment_<field>"` entry right above it describing it and its
allowed values (JSON has no `#` comments; keys starting with `_` are
ignored when loading).

**Which flakes get contacts — the `"search"` block.** `strategy` picks the
method. The default, `greedy`, places flakes in one pass in score order.
`search` usually places more flakes (TS34001: 19 → 21) but can take minutes
on a large chip; the GUI lists it under the advanced settings. The other
fields below only apply with `search`. What is maximised and what steers the
search are separate settings:

| Field | Options (default first) | Meaning |
|---|---|---|
| `strategy` | `"greedy"`, `"search"` | `greedy`: one pass in score order (all Hall attempts, then Ring). `search`: depth-first branch-and-bound over every flake's Hall/Ring options. JJ devices (if on) are placed before either, greedily. |
| `objective` | `"count"`, `"score"`, `"weighted"` | What is maximised: number of contacted flakes; sum of their scores; or `count_weight + score_weight·score − distance penalty` per flake. |
| `flake_order` | `"score"`, `"loaded"` | Heuristic: order flakes are decided in (highest score first, or file order). |
| `option_order` | `"distance"`, `"score"`, `"weighted"` | Heuristic: order a flake's options are tried in (farthest pad distance first, by score, or by weighted value). |
| `tie_break_by_score` | `true`, `false` | Among layouts with the same objective value, prefer the higher total flake score. |
| `hall_weight` | `1.5` | A Hall's objective value is multiplied by this, so Hall is preferred over Ring (`1.0` = no preference). Above 1 the search may place fewer flakes overall to get more Halls — with 1.5, 2 Halls beat 3 Rings. |
| `count_weight`, `score_weight`, `distance_penalty_max` | `1.0`, `0.8`, `0.7` | Weights for `"weighted"` only. The distance penalty is 0 at the farthest Ring pad distance and `distance_penalty_max` at the closest; Hall has none. |
| `ring_distance_levels` | `10` | Pad distances tried per Ring exit side, farthest to closest — 2 sides × 10 = 20 Ring options per flake. |
| `max_steps` | `20000` | Search budget (one step = trying one option of one flake in one search state). When reached, the best layout found so far is used. |

The heuristic settings only change the order things are tried in, never what
is maximised; they matter when a group of interacting flakes is too large to
search completely within `max_steps`. The run prints a line like
`Search: 132 candidates, 74 fit alone, 1 clusters (0 searched to completion), ...`
— "fit alone" is the most that could ever get contacts, and "searched to
completion" tells you whether more steps could still help.

**Other fields you may need:**

- **`num_halls_to_try`** / **`num_rings_to_try`** — with `"search"`: the most
  Hall / Ring placements allowed (`0` turns that mode off); with `"greedy"`:
  the number of placement attempts per mode.
- **`num_jjs_to_try`** (default `0` = off) — Josephson-junction devices, see
  [JJ devices](#jj-devices-the-jj-block) below.
- **`min_flake_score`** — flakes below this `flake_detection` score are never
  considered (this includes flakes you rescued by hand in the review UI —
  they keep their original score).
- **`min_flake_length_for_hall`** / **`min_flake_width_for_hall`** — size gate
  for trying a Hall bar on a flake.
- **`chip_border_margin_um`** — no contact geometry within this distance of
  the chip edge.
- **`hall.voltage_taper_factor`** / **`ring.voltage_taper_factor`** — voltage
  contacts widen into a trapezoid toward the arm (`1.5` = 1.5× wider at the
  far end; `1.0` = constant width).
- **`hall.voltage_side_bend_angle_deg`** — the 4 outer Hall voltage taps bend
  this many degrees away from the centre tap once outside the flake
  rectangle (`0` = straight).
- **`min_pad_spacing`** (in `hall` and `ring`) — minimum edge-to-edge gap
  between two bond pads, both within one flake's contacts and between
  different flakes' pads.

External arms are always one straight piece from the inner contact to its
pad; a layout that can't be connected with straight arms isn't used.

#### JJ devices (the `"jj"` block)

A Josephson-junction device, built from the JJ design rules and photos in
`JJ0001\JJ contact design` on the group share (`contact_placement/jj.py`).
Each device has:

- a current contact and a voltage contact on the flake;
- the JJ (`jj_width` 0.5 µm wide, 4.5 µm up to `jj_length_max` long), lying only on the flake,
  then a narrow neck, a wide neck, a funnel and a T-junction;
- 4 pads (`pad_size` 200 µm, `pad_spacing` 200 µm apart) in a 2 × 2 block,
  in a `device_area` square (600 µm) that moves with the block;
- traces joining each part to its pad, each ending in a 22 µm base
  (`trace_base_width`) on one of the pad's edges facing the gap.

The device is written in six parts, each on a CIF layer of your choice (below);
there is no cut mask. Every rule value is a field of the `jj` block, and its help text quotes the rule.

Two rectangles position everything. The **inner rectangle** is the largest
rectangle inside the flake (Hall's flake box); the contacts overlap it and
the JJ keeps `min_jj_side_distance` (0.5 µm) from its sides. The **outer
rectangle** is the smallest rectangle enclosing the flake (drawn in the
preview for reference).

The JJ ends half a narrow neck before the flake's own edge in the JJ's row
(`jj_end_at`: `"flake_edge"`, default), so the neck's middle is where the
flake ends. `"outer_rectangle"` uses the outer rectangle's edge instead, as
the rules word it. A real flake touches that rectangle at only a point or
two, so the JJ then hangs off the flake: on JJ0001 UL only 5 of 44 flakes
fit, and BE's flake did not.

| Field | Options (default first) | Meaning |
|---|---|---|
| `direction` | `"left_to_right"`, `"right_to_left"`, `"down_to_up"`, `"up_to_down"` | The JJ direction, one per chip. `left_to_right`: the JJ lead leaves the flake to the right, as in the design photos. The other directions turn the whole device by 90° / 180° / 270°. |
| `design` | `"auto"`, `"1"`, `"2"` | `auto` decides per flake. Design 1 when the inner rectangle's long side is within 45° of perpendicular to the JJ direction, otherwise Design 2. `"1"` / `"2"` force one design for every flake. |

- **Design 1** (long side across the JJ direction). The current and voltage
  contacts are strips across the flake that keep their direction at any
  angle. The current contact overlaps the inner rectangle's lowest 2 µm; the
  voltage contact sits 2 µm above it; the JJ is as high as the rules allow.
  Their overhangs are measured from the blocking (outer) rectangle's full
  extent across: current 2 µm (JJ side) / 10 µm (other side), voltage 4 µm /
  2 µm. (Design 2's still come from the inner rectangle, as its rules say.)
- **Current vs JJ area.** The current contact's area inside the blocking
  rectangle must be bigger than the JJ's (`current_jj_area_ratio_min` 1.0);
  the JJ is shortened, down to `jj_length`, to keep it.
- **Wide neck** 8.4 µm (`wide_neck_length`; the rules document's 4.4 was a
  mistake).
- **Six parts, each on its own layer.** Any CIF layer number works, also one
  that is not in the template, and parts may share a number. Stay below 101:
  the exported flakes are on layers 101 and up.

  | Field | Default | Part |
  |---|---|---|
  | `layer_jj_contact` | 41 | the JJ, narrow neck and wide neck, up to the funnel |
  | `layer_current_contact` | 43 | the current contact, without its trace |
  | `layer_voltage_contact` | 44 | the voltage contact, its connector and the voltage trace (the 3 × 15 µm rectangle) |
  | `layer_current_voltage` | 40 | the traces from the current contact and the voltage trace to their pads, with those 2 pads |
  | `layer_jj_traces` | 46 | the funnel, the T-junction and its two traces to the JJ pads |
  | `layer_jj_pads` | 40 | the two JJ pads |

  Touching pieces of one net on the same layer are merged into one polygon,
  as fabrication prefers: with every part on one layer, the device is three
  polygons (current, voltage, JJ). Parts on different layers meet edge to
  edge without overlapping, except that the JJ traces run
  `trace_pad_overlap` (15 µm) into their pads.
- **Design 2** (long side along the JJ direction). The contacts turn with
  the flake: the current contact across its far end, the voltage contact
  2 µm further in. The JJ stays along the JJ direction, at the JJ end.
- **Rotation.** Positive (counter-clockwise) rotation puts the JJ highest.
  For negative rotation the device is mirrored, so the current contact is
  highest. The current trace goes to the upper no-JJ-side pad (the lower one
  when mirrored) and the voltage trace to the other no-JJ-side pad. The
  T-junction's two exits go to the two pads on the JJ side.
- **Movable pads.** The pad block need not be centred on the flake. It may
  sit anywhere that keeps the flake inside the 200 × 200 µm gap between the
  pads; `pad_shift_steps` (8) positions are tried per axis, so 8 × 8 = 64
  layouts plus the centred one, which is tried first.
- **Traces.** Each trace's 22 µm base may sit at `trace_base_positions` (8)
  places along its pad's two edges facing the gap (4 on each, from the inner
  corner outward); the shortest trace that keeps the rules is used. Every
  trace keeps at least `min_trace_angle_deg` (100°) to the part it leaves
  (current contact, voltage trace, T-junction exit; 180° = straight on). The
  traces needn't be symmetric.
- **No overlaps.** Shapes only touch, never overlap (the CAD would write an
  overlap as a double layer): connectors and traces are cut back to the edge
  of the contact, voltage trace or pad they join.
- **Growth along the flake.** The contact values are for the drawings'
  flake size (inner rectangle's long side `d1_reference_long_side` 10 µm /
  `d2_reference_long_side` 12.5 µm). On a longer flake the sizes along its
  length (`current_width`, `current_overlap`, `min_voltage_current_distance`,
  `voltage_width`) grow by long side / reference, keeping the drawing's
  proportions, limited to `contact_growth_min` .. `contact_growth_max`
  (default 1 .. 3, e.g. `current_width` 5 → at most 15 µm).
- **Across the flake** the current and voltage contacts simply span the flake
  plus the rules' overhangs, whatever its width; this doesn't affect the JJ.
- **The JJ** is as long as fits (on the flake, clear of the voltage contact
  and the inner rectangle's sides), from `jj_length` 4.5 µm up to
  `jj_length_max` (10 µm). The voltage trace and its offsets, the lead and
  the pads keep their set sizes.
- **Spacing.** Device areas keep `min_device_spacing` (100 µm) apart, and
  Hall / Ring geometry stays that far outside them. All of a device area
  must be on the chip (inside `chip_border_margin_um`). Other flakes don't
  block a JJ device: its metal may cover flakes that get no device.
- **Order, `"greedy"`.** JJ is tried first: `num_jjs_to_try` attempts in
  score order (failed attempts count), each taking the first pad block
  position that fits, centred first. Hall and Ring then work on the flakes
  left over.
- **Order, `"search"`.** JJ is a third option type in the search, next to
  Hall and Ring: each pad block position is one option, so the search can
  move devices to fit more of them. `num_jjs_to_try` is then the most JJ
  devices allowed, and `search.jj_weight` (2.0) multiplies a JJ device's
  objective value, so JJ is preferred over Hall (`hall_weight` 1.5) and
  Ring. The search starts from the greedy layout, so it never does worse.
- For a JJ-only chip, set `num_halls_to_try` and `num_rings_to_try` to `0`.

When a flake can't take a JJ device, the GUI's device preview says which
rule failed. Try it on the test rectangle: rotate it with ⟲ / ⟳ 15° to see
the design switch and the mirroring.

## Running the full pipeline

```
python all_code.py                                   # input_folder from config/pipeline_config.json
python all_code.py --input_folder flakes/all -o out   # explicit input + output folder
python all_code.py -c config/TaS2011.json                    # one dataset, via its own pipeline config
python all_code.py --input_folder flakes/all --no-placement   # export CIFs, skip template placement (and contacts)
python all_code.py --input_folder flakes/all --no-contacts    # place flakes, skip contact_placement
python all_code.py --input_folder flakes/all --template my_master.cif
python all_code.py --input_folder flakes/all --interactive --detection_interactive   # pop flake_detection's review window
python all_code.py --input_folder flakes/all --interactive --grid_interactive        # pop grid_preperation's alignment window
python all_code.py -c config/TS34001.json -o out --from-stage contacts   # redo contacts only (see below)
python all_code.py -c config/TS34001.json --gui                          # open the GUI instead
```

`--interactive`, `--detection_interactive`, and `--grid_interactive` are
one-directional CLI overrides for the config flags of the same purpose
above — each forces the corresponding flag **on** for this run only; they
never turn one *off* if a config file already has it `true`.
`--detection_interactive`/`--grid_interactive` alone does nothing without
`--interactive` (or `"interactive": true` in `config/pipeline_config.json`)
also being on — the master switch always has the final say.

This runs `flake_detection` on every image, stages the ones with at least
one qualifying flake (every image, with the grid config's
`place_images_without_flakes`) into `<output>/selected_for_grid_preperation/`, runs
`grid_preperation` on that staged set, then `contact_placement` on the
placed flakes. Outputs land under:

```
<output>/flake_detection_results/     # annotated images + results.json
<output>/selected_for_grid_preperation/
<output>/cif_export_results/          # per-image CIFs + working template copy + cif_export_results.json
<output>/cif_export_results/contact_placement_results/   # contacts.cif + results.json
<output>/cif_export_results/template_snapshot/           # the working template before contacts (for --from-stage contacts)
<output>/timing.json                  # how long each stage took
<output>/run_info.json                # runs started from the GUI only: profile, configs, outcome
```

### Rerunning from a later stage

`--from-stage grid` reuses the detection results already in `--output`
(including choices saved in the review window) and reruns grid prep and
contacts. `--from-stage contacts` reruns only contact placement: it first
restores the working template from `template_snapshot/`, so contacts are
never spliced in twice, and running it repeatedly gives the same layout. Use
it after changing the `contact_placement` config. Both keep the earlier
stages' times in `timing.json`. The default is `detection`, the full
pipeline.

A run can be stopped cleanly between images by creating the file named in
the `FLAKEFORGE_STOP_FILE` environment variable; the pipeline then exits with
code 3. The GUI's Stop button does this for you.

A share path (`\\server\share\...`) passed on the command line must go
through PowerShell, not bash — bash collapses the leading `\\`. Putting it in
the pipeline config's `input_folder` works from either shell.

## Running `flake_detection` alone

```
python -m flake_detection.run --input_folder flakes/all
python -m flake_detection.run --input_folder flakes/all --config flake_detection/config/orange_flakes_tuned.json
python -m flake_detection.run --input_folder flakes/all --top-n 20
python -m flake_detection.run --input_folder flakes/all --save-config my_run_config.json
```

Writes `<output>/annotated/` (images with detection overlays) and
`<output>/results.json` (per-image, per-flake scores) — output defaults to
`<input_folder>/flake_detection_results/`.

Every candidate contour in an annotated image is drawn in the color of the
**first stage it failed**, so you can tell at a glance where the pipeline
stopped on it (see `flake_detection/detector.py`'s `_STAGE_COLORS`):

| Color | Stage failed | Label shown |
|---|---|---|
| 🔴 Red | Area filter (`min_flake_area`/`max_flake_area`) | `a:<area>` |
| 🔵 Blue | Bounding box touches the image border (`reject_border_touching`) | `border` |
| ⚪ Grey | Too irregular/spiky, size-relieved (`min_solidity`/`min_solidity_strict`) | `sol:<solidity><threshold>` |
| 🟠 Orange | Color fraction too low (`min_color_fraction`) | `cf:<value>` |
| 🟡 Yellow | Texture — weakest sub-score | `t:<texture_score> cf:<cf>` |
| 🟣 Purple | Isolation — weakest sub-score | `i:<isolation_score> cf:<cf>` |
| 🟢 Green (thicker outline) | Passed everything | `<final_score> cf:<cf>` |
| 🟣 Magenta rectangle | Dark-spot alert (unrelated to the above filter chain) | `dark <brightness>` |

A contour reaching texture/isolation scoring already cleared the area,
border, shape, and color filters, so yellow/purple mean "close, but not
good enough" rather than "wrong color entirely" (that's orange) or
"unmeasurable/malformed shape" (that's blue/grey). Tune whichever config
threshold matches the color you're seeing too much of.

### Interactive review

Set `"interactive_review": true` in the `flake_detection` config you run
with (and, if going through `all_code.py`, also `"interactive": true` in
`config/pipeline_config.json`, or pass `--interactive --detection_interactive`
— see above) to get a manual checkpoint right after detection finishes,
before anything downstream (`grid_preperation`, `contact_placement`) ever
reads the results:

```
python -m flake_detection.run --input_folder flakes/all --config flake_detection/config/orange_flakes_tuned.json
# (with interactive_review: true in that config file)
```

A maximized window opens, one image at a time, in alphabetical order of
image name. A panel on the right shows how many flakes are currently chosen
(green) — across all images and in the current image — updating with every
click, reset, and image change. Every contour that cleared
the **size filter** is outlined — green if currently chosen, red if
rejected — regardless of which later stage (border, shape, color, or final
score) actually rejected it, so you can both reject a false positive the
pipeline accepted and rescue a near-miss it didn't. Only contours that
failed the size filter itself are never shown (bulk dust/noise/grid-marker
debris — the pipeline keeps no geometry for those at all).

| Action | How |
|---|---|
| Toggle a flake | Click it (chosen ⇄ rejected) |
| Previous / next image | `◀`/`▶` buttons, or `←`/`→` keys |
| Save Changes | Rewrites this image's `contours/<stem>.json` (what `grid_preperation` reads) and `scores/<stem>.txt` to the currently-chosen flakes only, and rewrites `results.json` (which keeps every flake either way, chosen or not, for later inspection). Button, or `Enter` |
| Reset Changes | Reverts the current image to whatever was last saved to disk |
| Unchoose All | Rejects every flake in the current image (unsaved until you Save) |
| Show markers | Tick (or `M`) to shade the pixels detection treats as grid markers: the marker pixels in magenta at alpha 0.5, the isolation ring around them (`marker_dilation_px`) more faintly. Stays on across images |
| Skip All | Ends the review (always asks "are you sure?" first) — any image whose edits were never explicitly saved is left exactly as `detect_flakes()` originally wrote it |

Changes only take effect for `grid_preperation`/`contact_placement` runs
that happen *after* you Save — `all_code.py`'s orchestrator already gets
this ordering right (review happens before images are staged for
`grid_preperation`), but a standalone `grid_preperation`/`contact_placement`
run pointed at an old `flake_detection` output will only see whatever was
last saved there.

## Running `grid_preperation` alone

Expects a folder of already-selected images (e.g. `flake_detection`'s
output, or any folder you've curated by hand):

```
python -m grid_preperation.run --input_folder flakes/all
python -m grid_preperation.run --input_folder flakes/all --no-placement
python -m grid_preperation.run --input_folder flakes/all --config grid_preperation/config/example_config.json
python -m grid_preperation.run --input_folder flakes/all --template grid_preperation/BaseGrid.cif
```

Per image, this: runs `channels_model` to reconstruct a posterized image →
finds the 2 crosshair markers → calibrates pixel↔µm → extracts polygons
(each colored/layered by its own real source cluster color) → writes a
per-image CIF → splices it into the working template copy. Check
`<output>/cif_export_results.json` for per-image status — anything that
couldn't be confidently placed is reported as `alert` with a reason, never
silently guessed.

Debug output worth checking when tuning: `<output>/reconstructed/` (the
posterized image each source image got reduced to before marker/polygon
detection — shows what `channels_model` actually selected).

### Interactive alignment

Set `"interactive_alignment": true` in the `grid_preperation` config you run
with (and, if going through `all_code.py`, also `"interactive": true` in
`config/pipeline_config.json`, or pass `--interactive --grid_interactive` —
see above) to get a manual checkpoint between marker **detection** and
everything that consumes it (calibration, polygon extraction, CIF write,
template placement) — nothing gets written or spliced for ANY image until
you've had a chance to fix every image's alignment:

```
python -m grid_preperation.run --input_folder flakes/all --config grid_preperation/config/example_config.json
# (with interactive_alignment: true in that config file)
```

A maximized window opens, one image at a time (alphabetical order), showing its reconstructed
image with the two calibration crosshairs drawn — red for the left/filename
marker, green for the right (one grid column over), same colors as the
`draw_marker_centers` debug output. An image where automatic detection
failed outright still opens for review, seeded with two placeholder crosses
to place from scratch instead of just alerting.

| Action | How |
|---|---|
| Select a cross | Click it (red or green) |
| Move the selected cross | Drag it, or use arrow keys (1px; Shift+arrow = 10px) |
| Deselect (arrow keys navigate images again) | Click empty canvas space |
| Previous / next image | `◀`/`▶` buttons, or `←`/`→` keys (when nothing's selected) |
| Drop this image from the run entirely | "Drop Image" / "Include Image" toggle |
| Switch between the reconstructed image and the original photo | "Show Original" / "Show Reconstructed" button, or `O`. Stays on across images; the crosses and the magnifier follow the view |
| Save Changes | Writes `marker_overrides/<stem>.json` — a **permanent** override: every future run, interactive or not, uses this position/drop decision and skips automatic detection for that image. Button, or `Enter` |
| Reset Changes | Reverts the current image to whatever was last saved (or, if never saved, back to the original starting position) |
| Save All & Continue | Saves every image's current state, then ends the review (asks "are you sure?" first) |
| Skip All | Ends the review without saving (asks "are you sure?" first) — any image never explicitly saved is left exactly as it started |

Two aids for placing a cross precisely (mouse precision alone is coarser
than calibration wants — marker separation sets `scale_um_per_px` for the
**whole image**): while a cross is selected, a magnifier loupe appears in
the top-right corner showing a zoomed, full-resolution crop around it (sized
to fit a whole real crosshair, not just its core), with a full-span 1px
yellow guide cross through the exact position for judging fine alignment by
eye, plus a small color-matched cross marking the position itself. A live
readout under the title also shows both crosses' exact pixel coordinates and
the separation/angle/implied `scale_um_per_px` they'd produce.

**Absolute CAD position.** Calibration normally takes the red cross's chip
position from the image's grid ID (its filename) and the green one from one
grid step over. Tick **Absolute CAD position** to type them instead: the red
cross's CAD **X** and **Y** (µm) and the **red → green distance** (µm, along
the grid step from the red marker to the green one). The fields start with
the values the filename gives (when it is a grid ID). Use it for an image whose name is wrong or not a grid ID, or a marker
off the regular grid. The typed values are saved with the override
(`marker_overrides/<stem>.json`, `left_um` / `distance_um`) and used by every
later run; the image's filename is then not checked. While typing in a
field, the arrow keys and `O` act on the field, not on the crosses.

Like flake_detection's review, changes only take effect for runs that
happen *after* you Save — a saved override or drop decision persists across
every later run of `grid_preperation.run`, headless or not, until its
`marker_overrides/<stem>.json` file is deleted by hand.

## Running `contact_placement` alone

Expects a `grid_preperation` output folder (its `flakes/` subfolder and the
working template copy):

```
python -m contact_placement.run -c contact_placement/config/TaS2011.json --grid_preperation_output_dir out/cif_export_results
python -m contact_placement.ui      # interactive parameter form + preview before exporting
```

Writes `contact_placement_results/contacts.cif` and `results.json` (one
entry per candidate flake: `mode` = `jj` / `hall` / `ring` / `null` for no
contacts, plus the Ring exit side, pad-distance level, objective value, and
for a JJ device its design and angle),
and splices the contacts into the working template. Re-running on the same
folder splices a second copy on top — re-run on a fresh `grid_preperation`
output, or use `all_code.py --from-stage contacts`, which restores the
template first (see [Rerunning from a later stage](#rerunning-from-a-later-stage)).

Image file names must be the 2-letter grid cell of the image's top-left
marker (e.g. `AR.png`); any other name (e.g. `AR1.png`) fails calibration in
`grid_preperation` and its flakes never get contacts.

## `channels_model`

You normally don't run this directly — `grid_preperation` calls the
pretrained model automatically once it's downloaded (see Setup). Retraining
needs labeled data (`channels_model/data/images/<name>.png` +
`channels_model/data/labels/<name>.txt`, newline-separated channel numbers
1-8 that are "real content" for that image):

```
python -m channels_model.train --config channels_model/config/default_config.json
```

This runs k-fold cross-validation, refits on all the data, and exports
`channels_model.onnx` + `effective_config.json` to
`channels_model/training_outputs/` — the same layout as `channels_model/model/`.
Training never writes into `model/`: to use a newly trained model, copy its
folder's contents into `channels_model/model/` (keep the old one first).

The model (2026-12-17): one branch, RegNetY-400MF trained from scratch
(3.9M parameters, ~16 MB). Its input is 11 channels at 320 × 240: the
posterized image of all 8 colour groups (every pixel in its group's colour,
before any selection) plus the 8 group masks. Both are shrunk by
`channels_model/resize.py`, the same function at training and inference; the
ONNX file records its working size. Training augments each image's colours
as a whole (histogram matching to another image's palette, including any
`aug_color_reference_dirs` such as a new chip's photos; gain/offset/gamma),
which keeps the masks valid, plus flips, rotation and noise on the GPU, and
shuffles the mask order. Cross-validated exact-set accuracy: 40% (old
two-branch model 12–25%; always switching on the usual groups by brightness
20%); 89% of single group decisions right. Many remaining misses are thin
rim/halo groups that the training labels themselves mark inconsistently.

Each epoch also sweeps the decision threshold (0.05–0.95, one threshold
for all groups) on the held-out fold. The median of the folds' best
thresholds (0.70 for the current model) is stored in the ONNX file, and grid
preparation uses it unless `channels_model_threshold` is set. A higher
threshold drops fewer stray groups but more flake groups, so grid
preparation also keeps every group that makes up a flake flake_detection
chose (`channels_keep_detected_flakes`): a group covering at least
`channels_keep_flake_min_fraction` (5%) of a flake and concentrated on it
(that share at least `channels_keep_flake_min_enrichment` = 3 times its share
of the image, which keeps the substrate out). Those groups are added to the
CIF outlines only, not to the reconstructed image marker detection reads.
Each fold's best model and held-out probabilities are saved in
`model/folds/`, so thresholds can be re-examined without
retraining. Never regenerate
`channels_model/config/default_config.json` by re-running `Config().save(...)`
after changing the dataclass — merge new fields in by hand instead, or you'll
overwrite hand-tuned values.

## Tests

```
venv\Scripts\python.exe -m unittest discover -s tests                 # config saving, progress lines
venv\Scripts\python.exe -m unittest discover -s contact_placement/tests
$env:QT_QPA_PLATFORM = "offscreen"      # PowerShell; no window opens
venv\Scripts\python.exe -m unittest gui.tests.test_gui_smoke gui.tests.test_config_tab gui.tests.test_results gui.tests.test_chip_grid
```

The GUI tests run without opening a window. Some tests need real data and
are skipped otherwise: `FLAKEFORGE_TEST_RUNS` (a folder of earlier pipeline
outputs) for the contact-placement comparisons, and
`FLAKEFORGE_GUI_TEST_OUTPUT` / `FLAKEFORGE_GUI_TEST_INPUT` (an output folder,
or a folder of images) for the GUI runs.

## Repo layout

```
setup.ps1                      creates venv + installs requirements.txt
all_code.py                    full-pipeline CLI (--gui opens the GUI)
pipeline_progress.py           progress lines and clean stop, used by the GUI
config_io.py                   saves edited config values without rewriting the file
config/pipeline_config.json    paths to each stage's own config + input_folder
config/<dataset>.json          the same, per dataset (TaS2005, Ta2009, TaS2010, TaS2011, TS34001)
flake_detection/                image -> candidate-flake scoring
  run.py  config.py  detector.py  ui.py  config/*.json
grid_preperation/                image -> CIF polygons -> placed in master template
  run.py  config.py  channel_selection.py  markers.py  calibration.py  polygons.py  cif_io.py  ui.py
  BaseGrid.cif  (gitignored -- supply your own, see Setup)
  crosshair_template.png
  data/channels_cache/           (gitignored -- disk cache, rebuilt on demand)
contact_placement/              placed flakes -> Hall/Ring/JJ contacts, cut masks, bond pads
  run.py  config.py  layout.py  search.py  hall.py  ring.py  jj.py  contacts.py  geometry.py  cif_export.py  ui.py  config/*.json
channels_model/                  color-cluster "which channels are real content" model
  train.py  model.py  dataset.py  matlab_clustering.py  export.py  config.py
  outputs/  (gitignored -- download from Drive, see Setup)
  data/     (gitignored -- your own training images/labels + disk cache)
gui/                             PySide6 desktop GUI (python -m gui)
  app.py  run_tab.py  config_tab.py  detect_test_tab.py  results_tab.py  history_tab.py  chip_grid_tab.py
  field_meta.py                  per-field GUI info: unit, limits, choices, basic/advanced
  form_menus.py                  which drop-down menu and category each setting is in
  services/                      profiles, pre-flight checks, runner, config schema, results, history
tests/                           tests for config_io and pipeline_progress
```
