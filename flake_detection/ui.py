"""
Interactive post-detection review UI for flake_detection.

Launched by flake_detection.run (and, if PipelineConfig.interactive also
allows it, all_code.py's orchestrator) immediately after detect_flakes()
finishes, when DetectionConfig.interactive_review is True -- see that
field's own docstring for the full flag semantics.

One chip image at a time, showing EVERY contour that cleared the size
filter for that image (FlakeMetrics.chosen, see detector.py -- includes
candidates rejected for touching the image border, low solidity/shape,
wrong color, or a low final score -- not just ones that already passed
everything) outlined in green (chosen) or red (rejected). Clicking a flake
toggles it -- reject a false positive, or rescue any near-miss regardless of
which stage it originally failed. Only contours that failed the size filter
(or the even smaller _MIN_DISPLAY_AREA noise floor above it) never become a
FlakeMetrics at all -- those are dust/noise/grid-marker debris in bulk, with
no geometry here to bring them back with.

"Unchoose All" rejects every flake in the current image (saved only on
Save Changes, like a click). The "Show markers" tick (M key) shades, at
alpha 0.5, every marker pixel (marker colour + bright crosshair arms; never
part of a flake) and, at alpha 0.25, the marker_dilation_px ring around them
(left out of isolation only) -- needs the DetectionConfig.

Per-image "Save Changes" rewrites that image's own contours/<stem>.json
(the exact file grid_preperation reads) and scores/<stem>.txt to the
currently-chosen flakes only, and rewrites the shared results.json (which
keeps every flake regardless of chosen, so a rejection is still visible
later). "Reset Changes" reverts the current image to whatever was last
saved to disk (or, if never saved this session, back to the all-chosen
state detect_flakes() originally wrote). "Skip All" ends the review outright
-- any image whose edits were never explicitly saved is left exactly as
detect_flakes() wrote it.

Deliberately no standalone disk-reload entry point: once a flake is
rejected and saved, its contour_px is gone from contours.json for good (by
design -- see write_contours_json), so re-opening a review from results.json
+ contours.json alone could not fully reconstruct every flake's geometry.
Within a single run this module only ever mutates the in-memory
FlakeMetrics objects detect_flakes() itself just produced, so no geometry
is ever actually lost during one review session.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .detector import (
    ImageResult, marker_masks, shade_markers, write_contours_json, write_results_json,
    write_scores_txt,
)

_GREEN = (0, 210, 0)    # BGR -- chosen
_RED = (0, 0, 230)      # BGR -- rejected
_FALLBACK_W = 1200      # used only for the very first render, before the
_FALLBACK_H = 900       # canvas widget has been mapped and has a real size


class FlakeReviewUI:
    def __init__(
        self,
        root: tk.Tk,
        all_results: list[ImageResult],
        reviewable: list[ImageResult],
        output_folder: Path,
        config=None,
    ):
        self.root = root
        self.config = config  # DetectionConfig; needed only for the "Show markers" overlay
        self.all_results = all_results
        self.images = reviewable
        self.output_folder = output_folder
        self.contours_dir = output_folder / 'contours'
        self.scores_dir = output_folder / 'scores'
        self.results_json_path = output_folder / 'results.json'

        self.idx = 0
        # Snapshot of {contour_index: chosen} last written to disk for each
        # image -- initially matches what detect_flakes() itself wrote
        # (every flake chosen), since that's the on-disk state before any
        # review edit happens.
        self.saved = [self._chosen_snapshot(i) for i in range(len(self.images))]

        self._photo: ImageTk.PhotoImage | None = None  # keep a live ref, Tk drops GC'd images
        self._scale = 1.0
        self._offset = (0, 0)
        self._bgr_cache: dict[int, np.ndarray] = {}
        self._marker_cache: dict[int, tuple | None] = {}
        self.show_markers = tk.BooleanVar(root, value=False)

        root.title("Flake Detection — Review")
        try:
            root.state('zoomed')  # Windows/most X11 WMs: maximize, keep window chrome
        except tk.TclError:
            root.geometry(f"{root.winfo_screenwidth()}x{root.winfo_screenheight()}+0+0")

        style = ttk.Style(root)
        style.configure('Arrow.TButton', font=('TkDefaultFont', 20, 'bold'))
        style.configure('Big.TButton', font=('TkDefaultFont', 13, 'bold'), padding=(24, 14))

        top = ttk.Frame(root, padding=6)
        top.pack(side='top', fill='x')
        self.title_label = ttk.Label(top, text="", font=('TkDefaultFont', 10, 'bold'))
        self.title_label.pack(side='left')
        self.dirty_label = ttk.Label(top, text="", foreground='#b00000')
        self.dirty_label.pack(side='left', padx=10)

        middle = ttk.Frame(root)
        middle.pack(side='top', fill='both', expand=True)
        ttk.Button(
            middle, text="◀", style='Arrow.TButton', command=self._prev,
        ).pack(side='left', fill='y', padx=4, pady=4)
        ttk.Button(
            middle, text="▶", style='Arrow.TButton', command=self._next,
        ).pack(side='right', fill='y', padx=4, pady=4)

        # Live chosen-flake counter, refreshed by every _render() (i.e. after
        # each click toggle, reset, or image change). Counts the in-memory
        # selections, saved or not.
        counter = ttk.Frame(middle, padding=(12, 8))
        counter.pack(side='right', fill='y')
        ttk.Label(counter, text="Chosen flakes", font=('TkDefaultFont', 12, 'bold')).pack(side='top')
        self.total_count_label = ttk.Label(
            counter, text="0", font=('TkDefaultFont', 36, 'bold'), foreground='#008c00',
        )
        self.total_count_label.pack(side='top', pady=(4, 0))
        self.total_of_label = ttk.Label(counter, text="", font=('TkDefaultFont', 10))
        self.total_of_label.pack(side='top')
        ttk.Separator(counter, orient='horizontal').pack(side='top', fill='x', pady=12)
        ttk.Label(counter, text="This image", font=('TkDefaultFont', 11, 'bold')).pack(side='top')
        self.image_count_label = ttk.Label(
            counter, text="0", font=('TkDefaultFont', 24, 'bold'), foreground='#008c00',
        )
        self.image_count_label.pack(side='top', pady=(4, 0))
        self.image_of_label = ttk.Label(counter, text="", font=('TkDefaultFont', 10))
        self.image_of_label.pack(side='top')

        self.canvas = tk.Canvas(middle, bg='black', highlightthickness=0)
        self.canvas.pack(side='left', fill='both', expand=True, padx=4, pady=4)
        self.canvas.bind('<Button-1>', self._on_click)
        self.canvas.bind('<Configure>', lambda e: self._render())

        # bind_all (not bind on a specific widget) so these fire regardless
        # of which widget currently has keyboard focus -- e.g. right after
        # clicking a flake on the canvas, or after clicking a button.
        root.bind_all('<Left>', lambda e: self._prev())
        root.bind_all('<Right>', lambda e: self._next())
        root.bind_all('<Return>', lambda e: self._save())
        root.bind_all('<KeyPress-m>', lambda e: self._toggle_markers())
        root.bind_all('<KeyPress-M>', lambda e: self._toggle_markers())

        bottom = ttk.Frame(root, padding=(6, 8))
        bottom.pack(side='top', fill='x')
        action_row = ttk.Frame(bottom)
        action_row.pack(side='top', pady=(0, 6))
        ttk.Button(
            action_row, text="Reset Changes", style='Big.TButton', command=self._reset,
        ).pack(side='left', padx=10)
        ttk.Button(
            action_row, text="Save Changes", style='Big.TButton', command=self._save,
        ).pack(side='left', padx=10)
        ttk.Button(action_row, text="Unchoose All", command=self._unchoose_all).pack(side='left', padx=10)
        marker_tick = ttk.Checkbutton(
            action_row, text="Show markers (M)", variable=self.show_markers, command=self._render,
        )
        marker_tick.pack(side='left', padx=10)
        if config is None or not config.marker_removal_enabled:
            marker_tick.state(['disabled'])
        skip_row = ttk.Frame(bottom)
        skip_row.pack(side='top')
        ttk.Button(skip_row, text="Save All & Continue", command=self._save_all).pack(side='left', padx=4)
        ttk.Button(skip_row, text="Skip All", command=self._skip_all).pack(side='left', padx=4)

        self.status = ttk.Label(
            root,
            text="Click a flake to toggle chosen (green) / rejected (red).  "
                 "←/→: prev/next image.  Enter: save changes.  M: show/hide marker pixels.",
            padding=(6, 0),
        )
        self.status.pack(side='top', fill='x')

        self._render()

    # -- current-image helpers ------------------------------------------

    @property
    def result(self) -> ImageResult:
        return self.images[self.idx]

    def _chosen_snapshot(self, idx: int) -> dict[int, bool]:
        return {f.contour_index: f.chosen for f in self.images[idx].flakes}

    def _is_dirty(self, idx: int) -> bool:
        return self._chosen_snapshot(idx) != self.saved[idx]

    # -- rendering --------------------------------------------------------

    def _load_image(self, idx: int) -> np.ndarray:
        if idx not in self._bgr_cache:
            img = cv2.imread(self.images[idx].image_path)
            if img is None:
                img = np.zeros((_FALLBACK_H, _FALLBACK_W, 3), dtype=np.uint8)
            self._bgr_cache[idx] = img
        return self._bgr_cache[idx]

    def _marker_mask(self, idx: int) -> np.ndarray | None:
        """The pixels detection removed as markers on image `idx` (same
        blur + mask as detect_flakes), or None when there is no config or
        marker removal is off."""
        if self.config is None:
            return None
        if idx not in self._marker_cache:
            self._marker_cache[idx] = marker_masks(self._load_image(idx), self.config)
        return self._marker_cache[idx]

    def _render(self) -> None:
        result = self.result
        image_bgr = self._load_image(self.idx).copy()

        if self.show_markers.get():
            image_bgr = shade_markers(image_bgr, self._marker_mask(self.idx))

        for f in result.flakes:
            color = _GREEN if f.chosen else _RED
            contour = np.array(f.contour_px, dtype=np.int32).reshape(-1, 1, 2)
            cv2.drawContours(image_bgr, [contour], -1, color, 2)

        h, w = image_bgr.shape[:2]
        # winfo_width/height report 1 before the window is first mapped --
        # fall back to a sane default for that one frame; every subsequent
        # render (including the one <Configure> fires once real geometry is
        # known) uses the canvas's actual, current size, so resizing the
        # window rescales the image to match.
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        canvas_w = canvas_w if canvas_w > 1 else _FALLBACK_W
        canvas_h = canvas_h if canvas_h > 1 else _FALLBACK_H
        scale = min(canvas_w / w, canvas_h / h)
        disp_w, disp_h = max(1, int(w * scale)), max(1, int(h * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image_bgr, (disp_w, disp_h), interpolation=interp)
        self._scale = scale
        self._offset = ((canvas_w - disp_w) // 2, (canvas_h - disp_h) // 2)

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self.canvas.delete('all')
        self.canvas.create_image(self._offset[0], self._offset[1], anchor='nw', image=self._photo)

        name = Path(result.image_path).name
        n_chosen = sum(1 for f in result.flakes if f.chosen)
        self.title_label.config(
            text=f"[{self.idx + 1}/{len(self.images)}] {name}  ({n_chosen}/{len(result.flakes)} chosen)"
        )
        self.dirty_label.config(text="unsaved changes" if self._is_dirty(self.idx) else "")

        total_chosen = sum(1 for r in self.images for f in r.flakes if f.chosen)
        total_flakes = sum(len(r.flakes) for r in self.images)
        self.total_count_label.config(text=str(total_chosen))
        self.total_of_label.config(text=f"of {total_flakes} candidates\nin {len(self.images)} images", justify='center')
        self.image_count_label.config(text=str(n_chosen))
        self.image_of_label.config(text=f"of {len(result.flakes)} candidates")

    # -- click handling -----------------------------------------------------

    def _on_click(self, event: tk.Event) -> None:
        ox, oy = self._offset
        px = (event.x - ox) / self._scale
        py = (event.y - oy) / self._scale

        best, best_area = None, None
        for f in self.result.flakes:
            contour = np.array(f.contour_px, dtype=np.int32).reshape(-1, 1, 2)
            if cv2.pointPolygonTest(contour, (px, py), False) >= 0:
                # Smallest-area match wins so a click inside two overlapping
                # / nested flakes hits the one actually on top visually.
                if best_area is None or f.area_px < best_area:
                    best, best_area = f, f.area_px
        if best is not None:
            best.chosen = not best.chosen
            self._render()

    # -- navigation / actions -----------------------------------------------

    def _goto(self, new_idx: int) -> None:
        if 0 <= new_idx < len(self.images):
            self.idx = new_idx
            self._render()

    def _prev(self) -> None:
        self._goto(self.idx - 1)

    def _next(self) -> None:
        self._goto(self.idx + 1)

    def _unchoose_all(self) -> None:
        """Reject every flake in the current image (not saved until Save Changes)."""
        for f in self.result.flakes:
            f.chosen = False
        self._render()

    def _toggle_markers(self) -> None:
        if self.config is not None and self.config.marker_removal_enabled:
            self.show_markers.set(not self.show_markers.get())
            self._render()

    def _reset(self) -> None:
        snapshot = self.saved[self.idx]
        for f in self.result.flakes:
            f.chosen = snapshot.get(f.contour_index, f.chosen)
        self._render()

    def _save_index(self, idx: int) -> None:
        """Write contours/scores for image `idx` only -- does NOT touch
        results.json (see _save/_save_all, which call this per image then
        write results.json once at the end)."""
        result = self.images[idx]
        self.contours_dir.mkdir(parents=True, exist_ok=True)
        self.scores_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(result.image_path).stem
        write_contours_json(result, self.contours_dir / f"{stem}.json")
        write_scores_txt(result, self.scores_dir / f"{stem}.txt")
        self.saved[idx] = self._chosen_snapshot(idx)

    def _save(self) -> None:
        self._save_index(self.idx)
        write_results_json(self.all_results, self.results_json_path)
        self.status.config(text=f"Saved {Path(self.result.image_path).stem}.")
        self._render()

    def _save_all(self) -> None:
        dirty = sum(1 for i in range(len(self.images)) if self._is_dirty(i))
        if dirty == 0:
            msg = "Nothing has changed since the last save. Finish reviewing and continue?"
        else:
            msg = f"Save changes on {dirty} image(s) and finish reviewing?"
        if not messagebox.askyesno("Save All & Continue — are you sure?", msg):
            return
        for i in range(len(self.images)):
            self._save_index(i)
        write_results_json(self.all_results, self.results_json_path)
        self.root.destroy()

    def _skip_all(self) -> None:
        dirty = sum(1 for i in range(len(self.images)) if self._is_dirty(i))
        if dirty:
            msg = (
                f"{dirty} image(s) have unsaved changes that will be discarded "
                f"(files stay as flake_detection originally wrote them).\n\nFinish review anyway?"
            )
        else:
            msg = "Finish reviewing and continue?"
        if messagebox.askyesno("Skip All — are you sure?", msg):
            self.root.destroy()


def review_results(results: list[ImageResult], output_folder: str | Path, config=None) -> None:
    """
    Launch the interactive review window over every image that has at least
    one scored candidate (chosen or not -- results only ever includes an
    image at all if it had a chosen flake or a dark spot, see detect_flakes,
    so this is effectively every image already flagged). Mutates
    FlakeMetrics.chosen in place; only images the user explicitly Saves get
    their on-disk files rewritten (see FlakeReviewUI). Blocks until the
    window is closed (Skip All, or the window's own close button).

    config (the DetectionConfig used) enables the "Show markers" overlay.
    """
    reviewable = sorted((r for r in results if r.flakes), key=lambda r: Path(r.image_path).name.lower())
    if not reviewable:
        print("No flakes to review — skipping interactive review.")
        return
    root = tk.Tk()
    FlakeReviewUI(root, results, reviewable, Path(output_folder), config)
    root.mainloop()


def maybe_review(results: list[ImageResult], output_folder: str | Path, config) -> None:
    """
    Launch review_results only if config.interactive_review is set. The
    single gate both flake_detection.run and all_code.py's orchestrator
    check, so a headless/scripted detect_flakes() call never pops a GUI
    unless the caller's own config explicitly asked for it.
    """
    if getattr(config, 'interactive_review', False):
        review_results(results, output_folder, config)
