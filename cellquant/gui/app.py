"""CellQuant desktop window.

Napari shows the image, object labels, and classification overlay. Every
analysis action goes through AnalysisController, which calls the same engine
as a batch run.
"""

from __future__ import annotations

import html
import json
import math
import re
import sys
import traceback
from pathlib import Path

import numpy as np
from qtpy.QtCore import QEvent, QObject, Qt, QSize, QThread, QTimer, Signal
from qtpy.QtGui import QColor, QPalette
from qtpy.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QToolButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cellquant import keep_awake
from cellquant.controller import AnalysisController, display_z, read_unfinished_run
from cellquant.count_area import outside
from cellquant.errors import CellQuantError, RecipeValidationError
from cellquant.export_folder import new_export_folder
from cellquant.gui import guide
from cellquant.segmentation import FULL_3D_FLOW_SMOOTH, FULL_3D_NITER, FULL_3D_TILE_OVERLAP, TILE_OVERLAP_RANGE
from napari import layers as napari_layers
from napari.utils.colormaps import DirectLabelColormap


def choose_existing_directory(parent: QWidget | None, caption: str, start: str = "") -> str:
    """Return one existing directory, or \"\" if the user cancels.

    On Windows the native folder dialog returns the folder whose contents you are
    looking at, not a child you only highlighted. Clicking E14.5 while still in
    the parent therefore saved the parent. Use Qt's own dialog there so the
    highlighted folder is what is returned.
    """

    dialog = QFileDialog(parent, caption, start)
    dialog.setFileMode(QFileDialog.Directory)
    dialog.setOption(QFileDialog.ShowDirsOnly, True)
    dialog.setOption(QFileDialog.DontResolveSymlinks, True)
    if sys.platform.startswith("win"):
        dialog.setOption(QFileDialog.DontUseNativeDialog, True)
    _label_new_folder_button(dialog)
    if not dialog.exec():
        return ""
    highlighted = _highlighted_directory(dialog)
    if highlighted:
        return highlighted
    selected = dialog.selectedFiles()
    if not selected:
        return ""
    return str(Path(selected[0]).expanduser().resolve())


def _label_new_folder_button(dialog: QFileDialog) -> None:
    """Qt's own folder dialog makes new folders with an unlabelled icon: add a named button beside Choose."""

    icon = dialog.findChild(QToolButton, "newFolderButton")
    buttons = dialog.findChild(QDialogButtonBox, "buttonBox")
    if icon is None or buttons is None:
        return
    button = buttons.addButton("New folder", QDialogButtonBox.ActionRole)
    button.setObjectName("namedNewFolderButton")
    button.setToolTip("Make a new folder in the folder shown, type its name, then Choose")
    button.clicked.connect(icon.click)


def _highlighted_directory(dialog: QFileDialog) -> str:
    """The one folder highlighted in the dialog's list, or "" when none is.

    Single-clicking a folder and pressing Choose could still return the folder
    being looked at (its parent), so the highlighted folder is read directly.
    """

    directory = Path(dialog.directory().absolutePath())
    for view in (dialog.findChild(QAbstractItemView, "listView"), dialog.findChild(QAbstractItemView, "treeView")):
        if view is None or view.selectionModel() is None:
            continue
        names = {index.data() for index in view.selectionModel().selectedRows(0)}
        if len(names) == 1:
            candidate = directory / str(names.pop())
            if candidate.is_dir():
                return str(candidate.expanduser().resolve())
    return ""


def folder_image_counts(folder: str | Path) -> list[tuple[str, int]]:
    """Images under folder, counted per top-level subfolder ("." for files directly inside)."""

    import os

    from cellquant.experiment import _EXPERIMENT_FOLDERS
    from cellquant.image import IMAGE_SUFFIXES

    root = Path(folder)
    counts: dict[str, int] = {}
    for current, subfolders, names in os.walk(root):
        subfolders[:] = sorted(name for name in subfolders if name not in _EXPERIMENT_FOLDERS)
        found = sum(1 for name in names if Path(name).suffix.lower() in IMAGE_SUFFIXES)
        if not found:
            continue
        relative = Path(current).relative_to(root).parts
        key = relative[0] if relative else "."
        counts[key] = counts.get(key, 0) + found
    return sorted(counts.items())


def launch(experiment_dir: str | Path | None = None) -> None:
    from cellquant import errorlog

    errorlog.setup_logging()
    import napari

    from cellquant.gui import graphics

    from qtpy.QtWidgets import QApplication

    try:
        viewer = napari.Viewer(title="CellQuant")
        drawing_works = graphics.drawing_works(viewer)
    except Exception as exc:
        if not graphics.is_graphics_error(exc):
            raise
        traceback.print_exc()
        drawing_works = False
    # No usable OpenGL: the launcher reopens CellQuant with software graphics.
    if not drawing_works and graphics.remember_software_graphics():
        print("CellQuant: this computer's graphics cannot draw the viewer. Reopening with software graphics.", flush=True)
        raise SystemExit(graphics.GRAPHICS_EXIT_CODE)
    graphics.watch_viewer_errors(QApplication.instance(), viewer)
    window = CellQuantWindow(viewer, experiment_dir)
    errorlog.install_hooks()  # napari may have installed its own hook since; log first, then pass on to it
    napari.run()
    if not window.wait_for_run_to_stop(_EXIT_WAIT_SECONDS):
        # Closed with Exit during a step that cannot stop part-way (Cellpose's whole-volume 3D step):
        # finished images are saved and the run is offered again, so the program ends without waiting.
        import logging
        import os

        from cellquant import result_cache

        result_cache.remove_spill_folder()
        _settings().sync()
        logging.getLogger("cellquant.gui").warning("Closed with Exit during a run; a step was still running.")
        errorlog.flush_session_log()  # os._exit skips atexit
        errorlog.shutdown_logging()
        sys.stdout.flush()
        os._exit(0)
    if graphics.restart_requested:
        raise SystemExit(graphics.GRAPHICS_EXIT_CODE)


_OBJECT_LAYERS = ("Object fills", "Objects", "Classification", "Object IDs")
# Closing with Exit during a run waits this long for it to stop after the current step.
_EXIT_WAIT_SECONDS = 20
# QSettings key: the experiment folder whose last run stopped part-way, offered when CellQuant starts.
_UNFINISHED_KEY = "run/unfinished_experiment"
# Polygons drawn in step 5; only objects whose center is inside them are counted.
COUNT_AREA_LAYER = "Count area"
# Step 5 examples mode: the objects marked positive or negative.
EXAMPLES_LAYER = "Examples"
# Polygons drawn in step 3; objects entirely inside them are deleted.
DELETE_AREA_LAYER = "Delete area"
SELECTED_LAYER = "Selected objects"

# How a classification compares a value with its threshold (shown text, recipe value).
COMPARISONS = (("above the cutoff (>)", "above"), ("at least the cutoff (≥)", "at_least"))


def channel_colormaps(loaded) -> list:
    """Each channel in the color stored in the file (black to that color); gray when the file has none.

    Channels are never given colors the file does not specify.
    """

    from napari.utils.colormaps import Colormap

    colors = list(loaded.channel_colors or ())
    maps = []
    for index in range(loaded.n_channels):
        color = colors[index] if index < len(colors) else None
        if color is None:
            maps.append("gray")
            continue
        red, green, blue = (float(value) for value in color)
        code = "#{:02x}{:02x}{:02x}".format(*(int(round(value * 255)) for value in (red, green, blue)))
        maps.append(Colormap(colors=[[0.0, 0.0, 0.0, 1.0], [red, green, blue, 1.0]], name=f"file color {code}"))
    return maps


def _set_layer(layer, **values) -> None:
    """Set napari layer properties, skipping those that already have the value: napari redraws on
    every set (showing a layer that is already shown rebuilds its overlays)."""

    for name, value in values.items():
        if getattr(layer, name) != value:
            setattr(layer, name, value)


def _initial_contrast(layer) -> None:
    """The contrast napari gives a newly added image layer of the same pixels."""

    try:
        if not isinstance(layer.data, np.ndarray):
            raise TypeError("not a plain array")
        limits = layer._calc_data_range()  # what napari's Image uses for new layers
    except Exception:  # noqa: BLE001 - another napari: its public reset
        layer.reset_contrast_limits_range()
        layer.reset_contrast_limits()
        return
    layer.contrast_limits_range = limits
    layer.contrast_limits = tuple(layer.contrast_limits_range)
    low, high = layer.contrast_limits_range
    layer.iso_threshold = low + (high - low) / 2


_DISPLAY_SETTINGS = ("opacity", "gamma", "blending")


def _channel_display_state(layer) -> dict:
    """What the View panel's reset puts back: the display settings a channel layer has as it is loaded."""

    state = {name: getattr(layer, name) for name in _DISPLAY_SETTINGS}
    state["contrast_limits_range"] = tuple(layer.contrast_limits_range)
    state["contrast_limits"] = tuple(layer.contrast_limits)
    return state


def enclosed(labels: np.ndarray, label: int) -> np.ndarray | None:
    """Pixels enclosed by the pixels numbered ``label``, in each 2D plane; None when it encloses nothing."""

    from scipy import ndimage

    mask = labels == label
    where = np.nonzero(mask)
    if not where[0].size:
        return None
    inside = np.zeros_like(mask)
    planes = sorted(set(zip(*where[:-2]))) if labels.ndim > 2 else [()]
    for plane in planes:
        drawn = mask[plane]
        rows, columns = np.nonzero(drawn)
        box = (slice(rows.min(), rows.max() + 1), slice(columns.min(), columns.max() + 1))
        holes = ndimage.binary_fill_holes(drawn[box]) & ~drawn[box]
        inside[plane][box] = holes
    return inside if inside.any() else None


def drawn_polygons(layer) -> list[list[list[float]]]:
    """Closed shapes in a napari Shapes layer as (row, column) polygons. Lines and paths have no area."""

    polygons = []
    for vertices, kind in zip(layer.data, layer.shape_type, strict=False):
        corners = np.asarray(vertices, dtype=float)[:, -2:]
        if kind == "ellipse" and len(corners) == 4:
            # napari stores an ellipse as the four corners of its bounding box.
            angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)[:, None]
            half_a, half_b = (corners[1] - corners[0]) / 2.0, (corners[2] - corners[1]) / 2.0
            corners = corners.mean(axis=0) + np.cos(angles) * half_a + np.sin(angles) * half_b
        elif kind not in ("polygon", "rectangle"):
            continue
        if len(corners) >= 3:
            polygons.append(corners.tolist())
    return polygons


def format_channel_labels(names, n_channels: int) -> list[str]:
    """Stable labels: 'Channel 1 = Green' or 'Channel 1' when the file has no name."""

    labels = []
    for index in range(n_channels):
        raw = ""
        if names is not None and index < len(names) and names[index]:
            raw = str(names[index]).strip()
        if raw and not re.fullmatch(r"Channel\s+\d+", raw, flags=re.I):
            labels.append(f"Channel {index + 1} = {raw}")
        else:
            labels.append(f"Channel {index + 1}")
    return labels


def channel_label(index: int, name) -> str:
    """'Channel 2 = AF647' for the channel at index 1."""

    return format_channel_labels([None] * index + [name], index + 1)[-1]


def format_channel_order_text(names, n_channels: int) -> str:
    return " · ".join(format_channel_labels(names, n_channels))


# Cellpose's own default for the smallest object, in pixels (2D and stitching).
DEFAULT_CELLPOSE_MIN_SIZE = 15

# Typical mammalian nucleus diameter users can adjust (µm). Area of a circle that wide ≈ 28 µm².
DEFAULT_NUCLEUS_DIAMETER_UM = 6.0
DEFAULT_MIN_AREA_UM2 = 5.0


# Dropdown wording: the saved value first, then the plain words shown for it.
METHOD_OPTIONS = (("cellpose", "Cellpose (AI model)"), ("classical", "Classical (fast, no GPU)"))
THRESHOLD_OPTIONS = (("otsu", "Automatic (Otsu)"), ("manual", "Manual threshold"))
AREA_UNIT_OPTIONS = (("px", "pixels"), ("um2", "µm²"))
REGION_OPTIONS = (
    ("object", "Whole object"),
    ("eroded_object", "Object shrunk inward"),
    ("expanded_object", "Object grown outward"),
    ("ring", "Ring around the object"),
)
STATISTIC_OPTIONS = (
    ("mean", "Mean brightness"),
    ("median", "Median brightness"),
    ("min", "Minimum brightness"),
    ("max", "Maximum brightness"),
    ("std", "Brightness spread (standard deviation)"),
    ("integrated", "Total brightness (integrated)"),
    ("area", "Area"),
    ("equivalent_diameter", "Equivalent diameter"),
    ("centroid_x", "Center X"),
    ("centroid_y", "Center Y"),
    ("percent_above", "Percent of pixels above a level"),
)
# How a saved statistic reads in lists: the choices above, and the one step 4's "By overlap" makes (not a choice to add by hand).
STATISTIC_NAMES = (*STATISTIC_OPTIONS, ("object_overlap", "Percent of the object inside another analysis's objects"), ("by_hand", "set by hand"))
BACKGROUND_OPTIONS = (
    ("none", "None"),
    ("global", "Subtract image background"),
    ("local_ring", "Subtract local background (ring)"),
)


def _option_text(options, value) -> str:
    """The plain words shown for a saved value (the value itself when it has none)."""

    return next((text for key, text in options if key == value), str(value))


def _measurement_text(controller, measurement) -> str:
    """For example 'OTX2: Mean brightness, Whole object'."""

    return (
        f"{controller._channel_name(int(measurement.channel))}: "
        f"{_option_text(STATISTIC_NAMES, measurement.statistic)}, {_option_text(REGION_OPTIONS, measurement.region.type)}"
    )


def _fill_options(box: QComboBox, options) -> None:
    for value, text in options:
        box.addItem(text, value)


def _choose(box: QComboBox, value) -> None:
    index = box.findData(value)
    if index >= 0:
        box.setCurrentIndex(index)


def _show_row(form: QFormLayout, field: QWidget, visible: bool) -> None:
    """Show or hide one form row, its label included."""

    field.setVisible(visible)
    label = form.labelForField(field)
    if label is not None:
        label.setVisible(visible)


# Classification colors: one pair for every marker, remembered on this computer.
# Green and magenta: told apart with red-green color blindness, unlike green and red.
DEFAULT_POSITIVE_COLOR = "#26bf59"
DEFAULT_NEGATIVE_COLOR = "#d43fd4"


def _settings():
    from qtpy.QtCore import QSettings

    return QSettings("CellQuant", "CellQuant")


def classification_colors() -> tuple[str, str]:
    """(positive, negative) colors as #rrggbb."""

    try:
        settings = _settings()
        positive = str(settings.value("review/positive_color", DEFAULT_POSITIVE_COLOR))
        negative = str(settings.value("review/negative_color", DEFAULT_NEGATIVE_COLOR))
    except Exception:  # noqa: BLE001 - settings unreadable: use the defaults
        return DEFAULT_POSITIVE_COLOR, DEFAULT_NEGATIVE_COLOR
    valid = [value if QColor(value).isValid() else default for value, default in ((positive, DEFAULT_POSITIVE_COLOR), (negative, DEFAULT_NEGATIVE_COLOR))]
    return valid[0], valid[1]


# 64 common colors (CSS names) the object masks can be limited to; none picked = every object its own color.
MASK_PALETTE = (
    "#ff0000", "#ff4500", "#ff8c00", "#ffa500", "#ffd700", "#ffff00", "#adff2f", "#7fff00",
    "#00ff00", "#32cd32", "#008000", "#006400", "#00fa9a", "#20b2aa", "#00ffff", "#40e0d0",
    "#008b8b", "#00bfff", "#1e90ff", "#0000ff", "#0000cd", "#000080", "#4169e1", "#6a5acd",
    "#8a2be2", "#800080", "#9400d3", "#ba55d3", "#ff00ff", "#ff69b4", "#ff1493", "#c71585",
    "#dc143c", "#b22222", "#8b0000", "#a52a2a", "#800000", "#cd5c5c", "#f08080", "#fa8072",
    "#ffa07a", "#e9967a", "#d2691e", "#8b4513", "#a0522d", "#cd853f", "#deb887", "#f4a460",
    "#bdb76b", "#808000", "#6b8e23", "#556b2f", "#8fbc8f", "#2e8b57", "#5f9ea0", "#4682b4",
    "#87ceeb", "#b0c4de", "#dda0dd", "#ffc0cb", "#ffffff", "#c0c0c0", "#808080", "#000000",
)


def mask_colors() -> list[str]:
    """Colors the object masks cycle through as #rrggbb; empty = every object its own color."""

    try:
        saved = _settings().value("view/mask_colors", "")
    except Exception:  # noqa: BLE001 - settings unreadable: use the default
        return []
    # Some QSettings backends hand a comma-containing string back as a list; saved with ";" to avoid that.
    items = [str(item) for item in saved] if isinstance(saved, (list, tuple)) else str(saved).replace(",", ";").split(";")
    return [value for value in items if value in MASK_PALETTE]


def mask_colormap(colors: list[str]):
    """napari's usual random-looking object colors for none, else the chosen colors in turn."""

    from napari.utils.colormaps import CyclicLabelColormap, label_colormap

    if not colors:
        return label_colormap()
    rows = [(0.0, 0.0, 0.0, 0.0)] + [(c.redF(), c.greenF(), c.blueF(), 1.0) for c in map(QColor, colors)]
    return CyclicLabelColormap(colors=np.array(rows), background_value=0)


def classification_outline() -> bool:
    """Whether the positive/negative overlay shows object outlines only (default) or filled objects."""

    try:
        return str(_settings().value("review/classification_style", "outline")) != "fill"
    except Exception:  # noqa: BLE001 - settings unreadable: use the default
        return True


# Outline colors for the other analysis's objects in step 5, tried in turn: the first one that is not close to the
# positive and negative colors or to the mask colors chosen in step 3 is used.
OTHER_OBJECTS_COLORS = ("#ffd700", "#00ffff", "#ff8c00", "#ffffff")


def other_objects_color() -> str:
    """The outline color of the other analysis's objects (as #rrggbb), apart from every color the objects can have."""

    taken = [QColor(color) for color in (*classification_colors(), *mask_colors())]

    def gap(color: str) -> float:
        value = QColor(color)
        return min(((value.red() - t.red()) ** 2 + (value.green() - t.green()) ** 2 + (value.blue() - t.blue()) ** 2) ** 0.5 for t in taken)

    return next((color for color in OTHER_OBJECTS_COLORS if gap(color) >= 120), max(OTHER_OBJECTS_COLORS, key=gap))


def save_classification_style(outline: bool) -> None:
    _settings().setValue("review/classification_style", "outline" if outline else "fill")


def keep_awake_preferred() -> bool:
    try:
        return str(_settings().value("run/keep_awake", "true")).lower() == "true"
    except Exception:  # noqa: BLE001 - settings unreadable: use the default
        return True


def show_all_channels_preferred() -> bool:
    """Whether a segmented image opens with every channel visible (default: only the segmented one)."""

    try:
        return str(_settings().value("view/show_all_channels", "false")).lower() == "true"
    except Exception:  # noqa: BLE001 - settings unreadable: use the default
        return False


def save_show_all_channels(on: bool) -> None:
    _settings().setValue("view/show_all_channels", "true" if on else "false")


def save_keep_awake(on: bool) -> None:
    _settings().setValue("run/keep_awake", "true" if on else "false")


def save_classification_colors(positive: str, negative: str) -> None:
    settings = _settings()
    settings.setValue("review/positive_color", positive)
    settings.setValue("review/negative_color", negative)


def _rgba(color: str) -> np.ndarray:
    value = QColor(color)
    return np.array([value.redF(), value.greenF(), value.blueF(), 1.0], dtype=np.float32)


def _size_flag(name: str):
    policy = getattr(QSizePolicy, "Policy", QSizePolicy)
    return getattr(policy, name)


def release_window_size(viewer) -> None:
    """Keep the napari window free to resize.

    A large image or a wide file-name column makes a child widget report a
    huge minimum size. Qt then refuses to shrink the window. Reset those
    floors so the window can always be resized.
    """

    window = getattr(getattr(viewer, "window", None), "_qt_window", None)
    if window is None:
        return
    unbounded = QSize(16_777_215, 16_777_215)
    window.setMinimumSize(320, 240)
    window.setMaximumSize(unbounded)
    expanding = _size_flag("Expanding")
    targets = []
    qt_viewer = getattr(viewer.window, "_qt_viewer", None)
    if qt_viewer is not None:
        targets.append(qt_viewer)
        native = getattr(getattr(qt_viewer, "canvas", None), "native", None)
        if native is not None:
            targets.append(native)
    for widget in targets:
        widget.setMinimumSize(0, 0)
        widget.setMaximumSize(unbounded)
        widget.setSizePolicy(expanding, expanding)
    window.setSizePolicy(expanding, expanding)


_IMAGE_KINDS = {".nd2": "nd2", ".tif": "tiff", ".tiff": "tiff"}
_KIND_LABELS = {"nd2": "ND2", "tiff": "TIFF"}


def scan_images(folder: str | Path, cancelled=None) -> list[tuple[str, dict[str, int]]] | None:
    """Images under ``folder`` by top-level subfolder and file type ("." for files directly inside).

    Returns None when ``cancelled()`` turned true part-way: a big or network folder can take a long time to walk.
    """

    import os

    from cellquant.experiment import _EXPERIMENT_FOLDERS

    root = Path(folder)
    counts: dict[str, dict[str, int]] = {}
    for current, subfolders, names in os.walk(root):
        if cancelled is not None and cancelled():
            return None
        subfolders[:] = sorted(name for name in subfolders if name not in _EXPERIMENT_FOLDERS)
        relative = Path(current).relative_to(root).parts
        key = relative[0] if relative else "."
        for name in names:
            kind = _IMAGE_KINDS.get(Path(name).suffix.lower())
            if kind:
                counts.setdefault(key, {"nd2": 0, "tiff": 0})[kind] += 1
    return sorted(counts.items())


def suggested_results_folder(images: str | Path) -> str:
    """Beside the image folder, never inside it: "<parent>/<image folder name> CellQuant results"."""

    path = Path(images).expanduser()
    if not path.name or path.parent == path:
        return ""  # a drive root has no name to build one from
    return str(path.parent / f"{path.name} CellQuant results")


class _FolderScan(QObject):
    """Checks and counts an image folder off the interface thread, and says so by signal."""

    checked = Signal(int, bool)  # (request, the folder exists)
    counted = Signal(int, object)  # (request, scan_images result)

    def __init__(self, current) -> None:
        super().__init__()
        self._current = current  # the number of the latest request; older ones stop

    def start(self, request: int, folder: str) -> None:
        import threading

        threading.Thread(target=self._work, args=(request, folder), daemon=True).start()

    def _work(self, request: int, folder: str) -> None:
        stale = lambda: self._current() != request  # noqa: E731
        try:
            try:
                exists = Path(folder).expanduser().is_dir()
            except OSError:
                exists = False
            if stale():
                return
            self.checked.emit(request, exists)
            if not exists:
                return
            try:
                found = scan_images(Path(folder).expanduser(), stale)
            except OSError:
                found = []
            if found is not None and not stale():
                self.counted.emit(request, found)
        except RuntimeError:
            pass  # the dialog closed meanwhile


_NOTE_STYLES = {
    "info": "QLabel { background: rgba(60, 130, 220, 0.10); border-radius: 6px; padding: 6px; }",
    "warn": "QLabel { background: rgba(217, 164, 0, 0.18); border-radius: 6px; padding: 6px; }",
    "error": "QLabel { background: rgba(200, 50, 50, 0.22); border-radius: 6px; padding: 6px; }",
}


class NewExperimentDialog(QDialog):
    """Ask for the image folder and the results folder separately."""

    _DEBOUNCE_MS = 250  # typing a path scans only once the typing pauses

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New experiment")
        self.setMinimumWidth(560)
        self._generation = 0  # the number of the latest scan request; see _FolderScan
        self._scan_state: str | None = None  # None (no folder typed), "pending", "ok" or "missing"
        self._found: list[tuple[str, dict[str, int]]] | None = None
        self._results_touched = False  # once the user edits the results folder, it is no longer suggested
        self._suggested = ""
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit()
        self.name.setPlaceholderText("e.g. P7 OTX2 counts")
        self.name.setToolTip("A name for this experiment. It is shown in the window and saved with the experiment.")
        self.images = QLineEdit()
        self.images.setToolTip(
            "Only read, never changed. This folder and its subfolders are scanned, not folders beside it.\n"
            "After Browse, check the blue box shows the folder you meant (for example …\\E14.5_E17.5, "
            "not the parent that also holds P0_P21). Hover it for the count in each subfolder.\n"
            "You can leave out individual images in step 1 after they are listed."
        )
        self.results = QLineEdit()
        self.results.setToolTip(
            "Runs, measurements and exports are written here. Suggested beside the image folder until you type "
            "your own. Pick the image folder only if you want results next to the images."
        )
        form.addRow("Experiment name", self.name)
        form.addRow("Image folder", self._browse_row(self.images, self._pick_images, "Choose the folder of images in a file window."))
        self.images_check = QLabel("")
        self.images_check.setWordWrap(True)
        self.images_check.setTextFormat(Qt.RichText)
        form.addRow("", self.images_check)
        form.addRow("Results folder", self._browse_row(self.results, self._pick_results, "Choose the folder for the results in a file window."))
        self.results_check = QLabel("")
        self.results_check.setWordWrap(True)
        self.results_check.setTextFormat(Qt.RichText)
        form.addRow("", self.results_check)
        types = QHBoxLayout()
        self.use_nd2 = QCheckBox("ND2 files")
        self.use_tiff = QCheckBox("TIFF files")
        self.use_nd2.setToolTip("Include ND2 files when looking for images in the image folder.")
        self.use_tiff.setToolTip("Include TIFF files (.tif, .tiff) when looking for images in the image folder.")
        for box in (self.use_nd2, self.use_tiff):
            box.setChecked(True)
            types.addWidget(box)
        types.addStretch(1)
        types_box = QWidget()
        types_box.setLayout(types)
        types.setContentsMargins(0, 0, 0, 0)
        form.addRow("Look for", types_box)
        self.types_check = QLabel("")
        self.types_check.setWordWrap(True)
        form.addRow("", self.types_check)
        layout.addLayout(form)
        self._scan = _FolderScan(lambda: self._generation)
        self._scan.setParent(self)
        self._scan.checked.connect(self._on_checked)
        self._scan.counted.connect(self._on_counted)
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(self._DEBOUNCE_MS)
        self._debounce.timeout.connect(self._start_scan)
        self.images.textChanged.connect(self._images_changed)
        self.results.textEdited.connect(self._results_edited)
        self.results.textChanged.connect(lambda _text: self._update_ok())
        for box in (self.use_nd2, self.use_tiff):
            box.toggled.connect(lambda _checked: self._types_changed())
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        self.ok_button = buttons.button(QDialogButtonBox.Ok)
        self.ok_button.setToolTip("Create the experiment and open it.")
        buttons.button(QDialogButtonBox.Cancel).setToolTip("Close without creating an experiment.")
        layout.addWidget(buttons)
        self._show_images_note()
        self._update_ok()

    def experiment_name(self) -> str:
        return self.name.text().strip() or "Experiment"

    def images_folder(self) -> str:
        return self.images.text().strip()

    def results_folder(self) -> str:
        return self.results.text().strip()

    def overwrite_results(self) -> bool:
        """True when the user chose to overwrite earlier CellQuant results in the results folder."""

        return getattr(self, "_overwrite", False)

    def file_types(self) -> list[str]:
        return [kind for box, kind in ((self.use_nd2, "nd2"), (self.use_tiff, "tiff")) if box.isChecked()]

    def scanning(self) -> bool:
        """True while the image folder is still being checked or counted."""

        return self._scan_state == "pending" or (self._scan_state == "ok" and self._found is None)

    def done(self, result: int) -> None:
        self._generation += 1  # a scan still running stops
        self._debounce.stop()
        super().done(result)

    def _browse_row(self, field: QLineEdit, slot, tip: str) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(field)
        button = QPushButton("Browse…")
        button.setToolTip(tip)
        button.clicked.connect(slot)
        layout.addWidget(button)
        return row

    # -- the image folder: checked and counted in the background, shown as soon as it is typed or picked --------

    def _images_changed(self, _text: str = "") -> None:
        self._generation += 1
        self._found = None
        self._scan_state = "pending" if self.images.text().strip() else None
        if self._scan_state is None:
            self._debounce.stop()
            self._forget_suggestion()
        else:
            self._debounce.start()
        self._show_images_note()
        self._update_ok()

    def _start_scan(self) -> None:
        folder = self.images.text().strip()
        if folder:
            self._scan.start(self._generation, folder)

    def _on_checked(self, request: int, exists: bool) -> None:
        if request != self._generation:
            return
        self._scan_state = "ok" if exists else "missing"
        if exists:
            self._suggest_results()
        else:
            self._forget_suggestion()
        self._show_images_note()
        self._update_ok()

    def _on_counted(self, request: int, found) -> None:
        if request != self._generation:
            return
        self._found = list(found)
        self._show_images_note()

    def _types_changed(self) -> None:
        self._show_images_note()
        self._update_ok()

    def _show_images_note(self) -> None:
        images = self.images.text().strip()
        label = self.images_check
        label.setToolTip("")
        if not images:
            return self._say(label, "No image folder yet. You can also add images in step 1 afterwards.", "info")
        path = Path(images).expanduser()
        name = html.escape(path.name or str(path))
        if self._scan_state == "missing":
            return self._say(label, f"Not a folder: {html.escape(images)}. Check the spelling, or click Browse…", "error")
        if self._scan_state == "pending" or self._found is None:
            return self._say(label, f"Counting images in <b>{name}</b> and its subfolders…", "info")
        types = self.file_types()
        totals = {kind: sum(counts[kind] for _, counts in self._found) for kind in ("nd2", "tiff")}
        total = sum(totals[kind] for kind in types)
        left_out = [f"{totals[kind]} {_KIND_LABELS[kind]}" for kind in ("nd2", "tiff") if kind not in types and totals[kind]]
        extra = f" ({' and '.join(left_out)} not ticked, left out)" if left_out else ""
        lines = [
            f"{'(directly in this folder)' if key == '.' else key}: {sum(counts[kind] for kind in types)}"
            for key, counts in self._found
            if sum(counts[kind] for kind in types)
        ]
        label.setToolTip("\n".join([str(path), *lines]) if lines else str(path))
        if not total:
            kinds = " or ".join(_KIND_LABELS[kind] for kind in types) or "ND2 or TIFF"
            return self._say(label, f"No {kinds} images found in <b>{name}</b> or its subfolders{extra}. Check this is the right folder.", "warn")
        parts = ", ".join(f"{totals[kind]} {_KIND_LABELS[kind]}" for kind in types if totals[kind])
        self._say(label, f"Found <b>{total} image{'' if total == 1 else 's'}</b> ({parts}) in <b>{name}</b> and its subfolders{extra}", "info")

    @staticmethod
    def _say(label: QLabel, text: str, kind: str) -> None:
        label.setText(text)
        label.setStyleSheet(_NOTE_STYLES[kind] if text else "")
        label.setVisible(bool(text))

    # -- the results folder: suggested beside the images until the user types one ------------------------------

    def _suggest_results(self) -> None:
        if self._results_touched:
            return
        self._suggested = suggested_results_folder(self.images.text().strip())
        self.results.setText(self._suggested)  # setText does not count as the user editing it

    def _forget_suggestion(self) -> None:
        if not self._results_touched and self._suggested and self.results.text() == self._suggested:
            self.results.setText("")
        self._suggested = ""

    def _results_edited(self, text: str) -> None:
        self._results_touched = bool(text.strip())  # emptied again: suggest once more

    def _update_ok(self) -> None:
        results = self.results.text().strip()
        not_a_folder = bool(results) and Path(results).expanduser().is_file()
        self._say(self.results_check, f"Not a folder: {html.escape(results)}" if not_a_folder else "", "error")
        no_types = not self.file_types()
        self._say(self.types_check, "Tick ND2 files, TIFF files, or both." if no_types else "", "error")
        blocked = not results or no_types or self._scan_state == "missing" or not_a_folder
        self.ok_button.setEnabled(not blocked)
        why = "Choose a results folder." if not results else "Fix the red note first." if blocked else ""
        self.ok_button.setToolTip(why)

    def _pick_images(self) -> None:
        folder = choose_existing_directory(
            self,
            "Select the image folder (highlight it, then Choose)",
            self.images.text().strip(),
        )
        if not folder:
            return
        self.images.setText(folder)
        self._debounce.stop()
        self._start_scan()  # picked, not typed: no need to wait for the typing to pause

    def _pick_results(self) -> None:
        folder = choose_existing_directory(
            self,
            "Select the results folder (highlight it, then Choose)",
            self.results.text().strip(),
        )
        if folder:
            self._results_touched = True
            self.results.setText(folder)

    def _accept(self) -> None:
        results = self.results.text().strip()
        if not results:
            QMessageBox.warning(self, "Results folder", "Choose a folder for the results.")
            return
        if not self.file_types():
            QMessageBox.warning(self, "File types", "Tick ND2 files, TIFF files, or both.")
            return
        self._overwrite = False
        choice = ask_overwrite_or_new_folder(self, results)
        if choice is None:
            return
        if choice == "overwrite":
            self._overwrite = True
        elif choice != results:
            results = choice
            self.results.setText(choice)
        images = self.images.text().strip()
        if images and not Path(images).is_dir():
            QMessageBox.warning(self, "Image folder", f"This image folder could not be found:\n{images}")
            return
        if images and results_inside_images(images, results):
            answer = QMessageBox.question(
                self,
                "Save results with the images?",
                f"{results}\n\nThis is inside the image folder. Images are never changed. Save results there?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        self.accept()


def results_inside_images(images: str | Path, results: str | Path) -> bool:
    """True when the results folder is the image folder or one of its subfolders."""

    try:
        image_root = Path(images).expanduser().resolve()
        result_root = Path(results).expanduser().resolve()
    except OSError:
        return False
    return result_root == image_root or image_root in result_root.parents


def free_folder_beside(folder: str | Path) -> Path:
    """A folder name next to ``folder`` that is not taken yet: "Results 2", "Results 3", ..."""

    path = Path(folder).expanduser()
    number = 2
    while (candidate := path.with_name(f"{path.name} {number}")).exists():
        number += 1
    return candidate


def ask_overwrite_or_new_folder(parent: QWidget | None, results: str | Path) -> str | None:
    """The results folder holds outputs of an earlier CellQuant run: ask what to do.

    Returns "overwrite", the path of a new folder to use instead, or None to choose again.
    A folder without CellQuant outputs is returned unchanged without asking.
    """

    from cellquant.experiment import experiment_files

    folder = Path(results).expanduser()
    found = experiment_files(folder)
    if not found:
        return str(results)
    images = existing_experiment_images(folder)
    listed = ", ".join(f"{path.name}/" if path.is_dir() else path.name for path in found)
    about = f"Images: {images}\n" if images else ""
    new_folder = free_folder_beside(folder)
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Question)
    box.setWindowTitle("Folder has CellQuant results")
    box.setText(f"{folder.name} already has results from an earlier CellQuant run.")
    box.setInformativeText(
        f"{about}Found: {listed}\n\n"
        f"Overwrite deletes these, with their edits and approvals. Other files and the images are kept.\n"
        f"Create new folder saves to {new_folder.name} instead."
    )
    create = box.addButton("Create new folder", QMessageBox.AcceptRole)
    create.setToolTip(str(new_folder))
    overwrite = box.addButton("Overwrite", QMessageBox.DestructiveRole)
    overwrite.setToolTip(f"Delete the earlier CellQuant results in {folder}")
    cancel = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(create)
    box.setEscapeButton(cancel)
    box.exec()
    clicked = box.clickedButton()
    if clicked is overwrite:
        return "overwrite"
    if clicked is create:
        return str(new_folder)
    return None


def existing_experiment_images(results: str | Path) -> str | None:
    """The image folder of an experiment already saved in results, or None when there is none.

    Starting a new experiment there would reopen that one and list its images,
    not the ones in the folder just chosen.
    """

    path = Path(results).expanduser() / "experiment.json"
    if not path.is_file():
        return None
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("input_directory") or "")
    except (OSError, ValueError, AttributeError):
        return ""


# The keys CellQuant binds (see Footer, where they are set up). Only keys that really do something are listed.
SHORTCUTS = (
    ("PgUp / PgDn", "Show the previous / next image. Works anywhere in the window."),
    ("A", "Approve this image and open the next one to check (step 5). Not while typing in a box."),
    ("Ctrl+Z", "Undo the last edit (step 3). Not while typing in a box."),
    ("Esc", "Leave Delete objects, Select objects or the circle tools (step 3), or Mark + / Mark − (step 5)."),
    ("Ctrl+V", "Paste cells copied from a spreadsheet into the image list (step 1)."),
    ("Right mouse button + drag", "Move the image in the viewer, whatever tool is on. A plain right click does nothing new."),
)


def pan_camera(viewer, start, position, dims_displayed) -> None:
    """Move the view so the world point `start` comes back under the cursor, now at world point `position`. View only: no data is touched.

    Using world points (not screen pixels) keeps it right for a rotated or 3D view."""

    shift = np.asarray(start, dtype=float) - np.asarray(position, dtype=float)
    shown = list(dims_displayed)
    center = list(viewer.camera.center)
    offset = len(center) - len(shown)
    for k, axis in enumerate(shown):
        if offset + k >= 0 and axis < len(shift):
            center[offset + k] += float(shift[axis])
    viewer.camera.center = tuple(center)


class RightButtonPan(QObject):
    """Hold the right mouse button and drag to move the view, whichever tool is active; a plain right click does nothing.

    It sits on the canvas widget itself and keeps every right-button event to itself, so neither the active tool or layer
    (napari's or CellQuant's, including ones added later) nor the camera's own right-drag zoom ever sees one."""

    def __init__(self, viewer) -> None:
        super().__init__(viewer.window._qt_viewer.canvas.native)
        self.viewer = viewer
        self._start = None  # (world point under the cursor at the press, viewbox) while a right drag is on

    def _world(self, event, view=None):
        canvas = self.viewer.window._qt_viewer.canvas
        pos = (event.position().x(), event.position().y())
        if not hasattr(canvas, "_get_viewbox_at"):
            return canvas._map_canvas2world(pos), None  # napari 0.5: one view, mapped without naming it
        if view is None:
            view, _coords = canvas._get_viewbox_at(np.asarray(pos))
            view = view if view is not None else canvas.view
        return canvas._map_canvas2world(pos, view), view

    def eventFilter(self, obj, event) -> bool:
        kind = event.type()
        if kind not in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick, QEvent.MouseMove, QEvent.MouseButtonRelease):
            return False
        right = Qt.MouseButton.RightButton
        if kind in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick) and event.button() == right:
            # With another button already down (a left drag in progress) the right button only stays out of its way.
            if event.buttons() == right:
                try:
                    self._start = self._world(event)
                except Exception:  # noqa: BLE001 - no view to map into (no layers yet): nothing to move
                    self._start = None
            return True
        if kind == QEvent.MouseButtonRelease and event.button() == right:
            self._start = None
            return True
        if self._start is not None and not event.buttons() & right:
            self._start = None  # the release went elsewhere
        if self._start is None:
            return kind == QEvent.MouseMove and event.buttons() == right  # the right button alone is down but nothing to move
        if kind == QEvent.MouseMove:
            start, view = self._start
            position, _view = self._world(event, view)
            pan_camera(self.viewer, start, position, self.viewer.dims.displayed)
        return True


def bind_right_button_pan(viewer) -> None:
    native = viewer.window._qt_viewer.canvas.native
    if native.findChild(RightButtonPan) is None:
        native.installEventFilter(RightButtonPan(viewer))


class ShortcutsWindow(QDialog):
    """The keyboard shortcuts. Not modal: it can stay open while you work."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        self.setModal(False)
        layout = QVBoxLayout(self)
        self.table = QTableWidget(len(SHORTCUTS), 2)
        self.table.setHorizontalHeaderLabels(["Key", "What it does"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setWordWrap(True)
        self.table.setTextElideMode(Qt.ElideNone)
        for row, (key, what) in enumerate(SHORTCUTS):
            self.table.setItem(row, 0, QTableWidgetItem(key))
            self.table.setItem(row, 1, QTableWidgetItem(what))
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)
        self.resize(620, 60 + 44 * (len(SHORTCUTS) + 1))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.table.resizeRowsToContents()  # wrapped text needs the final column width


class CellQuantWindow:
    def __init__(self, viewer, experiment_dir: str | Path | None = None):
        self.viewer = viewer
        bind_right_button_pan(viewer)
        self.controller: AnalysisController | None = None
        self._glossary_window = None
        self._edit_cells = None  # step 5 Override calls window, made when first opened
        self._quantanalysis = None  # the QuantAnalysis statistics window, made on first use
        self._folder_lock = None  # this window's hold on the open experiment folder
        self._problem_text = ""  # what the Problem box shows now, for Copy details
        self._problem_bridge = _ProblemBridge()  # unexpected errors from any thread reach the Problem box on this one
        self._problem_bridge.raised.connect(self.show_error)
        from cellquant import errorlog

        errorlog.set_problem_handler(self._problem_bridge.raised.emit)
        self._managed: set[str] = set()
        self._contrast_hooks: dict[str, object] = {}  # channel layer name -> its contrast callback
        self._name_hooks: dict[str, object] = {}  # channel layer name -> the callback for the user renaming it
        self._naming_layer = False  # True while CellQuant itself names a channel layer
        self._ids_image_id: str | None = None  # image whose object numbers the Object IDs layer shows
        self._other_objects_name: str | None = None  # the layer showing another analysis's objects in step 5 (not a managed layer)
        self._other_objects_data = None  # the labels it shows
        self._channel_defaults: dict[str, object] = {}  # channel layer name -> colormap from the file
        self._display_defaults: dict[str, dict] = {}  # channel layer name -> its display settings as loaded (see _channel_display_state)
        self._mask_colors_set: dict[str, tuple] = {}  # object layer name -> (colors, layer, colormap) last set
        self._nav_ids: list[str] = []
        self._nav_index = 0
        self._batch: BatchWorker | None = None
        self._job: CallWorker | None = None
        self._shown_image_id: str | None = None
        self._pixel_scale: tuple[float, float, float] | None = None  # (z, y, x) in µm for the shown image (z None: no Z step, stays 1 px); None: pixels
        # While a cutoff slider moves, the step 4 Markers table is refilled once the movement stops (see show_classification).
        self._cutoff_settle = QTimer()
        self._cutoff_settle.setSingleShot(True)
        self._cutoff_settle.setInterval(250)
        self._cutoff_settle.timeout.connect(self.settle_cutoff)
        self._settle_due = False
        self._shown_z: tuple[str | None, int | None] = (None, None)
        self._labels_image_id: str | None = None  # image the Objects layer holds
        self._wanted_image_id: str | None = None
        self._marker_tries: set[tuple[str, str]] = set()  # (image, settings) whose missing markers were measured once
        self._loader: CallWorker | None = None
        self._preloader: CallWorker | None = None
        self._building = False
        # True while work runs that switches between analyses (Run all analyses, Export all analyses):
        # the settings pages and image navigation are locked, since they would show another analysis.
        self._exclusive = False
        self._show_note: str | None = None  # said before "Showing <image>" once the next image is shown, e.g. "Approved."
        self._nav_filter: str | None = None  # e.g. "failed images" while Previous / Next go through only those
        self._tabs = QTabWidget()
        self._experiment_panel = ExperimentPanel(self)
        self._objects_panel = ObjectsPanel(self)
        self._edit_panel = EditPanel(self)
        self._measurements_panel = MeasurementsPanel(self)
        self._review_panel = ReviewPanel(self)
        self._results_panel = ResultsPanel(self)
        self._exported_to: Path | None = None
        # Guidance for first-time users: a Start tab, then one numbered page per step.
        self._start_page = guide.StartPage(self)
        self._marker_setup = guide.MarkerSetup(self)
        self._hand_class_setup = guide.HandClassSetup(self)
        step4_extra = QWidget()  # Quick setup, then the classes set by hand
        step4_layout = QVBoxLayout(step4_extra)
        step4_layout.setContentsMargins(0, 0, 0, 0)
        step4_layout.addWidget(self._marker_setup)
        step4_layout.addWidget(self._hand_class_setup)
        self._results_summary = guide.ResultsSummary(self)
        self._step_pages = [
            guide.StepPage(self, 0, self._experiment_panel),
            guide.StepPage(self, 1, self._objects_panel),
            guide.StepPage(self, 2, self._edit_panel),
            guide.StepPage(self, 3, self._measurements_panel, extra=step4_extra, advanced=True),
            guide.StepPage(self, 4, self._review_panel),
            guide.StepPage(self, 5, self._results_panel, extra=self._results_summary, advanced=True),
        ]
        self._tabs.addTab(self._start_page, "Start")
        for page, step in zip(self._step_pages, guide.STEPS):
            index = self._tabs.addTab(page, guide.tab_text(step))
            self._tabs.setTabToolTip(index, step.name)
        self._tabs.setMinimumWidth(460)
        # Short names fit the dock (460 px); if a narrower one cuts the strip, it scrolls instead of eliding the names.
        self._tabs.setUsesScrollButtons(True)
        self._tabs.setElideMode(Qt.ElideNone)
        # Seven named tabs, each with its ✓, are wider than the panel with the theme's padding:
        # with less they all fit (the scroll buttons stay for a narrower panel or a wider font).
        self._tabs.tabBar().setStyleSheet("QTabBar::tab { padding-left: 3px; padding-right: 3px; }")
        self._analysis_bar = AnalysisBar(self)
        self._dock = QWidget()
        dock_layout = QVBoxLayout(self._dock)
        dock_layout.setContentsMargins(0, 0, 0, 0)
        dock_layout.addWidget(self._analysis_bar)
        # Shown while a run uses the settings, which are greyed out until it ends.
        self._run_lock_note = QLabel("🔒 <b>Running.</b> Settings locked.")
        self._run_lock_note.setToolTip("Settings unlock when the run finishes or you click Cancel.")
        self._run_lock_note.setWordWrap(True)
        self._run_lock_note.setStyleSheet("QLabel { background: rgba(80, 120, 200, 0.22); border-radius: 6px; padding: 6px; }")
        self._run_lock_note.setVisible(False)
        dock_layout.addWidget(self._run_lock_note)
        # Problems are shown here, in red, until dismissed or the next run starts.
        self._error_box = QWidget()
        error_row = QHBoxLayout(self._error_box)
        error_row.setContentsMargins(0, 0, 0, 0)
        self._error_note = QLabel("")
        self._error_note.setWordWrap(True)
        self._error_note.setTextFormat(Qt.RichText)
        self._error_note.setStyleSheet("QLabel { background: rgba(200, 50, 50, 0.25); border-radius: 6px; padding: 6px; }")
        dismiss = QPushButton("✕")
        dismiss.setToolTip("Hide this message.")
        dismiss.setFixedWidth(28)
        dismiss.clicked.connect(lambda: self._error_box.setVisible(False))
        copy_details = QPushButton("Copy details")
        copy_details.setToolTip("Copy this problem, the technical details and your software versions, to paste into a message.")
        copy_details.clicked.connect(self.copy_problem_details)
        open_logs = QPushButton("Open log folder")
        open_logs.setToolTip("Open the folder that holds the CellQuant log.")
        open_logs.clicked.connect(self.open_log_folder)
        error_row.addWidget(self._error_note, 1)
        error_row.addWidget(copy_details)
        error_row.addWidget(open_logs)
        error_row.addWidget(dismiss)
        self._error_box.setVisible(False)
        dock_layout.addWidget(self._error_box)
        dock_layout.addWidget(self._tabs, 1)
        self._keep_awake = keep_awake.KeepAwake()
        self._footer = Footer(self)
        self._tabs.currentChanged.connect(lambda _index: self._markers_page_shown())
        self._tabs.currentChanged.connect(lambda _index: self._edit_panel.leave_delete())
        self._tabs.currentChanged.connect(lambda _index: self._edit_panel._set_circle(None))
        self._tabs.currentChanged.connect(lambda _index: self._review_panel.leave_marking())
        self._tabs.currentChanged.connect(lambda _index: self.refresh_other_objects())
        main_dock = self.viewer.window.add_dock_widget(self._dock, name="CellQuant", area="right")
        from cellquant.gui.panel_fit import PanelFitter, PanelScroll
        from cellquant.gui.plan_dock import PlanDock

        self._plan_dock = PlanDock(self)
        self._plan_dock_widget = self.viewer.window.add_dock_widget(PanelScroll(self._plan_dock), name="Plan", area="left")
        self._plan_dock_widget.hide()
        from cellquant.gui.measure_dock import MeasureDock

        self._measure_dock = MeasureDock(self)
        self._measure_dock_widget = self.viewer.window.add_dock_widget(PanelScroll(self._measure_dock), name="Measure", area="right")
        self._measure_dock_widget.hide()
        run_dock = self.viewer.window.add_dock_widget(FooterScroll(self._footer), name="Run", area="bottom")
        # Under napari's layer controls: a view control that stays put whichever layer is selected.
        self._view_box = ViewBox(self)
        view_dock = self.viewer.window.add_dock_widget(PanelScroll(self._view_box), name="View", area="left")
        self._floating_headers = [floating_header(dock) for dock in (main_dock, self._plan_dock_widget, self._measure_dock_widget, run_dock, view_dock)]
        # napari's own layer controls and layer list: popped out they get the same header, minus Close, and they
        # cannot be hidden by accident. Any panel can be docked side by side with another, not just tabbed.
        qt_viewer = self.viewer.window._qt_viewer
        for dock in (qt_viewer.dockLayerControls, qt_viewer.dockLayerList):
            self._floating_headers.append(floating_header(dock, closable=False))
            keep_open(dock)
        from qtpy.QtWidgets import QMainWindow

        main_window = self.viewer.window._qt_window
        main_window.setDockOptions(main_window.dockOptions() | QMainWindow.DockOption.AllowNestedDocks)
        # In a window too short for a column of panels, they scroll instead of being drawn over each other:
        # first the Plan, then Measure and View, and napari's layer list and layer controls last.
        layer_docks = [qt_viewer.dockLayerList, qt_viewer.dockLayerControls]
        for dock in layer_docks:
            dock.setWidget(PanelScroll(dock.widget()))
        self._panel_fitter = PanelFitter(main_window, [self._plan_dock_widget, self._measure_dock_widget, view_dock, *layer_docks])
        guide.apply_help(self)
        self._add_help_entries()
        self._guide_timer = guide.start_refresh_timer(self)
        self._start_gpu_check()
        # Menus and number boxes change with the mouse wheel only after being clicked.
        self._wheel_guard = WheelGuard(self._tabs)
        from qtpy.QtWidgets import QApplication

        QApplication.instance().installEventFilter(self._wheel_guard)
        self.viewer.layers.events.inserted.connect(lambda _event: self._release_window_later())
        self.viewer.layers.events.removed.connect(lambda _event: self._release_window_later())
        self.viewer.layers.events.inserted.connect(lambda _event: self._view_box.refresh())
        self.viewer.layers.events.inserted.connect(lambda event: self._view_box.watch_color(event.value))
        self.viewer.layers.events.inserted.connect(lambda event: self._view_box.add_reset_button(event.value))
        self.viewer.layers.events.removed.connect(lambda event: self._view_box.reset_buttons.pop(event.value, None))
        self.viewer.layers.events.inserted.connect(lambda event: self._scale_layer(event.value))
        self.viewer.layers.events.inserted.connect(lambda _event: self._view_box.apply_rotation())
        self.viewer.layers.events.removed.connect(lambda _event: self._view_box.refresh())
        self._release_window_later()
        self._watch_settings()
        if experiment_dir:
            self.open_experiment(experiment_dir)
        else:
            QTimer.singleShot(0, self._offer_last_unfinished_run)
        self.refresh_guidance()

    # -- guidance ------------------------------------------------------------

    def _markers_page_shown(self) -> None:
        """Step 4 lists every channel but the one objects are found in, so read that from step 2 first."""

        if self._tabs.currentWidget() is not self._step_pages[3]:
            self._marker_setup.flush()  # a tick made a moment ago is applied, not lost, when the user moves on
            return
        if self.controller is None or self.is_busy():
            return
        self._panels_to_recipe()
        self._marker_setup.refresh()

    def go_to_step(self, index: int) -> None:
        if index < 0:
            self.go_to_start()
            return
        index = min(index, len(self._step_pages) - 1)
        self.refresh_guidance()  # unlocks the tab first
        self._tabs.setCurrentWidget(self._step_pages[index])

    def go_to_start(self) -> None:
        self._tabs.setCurrentWidget(self._start_page)
        self.refresh_guidance()

    def _update_action_states(self) -> None:
        """Buttons that would do nothing are off, with the reason in their tooltip (see guide.gate)."""

        self._experiment_panel.update_actions()
        self._edit_panel.update_actions()
        self._analysis_bar.refresh_plan_button()
        self._plan_dock.update_actions()

    def refresh_guidance(self) -> None:
        if self._run_lock_note.isVisibleTo(self._dock):
            # Settings rebuilt during a run (for example a refreshed list) start enabled; lock them too.
            for widget in self._settings_inputs():
                if not widget.testAttribute(Qt.WA_ForceDisabled):
                    self._settings_restore.setdefault(widget, True)
                    widget.setEnabled(False)
        self._update_action_states()
        states = guide.step_states(self)
        self._start_page.update_state(states)
        # A step's tab opens once every earlier step's Next is allowed; going back is always allowed.
        locked_by = None
        next_index = next((i for i, state in enumerate(states) if not state.done), None)
        for i, (page, state, step) in enumerate(zip(self._step_pages, states, guide.STEPS)):
            page.update_state(state)
            index = self._tabs.indexOf(page)
            self._tabs.setTabEnabled(index, locked_by is None)
            if locked_by is not None:
                blocker_step, blocker = locked_by
                self._tabs.setTabText(index, guide.tab_text(step))
                self._tabs.setTabToolTip(index, f"{step.name}: locked. Step {blocker_step.number} first: {blocker}")
            else:
                mark = " ✓" if state.done else (" →" if i == next_index else "")
                self._tabs.setTabText(index, guide.tab_text(step, mark))
                self._tabs.setTabToolTip(index, step.name)
            if locked_by is None and state.blocker:
                locked_by = (step, state.blocker)
        # The reason, always in view under the tab strip while a later tab is locked.
        lock_text = guide.lock_note_text(locked_by[0].number, locked_by[1]) if locked_by is not None else ""
        for page in (self._start_page, *self._step_pages):
            page.set_lock_note(lock_text)
        if not self._tabs.isTabEnabled(self._tabs.currentIndex()):
            open_pages = [page for page in self._step_pages if self._tabs.isTabEnabled(self._tabs.indexOf(page))]
            self._tabs.setCurrentWidget(open_pages[-1] if open_pages else self._start_page)

    def message(self, text: str) -> None:
        self._footer.message(text)

    def show_error(self, text: str) -> None:
        """A problem the user must see: a red box above the steps, and the Run log."""

        import html

        from cellquant import errorlog

        self._problem_text = text
        self._error_note.setText(f"<b>⚠ Problem:</b> {html.escape(text)}")
        self._error_box.setVisible(True)
        errorlog.log_problem(text)
        self._footer.message(f"Problem: {text}")

    def copy_problem_details(self) -> None:
        """Put the problem, the last traceback logged and the software versions on the clipboard."""

        from cellquant import errorlog

        from qtpy.QtWidgets import QApplication

        try:
            QApplication.clipboard().setText(errorlog.problem_details(self._problem_text))
            self._footer.message("Problem details copied.")
        except Exception:  # noqa: BLE001 - copying must never add a second problem
            pass

    def open_log_folder(self) -> None:
        from qtpy.QtCore import QUrl
        from qtpy.QtGui import QDesktopServices

        from cellquant import errorlog

        try:
            folder = errorlog.current_folder()
            folder.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        except Exception:  # noqa: BLE001
            pass

    def report_problem(self) -> None:
        """Help → Report a problem…: zip the logs (no images or data) where the person chooses."""

        from cellquant import errorlog

        suggested = Path.home() / "Desktop"
        if not suggested.is_dir():
            suggested = Path.home()
        name, _filter = QFileDialog.getSaveFileName(
            self._tabs, "Save the problem report", str(suggested / errorlog.report_name()), "Zip file (*.zip)"
        )
        if not name:
            return
        try:
            errorlog.build_report(name, errorlog.current_folder(), self._experiment_directory())
        except Exception as exc:  # noqa: BLE001
            self.show_error(f"The report could not be saved to {name}. {_error_text(exc)}")
            return
        QMessageBox.information(
            self._tabs,
            "Problem report saved",
            f"The report was saved to:\n{name}\n\nIt contains CellQuant's log files and your software versions. "
            "It contains no images or data.",
        )

    def _experiment_directory(self) -> Path | None:
        return Path(self.controller.directory) if self.controller is not None else None

    def open_guide(self) -> None:
        guide.GuideDialog(self._tabs, guide.guide_text()).exec()

    def open_output_glossary(self) -> None:
        from cellquant.gui.glossary_window import GlossaryWindow

        if self._glossary_window is None:
            self._glossary_window = GlossaryWindow(self._tabs, guide.glossary_text(), self._glossary_experiment)
        else:
            self._glossary_window.refresh_experiment()
        self._glossary_window.show()
        self._glossary_window.raise_()
        self._glossary_window.activateWindow()

    def show_shortcuts(self) -> None:
        """The keyboard shortcuts in a small window that stays open beside the work."""

        if getattr(self, "_shortcuts_window", None) is None:
            self._shortcuts_window = ShortcutsWindow(self._tabs)
        self._shortcuts_window.show()
        self._shortcuts_window.raise_()
        self._shortcuts_window.activateWindow()

    def open_quantanalysis(self, experiment: bool = True):
        """QuantAnalysis, the statistics window (one, reused). From step 6 it imports the open experiment."""

        try:
            from cellquant.gui.quantanalysis import open_window

            window = open_window(self.viewer.window._qt_window, lambda: self.controller, self.is_busy, self._quantanalysis)
        except ImportError as exc:
            self.show_error(f"QuantAnalysis could not start: {exc}. Install its libraries with: pip install \"cellquant[stats]\"")
            return None
        self._quantanalysis = window
        if experiment and self.controller is not None:
            # Opened again: the tables already imported from this experiment follow it; import only the first time.
            if any(sheet.origin == "experiment" for sheet in window.project.data.values()):
                window.refresh_imports(force=True)
            else:
                window.import_experiment()
        return window

    def analyze_results_folder(self) -> None:
        """QuantAnalysis on a saved results or export folder, without opening it as the experiment."""

        window = self.open_quantanalysis(experiment=False)
        if window is not None:
            window.open_folder_dialog()

    def _glossary_experiment(self):
        """The open experiment as the glossary reads it (None when no experiment is open)."""

        from cellquant.gui.glossary_window import ExperimentView

        controller = self.controller
        if controller is None:
            return None
        experiment = controller.experiment
        working = controller.directory / (controller.active_analysis().working_folder if experiment.analyses else "working")
        images = [(record.image_id, record.sample_name or record.filename) for record in experiment.images]
        return ExperimentView(controller.directory, working, images, controller.current_image_id)

    def _add_help_entries(self) -> None:
        """Put the output glossary in napari's Help menu (the menu bar's Help, if napari has no help_menu)."""

        window = self.viewer.window
        menu = getattr(window, "help_menu", None)
        if menu is None:
            from qtpy.QtWidgets import QMenu

            bar = window._qt_window.menuBar()
            menu = next((m for m in bar.findChildren(QMenu) if m.title().replace("&", "") == "Help"), None)
        if menu is None:
            return
        self._glossary_action = menu.addAction("Output glossary…")
        self._glossary_action.triggered.connect(lambda _checked=False: self.open_output_glossary())
        self._shortcuts_action = menu.addAction("Keyboard shortcuts…")
        self._shortcuts_action.triggered.connect(lambda _checked=False: self.show_shortcuts())
        self._report_action = menu.addAction("Report a problem…")
        self._report_action.triggered.connect(lambda _checked=False: self.report_problem())
        self._log_folder_action = menu.addAction("Open log folder")
        self._log_folder_action.triggered.connect(lambda _checked=False: self.open_log_folder())

    def open_experiment_dialog(self) -> None:
        directory = QFileDialog.getExistingDirectory(self._tabs, "Open an experiment folder")
        if directory:
            self.open_experiment(directory)

    def start_practice(self) -> None:
        folder = guide.choose_practice_folder(self._tabs)
        if folder is None or not self._settle_unrecorded_drawing():
            return
        from cellquant.practice import create_practice_experiment

        self.message("Making the practice images...")

        def ready(controller) -> None:
            lock = self._lock_folder(controller.directory)
            if lock is None:
                return
            self._hold_folder(lock)
            self.controller = controller
            self._exported_to = None
            self._measure_dock.forget()
            self._refresh_all()
            self.go_to_step(0)
            self.message(
                f"Practice experiment ready (3 images). Answers: {folder / 'README.txt'}."
            )

        self._start_job(lambda: create_practice_experiment(folder), ready)

    def apply_marker_setup(
        self,
        chosen: list[tuple[int, str]],
        rule: str = guide.RULE_MEAN,
        min_percent: float = guide.DEFAULT_MIN_PERCENT,
    ) -> None:
        """Step 4 quick setup: define the markers, measure this image, and pick starting cutoffs.

        With the percent rule the minimum percent is the user's; the starting pixel level of
        each marker is the automatic cutoff between dim and bright cells' mean brightness.
        """

        controller = self.require_controller()
        if controller is None:
            return
        self._record_drawing_first()
        self._panels_to_recipe()
        data = controller.recipe.model_dump(mode="json")
        if guide.overlap_markers(data) or guide.hand_classes(data):
            # Markers called by overlap with another analysis's objects, and classes set by hand, stay: the channels' markers are merged in beside them
            # (the first setup starts every marker again).
            segmentation = controller.recipe.object_set.segmentation_channel
            shown = {channel.channel_index for channel in controller.experiment.channels if channel.channel_index != segmentation}
            plan = guide.merge_marker_recipe(data, chosen, shown, rule, min_percent, reset_rule=True)
            self.apply_marker_merge(plan, clear_approvals=bool(plan.removed or plan.reset))
            return
        controller.set_recipe(guide.marker_recipe(data, chosen, rule=rule, min_percent=min_percent))
        controller.save()
        self._measurements_panel.refresh()
        self._results_panel.refresh()
        self._marker_setup.refresh()
        self._measure_new_markers(None, rerun=True, first=True)

    def apply_marker_merge(
        self, plan, *, clear_approvals: bool = False, min_percent: float | None = None, min_overlap: float | None = None, note: str = ""
    ) -> None:
        """Step 4 after markers exist: ticking or unticking a channel (or the rule) changed the markers.

        Markers that stay keep their cutoffs, cutoffs of single images, calls by hand and approvals (see
        ``quicksetup.merge_marker_recipe``); added ones are measured; ``min_percent`` is the new minimum
        percent for the percent markers that stay, ``min_overlap`` the new minimum overlap for the markers
        called by overlap that stay. ``note`` is added to the message said when the markers are measured.
        The user stays on step 4.
        """

        controller = self.require_controller()
        if controller is None:
            return
        self._record_drawing_first()
        if plan.changes:
            controller.set_recipe(plan.data)
        if clear_approvals:
            controller.clear_all_approvals("Approval was cleared because the markers changed.")
        image_id = self._nav_ids[self._nav_index] if self._nav_ids else controller.current_image_id
        if (min_percent is not None or min_overlap is not None) and image_id is not None:
            # A shared minimum percent (or overlap), like moving the slider: approved images keep the one they were approved with.
            stay = {}
            for item in controller.recipe.classifications:
                if item.id in plan.new_ids or item.name in plan.added:
                    continue
                if min_percent is not None and guide.uses_pixel_level(controller.recipe, item):
                    stay[item.id] = float(min_percent)
                elif min_overlap is not None and guide.uses_overlap(controller.recipe, item):
                    stay[item.id] = float(min_overlap)
            if stay:
                controller.update_thresholds(image_id, stay)
        controller.save()
        self._measurements_panel.refresh()
        self._results_panel.refresh()
        self._marker_setup.refresh()
        self._experiment_panel.refresh_status()
        if plan.added or plan.reset:
            self._measure_new_markers(set(plan.new_ids), rerun=False, first=False, note=note)
            return
        # Nothing to measure: markers were taken away (or the minimum changed); show the image at the new settings.
        self.markers_changed()
        if image_id is not None and not self.is_busy():
            self._measure_new_markers(set(), rerun=False, first=False, removed=plan.removed, note=note)
        elif plan.removed:
            self.message(f"Removed the marker{'s' if len(plan.removed) != 1 else ''} {', '.join(plan.removed)}.")

    def _measure_new_markers(
        self, only: set[str] | None, *, rerun: bool, first: bool, removed: list[str] | None = None, note: str = ""
    ) -> None:
        """Measure the markers in the image shown and give the markers in ``only`` (None: all) a starting cutoff.

        ``rerun`` runs the image again (the first setup); otherwise its objects are measured as they are, which
        keeps its approval. The user is not moved to another step.
        """

        controller = self.controller
        if controller is None or not self._nav_ids:
            return
        image_id = self._nav_ids[self._nav_index]
        self.message("Measuring the markers in this image...")

        def work():
            if rerun:
                return controller.run_image(image_id)
            try:
                return controller.measure_markers(image_id)
            except CellQuantError:
                return controller.run_image(image_id)  # never run: the objects are found first

        def measured(result) -> None:
            recipe = controller.recipe
            levels = {}
            for item in recipe.classifications:
                if (only is not None and item.id not in only) or not guide.uses_pixel_level(recipe, item):
                    continue
                spec = next(m for m in recipe.measurements if m.id == item.measurement)
                reference = next(
                    (m.id for m in recipe.measurements if m.channel == spec.channel and m.statistic == "mean"),
                    None,
                )
                if reference is not None and reference in result.objects.columns:
                    levels[spec.id] = (guide.starting_threshold(result.objects[reference].to_numpy(dtype=float)), None)
            if levels:
                result = controller.update_pixel_levels(image_id, levels) or result
            starting = {
                item.id: guide.starting_threshold(result.objects[item.measurement].to_numpy(dtype=float))
                for item in controller.recipe.classifications
                if (only is None or item.id in only)
                and item.measurement in result.objects.columns
                and not guide.uses_pixel_level(controller.recipe, item)
                and not guide.uses_overlap(controller.recipe, item)  # its cutoff is a minimum overlap, never a guess from the image
                and not guide.uses_hand(controller.recipe, item)  # a class set by hand has no cutoff
            }
            if first:
                updated = controller.update_thresholds(image_id, starting) or result
            else:  # markers added to an experiment being checked: no approval is cleared by their first cutoff
                updated = (controller.set_starting_cutoffs(image_id, starting) if starting else None) or result
            controller.save()
            self._measurements_panel.refresh()
            self._marker_setup.refresh()
            self._experiment_panel.refresh_status()  # measuring new markers can clear an approval
            self.show_result(updated)
            if first:
                # Step 5 starts on the first marker; the user opens it with Next.
                panel = self._review_panel
                first_id = controller.recipe.classifications[0].id if controller.recipe.classifications else None
                if first_id is not None and panel.display.findData(first_id) >= 0:
                    panel.display.setCurrentIndex(panel.display.findData(first_id))
            from cellquant.quantify import OVERLAP_NOT_MEASURED

            if removed:
                text = f"Removed the marker{'s' if len(removed) != 1 else ''} {', '.join(removed)}."
            else:
                text = "Markers measured. Next: check the cutoffs in step 5."
            if OVERLAP_NOT_MEASURED in updated.qc.warnings:
                text += " A marker called by overlap is blank in this image: the other analysis has no objects for it yet (run that analysis on this image first)."
            self.message(text + note)
            self.refresh_guidance()

        self._start_job(work, measured)

    def export_dialog(self) -> None:
        controller = self.require_controller()
        if controller is None:
            return
        directory = QFileDialog.getExistingDirectory(
            self._tabs,
            "Choose a folder for the results",
            str(controller.directory / "exports"),
        )
        if not directory:
            return
        self._record_drawing_first()
        # A new dated folder inside the chosen one, so an earlier export is never overwritten.
        folder = new_export_folder(directory, controller.active_analysis().name)

        def done(path) -> None:
            self._exported_to = Path(path)
            self._results_summary.show_exported(path)
            self.message(f"Results saved to {path}")
            self.refresh_guidance()

        options = self._results_panel.summary_options()
        self._start_job(lambda: controller.export(folder, **options), done)

    @staticmethod
    def _note_gpu(status) -> None:
        from cellquant import errorlog

        if isinstance(status, dict):
            errorlog.note_gpu(status)

    def _start_gpu_check(self) -> None:
        """Load PyTorch in the background to learn whether a GPU is usable."""

        if not self._objects_panel.engine.installed:
            self._objects_panel.show_gpu_status({"available": False})
            return
        from cellquant.engines import gpu_status

        self._gpu_check = CallWorker(gpu_status)
        self._gpu_check.succeeded.connect(self._objects_panel.show_gpu_status)
        self._gpu_check.succeeded.connect(self._note_gpu)
        self._gpu_check.failed.connect(lambda message: self._objects_panel.show_gpu_status({"available": False, "reason": message}))
        self._gpu_check.start()

    def _lock_folder(self, directory: str | Path, create: bool = False):
        """Hold an experiment folder for this window, or None (and say so) when another CellQuant window has it open."""

        from cellquant.instances import lock_folder

        if self._folder_lock is not None and self._folder_lock.covers(directory):
            return self._folder_lock
        root = Path(directory)
        lock = lock_folder(root.parent if root.name == "experiment.json" else root, create=create)
        if lock is None:
            self.show_error(
                f"{directory} is open in another CellQuant window. Close it there first, or open another experiment."
            )
        return lock

    def _hold_folder(self, lock) -> None:
        """Keep ``lock`` for the experiment now open, and let go of the previous folder."""

        if self._folder_lock is not None and self._folder_lock is not lock:
            self._folder_lock.release()
        self._folder_lock = lock

    def _drop_lock(self, lock) -> None:
        if lock is not None and lock is not self._folder_lock:
            lock.release()

    def open_experiment(self, directory: str | Path, offer_unfinished: bool = True) -> None:
        if not self._settle_unrecorded_drawing():
            return
        lock = self._lock_folder(directory)
        if lock is None:
            return
        try:
            controller = AnalysisController.open(directory)
        except Exception as exc:  # noqa: BLE001 - shown to the user; the window stays usable
            self._drop_lock(lock)
            self.show_error(f"{directory} could not be opened as an experiment. {_error_text(exc)}")
            return
        self._hold_folder(lock)
        self.controller = controller
        self._exported_to = None
        self._measure_dock.forget()
        self._find_moved_images(controller)
        self._refresh_all()
        self.go_to_start()
        if offer_unfinished and controller.has_unfinished_run():
            QTimer.singleShot(0, self._offer_unfinished_run)

    def _find_moved_images(self, controller: AnalysisController) -> None:
        """An experiment made on another computer or folder: find its images here, or ask where they are."""

        missing = controller.missing_images()
        if not missing:
            return
        recorded = controller.experiment.input_directory or ""
        parts = recorded.replace("\\", "/").split("/")
        guesses = []
        if len(parts) > 3 and parts[1].lower() == "users":  # same folders under another Windows user
            guesses.append(str(Path.home().joinpath(*parts[3:])))
        for guess in guesses:
            if controller.relocate_images(guess):
                missing = controller.missing_images()
                break
        if not missing:
            return
        where = choose_existing_directory(
            self._tabs,
            f"{len(missing)} images are not where this experiment saved them. Where are the original images? Subfolders are included.",
            recorded if Path(recorded).is_dir() else str(Path.home()),
        )
        if where:
            controller.relocate_images(where)

    def new_experiment(self) -> None:
        dialog = NewExperimentDialog(self._tabs)
        if dialog.exec() != QDialog.Accepted:
            return
        if not self._settle_unrecorded_drawing():
            return
        output = Path(dialog.results_folder())
        images = dialog.images_folder()
        overwrite = dialog.overwrite_results() if hasattr(dialog, "overwrite_results") else False
        if (output / "experiment.json").is_file() and not overwrite:
            self.message("That results folder already has an experiment. Use Open experiment… to open it, or choose another folder.")
            return
        lock = self._lock_folder(output, create=True)
        if lock is None:
            return
        if overwrite and not self._overwrite_results(output, lock):
            return
        try:
            controller = AnalysisController.create(output, dialog.experiment_name(), input_directory=images or None)
        except Exception as exc:  # noqa: BLE001 - e.g. a results folder that cannot be written
            self._drop_lock(lock)
            self.show_error(f"The experiment could not be created in {output}. {_error_text(exc)}")
            return
        file_types = dialog.file_types() if hasattr(dialog, "file_types") else ["nd2", "tiff"]
        controller.experiment.import_file_types = list(file_types)
        self._hold_folder(lock)
        self.controller = controller
        self._exported_to = None
        self._measure_dock.forget()
        self._refresh_all()
        self.go_to_step(0)
        if not images:
            self.message(f"Results will be saved in {output}. Add images when you are ready.")
            return
        self.message(f"Looking for images in {images} and its subfolders...")

        def listed(notices) -> None:
            self._refresh_all()
            self._experiment_panel.set_notices(notices)
            self.message(f"Images are read from {images}. Results are saved in {output}.")

        self._start_job(lambda: controller.add_image_paths([images], file_types=file_types), listed)

    def _overwrite_results(self, output: Path, lock) -> bool:
        """Delete the earlier CellQuant results in ``output`` (already locked by this window)."""

        from cellquant.experiment import delete_experiment_files

        if self.controller is not None and Path(self.controller.directory).resolve() == output.resolve():
            if self.is_busy():
                self._drop_lock(lock)
                self.show_error(f"{output} is still running here. Wait for it to finish, or click Cancel, then try again.")
                return False
            self.controller = None
        try:
            deleted = delete_experiment_files(output)
        except Exception as exc:  # noqa: BLE001 - shown to the user; nothing else is changed
            self._drop_lock(lock)
            self.show_error(f"The earlier results in {output} could not be deleted. {_error_text(exc)}")
            return False
        self._footer.log.append(f"Overwrote earlier results in {output}: deleted {', '.join(path.name for path in deleted)}.")
        return True

    def _record_drawing_first(self) -> bool:
        """Record drawing in the Objects layer that is not recorded yet (before leaving, running or exporting)."""

        try:
            return self._edit_panel.record_unrecorded()
        except RuntimeError:
            return True  # the panel is already gone (the window is closing)

    def _ask_unrecorded(self, images: int) -> str:
        """Drawing not recorded yet, and CellQuant is about to forget it: "record", "discard" or "cancel"."""

        box = QMessageBox(self.viewer.window._qt_window)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Unrecorded drawing")
        box.setText(f"The drawing on {images} image{'s' if images != 1 else ''} is not recorded yet.")
        box.setInformativeText("Record it to keep it, or discard it.")
        record = box.addButton("Record", QMessageBox.AcceptRole)
        discard = box.addButton("Discard", QMessageBox.DestructiveRole)
        cancel = box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(record)
        box.setEscapeButton(cancel)
        box.exec()
        clicked = box.clickedButton()
        return "record" if clicked is record else "discard" if clicked is discard else "cancel"

    def _settle_unrecorded_drawing(self, saving: bool = False) -> bool:
        """Before the drawing would be forgotten (closing, another experiment): ask Record / Discard / Cancel.

        False when the user cancelled, or recording failed (the drawing is kept and the reason shown).
        """

        count = self._edit_panel.unrecorded_count()
        if not count:
            return True
        answer = "record" if saving else self._ask_unrecorded(count)
        if answer == "record":
            return self._edit_panel.record_unrecorded()
        if answer == "discard":
            self._edit_panel.discard_unrecorded()
            return True
        return False

    def _tab_changed_from_drawing(self) -> None:
        """Leaving step 3 for another tab records the drawing."""

        if self._tabs.currentWidget() is not self._step_pages[2]:
            self._record_drawing_first()

    def require_controller(self) -> AnalysisController | None:
        if self.controller is None:
            self._footer.message("Open an experiment first: go to the Start tab.")
            return None
        return self.controller

    def show_current(self) -> None:
        controller = self.controller
        if self._exclusive and self.is_busy():
            return  # another analysis is active in the background; shown again when it finishes
        if controller is None or not self._nav_ids:
            self._clear_managed()
            if controller is not None:
                self._footer.set_position(0, 0, "")
            return
        image_id = self._nav_ids[self._nav_index]
        if image_id != self._labels_image_id:
            self._record_drawing_first()  # leaving an image: its unrecorded drawing is recorded, not lost
        controller.current_image_id = image_id
        record = controller.experiment.image(image_id)
        result = controller.recall(image_id, measure=False) if controller else None
        measuring = result is None and controller.is_pending(image_id) and not self.is_busy()
        # Run before the markers were set up (step 4 measures only the image shown): measure them now, once.
        tried = (image_id, controller.recipe.content_hash())
        markers = result is not None and not self.is_busy() and tried not in self._marker_tries and controller.lacks_markers(image_id)
        self._footer.set_position(self._nav_index, len(self._nav_ids), record.relative_path or record.filename, self._nav_filter)
        self._review_panel.update_status_line()
        self._experiment_panel.set_pixel_size(record.pixel_size_x, record.pixel_size_y, record.pixel_size_z)
        self._experiment_panel.show_channel_order(record)
        # Reading the file (an ND2 stack can take a second) happens off the interface thread,
        # so the window stays responsive. If the user keeps clicking Next, only the last
        # image asked for is shown.
        self._wanted_image_id = image_id
        if measuring:
            # Loaded objects: measure them first, then show the image once, as it was segmented.
            self._measure_loaded(image_id)
            return
        if markers:
            self._marker_tries.add(tried)
            self._measure_loaded(image_id, lambda: controller.measure_markers(image_id))
            return
        if self._loader is not None:
            return
        self._footer.message(f"Loading {record.relative_path or record.filename}...")
        self._load_in_background(record, result)

    def _load_in_background(self, record, result) -> None:
        controller = self.controller
        worker = CallWorker(lambda: controller._load_display(record, result=result))
        self._loader = worker

        def shown(loaded) -> None:
            self._loader = None
            if self.controller is not controller:
                return  # a different experiment was opened meanwhile
            if self._wanted_image_id != record.image_id:
                self.show_current()  # the user moved on while this one was loading
                return
            self._show_loaded(loaded, record, result)
            if result is not None:
                self._review_panel.show_result(result)
                self._results_panel.show_result(result)
                self._results_summary.show_result(result, controller.recipe)
            else:
                self._review_panel.show_no_result()
                self._results_panel.show_no_result()
                self._results_summary.show_result(None, controller.recipe)
            unit = (
                f"µm ({record.pixel_size_x:.3f} µm/pixel)"
                if record.pixel_size_x and record.pixel_size_y
                else "pixels — no pixel size in this image"
            )
            self._footer.set_units(f"{unit}   ·   Analyzed: {loaded.z_description}")
            note, self._show_note = self._show_note, None
            self._footer.message(f"{note} Showing {record.relative_path or record.filename}" if note else f"Showing {record.relative_path or record.filename}")
            self._preload_next()

        def failed(message: str) -> None:
            self._loader = None
            self._show_note = None
            if self.controller is not controller:
                return
            self.show_error(f"{record.relative_path or record.filename} could not be shown. {message}")
            self._clear_managed()
            if self._wanted_image_id != record.image_id:
                self.show_current()

        worker.succeeded.connect(shown)
        worker.failed.connect(failed)
        worker.start()

    def _preload_next(self) -> None:
        """Read the next image in the background so pressing Next shows it at once."""

        controller = self.controller
        if controller is None or self._preloader is not None or self._nav_index + 1 >= len(self._nav_ids):
            return
        try:
            record = controller.experiment.image(self._nav_ids[self._nav_index + 1])
            result = controller.recall(record.image_id, measure=False)
        except Exception:  # noqa: BLE001 - only a head start
            return
        worker = CallWorker(lambda: controller.preload_display(record, result))
        self._preloader = worker

        def done(_value=None) -> None:
            self._preloader = None

        worker.succeeded.connect(done)
        worker.failed.connect(done)
        worker.start()

    def image_loading(self) -> bool:
        return self._loader is not None

    def show_result(self, result) -> None:
        if result is None or self.controller is None:
            return
        image_id = result.provenance.get("image_id")
        if image_id == self._shown_image_id and self._has_image_layers() and self._shown_z == display_z(result):
            # Same image: keep the channel layers, and update the object layers in place.
            first_result = "Objects" not in self.viewer.layers
            self._set_labels(result.labels, result)
            if first_result:
                self._show_segmented_channel_only(
                    image_id, [layer for layer in self.viewer.layers if layer.name in self._managed and layer.name not in _OBJECT_LAYERS]
                )
        else:
            record = self.controller.experiment.image(image_id)
            self._wanted_image_id = image_id
            if self._loader is None:
                self._load_in_background(record, result)
            return
        self._review_panel.show_result(result)
        self._results_panel.show_result(result)
        self._results_summary.show_result(result, self.controller.recipe)
        unit = "µm" if result.spatial_unit == "um" else "pixels — no pixel size in this image"
        described = result.provenance.get("z_description")
        self._footer.set_units(f"{unit}   ·   Analyzed: {described}" if described else unit)

    def run_current(self) -> None:
        controller = self.require_controller()
        if controller is None:
            return
        if not self._nav_ids:
            self.message("No images to run: add images in step 1, or tick Include for at least one.")
            return
        self._record_drawing_first()
        self._panels_to_recipe()
        image_id = self._nav_ids[self._nav_index]
        self._start_job(lambda: controller.run_image(image_id, new_run=True), self._run_finished)

    def load_results_dialog(self) -> None:
        if self.is_busy():
            return
        controller = self.controller
        start = (controller.experiment.input_directory or str(controller.directory)) if controller else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self._tabs, "Choose the folder of masks", start)
        if not folder or self.is_busy():
            return
        if controller is None:
            controller = self._experiment_for_results(Path(folder))
            if controller is None:
                return
            start = folder
        self._panels_to_recipe()

        def found(originals) -> None:
            if not originals.needs_folder:
                self._after_job(lambda: self._load_results(folder, originals.found))
                return
            listed = f" ({len(originals.missing)} listed images are not where they were)" if originals.missing else ""
            where = choose_existing_directory(
                self._tabs, f"Where are the original images?{listed} Subfolders are included.", start
            )
            if not where:
                self._after_job(lambda: self._load_results(folder, originals.found))
                return
            self._after_job(lambda: self._start_job(
                lambda: controller.find_originals(folder, where),
                lambda again: self._after_job(lambda: self._load_results(folder, again.found)),
            ))

        self._footer.message("Looking for the original images...")
        self._start_job(lambda: controller.find_originals(folder), found)

    def _experiment_for_results(self, folder: Path) -> AnalysisController | None:
        """No experiment is open: make one for these results, in a folder the user picks."""

        package = folder.parent if folder.name.lower() == "results" else folder
        output = QFileDialog.getExistingDirectory(
            self._tabs, f"No experiment is open. Choose an empty folder to save a new one for {package.name}", str(package.parent)
        )
        if not output:
            return None
        choice = ask_overwrite_or_new_folder(self._tabs, output)
        if choice is None:
            return None
        overwrite = choice == "overwrite"
        output = Path(output if overwrite else choice)
        lock = self._lock_folder(output, create=True)
        if lock is None:
            return None
        if overwrite and not self._overwrite_results(output, lock):
            return None
        try:
            controller = AnalysisController.create(output, package.name)
        except Exception as exc:  # noqa: BLE001 - e.g. a folder that cannot be written
            self._drop_lock(lock)
            self.show_error(f"The experiment could not be created in {output}. {_error_text(exc)}")
            return None
        self._hold_folder(lock)
        self.controller = controller
        self._exported_to = None
        self._measure_dock.forget()
        self._refresh_all()
        self.go_to_step(0)
        return controller

    def _after_job(self, fn) -> None:
        """Run ``fn`` once the current job has finished (a job's result handler runs before it ends)."""

        from qtpy.QtCore import QTimer

        if self._job is not None or self._batch is not None:
            QTimer.singleShot(20, lambda: self._after_job(fn))
            return
        fn()

    def _load_results(self, folder: str, images: list[str]) -> None:
        controller = self.controller
        if controller is None:
            return
        self._start_job(lambda: controller.load_results(folder, images=images), self._results_loaded)

    def _measure_loaded(self, image_id: str, measure=None) -> None:
        """Measure the markers of loaded objects (or with ``measure``, of saved objects) off the
        interface thread, then show them."""

        controller = self.controller

        def measured(result) -> None:
            self._experiment_panel.refresh_table()
            self.refresh_guidance()
            if self._nav_ids and self._nav_ids[self._nav_index] == image_id:
                self.show_result(result)
            else:
                self._after_job(self.show_current)  # the user moved on meanwhile

        def failed(message: str) -> None:
            self.show_error(message)
            self._experiment_panel.refresh_table()
            self._after_job(self.show_current)

        if self._batch is not None or self._job is not None:
            return
        worker = CallWorker(measure or (lambda: controller.measure_loaded(image_id)), report=True)
        self._job = worker
        worker.succeeded.connect(measured)
        worker.failed.connect(failed)
        worker.step.connect(self._footer.show_step)
        worker.finished.connect(self._clear_job)
        self.set_busy(True)
        self._footer.message("Measuring markers in the saved objects..." if measure else "Measuring markers in the loaded objects...")
        worker.start()

    def _results_loaded(self, report) -> None:
        controller = self.controller
        if controller is None:
            return
        self._refresh_all(keep_image=True)
        if report.notices:
            self._experiment_panel.set_notices(report.notices)
        lines = [f"Loaded objects for {len(report.loaded)} of {len(controller.experiment.images)} images."]
        if report.settings:
            lines.append("Step 2 now uses the masks' " + " and ".join(report.settings) + ".")
        if report.problems:
            lines.append(f"{len(report.problems)} masks did not fit: " + " | ".join(report.problems[:5]))
            if len(report.problems) > 5:
                lines.append(f"… and {len(report.problems) - 5} more (see the Log).")
        if report.missing and report.loaded:
            lines.append(f"{len(report.missing)} images had no mask in the folder.")
        if report.unmatched:
            lines.append(f"{report.unmatched} files in the folder matched no image by name.")
        if report.duplicates:
            lines.append(f"{report.duplicates} images had more than one mask; the newest was used.")
        if not report.loaded and not report.problems:
            lines.append("No mask in the folder is named after an image of this experiment (for example image001_masks.tif).")
        if report.problems or not report.loaded:
            self.show_error(" ".join(lines))
        else:
            self._footer.message(" ".join(lines))
        shown = self._nav_ids[self._nav_index] if self._nav_ids else None
        if shown in report.loaded:
            self._after_job(lambda: self._measure_loaded(shown))

    def _run_finished(self, result) -> None:
        self.show_result(result)
        self._refresh_plan()
        self._experiment_panel.refresh_table()
        took = self._footer.run_time_text()
        if result.qc.warnings:
            if took:
                self._footer.log.append(f"Found {result.qc.n_objects} objects{took}.")
            self._footer.message(result.qc.warnings[0])
        else:
            self._footer.message(f"Found {result.qc.n_objects} objects{took}. Check that the outlines match, then continue.")
        self.refresh_guidance()

    def _start_job(self, fn, on_success) -> None:
        if self._batch is not None or self._job is not None:
            self._footer.message("Wait for the current analysis to finish.")
            return
        worker = CallWorker(fn, report=True)
        self._job = worker
        worker.succeeded.connect(on_success)
        worker.failed.connect(self.show_error)
        worker.step.connect(self._footer.show_step)
        worker.finished.connect(self._clear_job)
        self.set_busy(True)
        worker.start()

    def _clear_job(self) -> None:
        self._job = None
        self.set_busy(False)

    # Buttons that start work, or change what is being analyzed, are unavailable while work runs.
    _BUSY_BUTTONS = frozenset(
        {
            "Preview", "Run this image", "Load masks…", "Run selected images", "Run all images", "Find objects in all images",
            "Set up markers", "Export results…", "Add images…", "Add folder…", "Add column…", "New experiment…",
            "Open experiment…", "Try practice images",
            "Undo", "Undo all", "Record drawn edits", "Approve", "Use recommended",
            "Run all analyses", "Export all analyses…", "New analysis…", "One per channel…", "Rename…", "Remove",
            # Buttons that change the settings: never while images are being analyzed with them.
            "Load settings…", "Add measurement", "Remove measurement",
            "Add marker", "Remove marker", "Add result row", "Remove result row", "Apply pixel level",
            "Run all images (this analysis)", "Set sizes (µm)", "Reset cutoff", "Apply to all images",
            "Mark +", "Mark −", "Clear examples",
        }
    )

    @staticmethod
    def _busy_key(text: str) -> str:
        """A button's name without its trailing "…" (or "..."), so "Add images…" and "Add images" are one name."""

        return text.rstrip(" .…")

    def set_busy(self, busy: bool) -> None:
        """Grey out run buttons while an analysis runs; Cancel (and Pause for batches) become available."""

        if busy:
            names = {self._busy_key(name) for name in self._BUSY_BUTTONS}
            buttons = [
                button
                for button in [*self._dock.findChildren(QPushButton), *self._footer.findChildren(QPushButton)]
                if self._busy_key(button.text()) in names
            ]
            buttons.append(self._analysis_bar.choice)
            self._busy_restore = {button: not button.testAttribute(Qt.WA_ForceDisabled) for button in buttons}
            for button in buttons:
                button.setEnabled(False)
            if self._exclusive:
                self._tabs.setEnabled(False)
                self._footer.set_navigation_enabled(False)
            self._plan_dock.setEnabled(False)  # the plan is read when a run starts; no changes while it runs
            self._lock_settings(True)
            if self._footer.keep_awake.isChecked():
                self._keep_awake.hold()
            self._error_box.setVisible(False)
            self._footer.start_busy(batch=self._batch is not None)
        else:
            for button, enabled in getattr(self, "_busy_restore", {}).items():
                try:
                    button.setEnabled(enabled)
                except RuntimeError:
                    pass  # the button was rebuilt meanwhile
            self._busy_restore = {}
            self._keep_awake.release()
            self._lock_settings(False)
            self._footer.end_busy()
            self._plan_dock.setEnabled(True)
            self._update_action_states()  # the run changed what the buttons can do
            self._refresh_plan()
            if self._exclusive:
                self._exclusive = False
                self._tabs.setEnabled(True)
                self._footer.set_navigation_enabled(True)
                self._refresh_all(keep_image=True)

    def _settings_inputs(self) -> list[QWidget]:
        """Inputs that change the analysis settings. Display-only choices stay usable during a run."""

        from qtpy.QtWidgets import QAbstractSpinBox, QSlider

        view_only = {
            self._experiment_panel.show_type,
            self._experiment_panel.filter_box,
            self._objects_panel.advanced_toggle,
            self._review_panel.advanced_toggle,
            self._review_panel.display,
        }
        inputs: list[QWidget] = [self._review_panel.threshold_slider, self._review_panel.histogram]
        inputs.extend(self._review_panel.combined.settings_inputs())  # also while in a window of its own
        panels = (self._experiment_panel, self._objects_panel, self._measurements_panel, self._review_panel, self._marker_setup)
        for panel in panels:
            for kind in (QComboBox, QAbstractSpinBox, QLineEdit, QCheckBox, QSlider):
                inputs.extend(widget for widget in panel.findChildren(kind) if widget not in view_only)
        # The crop channels are a checkable list; they change the settings too.
        inputs.append(self._objects_panel.crop_channels)
        inputs.append(self._objects_panel.extra_channels)
        return inputs

    def _lock_settings(self, locked: bool) -> None:
        """Grey out the settings while a run uses them, so menus cannot be scrolled or changed."""

        if locked:
            widgets = self._settings_inputs()
            # The widget's own setting: a locked step tab greys its page without changing it.
            self._settings_restore = {widget: not widget.testAttribute(Qt.WA_ForceDisabled) for widget in widgets}
            for widget in widgets:
                widget.setEnabled(False)
        else:
            for widget, enabled in getattr(self, "_settings_restore", {}).items():
                try:
                    widget.setEnabled(enabled)
                except RuntimeError:
                    pass  # the widget was rebuilt meanwhile
            self._settings_restore = {}
            # Ancestor-disabled widgets were saved as False and setEnabled(False) sticks
            # after unlock; re-apply panel rules so Z-stack mode becomes usable again.
            self._objects_panel._apply_z_enablement()
            self._objects_panel._method_changed()
        self._run_lock_note.setVisible(locked)

    def _keep_awake_toggled(self, on: bool) -> None:
        save_keep_awake(on)
        if on and self.is_busy():
            self._keep_awake.hold()
        elif not on:
            self._keep_awake.release()

    def is_busy(self) -> bool:
        return self._job is not None or self._batch is not None

    def preview_current(self) -> None:
        controller = self.require_controller()
        if controller is None:
            return
        if not self._nav_ids:
            self.message("No images to run: add images in step 1, or tick Include for at least one.")
            return
        self._panels_to_recipe()
        image_id = self._nav_ids[self._nav_index]
        crop = _visible_crop(self.viewer)

        def finish(labels) -> None:
            self._set_labels(labels, None)
            self._footer.message("Preview shows the current field of view. Run analyzes the full image.")

        self._start_job(lambda: controller.preview(image_id, crop), finish)

    def start_batch(
        self,
        image_ids: list[str] | None,
        analyses: list[str] | None = None,
        *,
        work: list[tuple[str, list[str]]] | None = None,
        fresh: bool = False,
        continuing: bool = False,
    ) -> None:
        """Run the images with the current analysis, or (``analyses``) with each of those analyses in turn.

        ``work`` runs each analysis's own images (``continuing``: the rest of an unfinished run);
        ``fresh`` finds objects again.
        """

        controller = self.require_controller()
        if controller is None or self._batch is not None or self._job is not None:
            return
        self._record_drawing_first()
        self._panels_to_recipe()
        worker = BatchWorker(controller, image_ids, analyses, work=work, fresh=fresh, continuing=continuing)
        # Remembered until the run reaches its last image: the next start of CellQuant offers to continue it.
        _settings().setValue(_UNFINISHED_KEY, str(controller.directory))
        worker.progress.connect(self._footer.update_progress)
        worker.step.connect(self._footer.show_step)
        worker.finished_ok.connect(self._batch_finished)
        worker.failed.connect(self._batch_failed)
        self._batch = worker
        self.set_busy(True)
        worker.start()

    def run_all_analyses(self) -> None:
        """Run the plan: each analysis on the images ticked for it (all included images unless changed)."""

        self.run_plan()

    def run_plan(self) -> None:
        controller = self.require_controller()
        if controller is None or self.is_busy():
            return
        if not any(controller.planned_images(item.recipe_id) for item in controller.analyses()):
            self.message("Nothing is ticked in the plan: tick images for at least one analysis.")
            return
        self._exclusive = True
        self.start_batch(None, [item.recipe_id for item in controller.analyses()])

    # -- plan dock ---------------------------------------------------------------------------------

    def show_plan(self) -> None:
        if self.require_controller() is None:
            return
        # Popped out, like Measure: the column beside the image is too short for the list on most screens.
        first = not self._plan_dock_widget.isVisible()
        if first:
            # Before it is shown: shown docked for a moment, it would leave its column widened.
            self._plan_dock_widget.setFloating(True)
        self._plan_dock_widget.show()
        if first:
            # Qt opens it at its smallest size, a few rows of the list; open it at the size the Plan asks for.
            self._plan_dock_widget.resize(self._plan_dock_widget.size().expandedTo(self._plan_dock_widget.sizeHint()))
        self._plan_dock_widget.raise_()
        self._plan_dock.refresh()

    def show_measure(self) -> None:
        """Open the Measure window, popped out, and get the image ready to draw on."""

        if self.require_controller() is None:
            return
        first = not self._measure_dock_widget.isVisible()
        self._measure_dock_widget.show()
        if first:
            self._measure_dock_widget.setFloating(True)
        self._measure_dock_widget.raise_()
        if self._shown_image_id is not None:
            self._measure_dock.ensure_layer()
        self._measure_dock.refresh()

    def _refresh_plan(self) -> None:
        if self._plan_dock_widget.isVisible() or self._plan_dock.tree.topLevelItemCount():
            self._plan_dock.refresh()

    def plan_changed(self) -> None:
        """After the plan changed in the Plan dock: redraw it and the lists that depend on it.

        Redrawn on the next turn of the event loop: the change usually comes from a signal of a
        row or menu inside the dock, which must not be deleted while its signal runs.
        """

        def redraw() -> None:
            self._plan_dock.refresh()
            self._experiment_panel.refresh_table()
            self._objects_panel.refresh_image_channels()
            self.update_navigation()
            self.refresh_guidance()

        QTimer.singleShot(0, redraw)

    def open_in_analysis(self, image_id: str, recipe_id: str | None) -> None:
        """Show this image with this analysis (from the Plan dock), in step 5."""

        controller = self.controller
        if controller is None:
            return
        if self.is_busy():
            self.message("Wait for the current analysis to finish.")
            return
        if recipe_id and recipe_id != controller.recipe.recipe_id:
            self.switch_analysis(recipe_id)
        if image_id not in self._nav_ids:
            self.message("That image is left out (unticked in step 1). Tick Include to show it.")
            return
        self._nav_index = self._nav_ids.index(image_id)
        self.show_current()
        self.go_to_step(4)

    def _batch_finished(self, report) -> None:
        planned = getattr(self._footer, "_batch_total", 0)
        self._batch = None
        self.set_busy(False)
        self._remember_unfinished()
        if isinstance(report, list):
            self._analyses_finished(report, planned)
            return
        stopped = planned and len(report.jobs) < planned
        self._results_panel.show_queue(report)
        self._results_summary.show_batch(report)
        self.refresh_guidance()
        self._experiment_panel.refresh_table()
        if self.controller and self.controller.current_image_id in self.controller.last_results:
            self.show_result(self.controller.last_results[self.controller.current_image_id])
        self._footer.message(
            (f"Stopped after {len(report.jobs)} of {planned} images. " if stopped else "")
            + run_outcome(report.completed, report.warnings, report.failed) + "."
        )
        self._show_failed_images(report.failed, [report])

    def _batch_failed(self, message: str) -> None:
        """The batch stopped with an error before it could report: leave the running state and say why."""

        self._batch = None
        self.set_busy(False)
        self._remember_unfinished()
        self._experiment_panel.refresh_table()
        self.refresh_guidance()
        self.show_error(f"The run stopped: {message} Images finished before it stopped are kept.")

    # -- runs stopped part-way -----------------------------------------------------------------

    def _allow_close(self) -> bool:
        """Closing CellQuant during a run asks first: Exit (finished images are kept) or Stay."""

        window = self.viewer.window._qt_window
        from qtpy.QtWidgets import QApplication

        app = QApplication.instance()
        if not self.is_busy():
            # Drawing not recorded yet would be lost: ask first (recorded without asking when the computer shuts down).
            try:
                return self._settle_unrecorded_drawing(saving=app is not None and app.isSavingSession())
            except Exception as exc:  # noqa: BLE001 - closing must never fail because of this question
                _log_developer_error(exc)
                return True
        if not window.isVisible():
            return True
        if app is not None and app.isSavingSession():
            return True  # the computer is shutting down or restarting: the run is offered again next time
        if not self._confirm_exit_during_run():
            return False
        if self.controller is not None:
            self.controller.note_closing()
        if self._batch is not None:
            self._batch.paused = False
            self._batch.cancelled = True  # stops after the current step; the image being analyzed is not kept
        if self._job is not None:
            self._job.cancelled = True
        return True

    def wait_for_run_to_stop(self, seconds: float) -> bool:
        """After the window closed during a run: wait (up to ``seconds``) for it to stop. True when nothing runs.

        A small window says what is happening meanwhile, so a slow step does not look like a hang.
        """

        import time

        from qtpy.QtWidgets import QApplication

        workers = [worker for worker in (self._batch, self._job) if worker is not None and worker.isRunning()]
        if not workers:
            return True
        for worker in workers:
            # The window is closed: nothing may update it when the worker ends.
            for signal in ("progress", "step", "finished_ok", "failed", "succeeded"):
                try:
                    getattr(worker, signal).disconnect()
                except (AttributeError, TypeError, RuntimeError):
                    pass
        note = QLabel(
            "Stopping the run…\nCellQuant closes when the current step ends. Finished images are saved."
        )
        note.setWindowTitle("CellQuant")
        note.setMargin(16)
        note.show()
        end = time.monotonic() + seconds
        try:
            while any(worker.isRunning() for worker in workers) and time.monotonic() < end:
                QApplication.processEvents()
                for worker in workers:
                    worker.wait(50)
        finally:
            note.close()
        return not any(worker.isRunning() for worker in workers)

    def _confirm_exit_during_run(self) -> bool:
        box = QMessageBox(self.viewer.window._qt_window)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("CellQuant is running")
        box.setText("CellQuant is running.")
        status = self._footer.status.text().strip()
        if self._batch is not None:
            detail = (
                "If you exit now, the image being analyzed is lost. Finished images are saved, and CellQuant "
                "offers to continue the run from the last saved image the next time it opens."
            )
        else:
            detail = "If you exit now, the analysis going on is lost."
        box.setInformativeText((f"{status}\n\n" if status else "") + detail)
        exit_button = box.addButton("Exit", QMessageBox.DestructiveRole)
        stay_button = box.addButton("Stay", QMessageBox.RejectRole)
        exit_button.setToolTip("Close CellQuant now.")
        stay_button.setToolTip("Keep CellQuant open and let the run go on.")
        box.setDefaultButton(stay_button)
        box.setEscapeButton(stay_button)
        box.exec()
        return box.clickedButton() is exit_button

    def _remember_unfinished(self) -> None:
        """Keep (or drop) the folder of a run that stopped part-way, for the next start of CellQuant."""

        settings = _settings()
        if self.controller is not None and self.controller.has_unfinished_run():
            settings.setValue(_UNFINISHED_KEY, str(self.controller.directory))
        elif self.controller is not None and settings.value(_UNFINISHED_KEY, "") == str(self.controller.directory):
            settings.remove(_UNFINISHED_KEY)

    def _offer_last_unfinished_run(self) -> None:
        """At start: a run that stopped part-way last time (closed, crashed or restarted) is offered again."""

        if self.controller is not None or self.is_busy():
            return
        settings = _settings()
        folder = str(settings.value(_UNFINISHED_KEY, "") or "")
        if not folder:
            return
        data = read_unfinished_run(folder)
        if data is None or not (Path(folder) / "experiment.json").is_file():
            settings.remove(_UNFINISHED_KEY)
            return
        try:
            name = json.loads((Path(folder) / "experiment.json").read_text(encoding="utf-8")).get("experiment_name") or Path(folder).name
        except (OSError, ValueError):
            name = Path(folder).name
        total = sum(len(item[1]) for item in data["work"] if isinstance(item, list) and len(item) == 2 and isinstance(item[1], list))
        done = len(data.get("done") or [])
        choice, fresh = self._ask_unfinished(name, min(done, total), total, bool(data.get("cancelled")), folder=folder)
        if choice is None:
            return  # Not now: asked again next time
        self.open_experiment(folder, offer_unfinished=False)
        if self.controller is None or Path(self.controller.directory) != Path(folder).resolve():
            return
        unfinished = self.controller.unfinished_run()
        if unfinished is None:
            self._remember_unfinished()
            self.message("Every image of that run is finished: nothing is left to run.")
            return
        self._act_on_unfinished(unfinished, choice, fresh)

    def _offer_unfinished_run(self) -> None:
        """On opening an experiment whose last run stopped part-way: continue it, keep what finished, or start over."""

        controller = self.controller
        if controller is None or self.is_busy():
            return
        unfinished = controller.unfinished_run()
        if unfinished is None:
            self._remember_unfinished()
            return
        choice, fresh = self._ask_unfinished(
            controller.experiment.experiment_name, unfinished.done, unfinished.total, unfinished.cancelled
        )
        self._act_on_unfinished(unfinished, choice, fresh)

    def _ask_unfinished(self, name: str, done: int, total: int, cancelled: bool, folder: str | None = None):
        """(choice, find objects again): choice is "continue", "analysis", "restart" or None (Not now)."""

        dialog = UnfinishedRunDialog(self.viewer.window._qt_window, name, done, total, cancelled, folder)
        dialog.exec()
        return dialog.choice, dialog.fresh.isChecked()

    def _act_on_unfinished(self, unfinished, choice: str | None, fresh: bool) -> None:
        controller = self.controller
        if controller is None or choice is None:
            return
        if choice == "analysis":
            controller.forget_unfinished_run(
                f"Not continued: carrying on with the {unfinished.done} finished image{'s' if unfinished.done != 1 else ''}."
            )
            self._remember_unfinished()
            self.message(
                f"Carrying on with the {unfinished.done} finished images. The {unfinished.left} left can be run from step 2 at any time."
            )
            return
        self._exclusive = True  # the run may switch between analyses
        if choice == "continue":
            self.start_batch(None, work=unfinished.remaining, continuing=True)
        else:
            self.start_batch(None, work=unfinished.work, fresh=fresh)

    def _show_failed_images(self, count: int, reports=()) -> None:
        if not count:
            return
        reasons = [(job.filename, job.message) for report in reports for job in report.jobs if job.status == "Failure"]
        if not reasons:
            reasons = [(name, "") for name in self._footer.failed_files]
        listed = "; ".join(f"{name}: {message}" if message else name for name, message in reasons[:5])
        if len(reasons) > 5:
            listed += f"; and {len(reasons) - 5} more"
        self.show_error(
            f"{count} image{'s' if count != 1 else ''} failed"
            + (f" ({listed})" if listed else "")
            + ". Reasons: step 1 Status column. Step 5 Check: Failed goes through them."
        )

    def _analyses_finished(self, reports, planned: int) -> None:
        done = sum(len(report.jobs) for report in reports)
        lines = [
            f"{report.analysis}: {run_outcome(report.completed, report.warnings, report.failed)}"
            + (" (stopped)" if report.cancelled else "")
            for report in reports
        ]
        if reports:
            self._results_panel.show_queue(reports[-1])
        self._results_summary.show_analyses(reports)
        self.refresh_guidance()
        stopped = planned and done < planned
        self._footer.message(
            (f"Stopped after {done} of {planned} image runs. " if stopped else f"Ran {len(reports)} analyses. ")
            + " | ".join(lines)
        )
        self._show_failed_images(sum(report.failed for report in reports), reports)

    def export_all_dialog(self) -> None:
        controller = self.require_controller()
        if controller is None:
            return
        directory = QFileDialog.getExistingDirectory(
            self._tabs, "Choose a folder for the results of every analysis", str(controller.directory / "exports")
        )
        if not directory or self.is_busy():
            return
        self._record_drawing_first()
        folder = new_export_folder(directory)  # a new dated folder inside the chosen one
        self._panels_to_recipe()
        self._exclusive = True

        def done(path) -> None:
            self._exported_to = Path(path)
            self._results_summary.show_exported(path)
            self.message(f"Every analysis with results was saved to {path} (one folder each, and all_analyses_image_summary.csv).")
            self.refresh_guidance()

        options = self._results_panel.summary_options()
        self._start_job(lambda: controller.export_all(folder, **options), done)

    # -- analyses ----------------------------------------------------------------------------------

    def switch_analysis(self, recipe_id: str) -> None:
        controller = self.controller
        if controller is None or recipe_id == controller.recipe.recipe_id:
            return
        if self.is_busy():
            self.message("Wait for the current analysis to finish before switching.")
            self._analysis_bar.refresh()
            return
        self._record_drawing_first()  # drawing belongs to the analysis being left
        self._panels_to_recipe()  # the settings on screen belong to the analysis being left
        try:
            controller.switch_analysis(recipe_id)
        except (CellQuantError, KeyError, OSError) as exc:
            self.show_error(str(exc))
            self._analysis_bar.refresh()
            return
        self._drop_other_objects()  # the other analysis's objects belong to the analysis being left
        self._refresh_all(keep_image=True)
        self.refresh_guidance()
        item = controller.active_analysis()
        extras = controller.extra_channel_names()
        with_extra = f", with extra input channel{'s' if len(extras) > 1 else ''} {' and '.join(extras)}" if extras else ""
        self.message(f"Showing analysis '{item.name}': objects found in {controller._channel_name(controller.recipe.object_set.segmentation_channel)}{with_extra}.")

    def set_nav_filter(self, words: str | None, ids: list[str] | None = None) -> None:
        """Previous / Next go through only these images (words: what they are), or every included image (None)."""

        self._nav_filter = words if ids else None
        if ids:
            self._nav_ids = list(ids)
            self._nav_index = 0
            self.show_current()
            self.message(f"Previous / Next image now go through the {len(ids)} {words} only. Step 5 has Check all included images to go back.")
        else:
            self.update_navigation()
            self.show_current()
            self.message("Previous / Next image go through every included image.")

    def update_navigation(self) -> None:
        """Previous/Next image go through included images; keep the image on screen when possible."""

        if self.controller is None:
            return
        self._nav_filter = None
        current = self._nav_ids[self._nav_index] if self._nav_ids else None
        ids = self.controller.included_ids()
        self._nav_ids = ids
        if current in ids:
            self._nav_index = ids.index(current)
        else:
            self._nav_index = 0
            self.show_current()
        if self._nav_ids and current in ids:
            record = self.controller.experiment.image(current)
            self._footer.set_position(self._nav_index, len(ids), record.relative_path or record.filename)
        elif not ids:
            self._footer.set_position(0, 0, "")

    def _panels_to_recipe(self) -> None:
        if self.controller is None:
            return
        self.settle_cutoff()  # the Markers table shows the cutoff just dragged before it is read back
        self._objects_panel.write_recipe()
        self._measurements_panel.write_recipe()
        self._results_panel.write_reports()

    def _autosave(self) -> None:
        """Persist experiment.json (and current recipe panels) after Step 1 edits."""

        controller = self.controller
        if controller is None:
            return
        self._panels_to_recipe()
        controller.save()

    def _watch_settings(self) -> None:
        """Save the settings shortly after the user changes one, when the step changes, and on closing.

        Only signals sent by the user are watched, so filling the pages from saved settings saves nothing.
        """

        self._settings_save_timer = QTimer(self._dock)  # goes with the window, so it never fires after it
        self._settings_save_timer.setSingleShot(True)
        self._settings_save_timer.setInterval(800)
        self._settings_save_timer.timeout.connect(self._save_settings_quietly)
        save_soon = self._settings_save_timer.start
        from qtpy.QtWidgets import QAbstractSpinBox

        for widget in self._settings_inputs():
            if isinstance(widget, QComboBox):
                widget.activated.connect(lambda *_args: save_soon())
            elif isinstance(widget, (QAbstractSpinBox, QLineEdit)):
                widget.editingFinished.connect(save_soon)
            elif isinstance(widget, QCheckBox):
                widget.clicked.connect(lambda *_args: save_soon())
        self._tabs.currentChanged.connect(lambda _index: save_soon())
        self._tabs.currentChanged.connect(lambda _index: self._tab_changed_from_drawing())
        self._close_watcher = CloseWatcher(self._save_settings_quietly, self._dock, allow_close=self._allow_close)
        self.viewer.window._qt_window.installEventFilter(self._close_watcher)

    def _save_settings_quietly(self) -> None:
        # Never while a run uses the settings; a half-typed value is reported when the user runs.
        if self.controller is None or self.is_busy() or self._exclusive:
            return
        try:
            self._autosave()
        except (CellQuantError, ValueError):
            pass

    def _refresh_all(self, keep_image: bool = False) -> None:
        if self.controller is None:
            return
        current = self._nav_ids[self._nav_index] if keep_image and self._nav_ids else None
        self._nav_filter = None
        self._nav_ids = [record.image_id for record in self.controller.experiment.images if record.include]
        self._nav_index = self._nav_ids.index(current) if current in self._nav_ids else 0
        self._analysis_bar.refresh()
        self._refresh_plan()
        self._experiment_panel.refresh()
        self._objects_panel.refresh()
        self._measurements_panel.refresh()
        self._results_panel.refresh()
        self._marker_setup.refresh()
        notices = self.controller.channel_notices()
        self._experiment_panel.set_notices(notices)
        self.show_current()
        self._release_window_later()

    def _release_window_later(self) -> None:
        def release() -> None:
            try:
                release_window_size(self.viewer)
            except RuntimeError:
                pass  # the window was closed before this ran

        QTimer.singleShot(0, release)

    def markers_changed(self) -> None:
        """After step 4 added, removed or edited a marker: step 6's lists and the image on screen follow."""

        controller = self.controller
        if controller is None:
            return
        self._results_panel._fill_report_choices(controller)
        image_id = self._shown_image_id
        if self.is_busy() or image_id is None or image_id != self._labels_image_id:
            return
        result = controller.recall(image_id, measure=False)
        if result is not None:
            self.show_classification(result)

    def show_classification(self, result, moving: bool = False) -> None:
        """After a threshold change: recolor objects and update counts. Nothing is reloaded.

        ``moving``: a cutoff slider is being dragged. The overlay and counts follow every step; the Markers table
        (rebuilt whole) waits until the slider is released or stops for a moment (settle_cutoff)."""

        if result is None or self.controller is None:
            return
        self._set_classification_overlay(result)
        self._review_panel.show_result(result)
        self._results_panel.show_result(result)
        self._results_summary.show_result(result, self.controller.recipe)
        if moving:
            self._settle_due = True
            self._cutoff_settle.start()
            return
        self._settle_due = False
        self._cutoff_settle.stop()
        # The Markers table is read back into the settings before every run; keep its cutoffs current.
        self._measurements_panel.refresh()

    def settle_cutoff(self) -> None:
        """A cutoff slider stopped: the Markers table catches up (it is read back into the settings, so never left behind)."""

        self._cutoff_settle.stop()
        if not self._settle_due:
            return
        self._settle_due = False
        try:
            self._measurements_panel.refresh()
        except RuntimeError:
            pass  # the window was closed meanwhile

    def cutoff_mode_changed(self) -> None:
        """Step 4's "Set cutoff by" changed: step 5 shows the slider or the example tools."""

        if self.controller is None or not self._nav_ids:
            return
        result = self.controller.last_results.get(self._nav_ids[self._nav_index])
        if result is not None:
            self.show_classification(result)

    def show_examples(self, result, examples: dict[int, bool], disagree: list[int]) -> None:
        """The marked objects: a + or − at each one's center; ones the cutoff calls the other way ringed in red."""

        frame = result.objects
        frame = frame.loc[frame["object_id"].isin(list(examples))] if examples and "object_id" in frame.columns else frame.iloc[0:0]
        if frame.empty:
            self._drop(EXAMPLES_LAYER)
            return
        ids = [int(value) for value in frame["object_id"].tolist()]
        centers = self.object_centers(result, frame)
        positive, negative = classification_colors()
        properties = dict(
            symbol=["cross" if examples[object_id] else "hbar" for object_id in ids],
            face_color=[positive if examples[object_id] else negative for object_id in ids],
            border_color=["#e0533d" if object_id in disagree else "white" for object_id in ids],
            border_width=[0.25 if object_id in disagree else 0.08 for object_id in ids],
        )
        if EXAMPLES_LAYER in self.viewer.layers and self.viewer.layers[EXAMPLES_LAYER].ndim == centers.shape[1]:
            layer = self.viewer.layers[EXAMPLES_LAYER]
            layer.selected_data = set()
            layer.data = centers
        else:
            self._drop(EXAMPLES_LAYER)
            active = self.viewer.layers.selection.active
            layer = self.viewer.add_points(centers, name=EXAMPLES_LAYER, size=7)
            self._managed.add(layer.name)
            if active is not None and active in self.viewer.layers:
                self.viewer.layers.selection.active = active  # marking goes on in the layer chosen before
        layer.symbol = properties["symbol"]
        layer.face_color = properties["face_color"]
        layer.border_color = properties["border_color"]
        layer.border_width = properties["border_width"]

    def object_centers(self, result, frame) -> np.ndarray:
        """Each object's center in pixels ((z,) row, column), on its middle slice in a stack."""

        centers = np.column_stack([frame["centroid_y"].to_numpy(dtype=float), frame["centroid_x"].to_numpy(dtype=float)])
        if result.spatial_unit == "um":
            record = self.controller.experiment.image(result.provenance["image_id"])
            if record.pixel_size_x and record.pixel_size_y:
                centers = centers / np.array([record.pixel_size_y, record.pixel_size_x])
        if np.asarray(result.labels).ndim == 3 and "z_first" in frame.columns:
            # On the object's middle slice, like its number.
            middle = (frame["z_first"].to_numpy(dtype=float) + frame["z_last"].to_numpy(dtype=float)) / 2 - 1
            centers = np.column_stack([np.round(middle), centers])
        return centers

    def center_on(self, center) -> None:
        """Center the view on a point in pixels ((z,) row, column), on its slice in a stack."""

        labels = self._review_panel._labels
        if labels is None or labels not in self.viewer.layers:
            return
        point = np.asarray(center, dtype=float)
        world = np.asarray(labels.data_to_world(np.concatenate([[0.0] * (labels.ndim - point.size), point])))
        if point.size == 3:
            self.viewer.dims.set_point(0, float(world[-3]))
        self.viewer.camera.center = tuple(world[-2:])

    def open_edit_cells(self) -> None:
        """Step 5 Override calls: call single objects positive or negative by hand (one window, reused)."""

        from cellquant.gui.cell_calls_window import EditCellsWindow

        if self._edit_cells is None:
            self._edit_cells = EditCellsWindow(self, self._tabs)
        self._edit_cells.show()
        self._edit_cells.raise_()
        self._edit_cells.activateWindow()

    def refresh_edit_cells(self, result=None) -> None:
        if self._edit_cells is not None:
            self._edit_cells.refresh(result)

    def set_pixel_scale(self, record) -> None:
        """Give every layer the shown image's pixel size, so napari's scale bar reads in µm (px when unknown)."""

        x, y = record.pixel_size_x, record.pixel_size_y
        old = self._pixel_scale
        if x and y:
            self._pixel_scale = (float(record.pixel_size_z) if record.pixel_size_z else None, float(y), float(x))
        else:
            self._pixel_scale = None
        for layer in list(self.viewer.layers):
            self._scale_layer(layer)
        self._view_box.apply_rotation()
        if self._pixel_scale != old and self._has_image_layers():
            self.viewer.reset_view()  # the image is now a different size in the window: fit it again
        try:
            self.viewer.scale_bar.unit = "µm" if self._pixel_scale else "px"
        except Exception:  # noqa: BLE001 - older napari: the bar keeps its own unit
            pass

    def _scale_layer(self, layer) -> None:
        """Layers stay in pixel coordinates (shapes, points, painting); only their scale and unit change."""

        ndim = layer.ndim
        if ndim < 2:
            return
        if self._pixel_scale:
            z, y, x = self._pixel_scale
            axes = [(z or 1.0, "micrometer" if z else "pixel"), (y, "micrometer"), (x, "micrometer")]
        else:
            axes = [(1.0, "pixel")] * 3
        axes = ([(1.0, "pixel")] * max(ndim - 3, 0) + axes)[-ndim:]
        try:
            want = np.array([scale for scale, _unit in axes], dtype=float)
            if not np.allclose(layer.scale, want):
                layer.scale = want
            layer.units = tuple(unit for _scale, unit in axes)
        except Exception:  # noqa: BLE001 - older napari has no layer units
            pass

    def _has_image_layers(self) -> bool:
        return any(name in self.viewer.layers for name in self._managed if name not in _OBJECT_LAYERS)

    def _reusable_channel_layers(self, names: list[str], loaded) -> list | None:
        """The channel layers shown now, when the next image fits them (same channel names and size); else None."""

        layers = self.viewer.layers
        if self._view_box._stacks or len(set(names)) != len(names) or loaded.data.shape[0] != len(names):
            return None  # the view's max projection holds the old stacks, or channels the names cannot tell apart
        shown = [name for name in self._managed if name not in _OBJECT_LAYERS and name in layers and layers[name]._type_string == "image"]
        if sorted(shown) != sorted(names):
            return None
        found = [layers[name] for name in names]
        if any(tuple(layer.data.shape) != tuple(loaded.data.shape[1:]) for layer in found):
            return None
        return found

    def _refill_channel_layers(self, layers, loaded, colormaps, shown: list[bool]) -> None:
        """Give kept channel layers the next image's pixels, looking as newly added layers would
        (``shown``: which channels end up visible, so none is shown only to be hidden again)."""

        fresh = len(self.viewer.layers) == len([name for name in self._managed if name in self.viewer.layers])
        for layer, data, colormap, visible in zip(layers, loaded.data, colormaps, shown, strict=True):
            layer.data = data
            if getattr(colormap, "name", colormap) != layer.colormap.name:
                layer.colormap = colormap
            _set_layer(layer, blending="additive", opacity=1.0, gamma=1.0, visible=visible)
            _initial_contrast(layer)
        if fresh:
            # Only CellQuant's layers are open: napari would centre the sliders for a first new layer (the view is fitted in _fit_view).
            self.viewer.dims._go_to_center_step()

    def _view_area(self, layers) -> tuple:
        """The world area these layers cover in the shown axes (pixel size and turn included)."""

        shown = self.viewer.dims.ndisplay
        return tuple(tuple(np.round(np.asarray(layer.extent.world, dtype=float)[:, -min(shown, layer.ndim):], 6).ravel()) for layer in layers)

    def _fit_view(self, area, camera, layers) -> None:
        """Fit the view to the image once its layers have their µm scale. With layers of the user's own open, the next image
        covering the same area keeps the zoom and position (napari may have fitted a first new layer at its pixel size meanwhile)."""

        # Only CellQuant's layers are open: every image is fitted to the window, as napari does for a first new layer.
        fresh = len(self.viewer.layers) == len([name for name in self._managed if name in self.viewer.layers])
        if fresh or not area or self._view_area(layers) != area:
            self.viewer.reset_view()
            return
        center, zoom, angles = camera
        if tuple(self.viewer.camera.center) != center or self.viewer.camera.zoom != zoom or tuple(self.viewer.camera.angles) != angles:
            self.viewer.camera.update({"center": center, "zoom": zoom, "angles": angles})

    def _show_loaded(self, loaded, record, result) -> None:
        self._edit_panel.keep_drawing()
        # The area the last image covered and the view on it: the view is fitted again only when the area changes.
        before = [self.viewer.layers[name] for name in self._managed if name not in _OBJECT_LAYERS and name in self.viewer.layers and self.viewer.layers[name]._type_string == "image"]
        area, camera = self._view_area(before), (tuple(self.viewer.camera.center), self.viewer.camera.zoom, tuple(self.viewer.camera.angles))
        self._labels_image_id = None
        file_names = list(getattr(loaded, "channel_names", None) or record.channel_names or ())
        # Contrast is remembered per experiment channel, matched by the names stored in the file.
        by_index = {channel.channel_index: channel for channel in self.controller.experiment.channels}
        owners = self.controller.display_channels(record, loaded.n_channels)
        # A channel is shown under the experiment's name for it: the file's name, or the one the user
        # gave it by renaming its layer (see _channel_layer_renamed).
        shown_names = [
            by_index[owner].channel_name if owner in by_index else (file_names[position] if position < len(file_names) else "")
            for position, owner in enumerate(owners)
        ]
        names = format_channel_labels(shown_names, loaded.n_channels)
        # Removing and adding napari layers is most of the time a switch takes: when the next image
        # has the same channels and size (the usual case), its layers are kept and given the new pixels.
        layers = self._reusable_channel_layers(names, loaded)
        kept = layers is not None
        # The object layers are kept even when the channel layers are not: they get the next image's objects in place
        # (an image not analysed yet has none, so they go).
        self._clear_managed(keep=(*names, *_OBJECT_LAYERS) if kept else _OBJECT_LAYERS if result is not None else ())
        objects_before = self.viewer.layers["Objects"] if "Objects" in self.viewer.layers else None
        self._shown_image_id = record.image_id
        self._shown_z = display_z(result)
        self._edit_panel.clear_selection()
        colormaps = channel_colormaps(loaded)
        self.set_pixel_scale(record)
        if layers is None:
            added = self.viewer.add_image(
                loaded.data,
                channel_axis=0,
                name=names,
                colormap=colormaps,
                blending="additive",
            )
            layers = added if isinstance(added, list) else [added]
            kept_objects = [layer for layer in self.viewer.layers if layer.name in _OBJECT_LAYERS]
            if kept_objects:
                # New layers go on top: put the channels back under the objects, as when everything is added again.
                at = self.viewer.layers.index(kept_objects[0])
                self.viewer.layers.move_multiple([self.viewer.layers.index(layer) for layer in layers], at)
                if len(self.viewer.layers) == len([name for name in self._managed if name in self.viewer.layers]):
                    self.viewer.dims._go_to_center_step()  # what napari does for a first new layer
        else:
            for layer in layers:
                hook = self._contrast_hooks.pop(layer.name, None)
                if hook is not None:
                    layer.events.contrast_limits.disconnect(hook)  # the new pixels' contrast is not a choice to remember
                hook = self._name_hooks.pop(layer.name, None)
                if hook is not None:
                    layer.events.name.disconnect(hook)  # connected again below, for this image's channels
            self._refill_channel_layers(layers, loaded, colormaps, self._channels_shown(record.image_id, len(layers), result))
        self._channel_defaults = {layer.name: colormap for layer, colormap in zip(layers, colormaps, strict=False)}
        # As loaded: before the contrast remembered for the channel is applied below.
        self._display_defaults = {layer.name: _channel_display_state(layer) for layer in layers}
        for layer, owner in zip(layers, owners, strict=False):
            self._managed.add(layer.name)
            channel = by_index.get(owner) if owner is not None else None
            if channel is None:
                continue  # not in the channel list: nothing to remember its contrast under
            limits = channel.display_settings.get("contrast_limits")
            if limits:
                layer.contrast_limits = tuple(limits)
            hook = self._contrast_hooks[layer.name] = (
                lambda event, index=channel.channel_index, layer=layer: self._store_contrast(index, layer)
            )
            layer.events.contrast_limits.connect(hook)
            shown = {"label": layer.name}  # the name CellQuant gave the layer, to tell the user's renaming from it
            hook = self._name_hooks[layer.name] = (
                lambda event, index=channel.channel_index, position=layers.index(layer), layer=layer, shown=shown:
                self._channel_layer_renamed(index, position, layer, shown)
            )
            layer.events.name.connect(hook)
        self._view_box.reset()
        if result is not None:
            self._show_segmented_channel_only(record.image_id, layers)
        if loaded.data.ndim == 4:
            # Every slice is loaded, so the slider under the image scrolls the stack. Start on the
            # slice a one-slice analysis used, else the middle one.
            slice_index = loaded.z_index if loaded.z_mode == "single_plane" else loaded.data.shape[1] // 2
            self.viewer.dims.set_current_step(0, int(slice_index))
        labels = result.labels if result is not None else None
        self._set_labels(labels, result)
        if objects_before is not None and "Objects" in self.viewer.layers and self.viewer.layers["Objects"] is objects_before:
            self._reset_object_layers()
        self._fit_view(area, camera, layers)
        self.show_count_area(record)
        self._measure_dock.bring_back(record.image_id)
        self._release_window_later()
        self._experiment_panel.show_channel_order(record)

    def _reset_object_layers(self) -> None:
        """Object layers kept from the last image start as newly added ones would: no undo into the
        last image's objects, napari's pan tool, default opacity, and the usual layers shown."""

        layers = self.viewer.layers
        for name, opacity in (("Object fills", 0.35), ("Objects", 1.0), ("Classification", 0.85)):
            if name not in layers:
                continue
            layer = layers[name]
            if hasattr(layer, "_reset_history"):
                layer._reset_history()
            _set_layer(layer, mode="pan_zoom", selected_label=1, show_selected_label=False, opacity=opacity)
            _set_layer(layer, brush_size=10, preserve_labels=False, n_edit_dimensions=2)  # napari's defaults
        if "Objects" in layers and "Object fills" in layers:
            _set_layer(layers["Objects"], contour=2)
            self._review_panel.bind_labels(layers["Objects"], layers["Object fills"])
            self._edit_panel.bind_labels(layers["Objects"])

    def _show_segmented_channel_only(self, image_id: str, layers) -> None:
        """Review starts on the channel that was segmented; the others stay in the layer list, hidden."""

        if len(layers) < 2 or show_all_channels_preferred():
            return
        segmented = self.controller.segmentation_channel_for(image_id)[0]
        if 0 <= segmented < len(layers):
            for position, layer in enumerate(layers):
                _set_layer(layer, visible=position == segmented)

    def _channels_shown(self, image_id: str, count: int, result) -> list[bool]:
        """Which of an image's channel layers are visible once it is shown (see ``_show_segmented_channel_only``)."""

        if result is None or count < 2 or show_all_channels_preferred():
            return [True] * count
        segmented = self.controller.segmentation_channel_for(image_id)[0]
        return [position == segmented for position in range(count)] if 0 <= segmented < count else [True] * count

    def _channel_layer_renamed(self, index: int, position: int, layer, shown: dict) -> None:
        """The user renamed a channel layer in napari's layer list: the channel takes that name.

        The name is saved with the experiment and used from then on by the layer in every image, the
        channel lists, markers named after the channel and the exported column names. ``shown`` holds
        the label CellQuant gave the layer; a name that cannot be used puts that label back.
        """

        label = shown["label"]
        if self._naming_layer or layer.name == label:
            return
        typed = re.sub(r"^\s*Channel\s+\d+\s*=\s*", "", str(layer.name), flags=re.I).strip()
        controller = self.controller
        problem = ""
        if controller is None:
            problem = "Open an experiment before renaming a channel."
        elif self.is_busy():
            problem = "Wait for the current analysis to finish before renaming a channel."
        elif not typed:
            problem = "A channel needs a name."
        else:
            try:
                controller.rename_channel(index, typed)
            except (CellQuantError, OSError) as exc:
                problem = str(exc)
        self._naming_layer = True
        try:
            layer.name = label if problem else channel_label(position, typed)
        finally:
            self._naming_layer = False
        named = layer.name  # napari adds a number when another layer has the name
        if named != label:
            # What CellQuant keeps about this layer is filed under its name.
            self._managed.discard(label)
            self._managed.add(named)
            for filed in (self._contrast_hooks, self._name_hooks, self._channel_defaults, self._display_defaults, self._view_box._stacks):
                if label in filed:
                    filed[named] = filed.pop(label)
            shown["label"] = named
        if problem:
            self.message(problem)
            return
        self.message(f"Channel {position + 1} is now called {typed}. Markers named after it and exported columns use this name.")
        QTimer.singleShot(0, self._channel_names_changed)  # after napari has finished with the rename

    def rename_channels(self, names: dict[int, str]) -> None:
        """Rename channels from step 1 (``names``: channel index -> new name; unchanged ones are skipped).

        This goes the way renaming a channel's layer does: the layer is renamed and its handler names the
        channel, so both give the same refusals and refresh the same lists. With no layer on screen for
        the channel (no image shown yet) the channel is named directly.
        """

        controller = self.controller
        if controller is None:
            self.message("Open an experiment before renaming a channel.")
            return
        pending = {index: name for index, name in names.items() if name.strip() != controller._channel_name(index)}
        for index, typed in sorted(pending.items()):
            layer = self._layer_of_channel(index)
            if layer is not None:
                layer.name = typed  # its handler (_channel_layer_renamed) names the channel and refreshes the lists
                continue
            if self.is_busy():
                self.message("Wait for the current analysis to finish before renaming a channel.")
                return
            try:
                controller.rename_channel(index, typed)
            except (CellQuantError, OSError) as exc:
                self.message(str(exc))
                return
            self.message(f"Channel {index + 1} is now called {typed.strip()}. Markers named after it and exported columns use this name.")
            self._channel_names_changed()

    def _layer_of_channel(self, index: int):
        """The channel layer on screen for this experiment channel, or None."""

        controller = self.controller
        if controller is None or self._shown_image_id is None:
            return None
        try:
            record = controller.experiment.image(self._shown_image_id)
        except KeyError:
            return None
        layers = [layer for layer in self.viewer.layers if layer.name in self._name_hooks]
        owners = controller.display_channels(record, len(layers))
        for position, owner in enumerate(owners):
            label = channel_label(position, controller._channel_name(index))
            if owner == index and label in self._name_hooks and label in self.viewer.layers:
                return self.viewer.layers[label]
        return None

    def _channel_names_changed(self) -> None:
        """Every list that names channels or markers shows the names as they are now."""

        if self.controller is None:
            return
        if self.is_busy():
            QTimer.singleShot(300, self._channel_names_changed)  # a run started meanwhile: once it is done
            return
        self._panels_to_recipe()  # settings typed but not yet stored are kept
        self._analysis_bar.refresh()
        self._refresh_plan()
        self._experiment_panel.refresh()
        self._objects_panel.refresh()
        self._measurements_panel.refresh()
        self._results_panel.refresh()
        self._marker_setup.refresh()
        self._experiment_panel.set_notices(self.controller.channel_notices())
        self.markers_changed()  # steps 5 and 6 name the markers of the image on screen
        result = self.controller.recall(self._shown_image_id, measure=False) if self._shown_image_id else None
        if result is not None:
            self._results_panel.show_result(result)  # the counts by kind of object and the summary name the markers too
            self._results_summary.show_result(result, self.controller.recipe)
        self.refresh_guidance()  # the Start page and step headers list the markers by name

    def _store_contrast(self, index: int, layer) -> None:
        if self.controller is None:
            return
        for channel in self.controller.experiment.channels:
            if channel.channel_index == index:
                low, high = layer.contrast_limits
                channel.display_settings["contrast_limits"] = [float(low), float(high)]

    def _set_labels(self, labels, result) -> None:
        # Adding layers (object numbers, classification) makes napari select the newest one:
        # the layer the user had chosen stays chosen.
        layers = self.viewer.layers
        active = layers.selection.active
        name = active.name if active is not None else None
        try:
            self._set_labels_layers(labels, result)
        finally:
            if name is not None and name in layers and layers.selection.active is not layers[name]:
                layers.selection.active = layers[name]

    def _set_labels_layers(self, labels, result) -> None:
        # Adding or removing a napari layer takes on the order of a second, so
        # layers that already exist with the right shape get new data instead.
        self._edit_panel.keep_drawing()
        self._labels_image_id = None
        if labels is None:
            for name in _OBJECT_LAYERS:
                self._drop(name)
            self._drop_other_objects()
            return
        fills = self._layer_if_ndim("Object fills", labels.ndim)
        boundaries = self._layer_if_ndim("Objects", labels.ndim)
        if fills is not None and boundaries is not None:
            fills.data = labels
            boundaries.data = np.array(labels, copy=True)
        else:
            for name in ("Object fills", "Objects"):
                self._drop(name)
            fills = self.viewer.add_labels(labels, name="Object fills", opacity=0.35)
            boundaries = self.viewer.add_labels(np.array(labels, copy=True), name="Objects", opacity=1)
            boundaries.contour = 2
            self._managed.update({"Object fills", "Objects"})
            self._review_panel.bind_labels(boundaries, fills)
            self._edit_panel.bind_labels(boundaries)
        self.apply_mask_colors()
        if result is None:
            self._drop("Classification")
            self._drop("Object IDs")
            self._drop("Crop regions")
            self._drop_other_objects()
        else:
            self._set_classification_overlay(result)
            self._set_ids(result)
            self._set_crop_regions(result, labels.shape)
            self._labels_image_id = result.provenance.get("image_id")
            self._edit_panel.bring_back_drawing(self._labels_image_id, boundaries)

    def apply_mask_colors(self) -> None:
        """Give the object layers the colors chosen in step 3."""

        self._apply_other_objects_color()  # the other analysis's outlines keep apart from these colors
        colors = mask_colors()
        for name in ("Object fills", "Objects"):
            if name in self.viewer.layers:
                layer = self.viewer.layers[name]
                if self._mask_colors_set.get(name) == (colors, id(layer), id(layer.colormap)):
                    continue  # already these colors (setting them again redraws the layer)
                layer.colormap = mask_colormap(colors)
                self._mask_colors_set[name] = (colors, id(layer), id(layer.colormap))

    def _set_crop_regions(self, result, shape) -> None:
        """Outline the rectangles this image was segmented in (when the analysis crops)."""

        self._drop("Crop regions")
        rectangles = result.provenance.get("crop_rectangles") if result is not None else None
        if not rectangles or len(shape) != 2:
            return
        corners = [
            np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], dtype=float) for y0, y1, x0, x1 in rectangles
        ]
        layer = self.viewer.add_shapes(
            corners, shape_type="rectangle", name="Crop regions", edge_color="yellow", face_color="transparent", edge_width=3
        )
        self._managed.add(layer.name)

    def show_count_area(self, record) -> None:
        """Outline this image's saved count area (none: no layer)."""

        self._drop(COUNT_AREA_LAYER)
        if record.count_area:
            self.count_area_layer([np.asarray(polygon, dtype=float) for polygon in record.count_area])

    def count_area_layer(self, polygons=None):
        """The Count area shapes layer, added (with these polygons) when missing."""

        if COUNT_AREA_LAYER in self.viewer.layers:
            return self.viewer.layers[COUNT_AREA_LAYER]
        layer = self.viewer.add_shapes(
            polygons or None,
            ndim=2,
            shape_type="polygon",
            name=COUNT_AREA_LAYER,
            edge_color="cyan",
            face_color="transparent",
            edge_width=3,
        )
        self._managed.add(layer.name)
        return layer

    def delete_area_layer(self):
        """The Delete area shapes layer, added when missing."""

        if DELETE_AREA_LAYER in self.viewer.layers:
            return self.viewer.layers[DELETE_AREA_LAYER]
        layer = self.viewer.add_shapes(
            None, ndim=2, shape_type="polygon", name=DELETE_AREA_LAYER, edge_color="red", face_color="transparent", edge_width=3
        )
        self._managed.add(layer.name)
        return layer

    def _set_classification_overlay(self, result) -> None:
        choice = self._review_panel.classification_id()
        all_markers = self._review_panel.showing_all_markers()
        if not all_markers and (not choice or choice not in result.objects.columns):
            self._drop("Classification")
            return
        if all_markers:
            # Each object's mix of markers (counted objects only), see combined_markers.
            ids, flags = self._review_panel.combined.overlay_codes(result.objects)
            flags = flags.astype(np.int32)
        else:
            frame = result.objects
            if "excluded" in frame.columns:
                frame = frame.loc[~frame["excluded"].astype(bool)]
            frame = frame.loc[~outside(frame)]  # objects outside the count area are not colored
            ids = frame["object_id"].to_numpy(dtype=np.int64)
            flags = np.array([2 if _is_positive_flag(value) else 1 for value in frame[choice].tolist()], dtype=np.int32)
        # One lookup per pixel instead of one full-image comparison per object.
        labels = np.asarray(result.labels)
        codes = np.zeros(int(labels.max(initial=0)) + 1, dtype=np.int32)
        inside = ids < len(codes)
        codes[ids[inside]] = flags[inside]
        overlay = codes[labels]
        existing = self._layer_if_ndim("Classification", overlay.ndim)
        if existing is not None:
            # A cutoff move flips only a few objects: rewrite just their pixels, so napari redraws that part instead of the whole layer.
            shown = existing.data
            changed = np.nonzero(shown != overlay) if isinstance(shown, np.ndarray) and shown.shape == overlay.shape else None
            if changed is None or changed[0].size >= overlay.size // 4:
                existing.data = overlay
            elif changed[0].size:
                existing.data_setitem(changed, overlay[changed])
                existing._reset_history()  # a new call, not an edit to undo
            self.apply_classification_colors()  # one marker or All markers: different colors
            return
        self._drop("Classification")
        layer = self.viewer.add_labels(overlay, name="Classification", opacity=0.85)
        self._managed.add("Classification")
        self.apply_classification_colors()

    def _other_objects_wanted(self, result):
        """(layer name, labels) of the other analysis's objects to show with ``result``, or None: only in step 5, for a
        marker called by overlap, when that analysis has objects for this image in the same shape as these."""

        controller, panel = self.controller, self._review_panel
        pages = getattr(self, "_step_pages", None)
        if result is None or controller is None or not pages or self._tabs.currentWidget() is not pages[4]:
            return None
        other = panel.other_analysis()
        if other is None:
            return None
        labels = controller.objects_of(other["id"], result.provenance.get("image_id"))
        if labels is None or tuple(labels.shape) != tuple(np.asarray(result.labels).shape):
            return None
        return f"{other['channel_name']} objects (other analysis)", labels

    def _set_other_objects(self, result) -> None:
        """Step 5, a marker called by overlap: the other analysis's objects on the same image, as outlines in a color of
        their own, in a layer that cannot be edited. No such marker, another step, or no objects: no layer."""

        wanted = self._other_objects_wanted(result)
        self._review_panel.show_other_objects.setVisible(wanted is not None)  # nothing to show, nothing to hide
        if wanted is None:
            self._drop_other_objects()
            return
        name, labels = wanted
        layers = self.viewer.layers
        layer = self._other_objects_layer()
        if layer is not None and self._other_objects_name == name and self._other_objects_data is labels and layer.ndim == labels.ndim:
            self._apply_other_objects_color()
            return
        self._drop_other_objects()
        active = layers.selection.active
        layer = self.viewer.add_labels(np.asarray(labels), name=name, opacity=0.9)
        layer.contour = 2  # outlines only: the objects underneath stay visible
        layer.editable = False  # never the layer the edit tools or drawn edits use
        self._other_objects_name, self._other_objects_data = layer.name, labels
        _set_layer(layer, visible=self._review_panel.show_other_objects.isChecked())
        layer.events.visible.connect(lambda _event, layer=layer: self._other_objects_eye(layer))
        self._apply_other_objects_color()
        if active is not None and active in layers and layers.selection.active is not active:
            layers.selection.active = active  # the layer the user had chosen stays chosen

    def _other_objects_layer(self):
        name = self._other_objects_name
        return self.viewer.layers[name] if name and name in self.viewer.layers else None

    def _drop_other_objects(self) -> None:
        name, self._other_objects_name, self._other_objects_data = self._other_objects_name, None, None
        if name and name in self.viewer.layers:
            self.viewer.layers.remove(name)

    def _apply_other_objects_color(self) -> None:
        layer = self._other_objects_layer()
        if layer is None:
            return
        wanted = {0: np.array([0, 0, 0, 0], dtype=np.float32), None: _rgba(other_objects_color())}
        current = getattr(layer.colormap, "color_dict", None) if isinstance(layer.colormap, DirectLabelColormap) else None
        if current is None or not all(key in current and np.allclose(current[key], value) for key, value in wanted.items()):
            layer.colormap = DirectLabelColormap(color_dict=wanted)

    def _other_objects_eye(self, layer) -> None:
        """The layer's eye icon and the checkbox in step 5 say the same."""

        box = self._review_panel.show_other_objects
        if box.isChecked() != bool(layer.visible):
            box.blockSignals(True)
            box.setChecked(bool(layer.visible))
            box.blockSignals(False)

    def set_other_objects_visible(self, on: bool) -> None:
        layer = self._other_objects_layer()
        if layer is not None:
            _set_layer(layer, visible=bool(on))

    def refresh_other_objects(self) -> None:
        """A step or a marker was chosen: the other analysis's objects show only in step 5, for a marker called by overlap."""

        controller, image_id = self.controller, self._shown_image_id
        result = controller.last_results.get(image_id) if controller is not None and image_id is not None else None
        if result is None and controller is not None and image_id is not None and not self.is_busy():
            result = controller.recall(image_id, measure=False)
        self._set_other_objects(result)

    def apply_classification_colors(self) -> None:
        """Positive objects in the positive color, negative in the negative color; with All markers,
        each mix of markers in its own color."""

        self._apply_other_objects_color()  # the other analysis's outlines keep apart from these colors
        if "Classification" not in self.viewer.layers:
            return
        positive, negative = classification_colors()
        layer = self.viewer.layers["Classification"]
        if self._review_panel.showing_all_markers():
            colors = {code: _rgba(color) for code, color in self._review_panel.combined.code_colors().items()}
        else:
            colors = {1: _rgba(negative), 2: _rgba(positive)}
        # Setting a colormap or contour redraws the whole layer: only when it really changes (not on every cutoff move).
        wanted = {None: np.array([0, 0, 0, 0], dtype=np.float32), **colors}
        current = getattr(layer.colormap, "color_dict", None) if isinstance(layer.colormap, DirectLabelColormap) else None
        same = current is not None and all(code in current and np.allclose(current[code], color) for code, color in wanted.items())
        if not same or any(np.asarray(color)[3] != 0 for code, color in current.items() if code not in wanted):  # napari adds transparent entries
            layer.colormap = DirectLabelColormap(color_dict=wanted)
        contour = 2 if classification_outline() else 0
        if layer.contour != contour:
            layer.contour = contour

    def _set_ids(self, result) -> None:
        frame = result.objects
        if "excluded" in frame.columns:
            frame = frame.loc[~frame["excluded"].astype(bool)]
        image_id = result.provenance.get("image_id")
        if frame.empty:
            if self._ids_image_id != image_id:
                self._drop("Object IDs")  # kept from the last image: its numbers are not this image's
            return
        self._ids_image_id = image_id
        coords = np.column_stack([frame["centroid_y"].to_numpy(), frame["centroid_x"].to_numpy()])
        if result.spatial_unit == "um":
            record = self.controller.experiment.image(result.provenance["image_id"])
            if record.pixel_size_x and record.pixel_size_y:
                coords = coords / np.array([record.pixel_size_y, record.pixel_size_x])
        if np.asarray(result.labels).ndim == 3 and "z_first" in frame.columns:
            # Show each number on the object's middle slice.
            middle = (frame["z_first"].to_numpy(dtype=float) + frame["z_last"].to_numpy(dtype=float)) / 2 - 1
            coords = np.column_stack([np.round(middle), coords])
        features = {"object_id": [str(value) for value in frame["object_id"].tolist()]}
        visible = False
        if "Object IDs" in self.viewer.layers:
            existing = self.viewer.layers["Object IDs"]
            if existing.ndim == coords.shape[1]:
                # New numbers in the same layer: adding a layer of text takes far longer.
                existing.selected_data = set()
                existing.data = coords
                existing.features = features
                existing.face_color = "transparent"
                existing.border_color = "white"
                existing.size = 8
                existing.text = {"string": "{object_id}", "size": 10, "color": "white"}
                return
            visible = existing.visible
            self._drop("Object IDs")
        points = self.viewer.add_points(
            coords,
            name="Object IDs",
            size=8,
            face_color="transparent",
            border_color="white",
            features=features,
            text={"string": "{object_id}", "size": 10, "color": "white"},
            visible=visible,
        )
        self._managed.add(points.name)

    def _layer_if_ndim(self, name: str, ndim: int):
        """The layer to give new data in place: same number of dimensions (another image size is fine)."""

        if name in self.viewer.layers and self.viewer.layers[name].data.ndim == ndim:
            return self.viewer.layers[name]
        return None

    def _layer_if_shape(self, name: str, shape: tuple[int, ...]):
        if name in self.viewer.layers and tuple(self.viewer.layers[name].data.shape) == tuple(shape):
            return self.viewer.layers[name]
        return None

    def _drop(self, name: str) -> None:
        if name in self.viewer.layers:
            self.viewer.layers.remove(name)
        self._managed.discard(name)
        self._contrast_hooks.pop(name, None)
        self._name_hooks.pop(name, None)
        if name == "Object IDs":
            self._ids_image_id = None

    def _clear_managed(self, keep=()) -> None:
        self._measure_dock.keep()  # what is drawn to measure stays with its image
        for name in list(self._managed):
            if name not in keep:
                self._drop(name)
        self._drop_other_objects()  # shown again with the next image's objects, when a marker needs it


class ViewBox(QWidget):
    """View-only controls under napari's layer controls. Nothing here changes what is segmented or measured."""

    def __init__(self, shell: CellQuantWindow):
        super().__init__()
        self.shell = shell
        self._stacks: dict[str, tuple] = {}  # layer name -> (full stack, contrast limits)
        self.reset_buttons: dict = {}  # image layer -> its Reset channel display button in napari's layer controls
        self._step = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        rotate_row = QHBoxLayout()
        rotate_row.addWidget(QLabel("Rotate"))
        self.rotation = QSpinBox()
        self.rotation.setRange(0, 360)
        self.rotation.setWrapping(True)
        self.rotation.setSuffix("°")
        self.rotation.setToolTip(
            "Turn the picture clockwise, any whole degree from 0 to 360. This changes only what you see: "
            "the image, the objects and everything saved stay as they are, and drawing and clicking work as usual. "
            "Each image keeps its own angle, saved with the experiment."
        )
        self.rotation.valueChanged.connect(self._rotated)
        rotate_row.addWidget(self.rotation)
        self.reset_rotation = QPushButton("Reset")
        self.reset_rotation.setToolTip("Turn the picture back to how it was saved (0°).")
        self.reset_rotation.clicked.connect(lambda: self.rotation.setValue(0))
        rotate_row.addWidget(self.reset_rotation)
        rotate_row.addStretch(1)
        layout.addLayout(rotate_row)
        self.max_projection = QCheckBox("Max projection ⓘ")
        self.max_projection.setToolTip(
            "Show the brightest value of every Z slice as one flat image. This changes only what you see: "
            "what is segmented and measured is set by Z handling in step 2. Switch off to scroll the stack again."
        )
        self.max_projection.toggled.connect(self._toggled)
        layout.addWidget(self.max_projection)
        self.measure = QPushButton("Measure…")
        self.measure.setToolTip("Open the Measure window: draw lines or shapes on the image to get length, area and volume, and export them to a CSV.")
        self.measure.clicked.connect(lambda: shell.show_measure())
        layout.addWidget(self.measure)
        layout.addStretch(1)  # popped out and made taller, the rows stay together at the top
        self.refresh()

    def _image_layers(self):
        names = self.shell._managed
        return [
            layer for layer in self.shell.viewer.layers
            if layer.name in names and layer.name not in _OBJECT_LAYERS and hasattr(layer, "contrast_limits")
        ]

    def _differs(self, layer) -> bool:
        defaults = self.shell._display_defaults.get(layer.name)
        loaded_color = self.shell._channel_defaults.get(layer.name)
        if defaults is None or loaded_color is None:
            return False  # not a channel CellQuant loaded: nothing to go back to
        if getattr(layer.colormap, "name", layer.colormap) != getattr(loaded_color, "name", loaded_color):
            return True
        if any(getattr(layer, name) != defaults[name] for name in _DISPLAY_SETTINGS):
            return True
        return tuple(layer.contrast_limits) != defaults["contrast_limits"]

    def add_reset_button(self, layer) -> None:
        """Put **Reset channel display** under napari's controls for an image layer (the controls are made as the layer is added)."""

        if getattr(layer, "_type_string", "") != "image":
            return
        try:
            form = self.shell.viewer.window._qt_viewer.controls.widgets[layer].layout()
            button = QPushButton("Reset channel display")
            button.setToolTip(
                "Put this channel's color, contrast limits, opacity, gamma and blending back to how they were when the image "
                "was loaded (the color saved in the file, gray when it has none). This changes only what you see."
            )
            button.clicked.connect(lambda _checked=False, layer=layer: self._reset_channel(layer))
            form.addRow(button)
        except Exception:  # noqa: BLE001 - another napari lays its controls out differently: no button there
            return
        self.reset_buttons[layer] = button
        self._refresh_reset(layer)

    def _refresh_reset(self, layer) -> None:
        button = self.reset_buttons.get(layer)
        if button is None:
            return
        try:
            button.setEnabled(self._differs(layer))
        except RuntimeError:
            self.reset_buttons.pop(layer, None)  # napari took the controls away with the layer

    def watch_color(self, layer) -> None:
        """A change made in napari's layer controls enables the reset button at once."""

        events = getattr(layer, "events", None)
        for name in ("colormap", "opacity", "gamma", "blending", "contrast_limits"):
            if events is not None and hasattr(events, name):
                getattr(events, name).connect(lambda _event, layer=layer: self._refresh_reset(layer))

    def _reset_channel(self, layer) -> None:
        defaults = self.shell._display_defaults.get(layer.name)
        loaded_color = self.shell._channel_defaults.get(layer.name)
        if defaults is None or loaded_color is None:
            return
        if getattr(layer.colormap, "name", layer.colormap) != getattr(loaded_color, "name", loaded_color):
            layer.colormap = loaded_color
        _set_layer(layer, **{name: defaults[name] for name in _DISPLAY_SETTINGS})
        layer.contrast_limits_range = defaults["contrast_limits_range"]
        layer.contrast_limits = defaults["contrast_limits"]
        self._refresh_reset(layer)

    def refresh(self) -> None:
        try:
            layers = self._image_layers()
            for layer in list(self.reset_buttons):
                self._refresh_reset(layer)
            self.max_projection.setEnabled(any(layer.name in self._stacks or layer.data.ndim == 3 for layer in layers))
        except RuntimeError:
            pass  # the window was closed meanwhile

    def reset(self) -> None:
        """A new image was shown: it starts as the normal view."""

        self._stacks.clear()
        self.max_projection.blockSignals(True)
        self.max_projection.setChecked(False)
        self.max_projection.blockSignals(False)
        controller = self.shell.controller
        angle = 0
        if controller and controller.current_image_id:
            angle = controller.experiment.image(controller.current_image_id).view_angle
        self.rotation.blockSignals(True)
        self.rotation.setValue(angle)
        self.rotation.blockSignals(False)
        self.apply_rotation()
        if angle:
            self.shell.viewer.reset_view()
        self.refresh()

    def _rotated(self, degrees: int) -> None:
        controller = self.shell.controller
        if controller and controller.current_image_id:
            controller.set_view_angle(controller.current_image_id, degrees % 360)
        self.apply_rotation()
        try:
            self.shell.viewer.reset_view()  # a turned picture no longer fits the window it was zoomed to
        except RuntimeError:
            pass

    def apply_rotation(self) -> None:
        """Turn every layer, about the centre of the image, by this image's angle. Only the view turns: data, drawing
        and clicks stay in the image's own pixel coordinates (napari maps the pointer back through the layer)."""

        layers = list(self.shell.viewer.layers)
        reference = next((layer for layer in layers if isinstance(layer, (napari_layers.Image, napari_layers.Labels)) and layer.ndim >= 2), None)
        if reference is None:
            return
        degrees = self.rotation.value() % 360
        turn = np.radians(degrees)
        cos, sin = np.cos(turn), np.sin(turn)
        centre = np.asarray(reference.data.shape[-2:], dtype=float) * np.asarray(reference.scale[-2:], dtype=float) / 2
        for layer in layers:
            ndim = layer.ndim
            if ndim < 2:
                continue
            matrix = np.eye(ndim + 1)
            matrix[ndim - 2 : ndim, ndim - 2 : ndim] = [[cos, sin], [-sin, cos]]  # clockwise on screen (y runs down)
            matrix[ndim - 2 : ndim, ndim] = centre - matrix[ndim - 2 : ndim, ndim - 2 : ndim] @ centre
            if not np.allclose(layer.affine.affine_matrix, matrix):
                layer.affine = matrix

    def _toggled(self, on: bool) -> None:
        viewer = self.shell.viewer
        if on and viewer.dims.ndim > 2:
            self._step = viewer.dims.current_step[0]
        for layer in self._image_layers():
            limits = tuple(layer.contrast_limits)
            if on and layer.data.ndim == 3 and layer.name not in self._stacks:
                self._stacks[layer.name] = (layer.data, limits)
                layer.data = np.max(layer.data, axis=0)
                layer.contrast_limits = limits
            elif not on and layer.name in self._stacks:
                layer.data = self._stacks.pop(layer.name)[0]
                layer.contrast_limits = limits
        for layer in self._image_layers():
            self.shell._scale_layer(layer)  # swapping 3D and 2D data pads the scale; put the pixel size back
        self.apply_rotation()
        if not on and self._step is not None and viewer.dims.ndim > 2:
            viewer.dims.set_current_step(0, self._step)
        self.refresh()


class ExperimentPanel(QWidget):
    def __init__(self, shell: CellQuantWindow):
        super().__init__()
        self.shell = shell
        layout = QVBoxLayout(self)
        # Starting, opening and analyzing experiments live on the Start tab; this page only adds to the open one.
        self.no_experiment = QLabel("No experiment open. Go to the <b>Start</b> tab: <b>New experiment…</b>, <b>Open experiment…</b> or <b>Try practice images</b>.")
        self.no_experiment.setWordWrap(True)
        self.no_experiment.setTextFormat(Qt.RichText)
        self.no_experiment.setStyleSheet("QLabel { background: rgba(217, 164, 0, 0.14); border-radius: 6px; padding: 6px; }")
        layout.addWidget(self.no_experiment)
        buttons = QHBoxLayout()
        self.add_images_button = QPushButton("Add images…")
        self.add_folder_button = QPushButton("Add folder…")
        for button, slot in ((self.add_images_button, self._add_images), (self.add_folder_button, self._add_folder)):
            button.clicked.connect(slot)
            buttons.addWidget(button)
        load = QPushButton("Load masks…")
        load.clicked.connect(shell.load_results_dialog)
        load.setToolTip(
            "Open objects found elsewhere (a cluster run, Cellpose, another CellQuant experiment) "
            "over their original images.\n"
            "Pick the folder of masks: its original images are added (you are asked where they are "
            "if they moved), and each mask, a TIFF of object numbers named after its image, "
            "becomes that image's objects. Nothing is segmented.\n"
            "With no experiment open, you are asked where to save a new one.\n"
            "Markers are measured when an image is opened."
        )
        buttons.addWidget(load)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.notices = QLabel("")
        self.notices.setWordWrap(True)
        self.notices.setTextFormat(Qt.RichText)
        self.notices.setStyleSheet("QLabel { background: rgba(217, 164, 0, 0.14); border-radius: 6px; padding: 6px; }")
        self.notices.setVisible(False)
        layout.addWidget(self.notices)
        filter_row = QHBoxLayout()
        self.show_type = QComboBox()
        self.show_type.addItem("Show all files", "all")
        self.show_type.addItem("Show ND2 only", "nd2")
        self.show_type.addItem("Show TIFF only", "tiff")
        self.show_type.setToolTip("Show only one file type in the list. Combine with the text filter.")
        self.show_type.currentIndexChanged.connect(lambda _index: self._filter(self.filter_box.text()))
        self.filter_box = QLineEdit()
        self.filter_box.setPlaceholderText("Filter")
        self.filter_box.textChanged.connect(self._filter)
        filter_row.addWidget(self.show_type)
        filter_row.addWidget(self.filter_box, 1)
        layout.addLayout(filter_row)
        self.included_label = QLabel("")
        layout.addWidget(self.included_label)
        self.table = ManifestTable(self)
        self.table.setMinimumHeight(210)  # about six rows; the step page scrolls, so the window can still shrink
        self.table.setMinimumWidth(0)
        self.table.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustIgnored)
        self.table.setSizePolicy(_size_flag("Ignored"), _size_flag("Expanding"))
        self.table.setTextElideMode(Qt.ElideMiddle)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setWordWrap(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        header.setMinimumSectionSize(36)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.itemSelectionChanged.connect(self.update_actions)
        layout.addWidget(self.table)
        run_row = QHBoxLayout()
        add_column = self.add_column_button = QPushButton("Add column…")
        add_column.setToolTip(
            "Add a column of your own to the list (for example Genotype or Age), empty and ready to type or paste into. "
            "Results can be grouped by it. Pasting past the last column adds one too."
        )
        add_column.clicked.connect(self._add_column)
        run_row.addWidget(add_column)
        run_row.addStretch(1)
        run_selected = self.run_selected_button = QPushButton("Run selected images")
        run_selected.setToolTip("Run the images selected in the table (click rows; Ctrl or Shift for more), for example to rerun failed ones.")
        run_selected.clicked.connect(lambda: shell._results_panel._run_selected())
        run_row.addWidget(run_selected)
        layout.addLayout(run_row)
        self.channel_order = QLabel("No image open.")
        self.channel_order.setToolTip(
            "Channel order comes from each image file. Experimental conditions come from "
            "Sample name and Folder columns, not from renaming channels."
        )
        self.channel_order.setWordWrap(True)
        self.channel_order.setTextFormat(Qt.RichText)
        self.channel_order.setStyleSheet("QLabel { background: rgba(60, 130, 220, 0.10); border-radius: 6px; padding: 6px; }")
        self.rename_button = QPushButton("Rename…")
        self.rename_button.clicked.connect(self._rename_channels)
        order_row = QHBoxLayout()
        order_row.addWidget(self.channel_order, 1)
        order_row.addWidget(self.rename_button, 0, Qt.AlignTop)
        layout.addLayout(order_row)
        self._update_rename_button()
        self.pixel_summary = QLabel("")
        self.pixel_summary.setToolTip("Pixel size of the included images. Nothing to set.")
        self.pixel_summary.setWordWrap(True)
        self.pixel_summary.setVisible(False)
        self.change_sizes_button = QPushButton("Change…")
        self.change_sizes_button.setToolTip("Show the pixel size boxes, for example to correct a size you typed.")
        self.change_sizes_button.clicked.connect(self._show_size_controls)
        self.summary_row = QWidget()
        summary_layout = QHBoxLayout(self.summary_row)
        summary_layout.setContentsMargins(0, 0, 0, 0)
        summary_layout.addWidget(self.pixel_summary, 1)
        summary_layout.addWidget(self.change_sizes_button)
        self.summary_row.setVisible(False)
        self._changing_sizes = False
        self._size_controller = None
        layout.addWidget(self.summary_row)
        self.calibration_widget = QWidget()
        calibration = QHBoxLayout(self.calibration_widget)
        calibration.setContentsMargins(0, 0, 0, 0)
        self.pixel_x = QDoubleSpinBox()
        self.pixel_y = QDoubleSpinBox()
        self.pixel_z = QDoubleSpinBox()
        for box in (self.pixel_x, self.pixel_y, self.pixel_z):
            box.setDecimals(4)
            box.setMaximum(100000)
            box.setSpecialValueText("unset")
            box.setSuffix(" µm")
        self.pixel_z.setToolTip("Distance between slices of a Z-stack, in µm. Needed for 3D volumes and shapes.")
        apply_cal = self.apply_sizes_button = QPushButton("Set sizes (µm)")
        apply_cal.setToolTip("Save these sizes for the images chosen under Apply to.")
        apply_cal.clicked.connect(self._apply_pixel_size)
        self.size_scope = QComboBox()
        self.size_scope.addItem("this + images without a size", "missing")
        self.size_scope.addItem("this image only", "this")
        self.size_scope.addItem("all included images", "included")
        self.size_scope.setToolTip("Which images Set sizes changes. Sizes read from a file are kept unless you choose every included image.")
        calibration.addWidget(QLabel("X"))
        calibration.addWidget(self.pixel_x)
        calibration.addWidget(QLabel("Y"))
        calibration.addWidget(self.pixel_y)
        calibration.addWidget(QLabel("Z step"))
        calibration.addWidget(self.pixel_z)
        calibration.addWidget(apply_cal)
        layout.addWidget(self.calibration_widget)
        self.scope_widget = QWidget()
        scope_row = QHBoxLayout(self.scope_widget)
        scope_row.setContentsMargins(0, 0, 0, 0)
        scope_row.addWidget(QLabel("Apply to"))
        scope_row.addWidget(self.size_scope, 1)
        layout.addWidget(self.scope_widget)
        self.calibration_widget.setVisible(False)
        self.scope_widget.setVisible(False)
        self._pasting = False  # while a paste fills cells, other panels follow once at the end
        self._pasted_headers: set[str] = set()

    def update_actions(self) -> None:
        """Buttons that would do nothing are off, with the reason in their tooltip."""

        if self.shell.is_busy():
            return  # the run buttons are locked while a run goes on; set_busy puts them back
        controller = self.shell.controller
        open_first = "Open an experiment first (Start tab)."
        for button in (self.add_images_button, self.add_folder_button, self.add_column_button):
            guide.gate(button, controller is not None, open_first)
        guide.gate(
            self.run_selected_button,
            controller is not None and bool(self.selected_ids()),
            open_first if controller is None else "Select images in the list first (click rows; Ctrl or Shift for more).",
        )

    def _update_rename_button(self) -> None:
        controller = self.shell.controller
        can = controller is not None and bool(controller.experiment.channels)
        self.rename_button.setEnabled(can)
        self.rename_button.setToolTip(
            "Give the channels names of your own, for example OTX2 instead of AF594. The names are used in every image, "
            "the channel lists, markers named after a channel and the exported columns. (You can also rename a channel's layer in the layer list.)"
            if can
            else "Open an experiment first: the channels are named for the whole experiment."
        )

    def _rename_channels(self) -> None:
        controller = self.shell.controller
        if controller is None or not controller.experiment.channels:
            self.shell.message("Open an experiment before renaming a channel.")
            return
        channels = sorted(controller.experiment.channels, key=lambda item: item.channel_index)
        dialog = QDialog(self)
        dialog.setWindowTitle("Rename channels")
        column = QVBoxLayout(dialog)
        column.addWidget(QLabel("Name each channel. The names are used in every image of the experiment."))
        form = QFormLayout()
        fields = {}
        for channel in channels:
            field = QLineEdit(str(channel.channel_name))
            field.setToolTip(f"The name of channel {channel.channel_index + 1}. Two channels cannot share a name.")
            fields[channel.channel_index] = field
            form.addRow(f"Channel {channel.channel_index + 1}", field)
        column.addLayout(form)
        problem = QLabel("")
        problem.setWordWrap(True)
        problem.setStyleSheet("QLabel { color: #c0392b; }")
        column.addWidget(problem)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok = buttons.button(QDialogButtonBox.Ok)
        ok.setToolTip("Save these names.")
        buttons.button(QDialogButtonBox.Cancel).setToolTip("Close without renaming anything.")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        column.addWidget(buttons)

        def check() -> None:
            # Silent until something is wrong; then the reason, in red, with OK off.
            typed = {index: field.text().strip() for index, field in fields.items()}
            why = ""
            if any(not name for name in typed.values()):
                why = "A channel needs a name."
            elif len({name.casefold() for name in typed.values()}) < len(typed):
                why = "Two channels have the same name."
            problem.setText(why)
            ok.setEnabled(not why)

        for field in fields.values():
            field.textChanged.connect(check)
        check()
        self._rename_dialog = dialog  # for tests
        self._rename_fields = fields
        if dialog.exec() != QDialog.Accepted:
            return
        self.shell.rename_channels({index: field.text().strip() for index, field in fields.items()})

    def refresh(self) -> None:
        self.refresh_table()
        controller = self.shell.controller
        self.no_experiment.setVisible(controller is None)
        self._update_rename_button()
        self.update_actions()
        if controller is None:
            self.channel_order.setText("No image open.")
            return
        image_id = self.shell._shown_image_id or controller.current_image_id
        if image_id:
            try:
                self.show_channel_order(controller.experiment.image(image_id))
                return
            except KeyError:
                pass
        if controller.experiment.images:
            self.show_channel_order(controller.experiment.images[0])
        else:
            self.channel_order.setText("No image open.")

    def show_channel_order(self, record) -> None:
        controller = self.shell.controller
        names = controller.shown_channel_names(record) if controller is not None else list(record.channel_names or ())  # a renamed channel under its new name
        count = record.number_of_channels or len(names)
        if not count:
            self.channel_order.setText("No channel information in the file.")
            return
        order = format_channel_order_text(names, count)
        path = record.relative_path or record.filename
        self.channel_order.setText(f"Channels: {order}")
        self.channel_order.setToolTip(
            f"{path}\nChannel order comes from each image file. Experimental conditions come from "
            "Sample name and Folder columns, not from renaming channels."
        )

    def refresh_table(self) -> None:
        controller = self.shell.controller
        self.table.blockSignals(True)
        self.table.clear()
        if controller is None:
            self.table.blockSignals(False)
            return
        details = ["Slices", "Channels", "µm/pixel", "Objective"]
        columns = ["Include", "Image", "Sample name", *details, *controller.experiment.metadata_columns, "Status"]
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        records = controller.experiment.images
        self.table.setRowCount(len(records))
        for row, record in enumerate(records):
            include = QTableWidgetItem()
            include.setCheckState(Qt.Checked if record.include else Qt.Unchecked)
            include.setData(Qt.UserRole, record.image_id)
            self.table.setItem(row, 0, include)
            label = record.relative_path or record.filename
            if record.positions_in_file > 1:
                label += f" [position {record.position + 1}]"
            image_item = _read_only(label)
            image_item.setToolTip(record.source_path)
            self.table.setItem(row, 1, image_item)
            self.table.setItem(row, 2, QTableWidgetItem(record.sample_name))
            channels = ", ".join(controller.shown_channel_names(record)) if record.channel_names else str(record.number_of_channels or "")
            values = [
                (
                    f"{record.z_planes} × {record.pixel_size_z:g} µm"
                    if record.z_planes > 1 and record.pixel_size_z
                    else str(record.z_planes or 1)
                ),
                channels,
                f"{record.pixel_size_x:.3f}" if record.pixel_size_x else "not set",
                record.objective,
            ]
            for offset, value in enumerate(values):
                self.table.setItem(row, 3 + offset, _read_only(value))
            first_meta = 3 + len(details)
            for offset, column in enumerate(controller.experiment.metadata_columns):
                self.table.setItem(row, first_meta + offset, QTableWidgetItem(str(record.user_metadata.get(column, ""))))
            self.table.setItem(row, len(columns) - 1, _status_item(record))
        header = self.table.horizontalHeader()
        for column in range(self.table.columnCount()):
            if self.table.columnWidth(column) > 220:
                self.table.setColumnWidth(column, 220)
        header.setStretchLastSection(True)
        self.table.blockSignals(False)
        self._filter(self.filter_box.text())
        self._update_included_label()
        self._update_calibration_visibility()
        self.update_actions()
        self.shell._release_window_later()

    def refresh_status(self) -> None:
        """Rewrite only the Status column, after a change elsewhere (an edit, Include) changed an image's state."""

        controller = self.shell.controller
        if controller is None or not self.table.columnCount():
            return
        column = self.table.columnCount() - 1
        records = {record.image_id: record for record in controller.experiment.images}
        self.table.blockSignals(True)
        try:
            for row in range(self.table.rowCount()):
                item = self.table.item(row, 0)
                record = records.get(item.data(Qt.UserRole)) if item is not None else None
                if record is not None:
                    self.table.setItem(row, column, _status_item(record))
        finally:
            self.table.blockSignals(False)

    @staticmethod
    def _lacks_size(record) -> bool:
        return not record.pixel_size_x or not record.pixel_size_y or (record.z_planes > 1 and not record.pixel_size_z)

    def _update_calibration_visibility(self) -> None:
        # The manual controls appear only when an included image lacks a pixel size, or a Z step for a stack.
        controller = self.shell.controller
        included = [r for r in controller.experiment.images if r.include] if controller is not None else []
        missing = [r for r in included if self._lacks_size(r)]
        if controller is not self._size_controller:
            self._size_controller, self._changing_sizes = controller, False
        self._changing_sizes = self._changing_sizes and bool(included)
        self.calibration_widget.setVisible(bool(missing) or self._changing_sizes)
        self.scope_widget.setVisible(bool(missing) or self._changing_sizes)
        self.pixel_summary.setVisible(bool(included) and not missing)
        self.summary_row.setVisible(bool(included) and not missing)
        self.change_sizes_button.setVisible(not self._changing_sizes)
        for widget in (self.pixel_x, self.pixel_y, self.pixel_z, self.apply_sizes_button):
            widget.setToolTip(widget.toolTip().split("\n\nShown because")[0])
        if missing:
            why = f"\n\nShown because {len(missing)} included image{'s lack' if len(missing) != 1 else ' lacks'} a pixel size or Z step."
            for widget in (self.pixel_x, self.pixel_y, self.pixel_z, self.apply_sizes_button):
                widget.setToolTip(widget.toolTip() + why)
            return
        if not included:
            return

        def span(values: list[float]) -> str:
            low, high = min(values), max(values)
            return f"{low:.3f}" if f"{low:.3f}" == f"{high:.3f}" else f"{low:.3f}–{high:.3f}"

        x_text = span([r.pixel_size_x for r in included])
        y_text = span([r.pixel_size_y for r in included])
        text = f"Pixel size {x_text} µm/pixel" if x_text == y_text else f"Pixel size X {x_text}, Y {y_text} µm/pixel"
        z_steps = [r.pixel_size_z for r in included if r.z_planes > 1 and r.pixel_size_z]
        if z_steps:
            text += f", Z step {span(z_steps)} µm"
        self.pixel_summary.setText(text)

    def _show_size_controls(self) -> None:
        self._changing_sizes = True
        self._update_calibration_visibility()

    def set_notices(self, notices: list[str]) -> None:
        self.notices.setText("<br>".join(f"• {text}" for text in notices))
        self.notices.setVisible(bool(notices))

    def set_pixel_size(self, x, y, z=None) -> None:
        self.pixel_x.setValue(float(x or 0))
        self.pixel_y.setValue(float(y or 0))
        self.pixel_z.setValue(float(z or 0))

    def apply_cell_edit(self, row: int, column: int) -> None:
        controller = self.shell.controller
        if controller is None:
            return
        image_item = self.table.item(row, 0)
        if image_item is None:
            return
        image_id = image_item.data(Qt.UserRole)
        record = controller.experiment.image(image_id)
        header = self.table.horizontalHeaderItem(column).text()
        if header in {"Image", "Slices", "Channels", "µm/pixel", "Objective", "Status"}:
            return
        if header == "Include":
            controller.set_included(image_id, image_item.checkState() == Qt.Checked)
            self._update_included_label()
            self._update_calibration_visibility()
            self.shell.update_navigation()
            self.shell._objects_panel.refresh_image_channels()
        elif header == "Sample name":
            controller.set_sample_name(image_id, self.table.item(row, column).text())
        elif header in controller.experiment.metadata_columns:
            controller.set_metadata(image_id, header, self.table.item(row, column).text())
        else:
            return
        record.sample_name = controller.experiment.image(image_id).sample_name
        if self._pasting:
            self._pasted_headers.add(header)  # the other panels follow, and the experiment is saved, once when the paste is done
            return
        self.shell._autosave()
        self._cell_edited_elsewhere(header)

    def _cell_edited_elsewhere(self, header: str) -> None:
        if header == "Include":
            self.refresh_status()
            self.shell._review_panel.update_status_line()
        if header in ("Include", "Sample name"):
            self.shell._review_panel._show_strip()  # step 5 lists the included images by sample name

    # Names the image list or the exported files already use for something else.
    RESERVED_COLUMNS = (
        "Include", "Image", "Sample name", "Slices", "Channels", "µm/pixel", "Objective", "Status",
        "sample_name", "filename", "image_id", "total_objects", "count_area", "count_area_unit",
        "n_unmeasured", "n_called_by_hand", "qc_status",
    )

    def column_name_problem(self, name: str) -> str:
        """Why ``name`` cannot be a new column ("" when it can)."""

        controller = self.shell.controller
        cleaned = name.strip()
        if not cleaned:
            return "Type a name for the column."
        taken = {*(column.lower() for column in self.RESERVED_COLUMNS), *(column.lower() for column in (controller.experiment.metadata_columns if controller else ()))}
        if cleaned.lower() in taken:
            return f"“{cleaned}” is already used. Choose another name."
        return ""

    def add_metadata_column(self, name: str) -> None:
        """Add an empty column to the image list: the one path for pasting past the last column and the button."""

        controller = self.shell.controller
        if controller is None:
            return
        controller.add_metadata_column(name)
        self.refresh_table()
        self.shell._results_panel._fill_summary_options(controller)

    def _add_column(self) -> None:
        controller = self.shell.require_controller()
        if controller is None or self.shell.is_busy():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Add column")
        column = QVBoxLayout(dialog)
        column.addWidget(QLabel("Name of the new column (for example Genotype or Age):"))
        field = QLineEdit()
        column.addWidget(field)
        problem = QLabel("")
        problem.setWordWrap(True)
        problem.setStyleSheet("QLabel { color: #c0392b; }")
        column.addWidget(problem)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        column.addWidget(buttons)
        ok = buttons.button(QDialogButtonBox.Ok)

        def check(text: str) -> None:
            # Silent while nothing has been typed; then the reason, in red, with OK off.
            why = self.column_name_problem(text) if text else ""
            problem.setText(why)
            ok.setEnabled(bool(text.strip()) and not why)

        field.textChanged.connect(check)
        check("")
        self._column_dialog = dialog  # for tests
        self._column_field = field
        if dialog.exec() != QDialog.Accepted:
            return
        name = field.text().strip()
        if self.column_name_problem(name):
            return
        self.add_metadata_column(name)
        self.shell._autosave()
        self.shell.message(f"Added the column “{name}”. Type or paste values into it.")

    def paste_into(self, row: int, column: int, text: str) -> None:
        controller = self.shell.controller
        if controller is None:
            return
        lines = [line.split("\t") for line in text.strip().splitlines() if line.strip()]
        headers = [self.table.horizontalHeaderItem(index).text() for index in range(self.table.columnCount())]
        self._pasting, self._pasted_headers = True, set()
        try:
            self._paste_cells(controller, row, column, lines, headers)
        finally:
            self._pasting = False
            if self._pasted_headers:
                self.shell._autosave()  # one save for the whole paste
            for header in ("Include", "Sample name"):
                if header in self._pasted_headers:
                    self._cell_edited_elsewhere(header)

    def _paste_cells(self, controller, row: int, column: int, lines: list[list[str]], headers: list[str]) -> None:
        for row_offset, values in enumerate(lines):
            target_row = row + row_offset
            if target_row >= self.table.rowCount():
                break
            for col_offset, value in enumerate(values):
                target_column = column + col_offset
                if target_column >= len(headers):
                    self.add_metadata_column(f"Metadata {target_column - 2}")
                    headers = [self.table.horizontalHeaderItem(index).text() for index in range(self.table.columnCount())]
                item = self.table.item(target_row, target_column)
                if item is not None and headers[target_column] not in {"Image", "Slices", "Channels", "µm/pixel", "Objective", "Status"}:
                    # Setting the text would also apply the cell through itemChanged: apply it once, here.
                    self.table.blockSignals(True)
                    try:
                        item.setText(value)
                    finally:
                        self.table.blockSignals(False)
                    self.apply_cell_edit(target_row, target_column)

    def _add_images(self) -> None:
        controller = self.shell.require_controller()
        if controller is None:
            return
        start = controller.experiment.input_directory or ""
        patterns = " ".join(
            pattern for kind, pattern in (("nd2", "*.nd2"), ("tiff", "*.tif *.tiff")) if kind in self.file_types()
        )
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose images", start, f"Images ({patterns});;All images (*.nd2 *.tif *.tiff)")
        if paths:
            self._import(controller, paths)

    def _add_folder(self) -> None:
        controller = self.shell.require_controller()
        if controller is None:
            return
        start = controller.experiment.input_directory or ""
        directory = choose_existing_directory(
            self,
            "Select a folder of images (highlight it, then Choose; subfolders are included)",
            start,
        )
        if directory:
            self._import(controller, [directory])

    def _import(self, controller, paths) -> None:
        """Read the image list off the interface thread: a large folder takes a while to scan."""

        self.shell._footer.message("Looking for images (subfolders are included)...")

        def listed(notices) -> None:
            self.shell._refresh_all()
            self.set_notices(notices)
            self.shell._footer.message(notices[0] if notices else "No new images were added.")

        types = self.file_types()
        self.shell._start_job(lambda: controller.add_image_paths(paths, file_types=types), listed)

    def _apply_pixel_size(self) -> None:
        controller = self.shell.controller
        if controller is None or not self.shell._nav_ids:
            return
        image_id = self.shell._nav_ids[self.shell._nav_index]
        x = self.pixel_x.value() or None
        y = self.pixel_y.value() or None
        z = self.pixel_z.value()
        scope = self.size_scope.currentData()
        self._changing_sizes = False
        targets = [image_id]
        if scope == "included":
            targets += [record.image_id for record in controller.experiment.images if record.include]
        elif scope == "missing":
            targets += [record.image_id for record in controller.experiment.images if self._lacks_size(record)]
        targets = list(dict.fromkeys(targets))
        sizes = {}
        for target in targets:
            record = controller.experiment.image(target)
            if scope == "missing" and target != image_id:
                # Only fill what is missing; sizes read from the file stay.
                sizes[target] = (record.pixel_size_x or x, record.pixel_size_y or y, record.pixel_size_z or z)
            else:
                sizes[target] = (x, y, z)
        # Images with results measured at the old sizes must be run again; approved ones are asked about first.
        stale = [target for target in targets if controller.pixel_size_makes_stale(target, *sizes[target])]
        approved = [target for target in stale if controller.experiment.image(target).processing_status == "approved"]
        if approved and not self._ask_change_approved(len(approved), len(stale)):
            self.shell.message("Pixel size not changed.")
            return
        for target in targets:
            controller.set_pixel_size(target, *sizes[target])
        self.refresh_table()
        self.shell._objects_panel.update_recommendation()
        self.shell._objects_panel._update_size_hint()
        if self.shell._shown_image_id in targets:
            self.shell.set_pixel_scale(controller.experiment.image(self.shell._shown_image_id))
            self.shell._measure_dock.refresh()
        self.shell._footer.set_units("µm" if x and y else "pixels — no pixel size in this image", keep_detail=True)
        rerun = f" {len(stale)} image{'s need' if len(stale) != 1 else ' needs'} running again." if stale else ""
        done = f"Pixel size set for {len(targets)} image{'s' if len(targets) != 1 else ''}.{rerun}"
        if stale:
            self.shell._show_note = done  # kept in the footer when the image is shown again
            self.shell._refresh_all(keep_image=True)  # every step shows the images that must be run again
        self.shell.message(done)
        self.shell._autosave()

    def _ask_change_approved(self, approved: int, stale: int) -> bool:
        """Approved images lose their approval when their pixel size changes: ask before changing anything."""

        answer = QMessageBox.question(
            self,
            "Change pixel size",
            f"{approved} approved image{'s' if approved != 1 else ''} would need running and approving again, because areas, "
            f"volumes and lengths depend on the pixel size ({stale} image{'s' if stale != 1 else ''} with results in all). Change the pixel size?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes

    def _filter(self, text: str) -> None:
        query = text.casefold()
        kind = self.show_type.currentData() if hasattr(self, "show_type") else "all"
        suffixes = {"nd2": (".nd2",), "tiff": (".tif", ".tiff")}.get(kind)
        for row in range(self.table.rowCount()):
            file_item = self.table.item(row, 1)
            sample_item = self.table.item(row, 2)
            haystack = " ".join(
                item.text() for item in (file_item, sample_item) if item is not None
            ).casefold()
            hidden = bool(query) and query not in haystack
            if suffixes and file_item is not None:
                path = (file_item.toolTip() or file_item.text()).casefold()
                hidden = hidden or not path.endswith(suffixes)
            self.table.setRowHidden(row, hidden)

    def file_types(self) -> list[str]:
        """The file types Add images and Add folder take: those chosen when the experiment was made."""

        controller = self.shell.controller
        return list(controller.experiment.import_file_types) if controller and controller.experiment.import_file_types else ["nd2", "tiff"]

    def selected_ids(self) -> list[str]:
        rows = sorted({index.row() for index in self.table.selectionModel().selectedRows()})
        return [self.table.item(row, 0).data(Qt.UserRole) for row in rows if self.table.item(row, 0) is not None]

    def _update_included_label(self) -> None:
        controller = self.shell.controller
        if controller is None:
            self.included_label.setText("")
            return
        total = len(controller.experiment.images)
        included = len(controller.included_ids())
        kinds = {}
        for record in controller.experiment.images:
            if record.include:
                kind = "ND2" if record.source_path.lower().endswith(".nd2") else "TIFF"
                kinds[kind] = kinds.get(kind, 0) + 1
        detail = ", ".join(f"{count} {kind}" for kind, count in sorted(kinds.items()))
        self.included_label.setText(
            f"<b>{included} of {total} images included</b>" + (f" ({detail})" if detail else "")
        )
        self.included_label.setToolTip("Run all images analyzes only included images.")


# One set of words for how each image of a run went, used everywhere a run is summarized.
JOB_WORDS = {"Success": "finished", "Warning": "needs a look", "Failure": "failed"}
QC_WORDS = {"success": "No problems found", "warning": "Needs a look (see Run log)"}


def run_outcome(completed: int, warnings: int, failed: int) -> str:
    """For example '7 finished, 1 needs a look, 1 failed'."""

    parts = [f"{completed} finished"]
    if warnings:
        parts.append(f"{warnings} need{'s' if warnings == 1 else ''} a look")
    if failed:
        parts.append(f"{failed} failed")
    return ", ".join(parts)


# Plain words for an image's state. A failed run and a run with warnings are both saved as
# needs_attention; last_result tells them apart.
STATUS_WORDS = {
    "not_analyzed": "Not run",
    "analyzed": "Analyzed",
    "needs_attention": "Needs a look",
    "reviewed": "Reviewed",
    "approved": "Approved",
    "excluded": "Left out",
    "running": "Running",
}


def _status_text(record) -> str:
    if record.last_result == "Failure" and record.processing_status == "needs_attention":
        return "Failed"
    return STATUS_WORDS.get(record.processing_status, record.processing_status.replace("_", " ").capitalize())


def _status_item(record) -> QTableWidgetItem:
    status = _status_text(record)
    if record.last_message and record.last_result == "Failure":
        status = f"{status}: {record.last_message}"
    item = _read_only(status)
    item.setToolTip(record.last_message or status)
    return item


def _expression_cell(item: QTableWidgetItem | None) -> str:
    """The saved expression behind a result-row cell (its text for rows typed by older versions)."""

    if item is None:
        return ""
    return str(item.data(Qt.UserRole) or item.text()).strip()


def _read_only(text: str) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
    return item


class ManifestTable(QTableWidget):
    def __init__(self, panel: ExperimentPanel):
        super().__init__()
        self.panel = panel
        self.setSortingEnabled(True)
        self.itemChanged.connect(lambda item: panel.apply_cell_edit(item.row(), item.column()))
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls()]
        controller = self.panel.shell.require_controller()
        if controller is not None and paths:
            # The same as Add images / Add folder: off the interface thread, with the ticked file types.
            self.panel._import(controller, paths)

    def keyPressEvent(self, event) -> None:
        from qtpy.QtGui import QKeySequence
        from qtpy.QtWidgets import QApplication

        if event.matches(QKeySequence.Paste):
            self.panel.paste_into(self.currentRow(), self.currentColumn(), QApplication.clipboard().text())
            return
        super().keyPressEvent(event)


class CollapsibleSection(QWidget):
    """A heading that opens and closes the box under it (closed until it is opened, or something in it is in use).

    Give it the box (``body``), or leave it out and fill an empty one with ``add_widget``.
    """

    def __init__(self, title: str, body: QWidget | None = None, tip: str = ""):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)
        self.title = title
        self.header = QToolButton()
        self.header.setText(title)
        self.header.setCheckable(True)
        self.header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.header.setArrowType(Qt.RightArrow)
        self.header.setStyleSheet("QToolButton { border: none; font-weight: bold; text-align: left; }")
        self.header.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        if tip:
            self.header.setToolTip(tip)
        self.header.toggled.connect(self.set_open)
        self.toggle = self.header
        if body is None:
            body = QWidget()
            inner = QVBoxLayout(body)
            inner.setContentsMargins(12, 0, 0, 0)
        self.body = body
        self.body.setVisible(False)
        outer.addWidget(self.header)
        outer.addWidget(self.body)

    def add_widget(self, widget: QWidget) -> None:
        self.body.layout().addWidget(widget)

    def is_open(self) -> bool:
        return self.header.isChecked()

    def set_open(self, on: bool) -> None:
        self.header.blockSignals(True)
        self.header.setChecked(on)
        self.header.blockSignals(False)
        self.header.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.body.setVisible(on)


class ObjectsPanel(QWidget):
    def __init__(self, shell: CellQuantWindow):
        super().__init__()
        self.shell = shell
        self._noted_model_swaps: set[str] = set()
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self._form = form
        self.object_name = QLineEdit("Objects")
        self.channel = QComboBox()
        self.channel.currentIndexChanged.connect(lambda _index: self._update_channel_counts())
        self.method = QComboBox()
        _fill_options(self.method, METHOD_OPTIONS)
        self.threshold_method = QComboBox()
        _fill_options(self.threshold_method, THRESHOLD_OPTIONS)
        self.threshold = QDoubleSpinBox()
        self.threshold.setMaximum(1e9)
        self.sigma = QDoubleSpinBox()
        self.sigma.setMaximum(100)
        self.sigma.setSuffix(" px")  # the smoothing is a Gaussian width in pixels
        guide.add_range_tip(self.sigma, "px")
        self.min_area = QDoubleSpinBox()
        self.max_area = QDoubleSpinBox()
        for box in (self.min_area, self.max_area):
            box.setSpecialValueText("none")  # 0 keeps every size
        for box in (self.min_area, self.max_area):
            box.setMaximum(1e12)
        self.min_area.setValue(DEFAULT_MIN_AREA_UM2)
        self.area_unit = QComboBox()
        _fill_options(self.area_unit, AREA_UNIT_OPTIONS)
        _choose(self.area_unit, "um2")
        # The size boxes show the unit chosen next to them. Choosing another unit converts what is typed
        # (see _area_unit_changed); loading settings or showing another image only changes the unit.
        self._area_unit_shown = "um2"
        self._loading_area = False
        self.min_area.setSuffix(" µm²")
        self.max_area.setSuffix(" µm²")
        self.area_unit.currentIndexChanged.connect(self._area_unit_changed)
        self.nucleus_diameter_um = QDoubleSpinBox()
        self.nucleus_diameter_um.setRange(1.0, 50.0)
        self.nucleus_diameter_um.setDecimals(1)
        self.nucleus_diameter_um.setSingleStep(0.5)
        self.nucleus_diameter_um.setValue(DEFAULT_NUCLEUS_DIAMETER_UM)
        self.nucleus_diameter_um.setToolTip(
            "Typical nucleus diameter in micrometers. Most nuclei are about 5–7 µm across. "
            "Sizes the 3D smallest-object cutoff, Cellpose's resizing when Resize to nucleus size is on, "
            "and the suggested debris floor in µm²."
        )
        guide.add_range_tip(self.nucleus_diameter_um, "µm")
        self.size_hint = QLabel("")
        self.size_hint.setWordWrap(True)
        self.nucleus_diameter_um.valueChanged.connect(lambda _value: self._update_size_hint())
        # Z-stacks: 2D (one slice / max projection), 2D + stitching, or true 3D.
        from cellquant.hardware import Z_OPTION_LABELS

        self._gpu_status: dict = {}
        self._recommended: str | None = None
        self.z_stack = QComboBox()
        for mode, text in Z_OPTION_LABELS.items():
            self.z_stack.addItem(text, mode)
        self.z_stack.setToolTip(
            "2D: one slice — only that plane.\n"
            "2D: max projection — brightest value through all slices (nuclei at different depths can merge).\n"
            "2D + stitching — segment each slice, then join overlapping outlines into 3D objects.\n"
            "True 3D — segment the whole volume at once (slow; needs closely spaced slices).\n"
            "Times are estimates for this computer."
        )
        self.z_slice = QSpinBox()
        self.z_slice.setRange(0, 1000)
        self.z_slice.setSpecialValueText("middle")
        self.z_slice.setToolTip("Which slice to analyze (1 = first). 'middle' uses the middle slice of each image.")
        guide.add_range_tip(self.z_slice)
        self.z_slice.setEnabled(False)
        z_row = QHBoxLayout()
        z_row.addWidget(self.z_stack, 1)
        self.z_slice_label = QLabel("Slice")
        z_row.addWidget(self.z_slice_label)
        z_row.addWidget(self.z_slice)
        z_row.setContentsMargins(0, 0, 0, 0)
        self.z_link = QDoubleSpinBox()
        self.z_link.setRange(0.05, 0.95)
        self.z_link.setSingleStep(0.05)
        self.z_link.setValue(0.25)
        self.z_link.setToolTip(
            "How much an outline must overlap the one in the next slice to be the same nucleus "
            "(intersection over union). Lower: fewer nuclei split across slices, but stacked nuclei may join. "
            "Higher: the reverse. 0.25 is Cellpose's usual value."
        )
        guide.add_range_tip(self.z_link)
        self.z_scale = QComboBox()
        self.z_scale.addItem("Whole stack (recommended)", "stack")
        self.z_scale.addItem("Each slice separately", "slice")
        self.z_scale.setToolTip(
            "Scale brightness (and automatic thresholds) once for the whole stack, so a dim top or bottom "
            "slice stays dim and its outlines match the neighboring slices. 'Each slice' is Cellpose's default."
        )
        self.z_min_slices = QSpinBox()
        self.z_min_slices.setRange(1, 100)
        self.z_min_slices.setToolTip("Remove objects found in fewer slices than this. 1 keeps everything; one-slice objects are flagged either way.")
        guide.add_range_tip(self.z_min_slices, "slices")
        self.z3d_box = QWidget()
        z3d = QFormLayout(self.z3d_box)
        self._z3d_form = z3d
        z3d.setContentsMargins(0, 0, 0, 0)
        z3d.addRow("Link overlap", self.z_link)
        z3d.addRow("Brightness", self.z_scale)
        z3d.addRow("Minimum slices", self.z_min_slices)
        self.z3d_box.setVisible(False)
        self.z_recommend = QLabel("")
        self.z_recommend.setWordWrap(True)
        self.z_recommend.setTextFormat(Qt.RichText)
        self.z_recommend.setStyleSheet("QLabel { background: rgba(60, 130, 220, 0.14); border-radius: 6px; padding: 6px; }")
        self.z_use = QPushButton("Use recommended")
        self.z_use.setToolTip("Choose the Z option suggested for this computer.")
        self.z_use.clicked.connect(self.use_recommendation)
        self.z_recommend.setSizePolicy(_size_flag("Preferred"), _size_flag("MinimumExpanding"))
        self.z_recommend_box = QWidget()
        recommend_column = QVBoxLayout(self.z_recommend_box)
        recommend_column.setContentsMargins(0, 0, 0, 0)
        recommend_column.addWidget(self.z_recommend)
        use_row = QHBoxLayout()
        use_row.addStretch(1)
        use_row.addWidget(self.z_use)
        recommend_column.addLayout(use_row)
        self.z_recommend_box.setVisible(False)
        self.z_box = QWidget()
        z_column = QVBoxLayout(self.z_box)
        z_column.setContentsMargins(0, 0, 0, 0)
        z_column.addLayout(z_row)
        z_column.addWidget(self.z3d_box)
        self.z_stack.currentIndexChanged.connect(lambda _index: self._z_mode_changed())
        self.z_stack.activated.connect(lambda _index: self._note_z_mode())  # only a choice made by the user
        from cellquant.engines import CELLPOSE_CLASSIC, CELLPOSE_SAM, ENGINE_LABELS, cellpose_engine

        self.engine = cellpose_engine()
        # Whether a GPU was found, at the top of the page so it is seen before any run.
        self.gpu_label = QLabel("")
        self.gpu_label.setWordWrap(True)
        self.gpu_label.setTextFormat(Qt.RichText)
        # No GPU switch: Cellpose uses a usable GPU on its own; the banner says which is used.
        self.gpu_banner = QWidget()
        gpu_row = QHBoxLayout(self.gpu_banner)
        gpu_row.setContentsMargins(0, 0, 0, 0)
        gpu_row.addWidget(self.gpu_label, 1)
        self._show_gpu_banner("Checking for a GPU...", "neutral")
        layout.addWidget(self.gpu_banner)
        # One engine is installed per environment; the other is listed so users know it exists.
        self.engine_choice = QComboBox()
        for key in (CELLPOSE_SAM, CELLPOSE_CLASSIC):
            if self.engine.installed and key == self.engine.key:
                self.engine_choice.addItem(self.engine.label, key)
            else:
                self.engine_choice.addItem(f"{ENGINE_LABELS[key]} (not installed)", key)
                self.engine_choice.model().item(self.engine_choice.count() - 1).setEnabled(False)
        if self.engine.installed:
            self.engine_choice.setCurrentIndex(max(0, self.engine_choice.findData(self.engine.key)))
            self.engine_choice.setToolTip(
                "The Cellpose installed in this environment. To use the other one, start CellQuant with it "
                "(Open CellQuant.bat asks which one)."
            )
        else:
            self.engine_choice.insertItem(0, "Cellpose not installed", None)
            self.engine_choice.setCurrentIndex(0)
            self.engine_choice.setEnabled(False)
            self.engine_choice.setToolTip("Install Cellpose 3 or 4 to use the cellpose method.")
        self.engine_choice_label = QLabel("Cellpose engine")
        self.method.currentIndexChanged.connect(lambda _index: self.update_recommendation())
        self.method.currentIndexChanged.connect(lambda _index: self._method_changed())
        self.threshold_method.currentIndexChanged.connect(lambda _index: self._method_changed())
        # Root decisions first: what to segment, how, then how to treat Z, then size.
        default_label = QLabel("Default channel")
        default_label.setToolTip("Used for every image left on Default below.")
        form.addRow(default_label, self.channel)
        self._build_image_channels()
        form.addRow(self.image_channels_box)
        form.addRow("Method", self.method)
        form.addRow(self.engine_choice_label, self.engine_choice)
        form.addRow("Z-stack mode", self.z_box)  # shown only when an included image is a Z-stack (_update_z_visibility)
        form.addRow(self.z_recommend_box)  # full width, so the explanation is readable
        form.addRow("Nucleus diameter (µm)", self.nucleus_diameter_um)
        form.addRow(self.size_hint)
        form.addRow("Size unit", self.area_unit)
        form.addRow("Min size", self.min_area)
        form.addRow("Max size", self.max_area)
        form.addRow("Threshold", self.threshold_method)
        form.addRow("Manual threshold", self.threshold)
        form.addRow("Smoothing sigma", self.sigma)
        layout.addLayout(form)
        self.crop = QCheckBox("Crop to the region of interest before finding objects")
        self.crop.setToolTip(
            "Find the area(s) holding the positive cells on the channels ticked below, grow them by the margin, "
            "and find objects only inside rectangles around them. Brightness scaling and thresholds still come "
            "from the whole image, and results stay in full-image coordinates. Off by default."
        )
        self.crop_box = QGroupBox("Crop settings")
        crop_form = QFormLayout(self.crop_box)
        self.crop_channels = QListWidget()
        self.crop_channels.setMaximumHeight(90)
        self.crop_channels.setToolTip(
            "The region must be positive on every ticked channel (AND). By default the channel of the results' "
            "denominator (for example the reporter)."
        )
        self.crop_margin = QDoubleSpinBox()
        self.crop_margin.setRange(0, 1000)
        self.crop_margin.setValue(50.0)
        self.crop_margin.setSuffix(" µm")
        guide.add_range_tip(self.crop_margin)
        self.crop_warning = QLabel("")
        self.crop_warning.setWordWrap(True)
        self.crop_warning.setStyleSheet("QLabel { color: #b9770e; }")
        crop_form.addRow("Positive on", self.crop_channels)
        crop_form.addRow("Margin", self.crop_margin)
        crop_form.addRow(self.crop_warning)
        self.crop_box.setVisible(False)
        self.crop.toggled.connect(self.crop_box.setVisible)
        self.crop.toggled.connect(lambda _checked: self._crop_changed())
        self.crop_channels.itemChanged.connect(lambda _item: self._crop_changed())
        # Rarely used: collapsed until needed, and open from the start when a saved recipe already crops.
        self.crop_section = CollapsibleSection("Region of interest (optional)", tip="Optional: find objects only in the part of the image that holds the positive cells.")
        self.crop_section.add_widget(self.crop)
        self.crop_section.add_widget(self.crop_box)
        layout.addWidget(self.crop_section)
        self.advanced_toggle = QCheckBox("Advanced")
        self.advanced_box = QGroupBox("Advanced")
        self.advanced_box.setVisible(False)
        self.advanced_toggle.toggled.connect(self.advanced_box.setVisible)
        advanced = QFormLayout(self.advanced_box)
        self._advanced_form = advanced
        self.fill_holes = QCheckBox("Fill holes")
        self.fill_holes.setChecked(True)
        self.opening = QSpinBox()
        self.closing = QSpinBox()
        self.watershed = QCheckBox("Watershed")
        self.watershed_distance = QDoubleSpinBox()
        self.watershed_distance.setValue(5)
        self.compactness = QDoubleSpinBox()
        # Editable so a path to a trained model can be typed in.
        self.cellpose_model = QComboBox()
        self.cellpose_model.setEditable(True)
        self.cellpose_model.addItems(list(self.engine.models))
        self.diameter = QDoubleSpinBox()
        self.diameter.setRange(0, 10000)
        self.diameter.setSpecialValueText("from µm")
        self.diameter.setToolTip(
            "Optional Cellpose diameter in pixels. Leave at 0 to convert Nucleus diameter (µm) "
            "with each image's own pixel size, or to let Cellpose decide when pixel size is unknown."
        )
        guide.add_range_tip(self.diameter, "px")
        # Off by default: Cellpose-SAM sees the image at its own size (settings saved before keep resizing).
        self.resize_to_diameter = QCheckBox("Resize to nucleus size")
        self.resize_to_diameter.setToolTip(
            "Off: Cellpose-SAM sees each image at its own size. Fast, and good for most nuclei.\n"
            "On: the image is first enlarged or shrunk so nuclei are about 30 px across, Cellpose-SAM's "
            "training size, using Nucleus diameter. Can help with very small or very large nuclei, but "
            "small nuclei make it much slower (10 px nuclei: about 9 times the work in 2D, more in 3D).\n"
            "Classic Cellpose always resizes."
        )
        self.flow = QDoubleSpinBox()
        self.flow.setValue(0.4)
        self.cellprob = QDoubleSpinBox()
        self.cellprob.setRange(-6, 6)
        guide.add_range_tip(self.cellprob)
        # Full 3D only (Cellpose-SAM paper defaults); 0 voxels = scaled to each image.
        self.niter_3d = QSpinBox()
        self.niter_3d.setRange(10, 10000)
        self.niter_3d.setSingleStep(100)
        self.niter_3d.setValue(FULL_3D_NITER)
        guide.add_range_tip(self.niter_3d)
        self.flow3d_smooth = QDoubleSpinBox()
        self.flow3d_smooth.setRange(0, 10)
        self.flow3d_smooth.setDecimals(1)
        self.flow3d_smooth.setSingleStep(0.5)
        self.flow3d_smooth.setValue(FULL_3D_FLOW_SMOOTH)
        guide.add_range_tip(self.flow3d_smooth)
        self.tile_overlap_3d = QDoubleSpinBox()
        self.tile_overlap_3d.setRange(*TILE_OVERLAP_RANGE)
        self.tile_overlap_3d.setDecimals(2)
        self.tile_overlap_3d.setSingleStep(0.05)
        self.tile_overlap_3d.setValue(FULL_3D_TILE_OVERLAP)
        guide.add_range_tip(self.tile_overlap_3d)
        # 2D and stitching only; in true 3D the 3D smallest object replaces it.
        self.min_size_px = QSpinBox()
        self.min_size_px.setRange(0, 1000000)
        self.min_size_px.setValue(DEFAULT_CELLPOSE_MIN_SIZE)
        guide.add_range_tip(self.min_size_px, "px")
        self.augment = QCheckBox("Average over tiles (slower)")
        self.min_voxels_3d = QSpinBox()
        self.min_voxels_3d.setRange(0, 1000000)
        self.min_voxels_3d.setSpecialValueText("auto")
        guide.add_range_tip(self.min_voxels_3d, "voxels")
        self.watershed.toggled.connect(lambda _checked: self._method_changed())
        self.resize_to_diameter.toggled.connect(lambda _checked: self._show_3d_rows())
        self.object_name.setToolTip("The name of the objects in the results, for example Nuclei.")
        advanced.addRow("Object set name", self.object_name)
        advanced.addRow(self.fill_holes)
        advanced.addRow("Opening radius (px)", self.opening)
        advanced.addRow("Closing radius (px)", self.closing)
        advanced.addRow(self.watershed)
        advanced.addRow("Watershed minimum distance", self.watershed_distance)
        advanced.addRow("Watershed compactness", self.compactness)
        advanced.addRow("Cellpose model", self.cellpose_model)
        # Cellpose-SAM only: up to two more channels it reads together with the source channel.
        self.extra_channels = QListWidget()
        self.extra_channels.setMaximumHeight(70)
        self.extra_channels_note = QLabel("")
        self.extra_channels_note.setWordWrap(True)
        self.extra_channels_note.setStyleSheet("QLabel { color: #b9770e; }")
        self.extra_channels.itemChanged.connect(lambda _item: self._extra_channels_changed())
        self.channel.currentIndexChanged.connect(lambda _index: self._fill_extra_channels())
        advanced.addRow("Extra input channels", self.extra_channels)
        advanced.addRow(self.extra_channels_note)
        advanced.addRow(self.resize_to_diameter)
        advanced.addRow("Cellpose diameter (px)", self.diameter)
        advanced.addRow("Flow threshold", self.flow)
        advanced.addRow("Cell probability threshold", self.cellprob)
        advanced.addRow("Smallest object (px)", self.min_size_px)
        advanced.addRow(self.augment)
        advanced.addRow("3D iterations", self.niter_3d)
        advanced.addRow("3D flow smoothing", self.flow3d_smooth)
        advanced.addRow("3D smallest object (voxels)", self.min_voxels_3d)
        advanced.addRow("3D tile overlap", self.tile_overlap_3d)
        layout.addWidget(self.advanced_toggle)
        layout.addWidget(self.advanced_box)
        actions = QHBoxLayout()
        preview = QPushButton("Preview")
        preview.clicked.connect(shell.preview_current)
        preview.setToolTip("Find objects in the part of the image on screen, to check the settings quickly.")
        run = QPushButton("Run this image")
        run.clicked.connect(shell.run_current)
        run.setToolTip("Find objects and measure markers in the whole image on screen. Use it to try the settings on one image.")
        run_all = QPushButton("Find objects in all images")
        run_all.clicked.connect(lambda: shell._results_panel._run_all())
        run_all.setToolTip(
            "Run every included image with the current settings, one after another (the same as Run all images in step 6). "
            "Use it when you already know the settings: no need to run or review one image first."
        )
        actions.addWidget(preview)
        actions.addWidget(run)
        layout.addLayout(actions)
        layout.addWidget(run_all)
        layout.addStretch(1)
        self._update_size_hint()
        self._method_changed()
        self._update_z_visibility()

    def _note_model_swap(self, saved: str, used: str) -> None:
        """Say in the run log, once per saved name, that a saved model is not available in this engine."""

        from cellquant.engines import ENGINE_LABELS

        if saved in self._noted_model_swaps:
            return
        self._noted_model_swaps.add(saved)
        footer = getattr(self.shell, "_footer", None)
        if footer is not None:
            footer.log.append(
                f"Saved Cellpose model '{saved}' is not available in {ENGINE_LABELS[self.engine.key]}; using '{used}' instead."
            )

    def refresh(self) -> None:
        controller = self.shell.controller
        self.channel.clear()
        if controller is None:
            return
        for channel in controller.experiment.channels:
            self.channel.addItem(channel_label(channel.channel_index, channel.channel_name), channel.channel_index)
        recipe = controller.recipe
        self.object_name.setText(recipe.object_set.name)
        _choose(self.method, recipe.object_set.algorithm)
        channel_index = self.channel.findData(recipe.object_set.segmentation_channel)
        if channel_index >= 0:
            self.channel.setCurrentIndex(channel_index)
        self.z_stack.setCurrentIndex(max(0, self.z_stack.findData(recipe.z_stack)))
        self.z_slice.setValue(0 if recipe.z_index is None else recipe.z_index + 1)
        self.z_link.setValue(recipe.z_stitch_threshold)
        self.z_scale.setCurrentIndex(max(0, self.z_scale.findData(recipe.z_scale_brightness)))
        self.z_min_slices.setValue(recipe.z_min_slices)
        self._apply_z_enablement()
        parameters = recipe.object_set.parameters
        _choose(self.threshold_method, str(parameters.get("threshold_method", "otsu")))
        if parameters.get("threshold") is not None:
            self.threshold.setValue(float(parameters["threshold"]))
        self.sigma.setValue(float(parameters.get("sigma", 0)))
        self.fill_holes.setChecked(bool(parameters.get("fill_holes", True)))
        self.opening.setValue(int(parameters.get("opening_radius_px", 0)))
        self.closing.setValue(int(parameters.get("closing_radius_px", 0)))
        self.watershed.setChecked(bool(parameters.get("use_watershed", False)))
        self.watershed_distance.setValue(float(parameters.get("watershed_min_distance_px", 5)))
        self.compactness.setValue(float(parameters.get("watershed_compactness", 0)))
        saved_model = parameters.get("model")
        model = saved_model or self.engine.default_model
        if saved_model and self.engine.installed and self.engine.key is not None:
            from cellquant.segmentation import engine_model

            model = engine_model(self.engine, saved_model)
            if model != saved_model:
                self._note_model_swap(str(saved_model), str(model))
        self.cellpose_model.setCurrentText(str(model or ""))
        self._refresh_crop(controller)
        from cellquant.segmentation import extra_channel_indices

        self._fill_extra_channels(extra_channel_indices(parameters))
        pixel = self._pixel_size_um()
        if parameters.get("diameter_um") is not None:
            self.nucleus_diameter_um.setValue(float(parameters["diameter_um"]))
        elif parameters.get("diameter_px") and pixel:
            self.nucleus_diameter_um.setValue(float(parameters["diameter_px"]) * float(pixel))
        else:
            self.nucleus_diameter_um.setValue(DEFAULT_NUCLEUS_DIAMETER_UM)
        # Advanced px override only when the recipe stored pixels without a µm value.
        if parameters.get("diameter_px") and parameters.get("diameter_um") is None:
            self.diameter.setValue(float(parameters["diameter_px"]))
        else:
            self.diameter.setValue(0)
        # Cellpose settings saved without the key resized; a new Cellpose setup starts without resizing,
        # and so does true 3D, where resizing small nuclei is very slow.
        resize = recipe.object_set.algorithm == "cellpose" and recipe.z_stack != "full_3d"
        self.resize_to_diameter.setChecked(bool(parameters.get("resize_to_diameter", resize)))
        self._show_3d_rows()
        self.flow.setValue(float(parameters.get("flow_threshold", 0.4)))
        self.cellprob.setValue(float(parameters.get("cellprob_threshold", 0)))
        self.niter_3d.setValue(int(parameters.get("niter_3d") or FULL_3D_NITER))
        self.flow3d_smooth.setValue(float(parameters.get("flow3D_smooth", FULL_3D_FLOW_SMOOTH)))
        self.min_voxels_3d.setValue(int(parameters.get("min_voxels_3d") or 0))
        self.tile_overlap_3d.setValue(float(parameters.get("tile_overlap_3d") or FULL_3D_TILE_OVERLAP))
        self.min_size_px.setValue(int(parameters.get("min_size", DEFAULT_CELLPOSE_MIN_SIZE)))
        self.augment.setChecked(bool(parameters.get("augment", False)))
        has_calibration = pixel is not None
        self._loading_area = True  # the saved numbers are in the saved unit: nothing is converted
        if parameters.get("min_area_um2") is not None:
            _choose(self.area_unit, "um2")
            self.min_area.setValue(float(parameters["min_area_um2"]))
        elif parameters.get("min_area_px") is not None:
            _choose(self.area_unit, "px")
            self.min_area.setValue(float(parameters["min_area_px"]))
        else:
            if has_calibration:
                _choose(self.area_unit, "um2")
                self.min_area.setValue(DEFAULT_MIN_AREA_UM2)
            else:
                _choose(self.area_unit, "px")
                self.min_area.setValue(0)
        if parameters.get("max_area_um2") is not None:
            self.max_area.setValue(float(parameters["max_area_um2"]))
        elif parameters.get("max_area_px") is not None:
            self.max_area.setValue(float(parameters["max_area_px"]))
        else:
            self.max_area.setValue(0)
        self._loading_area = False
        self._update_size_hint()
        self.update_recommendation()
        self.refresh_image_channels()

    # -- a channel per image: set in the Plan (one home for it); step 2 keeps the default and a count --------------

    def _build_image_channels(self) -> None:
        box = QWidget()
        column = QVBoxLayout(box)
        column.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.plan_channels_button = QPushButton("Different channel for some images…")
        self.plan_channels_button.setToolTip(
            "Open the Plan (also Analyses ▾ → Plan…): choose, for single images, a folder or a channel layout, "
            "the channel objects are found in. Images left on Default use the Default channel above. One run does them all."
        )
        self.plan_channels_button.clicked.connect(lambda: self.shell.show_plan())
        row.addWidget(self.plan_channels_button)
        row.addStretch(1)
        self.image_channel_counts = QLabel("")
        self.image_channel_counts.setStyleSheet("QLabel { color: gray; }")
        self.image_channel_counts.setWordWrap(True)
        column.addLayout(row)
        column.addWidget(self.image_channel_counts)
        self.image_channels_box = box

    def _image_channel_text(self, controller, ids: list[str]) -> str:
        chosen = controller.group_plan_channel(ids)
        if chosen is None:
            return "Default"
        return "Mixed" if chosen == "mixed" else str(chosen)

    def refresh_image_channels(self) -> None:
        """After images were included, left out or given another channel: the counts, and whether the Z options apply."""

        self._update_channel_counts()
        self._update_z_visibility()

    def _update_channel_counts(self) -> None:
        """How many images use each channel; Default names the channel chosen above, saved or not."""

        controller = self.shell.controller
        if controller is None:
            self.image_channel_counts.setText("")
            return
        counts: dict[str, int] = {}
        for record in controller.experiment.images:
            if record.include:
                text = self._image_channel_text(controller, [record.image_id])
                counts[text] = counts.get(text, 0) + 1
        index = self.channel.currentData()
        if index is None:
            index = controller.recipe.object_set.segmentation_channel
        default = channel_label(index, controller._channel_name(index))
        self.image_channel_counts.setText(
            " · ".join(f"{name}: {count}" for name, count in counts.items()).replace("Default:", f"Default ({default.split(' = ')[-1]}):")
        )

    def _pixel_size_um(self) -> float | None:
        controller = self.shell.controller
        if controller is None:
            return None
        for record in controller.experiment.images:
            if record.include and record.pixel_size_x:
                return float(record.pixel_size_x)
        for record in controller.experiment.images:
            if record.pixel_size_x:
                return float(record.pixel_size_x)
        return None

    def _shown_pixel_size(self) -> float | None:
        """µm per pixel of the image on screen (None when it has no size, or different X and Y sizes)."""

        controller = self.shell.controller
        image_id = self.shell._shown_image_id or (self.shell._nav_ids[self.shell._nav_index] if self.shell._nav_ids else None)
        if controller is None or image_id is None:
            return None
        record = controller.experiment.image(image_id)
        try:
            from cellquant.errors import CalibrationError
            from cellquant.regions import isotropic_pixel_size

            return isotropic_pixel_size(record.pixel_size_x, record.pixel_size_y)
        except CalibrationError:
            return None

    def _area_unit_changed(self, _index: int = 0) -> None:
        """Follow the Size unit in the boxes' suffix; when the user chose it, convert Min size and Max size
        with the shown image's pixel size, so 20 µm² does not silently become 20 px²."""

        unit = str(self.area_unit.currentData())
        previous, self._area_unit_shown = self._area_unit_shown, unit
        suffix = " µm²" if unit == "um2" else " px²"
        for box in (self.min_area, self.max_area):
            box.setSuffix(suffix)
        if self._loading_area or unit == previous or not (self.min_area.value() or self.max_area.value()):
            return
        pixel = self._shown_pixel_size()
        if not pixel:
            self.shell.message("Min size and Max size kept as typed: the image shown has no pixel size to convert them with.")
            return
        factor = pixel * pixel if unit == "um2" else 1.0 / (pixel * pixel)
        for box in (self.min_area, self.max_area):
            if box.value():
                box.setValue(box.value() * factor)
        self.shell.message(f"Min size and Max size converted to {suffix.strip()} with {pixel:g} µm/pixel.")

    def _update_size_hint(self) -> None:
        diameter = self.nucleus_diameter_um.value()
        typical_area = math.pi * (diameter / 2.0) ** 2
        pixel = self._pixel_size_um()
        if pixel:
            px = diameter / pixel
            self.size_hint.setText(f"≈ {typical_area:.0f} µm², {px:.0f} px across")
            self.size_hint.setToolTip(
                f"A {diameter:g} µm nucleus is about {typical_area:.0f} µm² "
                f"(≈ {px:.0f} px across at {pixel:g} µm/pixel). "
                f"Min size defaults to {DEFAULT_MIN_AREA_UM2:g} µm² to drop debris."
            )
        else:
            self.size_hint.setText(f"≈ {typical_area:.0f} µm² (no pixel size)")
            self.size_hint.setToolTip(
                f"A {diameter:g} µm nucleus is about {typical_area:.0f} µm². "
                "Set µm/pixel in step 1 to convert this for Cellpose and to use µm² size filters."
            )

    def _method_changed(self) -> None:
        """Show only the settings the chosen method uses."""

        cellpose = self.method.currentData() == "cellpose"
        self.engine_choice_label.setVisible(cellpose)
        self.engine_choice.setVisible(cellpose)
        _show_row(self._form, self.threshold_method, not cellpose)
        _show_row(self._form, self.threshold, not cellpose and self.threshold_method.currentData() == "manual")
        _show_row(self._form, self.sigma, not cellpose)
        advanced = self._advanced_form
        for widget in (self.fill_holes, self.opening, self.closing, self.watershed):
            _show_row(advanced, widget, not cellpose)
        for widget in (self.watershed_distance, self.compactness):
            _show_row(advanced, widget, not cellpose and self.watershed.isChecked())
        for widget in (self.cellpose_model, self.cellprob):
            _show_row(advanced, widget, cellpose)
        self._show_3d_rows()
        self._refresh_gpu_banner()

    def _engine_key(self) -> str | None:
        """The engine these settings use: the installed one, else the one saved in the settings
        (a computer that only prepares cluster packages has no Cellpose)."""

        if self.engine.installed and self.engine.key is not None:
            return self.engine.key
        controller = self.shell.controller
        if controller is None:
            return None
        return (controller.recipe.object_set.parameters or {}).get("engine")

    def _show_3d_rows(self) -> None:
        if not hasattr(self, "min_voxels_3d"):  # the Z options are built before the Advanced box
            return
        from cellquant.engines import CELLPOSE_CLASSIC

        cellpose = self.method.currentData() == "cellpose"
        mode = self.z_stack.currentData()
        full_3d = cellpose and mode == "full_3d"
        for widget in (self.niter_3d, self.flow3d_smooth, self.min_voxels_3d, self.tile_overlap_3d):
            _show_row(self._advanced_form, widget, full_3d)
        # Cellpose ignores the flow threshold when it segments the whole volume.
        _show_row(self._advanced_form, self.flow, cellpose and mode != "full_3d")
        for widget in (self.min_size_px, self.augment):
            _show_row(self._advanced_form, widget, cellpose and mode != "full_3d")
        # Classic Cellpose always resizes to its diameter.
        _show_row(self._advanced_form, self.resize_to_diameter, cellpose and self._engine_key() != CELLPOSE_CLASSIC)
        # The diameter sizes Cellpose's resizing (always for classic Cellpose, optional for Cellpose-SAM)
        # and the 3D smallest-object cutoff; Cellpose-SAM without resizing in 2D does not use it.
        diameter = cellpose and (
            self._engine_key() == CELLPOSE_CLASSIC or self.resize_to_diameter.isChecked() or mode == "full_3d"
        )
        sam = cellpose and self._engine_key() != CELLPOSE_CLASSIC
        _show_row(self._advanced_form, self.extra_channels, sam)
        self._show_extra_channels_note()
        _show_row(self._form, self.nucleus_diameter_um, diameter)
        _show_row(self._form, self.size_hint, diameter)
        _show_row(self._advanced_form, self.diameter, diameter)
        # Link overlap and Brightness belong to 2D + stitching only.
        _show_row(self._z3d_form, self.z_link, mode == "stitch_slices")
        _show_row(self._z3d_form, self.z_scale, mode == "stitch_slices")

    def extra_channel_choice(self) -> list[int]:
        """The extra input channels ticked, in list order."""

        return [
            int(self.extra_channels.item(row).data(Qt.UserRole))
            for row in range(self.extra_channels.count())
            if self.extra_channels.item(row).checkState() == Qt.Checked
        ]

    def _fill_extra_channels(self, chosen: list[int] | None = None) -> None:
        """Every channel but the Default channel; ticks are kept (or taken from `chosen`) when still valid."""

        if not hasattr(self, "extra_channels"):
            return
        controller = self.shell.controller
        keep = set(self.extra_channel_choice() if chosen is None else chosen)
        source = self.channel.currentData()
        self.extra_channels.blockSignals(True)
        self.extra_channels.clear()
        if controller is not None:
            for channel in controller.experiment.channels:
                if channel.channel_index == source:
                    continue
                item = QListWidgetItem(channel_label(channel.channel_index, channel.channel_name))
                item.setData(Qt.UserRole, channel.channel_index)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if channel.channel_index in keep else Qt.Unchecked)
                self.extra_channels.addItem(item)
        self.extra_channels.blockSignals(False)
        self._extra_channels_changed()

    def _extra_channels_changed(self) -> None:
        """At most two ticked (the others are greyed out), and the note names what is read together."""

        from cellquant.segmentation import MAX_INPUT_CHANNELS

        limit = MAX_INPUT_CHANNELS - 1
        full = len(self.extra_channel_choice()) >= limit
        self.extra_channels.blockSignals(True)
        for row in range(self.extra_channels.count()):
            item = self.extra_channels.item(row)
            block = full and item.checkState() != Qt.Checked
            item.setFlags(item.flags() & ~Qt.ItemIsEnabled if block else item.flags() | Qt.ItemIsEnabled)
            item.setToolTip(f"Cellpose-SAM reads at most {MAX_INPUT_CHANNELS} channels: the source channel and {limit} more." if block else "")
        self.extra_channels.blockSignals(False)
        self._show_extra_channels_note()

    def _show_extra_channels_note(self) -> None:
        if not hasattr(self, "extra_channels_note"):
            return
        from cellquant.engines import CELLPOSE_CLASSIC

        names = []
        for row in range(self.extra_channels.count()):
            item = self.extra_channels.item(row)
            if item.checkState() == Qt.Checked:
                names.append(item.text().split(" = ", 1)[-1])
        controller = self.shell.controller
        index = self.channel.currentData()
        source = controller._channel_name(index) if controller is not None and index is not None else self.channel.currentText().split(" = ", 1)[-1]
        if names:
            self.extra_channels_note.setText(
                f"Objects are found from {' + '.join([source, *names])} together. A marker you measure, used here, can favor marker-positive cells."
            )
        shown = bool(names) and self.method.currentData() == "cellpose" and self._engine_key() != CELLPOSE_CLASSIC
        _show_row(self._advanced_form, self.extra_channels_note, shown)

    def _refresh_crop(self, controller) -> None:
        from cellquant.crop import crop_channels

        recipe = controller.recipe
        spec = recipe.crop
        chosen = set(crop_channels(recipe))
        self.crop_channels.blockSignals(True)
        self.crop_channels.clear()
        for channel in controller.experiment.channels:
            item = QListWidgetItem(channel.channel_name)
            item.setData(Qt.UserRole, channel.channel_index)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if channel.channel_index in chosen else Qt.Unchecked)
            self.crop_channels.addItem(item)
        self.crop_channels.blockSignals(False)
        self.crop.blockSignals(True)
        self.crop.setChecked(bool(spec is not None and spec.enabled))
        self.crop.blockSignals(False)
        self.crop_box.setVisible(self.crop.isChecked())
        if self.crop.isChecked():
            self.crop_section.set_open(True)
        self.crop_margin.setValue(float(spec.margin_um) if spec is not None else 50.0)
        self._show_crop_warning()

    def crop_settings(self, recipe_data: dict) -> dict | None:
        """The crop settings on screen, for the recipe (None when never used)."""

        previous = recipe_data.get("crop") or {}
        channels = [
            int(self.crop_channels.item(row).data(Qt.UserRole))
            for row in range(self.crop_channels.count())
            if self.crop_channels.item(row).checkState() == Qt.Checked
        ]
        if not self.crop.isChecked() and not previous:
            return None
        return {**previous, "enabled": self.crop.isChecked(), "channels": channels or None, "margin_um": self.crop_margin.value()}

    def _crop_changed(self) -> None:
        controller = self.shell.controller
        if controller is None:
            return
        data = controller.recipe.model_dump(mode="json")
        data["crop"] = self.crop_settings(data)
        try:
            controller.set_recipe(data)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.shell.message(str(exc))
            return
        self._show_crop_warning()

    def _show_crop_warning(self) -> None:
        controller = self.shell.controller
        warnings = controller.crop_warnings() if controller is not None else []
        self.crop_warning.setText(" ".join(f"⚠ {text}" for text in warnings))
        self.crop_warning.setVisible(bool(warnings))

    def _apply_z_enablement(self) -> None:
        """Keep Z-stack mode usable; never leave the combo stuck disabled after a run lock.

        Locking settings calls setEnabled(False) on each child. That sticks even after the
        parent row is re-enabled, so a refresh that only toggled z_box could leave the
        dropdown permanently greyed out.
        """

        controller = self.shell.controller
        has_stacks = bool(
            controller
            and any(record.z_planes > 1 for record in controller.experiment.images)
        )
        busy = self.shell.is_busy()
        self.z_box.setEnabled(True)
        self.z_recommend_box.setEnabled(True)
        self.z_stack.setEnabled(not busy)
        if not has_stacks:
            self.z_stack.setToolTip(
                "None of the listed images are Z-stacks yet. You can still choose a mode; "
                "it applies when a Z-stack is analyzed."
            )
        else:
            self.z_stack.setToolTip(
                "2D: one slice — only that plane.\n"
                "2D: max projection — brightest value through all slices (nuclei at different depths can merge).\n"
                "2D + stitching — segment each slice, then join overlapping outlines into 3D objects.\n"
                "True 3D — segment the whole volume at once (slow; needs closely spaced slices).\n"
                "Times are estimates for this computer."
            )
        self._update_z_visibility()
        self._z_mode_changed()

    def _has_included_stacks(self) -> bool:
        controller = self.shell.controller
        return bool(controller and any(record.include and record.z_planes > 1 for record in controller.experiment.images))

    def _update_z_visibility(self) -> None:
        """The Z-stack mode controls (and the recommendation) only when an included image has more than one slice."""

        stacks = self._has_included_stacks()
        _show_row(self._form, self.z_box, stacks)
        self.z_recommend_box.setVisible(stacks and self._recommended is not None)

    def _z_mode_changed(self) -> None:
        mode = self.z_stack.currentData()
        if mode == "full_3d" and hasattr(self, "resize_to_diameter"):
            self.resize_to_diameter.setChecked(False)  # true 3D starts without resizing; it can be ticked again
        busy = self.shell.is_busy()
        self.z_slice.setVisible(mode == "single_plane")
        self.z_slice_label.setVisible(mode == "single_plane")
        self.z_slice.setEnabled(not busy and mode == "single_plane")
        self.z3d_box.setVisible(mode in ("stitch_slices", "full_3d"))
        self.z_link.setEnabled(not busy and mode == "stitch_slices")
        self.z_scale.setEnabled(not busy and mode == "stitch_slices")  # whole-volume 3D always scales the whole stack
        self.z_min_slices.setEnabled(not busy and mode in ("stitch_slices", "full_3d"))
        self._show_3d_rows()
        self._show_recommendation_state()

    def recommendation(self):
        """The Z option suggested for this computer and these images, or None."""

        from cellquant.hardware import detect_hardware, recommend
        from cellquant.volume import anisotropy

        controller = self.shell.controller
        if controller is None:
            return None
        records = [record for record in controller.experiment.images if record.include] or controller.experiment.images
        stacks = [
            (record.z_planes, *(record.dimensions[:2] if len(record.dimensions) >= 2 else (1024, 1024)))
            for record in records
        ]
        ratios = [
            anisotropy(record.pixel_size_x, record.pixel_size_z)
            for record in records
            if record.z_planes > 1
        ]
        known = [value for value in ratios if value]
        return recommend(
            method=self.method.currentData(),
            engine=self.engine.key if self.engine.installed else None,
            use_gpu=self.use_gpu(),
            stacks=stacks,
            anisotropy=sorted(known)[len(known) // 2] if known else None,
            hardware=detect_hardware(self._gpu_status),
        )

    def update_recommendation(self) -> None:
        """Refresh the estimated time beside each Z option and the suggestion."""

        from cellquant.hardware import Z_OPTION_LABELS, format_seconds

        suggestion = self.recommendation()
        if suggestion is None:
            self._recommended = None
            for index in range(self.z_stack.count()):
                self.z_stack.setItemText(index, Z_OPTION_LABELS[self.z_stack.itemData(index)])
            self.z_recommend_box.setVisible(False)
            return
        self._recommended = suggestion.mode
        for index in range(self.z_stack.count()):
            mode = self.z_stack.itemData(index)
            item = suggestion.estimates[mode]
            text = f"{Z_OPTION_LABELS[mode]}  (~{format_seconds(item.seconds_per_image)}/image"
            text += ", measured)" if item.measured else ")"
            if item.warning:
                text += f"  ⚠ {item.warning}"
            if mode == suggestion.mode:
                text += "  ★ recommended"
            self.z_stack.setItemText(index, text)
        self.z_recommend.setText(f"<b>Recommended here:</b> {Z_OPTION_LABELS[suggestion.mode]}")
        self.z_recommend.setToolTip(suggestion.reason)
        self.z_recommend_box.setVisible(self._has_included_stacks())
        self._show_recommendation_state()

    def _show_recommendation_state(self) -> None:
        chosen = self.z_stack.currentData() == self._recommended
        self.z_use.setEnabled(not self.shell.is_busy() and self._recommended is not None and not chosen)
        self.z_use.setText("In use" if chosen else "Use recommended")

    def use_recommendation(self) -> None:
        if self._recommended is None:
            return
        self.z_stack.setCurrentIndex(max(0, self.z_stack.findData(self._recommended)))
        self.update_recommendation()
        self._note_z_mode()

    def _note_z_mode(self) -> None:
        from cellquant.hardware import Z_OPTION_LABELS

        self.shell.message(f"Z-stacks: using {Z_OPTION_LABELS[self.z_stack.currentData()]}.")

    def show_gpu_status(self, status: dict) -> None:
        """Called once PyTorch has been checked in the background."""

        self._gpu_status = dict(status)
        self._gpu_checked = True
        self._refresh_gpu_banner()
        self.shell.message(self._gpu_summary())
        self.update_recommendation()

    def use_gpu(self) -> bool:
        """Cellpose uses the GPU whenever this computer has a usable one."""

        return self.engine.installed and bool(self._gpu_status.get("available"))

    def _gpu_summary(self) -> str:
        status = self._gpu_status
        if not self.engine.installed:
            return "Cellpose is not installed, so no GPU is used; the classical method runs on the CPU."
        if status.get("available"):
            memory = f", {status['memory_gb']:.0f} GB" if status.get("memory_gb") else ""
            if status.get("kind") == "mps":
                return f"Apple GPU found: {status.get('name') or 'Apple silicon GPU'} (shares the Mac's memory)."
            return f"NVIDIA GPU found: {status.get('name') or 'NVIDIA GPU'}{memory}."
        if status.get("nvidia_gpu"):
            return (
                f"NVIDIA GPU found ({status['nvidia_gpu']}), but CellQuant cannot use it yet, so Cellpose will run on the "
                f"CPU (slower). {status.get('reason', '')}"
            ).strip()
        return f"No usable GPU found; Cellpose will run on the CPU (slower). {status.get('reason', '')}".strip()

    def _show_gpu_banner(self, html: str, tone: str, tip: str = "") -> None:
        colors = {"good": "rgba(60, 170, 90, 0.22)", "warn": "rgba(217, 164, 0, 0.18)", "neutral": "rgba(128, 128, 128, 0.16)"}
        self.gpu_label.setText(html)
        self.gpu_label.setToolTip(tip)
        self.gpu_label.setStyleSheet(f"QLabel {{ background: {colors[tone]}; border-radius: 6px; padding: 6px; }}")

    def _refresh_gpu_banner(self) -> None:
        """Say plainly whether a GPU was found and whether Cellpose will use it."""

        if not getattr(self, "_gpu_checked", False):
            return
        status = self._gpu_status
        cellpose = self.method.currentData() == "cellpose"
        if not self.engine.installed:
            self._show_gpu_banner("Cellpose not installed: CPU only.", "neutral", self._gpu_summary())
        elif status.get("available"):
            memory = f" ({status['memory_gb']:.0f} GB)" if status.get("memory_gb") else ""
            found = f"<b>✔ NVIDIA GPU found:</b> {status.get('name') or 'NVIDIA GPU'}{memory}."
            if status.get("kind") == "mps":
                found = f"<b>✔ Apple GPU found:</b> {status.get('name') or 'Apple silicon GPU'}."
            if cellpose:
                self._show_gpu_banner(f"{found} Cellpose will run on the GPU.", "good")
            else:
                self._show_gpu_banner(found, "good", "The classical method does not use the GPU; Cellpose would.")
        elif status.get("nvidia_gpu"):
            self._show_gpu_banner(
                f"<b>⚠ NVIDIA GPU found but not usable.</b> Cellpose on CPU.",
                "warn",
                f"{status['nvidia_gpu']}: CellQuant cannot use it yet, so Cellpose will run on the CPU (much slower). "
                f"{status.get('reason', '')}".strip(),
            )
        else:
            reason = status.get("reason", "")
            self._show_gpu_banner(
                "<b>No usable GPU found.</b> Cellpose on CPU.", "warn", f"Cellpose will run on the CPU (slower). {reason}".strip()
            )

    def write_recipe(self) -> None:
        controller = self.shell.controller
        if controller is None:
            return
        data = controller.recipe.model_dump(mode="json")
        parameters = {
            "sigma": self.sigma.value(),
            "threshold_method": self.threshold_method.currentData(),
            "fill_holes": self.fill_holes.isChecked(),
            "opening_radius_px": self.opening.value(),
            "closing_radius_px": self.closing.value(),
            "use_watershed": self.watershed.isChecked(),
            "watershed_min_distance_px": self.watershed_distance.value(),
            "watershed_compactness": self.compactness.value(),
        }
        if self.threshold_method.currentData() == "manual":
            parameters["threshold"] = self.threshold.value()
        if self.min_area.value() > 0:
            key = "min_area_um2" if self.area_unit.currentData() == "um2" else "min_area_px"
            parameters[key] = self.min_area.value()
        if self.max_area.value() > 0:
            key = "max_area_um2" if self.area_unit.currentData() == "um2" else "max_area_px"
            parameters[key] = self.max_area.value()
        if self.method.currentData() == "cellpose":
            size_filters = {
                key: value
                for key, value in parameters.items()
                if key in {"min_area_px", "max_area_px", "min_area_um2", "max_area_um2"}
            }
            previous = data["object_set"].get("parameters") or {}
            local = self.engine.installed and self.engine.key is not None
            # The µm diameter is converted with each image's own pixel size when it runs;
            # a diameter in pixels (Advanced) is used as is in every image instead.
            diameter_px = self.diameter.value() or None
            diameter_um = None if diameter_px else self.nucleus_diameter_um.value()
            parameters = {
                # The engine is saved so these settings are not run under the other Cellpose.
                # Without Cellpose here (for example on a computer that only prepares cluster packages),
                # the engine and model already in the settings are kept.
                "engine": self.engine.key if local else previous.get("engine"),
                "model": (self.cellpose_model.currentText() or self.engine.default_model) if local else previous.get("model"),
                "diameter_um": diameter_um,
                "diameter_px": diameter_px,
                # Chosen from the hardware unless the settings name one; a named one is kept.
                **({"precision": previous["precision"]} if previous.get("precision") else {}),
                "flow_threshold": self.flow.value(),
                "cellprob_threshold": self.cellprob.value(),
                # Found on this computer; without Cellpose here, the saved value is kept.
                "gpu": self.use_gpu() if local else bool(previous.get("gpu", False)),
                **size_filters,
            }
            # Written only when used (Cellpose-SAM), so settings saved by earlier versions keep their content.
            from cellquant.engines import CELLPOSE_CLASSIC

            extra = self.extra_channel_choice() if local else list(previous.get("extra_channels") or [])
            if extra and self._engine_key() != CELLPOSE_CLASSIC:
                parameters["extra_channels"] = extra
            if not self.resize_to_diameter.isChecked() or self.z_stack.currentData() == "full_3d":
                # Written when off, and always in true 3D (where it starts off), so 2D settings that
                # resize stay as every earlier version saved them.
                parameters["resize_to_diameter"] = self.resize_to_diameter.isChecked()
            if self.z_stack.currentData() != "full_3d":
                # Written only when changed, so settings saved by earlier versions keep their content.
                if self.min_size_px.value() != DEFAULT_CELLPOSE_MIN_SIZE:
                    parameters["min_size"] = self.min_size_px.value()
                if self.augment.isChecked():
                    parameters["augment"] = True
            if self.z_stack.currentData() == "full_3d":
                # Only for full 3D, so the settings (and saved results) of the other modes do not change.
                parameters["niter_3d"] = self.niter_3d.value()
                parameters["flow3D_smooth"] = self.flow3d_smooth.value()
                if self.min_voxels_3d.value():
                    parameters["min_voxels_3d"] = self.min_voxels_3d.value()
                # Written only when changed, so full 3D settings saved before keep their content (and cached objects).
                if round(self.tile_overlap_3d.value(), 2) != FULL_3D_TILE_OVERLAP:
                    parameters["tile_overlap_3d"] = round(self.tile_overlap_3d.value(), 2)
        data["z_stack"] = self.z_stack.currentData() or "max_projection"
        data["z_index"] = None if self.z_stack.currentData() != "single_plane" or self.z_slice.value() == 0 else self.z_slice.value() - 1
        data["z_stitch_threshold"] = round(self.z_link.value(), 3)
        data["z_scale_brightness"] = self.z_scale.currentData() or "stack"
        data["z_min_slices"] = self.z_min_slices.value()
        data["crop"] = self.crop_settings(data)
        data["object_set"] = {
            "name": self.object_name.text() or "Objects",
            "segmentation_channel": int(self.channel.currentData() or 0),
            "algorithm": self.method.currentData(),
            "parameters": parameters,
        }
        controller.set_recipe(data)


class MeasurementsPanel(QWidget):
    def __init__(self, shell: CellQuantWindow):
        super().__init__()
        self.shell = shell
        layout = QVBoxLayout(self)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Id", "Channel", "Region", "Statistic", "Background", "Pixel level"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        measurements_label = QLabel("Measurements")
        measurements_label.setToolTip("What is measured in each marker channel.")
        layout.addWidget(measurements_label)
        layout.addWidget(self.table)
        self.form = self._measurement_form()
        layout.addLayout(self.form)
        add = QPushButton("Add measurement")
        add.clicked.connect(self._add)
        remove = QPushButton("Remove measurement")
        remove.clicked.connect(self._remove)
        layout.addWidget(add)
        layout.addWidget(remove)
        markers_label = QLabel("Markers")
        markers_label.setToolTip("How each object is called positive or negative.")
        layout.addWidget(markers_label)
        self.classes = QTableWidget(0, 4)
        self.classes.setHorizontalHeaderLabels(["Name", "Measurement", "Cutoff", "Positive when"])
        layout.addWidget(self.classes)
        self.class_name = QLineEdit()
        self.class_measurement = QComboBox()
        self.class_measurement.currentIndexChanged.connect(lambda _index: self._class_measurement_changed())
        self.class_threshold = QDoubleSpinBox()
        self.class_threshold.setMaximum(1e12)
        self.class_threshold.setMinimum(-1e12)
        self.class_comparison = QComboBox()
        for text, value in COMPARISONS:
            self.class_comparison.addItem(text, value)
        self.class_comparison.setToolTip(
            "above: positive when the value is greater than the cutoff (equal is negative).\n"
            "at least: positive when the value is greater than or equal to the cutoff.\n"
            "For a percent-of-pixels measurement, 'at least' reads as 'at least N% of the pixels'."
        )
        row = QFormLayout()
        row.addRow("Name", self.class_name)
        row.addRow("Measurement", self.class_measurement)
        row.addRow("Cutoff", self.class_threshold)
        row.addRow("Positive when", self.class_comparison)
        layout.addLayout(row)
        class_buttons = QHBoxLayout()
        add_class = QPushButton("Add marker")
        add_class.clicked.connect(self._add_class)
        remove_class = QPushButton("Remove marker")
        remove_class.setToolTip("Remove the marker selected in the Markers table, and the result rows that use it.")
        remove_class.clicked.connect(self._remove_class)
        class_buttons.addWidget(add_class)
        class_buttons.addWidget(remove_class)
        layout.addLayout(class_buttons)

    def _measurement_form(self) -> QFormLayout:
        self.meas_channel = QComboBox()
        self.region = QComboBox()
        _fill_options(self.region, REGION_OPTIONS)
        self.region.currentIndexChanged.connect(lambda _index: self._statistic_changed())
        self.distance = QDoubleSpinBox()
        self.distance.setMaximum(10000)
        guide.add_range_tip(self.distance, "px")
        self.inner = QDoubleSpinBox()
        self.outer = QDoubleSpinBox()
        self.outer.setValue(2)
        self.statistic = QComboBox()
        _fill_options(self.statistic, STATISTIC_OPTIONS)
        self.statistic.setToolTip(
            "Percent of pixels above a level: the percent (0-100) of the region's pixels at or above the pixel level\n"
            "(after background correction, if any). Classify it with 'at least' and a minimum percent."
        )
        self.statistic.currentIndexChanged.connect(lambda _index: self._statistic_changed())
        self.pixel_level = QDoubleSpinBox()
        self.pixel_level.setRange(-1e12, 1e12)
        self.pixel_level.setDecimals(3)
        self.pixel_level.setToolTip("A pixel counts when its value is at or above this level (same units as the image).")
        self.use_high = QCheckBox("at most")
        self.pixel_level_high = QDoubleSpinBox()
        self.pixel_level_high.setRange(-1e12, 1e12)
        self.pixel_level_high.setDecimals(3)
        self.pixel_level_high.setToolTip("Optional: pixels brighter than this do not count (for example saturated spots).")
        self.use_high.toggled.connect(lambda _on: self._statistic_changed())
        high_row = QHBoxLayout()
        high_row.addWidget(self.use_high)
        high_row.addWidget(self.pixel_level_high)
        self.background = QComboBox()
        _fill_options(self.background, BACKGROUND_OPTIONS)
        self.background.currentIndexChanged.connect(lambda _index: self._statistic_changed())
        form = QFormLayout()
        self._measurement_rows = form
        form.addRow("Channel", self.meas_channel)
        form.addRow("Region", self.region)
        form.addRow("Distance (px)", self.distance)
        form.addRow("Ring inner (px)", self.inner)
        form.addRow("Ring outer (px)", self.outer)
        form.addRow("Statistic", self.statistic)
        form.addRow("Pixel level", self.pixel_level)
        self.high_row = QWidget()
        self.high_row.setLayout(high_row)
        high_row.setContentsMargins(0, 0, 0, 0)
        form.addRow("Upper pixel level", self.high_row)
        form.addRow("Background", self.background)
        self._statistic_changed()
        return form

    def _statistic_changed(self) -> None:
        """Show only the settings the chosen region, statistic and background use."""

        percent = self.statistic.currentData() == "percent_above"
        self.pixel_level.setEnabled(percent)
        self.use_high.setEnabled(percent)
        self.pixel_level_high.setEnabled(percent and self.use_high.isChecked())
        form = getattr(self, "_measurement_rows", None)
        if form is None:
            return  # still being built
        region = self.region.currentData()
        ring = region == "ring" or self.background.currentData() == "local_ring"
        _show_row(form, self.distance, region in ("eroded_object", "expanded_object"))
        _show_row(form, self.inner, ring)
        _show_row(form, self.outer, ring)
        _show_row(form, self.pixel_level, percent)
        _show_row(form, self.high_row, percent)

    def _class_measurement_changed(self) -> None:
        controller = self.shell.controller
        if controller is None:
            return
        spec = next((m for m in controller.recipe.measurements if m.id == self.class_measurement.currentData()), None)
        if spec is not None and spec.statistic == "percent_above":
            self.class_comparison.setCurrentIndex(self.class_comparison.findData("at_least"))
            if self.class_threshold.value() <= 0 or self.class_threshold.value() > 100:
                self.class_threshold.setValue(50.0)

    def refresh(self) -> None:
        controller = self.shell.controller
        self.meas_channel.clear()
        self.class_measurement.blockSignals(True)
        self.class_measurement.clear()
        if controller is None:
            self.class_measurement.blockSignals(False)
            return
        for channel in controller.experiment.channels:
            self.meas_channel.addItem(channel_label(channel.channel_index, channel.channel_name), channel.channel_index)
        self.table.setRowCount(len(controller.recipe.measurements))
        for row, measurement in enumerate(controller.recipe.measurements):
            self.table.setItem(row, 0, QTableWidgetItem(measurement.id))
            self.table.setItem(row, 1, QTableWidgetItem(controller._channel_name(int(measurement.channel))))
            self.table.setItem(row, 2, QTableWidgetItem(_option_text(REGION_OPTIONS, measurement.region.type)))
            self.table.setItem(row, 3, QTableWidgetItem(_option_text(STATISTIC_NAMES, measurement.statistic)))
            self.table.setItem(row, 4, QTableWidgetItem(_option_text(BACKGROUND_OPTIONS, measurement.background.type)))
            level = ""
            if measurement.pixel_level is not None:
                level = f"≥ {measurement.pixel_level:g}"
                if measurement.pixel_level_high is not None:
                    level += f" and ≤ {measurement.pixel_level_high:g}"
            self.table.setItem(row, 5, QTableWidgetItem(level))
            if measurement.statistic != "by_hand":  # a class set by hand is made in the box under Quick setup, not from here
                self.class_measurement.addItem(_measurement_text(controller, measurement), measurement.id)
        self.class_measurement.blockSignals(False)
        self.classes.setRowCount(len(controller.recipe.classifications))
        shown = controller.marker_names()  # a marker follows its channel when the user renames it; the settings keep the name it was made with
        for row, classification in enumerate(controller.recipe.classifications):
            name_item = QTableWidgetItem(shown.get(classification.id, classification.name))
            name_item.setData(Qt.UserRole, classification.name)
            name_item.setData(Qt.UserRole + 1, name_item.text())
            self.classes.setItem(row, 0, name_item)
            spec = next((m for m in controller.recipe.measurements if m.id == classification.measurement), None)
            measured = QTableWidgetItem(_measurement_text(controller, spec) if spec is not None else classification.measurement)
            measured.setData(Qt.UserRole, classification.measurement)
            measured.setFlags(measured.flags() & ~Qt.ItemIsEditable)
            self.classes.setItem(row, 1, measured)
            if guide.uses_hand(controller.recipe, classification):
                # A class set by hand has no cutoff: shown, never edited, and written back as it is.
                name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
                name_item.setData(Qt.UserRole + 2, classification.id)
                cutoff = QTableWidgetItem("set by hand")
                cutoff.setFlags(cutoff.flags() & ~Qt.ItemIsEditable)
                self.classes.setItem(row, 2, cutoff)
                self.classes.removeCellWidget(row, 3)
                self.classes.setItem(row, 3, QTableWidgetItem(""))
                self.classes.item(row, 3).setFlags(Qt.NoItemFlags)
                continue
            self.classes.setItem(row, 2, QTableWidgetItem(str(classification.threshold)))
            self.classes.setCellWidget(row, 3, self._comparison_box(classification.comparison))

    def _comparison_box(self, value: str) -> QComboBox:
        box = QComboBox()
        for text, data in COMPARISONS:
            box.addItem(text, data)
        box.setCurrentIndex(max(box.findData(value), 0))
        box.setToolTip(self.class_comparison.toolTip())
        return box

    def _row_comparison(self, row: int) -> str:
        box = self.classes.cellWidget(row, 3)
        return str(box.currentData()) if isinstance(box, QComboBox) else "above"

    def write_recipe(self) -> None:
        controller = self.shell.controller
        if controller is None:
            return
        data = controller.recipe.model_dump(mode="json")
        measurements = []
        for row in range(self.table.rowCount()):
            existing = data["measurements"][row] if row < len(data["measurements"]) else None
            if existing:
                measurements.append(existing)
        data["measurements"] = measurements
        classifications = []
        for row in range(self.classes.rowCount()):
            name_item = self.classes.item(row, 0)
            name = name_item.text()
            hand_id = name_item.data(Qt.UserRole + 2)
            if hand_id is not None:
                kept = next((item for item in data["classifications"] if item["id"] == hand_id), None)
                if kept is not None:
                    classifications.append(kept)  # a class set by hand has no cutoff to read back
                    continue
            if name_item.data(Qt.UserRole) is not None and name == name_item.data(Qt.UserRole + 1):
                name = str(name_item.data(Qt.UserRole))  # shown under its channel's new name and not edited: the settings keep their name
            measurement_item = self.classes.item(row, 1)
            measurement = str(measurement_item.data(Qt.UserRole) or measurement_item.text())
            try:
                threshold = float(self.classes.item(row, 2).text())
            except ValueError:
                raise RecipeValidationError(f"The cutoff of {name} must be a number.") from None
            previous = next((item for item in data["classifications"] if item["name"] == name), None)
            if previous:
                entry = dict(previous)
            else:
                # A new marker gets an id no other marker uses (a removed marker can leave a gap).
                taken = {item["id"] for item in data["classifications"]} | {item["id"] for item in classifications}
                number = row + 1
                while f"class_{number}" in taken:
                    number += 1
                entry = {"id": f"class_{number}"}
            entry.update(
                {
                    "name": name,
                    "measurement": measurement,
                    "method": "threshold",
                    "threshold": threshold,
                    "comparison": self._row_comparison(row),
                }
            )
            classifications.append(entry)
        before = [item.model_dump(mode="json") for item in controller.recipe.classifications]
        data["classifications"] = classifications
        controller.set_recipe(data)
        if [item.model_dump(mode="json") for item in controller.recipe.classifications] != before:

            def follow() -> None:
                try:
                    self.shell.markers_changed()
                except RuntimeError:
                    pass  # the window was closed before this ran

            QTimer.singleShot(0, follow)  # not while the settings are being read

    def _add(self) -> None:
        controller = self.shell.require_controller()
        if controller is None:
            return
        self.write_recipe()
        data = controller.recipe.model_dump(mode="json")
        region_type = self.region.currentData()
        region: dict = {"type": region_type}
        if region_type in {"eroded_object", "expanded_object"}:
            region["distance_px"] = self.distance.value()
        elif region_type == "ring":
            region["inner_px"] = self.inner.value()
            region["outer_px"] = self.outer.value()
        background: dict = {"type": self.background.currentData()}
        if background["type"] == "local_ring":
            background["inner_px"] = self.inner.value()
            background["outer_px"] = self.outer.value()
        measurement_id = f"measurement_{len(data['measurements']) + 1}"
        entry = {
            "id": measurement_id,
            "channel": int(self.meas_channel.currentData() or 0),
            "region": region,
            "statistic": self.statistic.currentData(),
            "background": background,
        }
        if entry["statistic"] == "percent_above":
            entry["pixel_level"] = self.pixel_level.value()
            if self.use_high.isChecked():
                entry["pixel_level_high"] = self.pixel_level_high.value()
        data["measurements"].append(entry)
        try:
            controller.set_recipe(data)
        except CellQuantError as exc:
            self.shell.show_error(str(exc))
            return
        self.refresh()

    def _remove(self) -> None:
        controller = self.shell.controller
        if controller is None or self.table.currentRow() < 0:
            return
        row = self.table.currentRow()
        if row < 0 or row >= self.table.rowCount():
            self.shell.message("Click a row in the Measurements table first, then Remove measurement.")
            return
        self.write_recipe()
        data = controller.recipe.model_dump(mode="json")
        removed = data["measurements"][row]["id"]
        users = [item["name"] for item in data["classifications"] if item["measurement"] == removed]
        if users:
            self.shell.message(
                f"{removed} is used by {', '.join(users)}. Remove or change that marker first."
            )
            return
        del data["measurements"][row]
        try:
            controller.set_recipe(data)
        except (CellQuantError, ValueError) as exc:
            self.shell.show_error(str(exc))
            return
        self.refresh()

    def _add_class(self) -> None:
        if not self.class_name.text().strip():
            self.shell.message("Type a name for the marker first, for example OTX2.")
            return
        if self.class_measurement.currentData() is None:
            self.shell.message("Add a measurement first: a marker is called from one.")
            return
        row = self.classes.rowCount()
        self.classes.insertRow(row)
        self.classes.setItem(row, 0, QTableWidgetItem(self.class_name.text().strip()))
        measured = QTableWidgetItem(self.class_measurement.currentText())
        measured.setData(Qt.UserRole, self.class_measurement.currentData())
        measured.setFlags(measured.flags() & ~Qt.ItemIsEditable)
        self.classes.setItem(row, 1, measured)
        self.classes.setItem(row, 2, QTableWidgetItem(str(self.class_threshold.value())))
        self.classes.setCellWidget(row, 3, self._comparison_box(str(self.class_comparison.currentData())))
        self.class_name.clear()

    def _remove_class(self) -> None:
        controller = self.shell.controller
        if controller is None:
            return
        row = self.classes.currentRow()
        if row < 0 or row >= self.classes.rowCount():
            self.shell.message("Click a row in the Markers table first, then Remove marker.")
            return
        try:
            self.write_recipe()
        except (CellQuantError, ValueError) as exc:
            self.shell.show_error(str(exc))
            return
        data = controller.recipe.model_dump(mode="json")
        removed = data["classifications"][row]
        # Result rows name a marker by its id or its name, as one word of the expression.
        tokens = "|".join(re.escape(token) for token in {removed["id"], removed["name"]} if token)
        uses = re.compile(rf"(?<![^\s()])(?:{tokens})(?![^\s()])")
        used_by = [item for item in data["reports"] if uses.search(f"{item['numerator']} {item['denominator']}")]
        if used_by:
            answer = QMessageBox.question(
                self,
                "Remove marker?",
                f"{len(used_by)} result row(s) use {removed['name']} and will be removed too. Continue?",
            )
            if answer != QMessageBox.Yes:
                return
        data["classifications"] = [item for index, item in enumerate(data["classifications"]) if index != row]
        data["reports"] = [item for item in data["reports"] if item not in used_by]
        try:
            controller.set_recipe(data)
        except (CellQuantError, ValueError) as exc:
            self.shell.show_error(str(exc))
            return
        controller.save()
        self.refresh()
        self.shell._results_panel.refresh()
        self.shell._marker_setup.refresh()
        self.shell.markers_changed()
        self.shell.message(f"Removed the marker {removed['name']}.")


class MaskColorDialog(QDialog):
    """Pick which of 64 common colors the object masks use; none picked means all different."""

    def __init__(self, on_change, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Mask colors")
        self._on_change = on_change
        layout = QVBoxLayout(self)
        self.all_different = QCheckBox("All different")
        self.all_different.setToolTip("Every object gets its own color, with no limit on how many. Untick to pick colors.")
        self.all_different.toggled.connect(self._changed)
        layout.addWidget(self.all_different)
        self._grid_holder = QWidget()
        grid = QGridLayout(self._grid_holder)
        grid.setSpacing(2)
        self.swatches: dict[str, QToolButton] = {}
        for index, color in enumerate(MASK_PALETTE):
            button = QToolButton()
            button.setCheckable(True)
            button.setFixedSize(28, 28)
            button.setToolTip(color)
            button.setStyleSheet(
                f"QToolButton {{ background: {color}; border: 2px solid transparent; }}"
                "QToolButton:checked { border: 3px solid #ffffff; }"
            )
            button.toggled.connect(self._changed)
            grid.addWidget(button, index // 8, index % 8)
            self.swatches[color] = button
        layout.addWidget(self._grid_holder)
        self.note = QLabel("Tick one or more colors; they are used in turn.")
        layout.addWidget(self.note)
        self._loading = False

    def load(self, colors: list[str]) -> None:
        self._loading = True
        self.all_different.setChecked(not colors)
        for color, button in self.swatches.items():
            button.setChecked(color in colors)
        self._loading = False
        self._refresh()

    def chosen(self) -> list[str]:
        if self.all_different.isChecked():
            return []
        return [color for color, button in self.swatches.items() if button.isChecked()]

    def _refresh(self) -> None:
        self._grid_holder.setEnabled(not self.all_different.isChecked())
        self.note.setVisible(not self.all_different.isChecked())

    def _changed(self, _on=None) -> None:
        if self._loading:
            return
        self._refresh()
        self._on_change(self.chosen())


class EditPanel(QWidget):
    """Step 3: fix the objects found in step 2 before markers are measured."""

    def __init__(self, shell: CellQuantWindow):
        super().__init__()
        self.shell = shell
        self._labels = None
        self._click_bound = False
        self._cue_connected = False
        layout = QVBoxLayout(self)
        # One button per function. Which ones show depends on the mode: Home, Delete or Add (or all).
        self._mode = "home"
        self._buttons: dict[str, QPushButton] = {}
        rows = (
            ("Delete objects", self._enter_delete, "Add new objects", self._enter_add),
            ("Select objects", self._enter_select, None, None),
            ("Delete selected", self._delete_selected, "Restore selected", self._restore_selected),
            ("Clear selection", self.clear_picked, None, None),
            ("Draw area", self._draw_area, "Delete in area", self._delete_in_area),
            ("Keep only", self._keep_only, "Delete circle", self._delete_circle_mode),
            ("Draw new object", self._draw_new, "Circle", self._circle_mode),
            ("Record drawn edits", self._commit, "Record all images", self._commit_all),  # a row of their own: no label cut off
            ("Undo", self._undo, "Undo all", self._reset),
            ("Reset all images", self._reset_all, "Back", self._go_home),
        )
        self._rows: list[tuple[QWidget, list[str]]] = []
        for left, left_slot, right, right_slot in rows:
            holder = QWidget()
            line = QHBoxLayout(holder)
            line.setContentsMargins(0, 0, 0, 0)
            names = []
            for text, slot in ((left, left_slot), (right, right_slot)):
                if text is None:
                    continue
                button = QPushButton(text)
                button.clicked.connect(slot)
                line.addWidget(button)
                self._buttons[text] = button
                names.append(text)
            layout.addWidget(holder)
            self._rows.append((holder, names))
        self.undo_button = self._buttons["Undo"]
        # Shown next to the record buttons while the image on screen has drawing that is not recorded yet.
        self.unrecorded_note = QLabel("● Unrecorded drawing on this image")
        self.unrecorded_note.setStyleSheet("QLabel { background: rgba(217, 164, 0, 0.25); border-radius: 4px; padding: 3px; font-weight: bold; }")
        self.unrecorded_note.setToolTip("It is recorded when you move to another image or tab, run or export, or click Record drawn edits.")
        self.unrecorded_note.setWordWrap(True)
        self.unrecorded_note.hide()
        layout.insertWidget(layout.indexOf(self._buttons["Record drawn edits"].parentWidget()), self.unrecorded_note)
        # Circle: diameter in pixels; the default is the median object size until the user sets it.
        self.circle_size_label = QLabel("Size")
        self.circle_size = QSpinBox()
        self.circle_size.setRange(3, 500)
        self.circle_size.setValue(20)
        self.circle_size.setSuffix(" px")
        self.circle_size.setToolTip("Circle diameter in pixels. Starts at the median size of the objects in this image.")
        self.circle_size.valueChanged.connect(self._size_changed)
        self.circle_size_row = QWidget()
        size_line = QHBoxLayout(self.circle_size_row)
        size_line.setContentsMargins(0, 0, 0, 0)
        size_line.addWidget(self.circle_size_label)
        size_line.addWidget(self.circle_size)
        size_line.addStretch(1)
        layout.insertWidget(layout.indexOf(self._buttons["Undo"].parentWidget()), self.circle_size_row)
        self._circle: str | None = None  # "add", "delete" or off
        self._size_edited_for: str | None = None
        self._setting_size = False
        self._buttons["Circle"].setCheckable(True)
        self._buttons["Delete circle"].setCheckable(True)
        self._buttons["Delete objects"].setCheckable(True)
        self._buttons["Select objects"].setCheckable(True)
        self._selected: set[int] = set()
        for text, button in self._buttons.items():
            if text in guide.BUTTON_HELP:
                button.setToolTip(guide.BUTTON_HELP[text])
        self.mask_colors_row = QWidget()
        colors_line = QHBoxLayout(self.mask_colors_row)
        colors_line.setContentsMargins(0, 0, 0, 0)
        colors_line.addWidget(QLabel("Mask colors"))
        self.mask_colors_button = QPushButton()
        self.mask_colors_button.setToolTip("Colors of the object masks: every object its own color, or the colors you tick, used in turn. Remembered on this computer.")
        self.mask_colors_button.clicked.connect(self._pick_mask_colors)
        colors_line.addWidget(self.mask_colors_button)
        colors_line.addStretch(1)
        self._mask_dialog = None
        self._show_mask_colors()
        layout.addWidget(self.mask_colors_row)
        self.show_all = QCheckBox("Show all functions")
        self.show_all.setToolTip("Show every function at once instead of one task at a time.")
        self.show_all.toggled.connect(lambda _on: self._apply_mode())
        # Drawing not recorded yet, per (analysis, image): (objects it was drawn on, drawn objects).
        # Kept when you move to another image, so Record all images can save every image at once.
        self._pending: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        # (image, objects) the Objects layer was last given, before any drawing.
        self._shown: tuple[str, np.ndarray] | None = None
        # Draw new object: the number being drawn, and closed outlines on the image shown not recorded yet.
        self._drawing_label: int | None = None
        self._closed: tuple[str | None, set[int]] = (None, set())
        self._filling = False
        self.pending_note = QLabel("")
        self.pending_note.setToolTip("Drawing on these images is recorded when you move to another image or tab, run or export, or click Record all images.")
        self.pending_note.hide()
        layout.addWidget(self.pending_note)
        # Why Record drawn edits did nothing, or that it worked; blank otherwise.
        self.record_status = QLabel("")
        self.record_status.setWordWrap(True)
        self.record_status.hide()
        layout.addWidget(self.record_status)
        layout.addStretch(1)
        layout.addWidget(self.show_all)
        self._apply_mode()

    def refresh(self) -> None:
        return

    def update_actions(self) -> None:
        """Undo is off while the image shown has no recorded edit to take back, and says why.

        Record drawn edits and Undo all stay on: what was painted in the Objects layer and not recorded
        yet is only known when they are clicked, and they then say when there was nothing to do.
        """

        controller = self.shell.controller
        if self.shell.is_busy():
            return  # the edit buttons are locked while a run goes on; set_busy puts them back
        image_id = self.shell._nav_ids[self.shell._nav_index] if controller is not None and self.shell._nav_ids else None
        guide.gate(self.undo_button, image_id is not None and controller.can_undo(image_id), "No recorded edit on this image to undo.")

    _MODE_BUTTONS = {
        "home": ("Delete objects", "Select objects", "Add new objects", "Undo", "Undo all", "Record drawn edits", "Reset all images"),
        "delete": ("Delete objects", "Draw area", "Delete in area", "Keep only", "Delete circle", "Undo", "Undo all", "Back"),
        "select": ("Select objects", "Delete selected", "Restore selected", "Clear selection", "Undo", "Undo all", "Back"),
        "add": ("Draw new object", "Circle", "Record drawn edits", "Record all images", "Undo", "Undo all", "Back"),
    }
    _MODE_HINT = {
        "home": "Pick a task: delete objects or add new ones.",
        "delete": "Click an object to delete it, or <b>Delete circle</b> and click or drag a circle. <b>Back</b> or Esc to stop.",
        "select": "Click an object to select it (Shift+click adds more), then <b>Delete selected</b> or <b>Restore selected</b>. <b>Back</b> or Esc stops.",
        "add": "<b>Draw new object</b> and outline each object, or <b>Circle</b> and click one: each is recorded as a new object.",
    }

    def _apply_mode(self) -> None:
        everything = self.show_all.isChecked()
        wanted = set(self._buttons) - {"Back"} if everything else set(self._MODE_BUTTONS[self._mode])
        for holder, names in self._rows:
            for name in names:
                self._buttons[name].setVisible(name in wanted)
            holder.setVisible(any(name in wanted for name in names))
        self.circle_size_row.setVisible("Circle" in wanted or "Delete circle" in wanted)
        self.mask_colors_row.setVisible(everything or self._mode == "home")
        hint = "Delete: click <b>Delete objects</b>, then click objects. Add: outline objects after <b>Draw new object</b>." if everything else self._MODE_HINT[self._mode]
        card = getattr(self.shell, "_step_pages", None)
        card = getattr(card[2], "todo_card", None) if card else None
        if card is not None:
            card.setText(f"{hint} ⓘ")

    def _show_mask_colors(self) -> None:
        chosen = mask_colors()
        self.mask_colors_button.setText(f"{len(chosen)} colors" if chosen else "All different")

    def _pick_mask_colors(self) -> None:
        if self._mask_dialog is None:
            self._mask_dialog = MaskColorDialog(self._set_mask_colors, self)
        self._mask_dialog.load(mask_colors())
        self._mask_dialog.show()
        self._mask_dialog.raise_()

    def _set_mask_colors(self, colors: list[str]) -> None:
        try:
            _settings().setValue("view/mask_colors", ";".join(colors))
        except Exception:  # noqa: BLE001 - not remembered, still applied
            pass
        self._show_mask_colors()
        self.shell.apply_mask_colors()

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        if (self._circle, mode) not in (("add", "add"), ("delete", "delete")):
            self._set_circle(None)
        self._apply_mode()
        self._show_delete_cue(mode in ("delete", "select"))
        self._buttons["Delete objects"].setChecked(mode == "delete")
        self._buttons["Select objects"].setChecked(mode == "select")
        if mode != "select":
            self.clear_picked()

    def leave_delete(self) -> None:
        if self._circle:
            self._set_circle(None)  # Esc first puts the circle tool down
            return
        if self._mode in ("delete", "select"):
            self.set_mode("home")

    def _show_delete_cue(self, on: bool) -> None:
        """Delete mode shows a cross cursor over the image (napari resets it when another layer is chosen)."""

        viewer = self.shell.viewer
        if on:
            self._pan_active_layer()
        if on and not self._cue_connected:
            viewer.layers.selection.events.active.connect(self._cross_cursor)
            self._cue_connected = True
        elif not on and self._cue_connected:
            viewer.layers.selection.events.active.disconnect(self._cross_cursor)
            self._cue_connected = False
        if on:
            viewer.cursor.style = "cross"
        else:
            active = viewer.layers.selection.active
            viewer.cursor.style = getattr(active, "cursor", "standard") if active is not None else "standard"

    def _pan_active_layer(self) -> None:
        """Click-to-pick needs napari's pan tool on the layer in use: a paint, pick or other tool would take the click."""

        viewer = self.shell.viewer
        for layer in (self._labels, viewer.layers.selection.active):
            if layer is not None and layer in viewer.layers and layer.name != DELETE_AREA_LAYER:
                if getattr(layer, "mode", "pan_zoom") not in ("pan_zoom", "transform"):
                    layer.mode = "pan_zoom"

    def _cross_cursor(self, _event=None) -> None:
        if self._mode in ("delete", "select") and not self._circle:
            self._pan_active_layer()
            self.shell.viewer.cursor.style = "cross"

    def _enter_delete(self) -> None:
        # Pressing it again leaves delete mode.
        self.set_mode("home" if self._mode == "delete" else "delete")

    def _enter_select(self) -> None:
        self.set_mode("home" if self._mode == "select" else "select")

    def _enter_add(self) -> None:
        self.set_mode("add")

    def _go_home(self) -> None:
        self.set_mode("home")

    def _draw_new(self) -> None:
        """Select the Objects layer, give it an unused number, and switch on napari's brush."""

        controller = self.shell.require_controller()
        if controller is None or not self.shell._nav_ids:
            return
        if self._labels is None or self._labels not in self.shell.viewer.layers:
            self.shell.message("Run step 2 on this image first.")
            return
        layer = self._labels
        self._set_circle(None)
        self.shell.viewer.layers.selection.active = layer
        layer.selected_label = self._drawing_label = self._next_label()
        layer.mode = "paint"

    def _circle_mode(self) -> None:
        """Switch the circle that adds objects on or off (the button is a toggle)."""

        self._set_circle("add" if self._buttons["Circle"].isChecked() else None, warn=True)

    def _delete_circle_mode(self) -> None:
        """Switch the circle that deletes the objects inside it on or off."""

        self._set_circle("delete" if self._buttons["Delete circle"].isChecked() else None, warn=True)

    def _set_circle(self, kind: str | None, warn: bool = False) -> None:
        viewer = self.shell.viewer
        if kind is not None:
            controller = self.shell.controller
            if controller is None or not self.shell._nav_ids or self._labels is None or self._labels not in viewer.layers:
                if warn:
                    self.shell.message("Run step 2 on this image first.")
                kind = None
        self._buttons["Circle"].setChecked(kind == "add")
        self._buttons["Delete circle"].setChecked(kind == "delete")
        if kind == self._circle:
            return
        self._circle = kind
        if kind is not None:
            self._default_size()
            viewer.layers.selection.active = self._labels
            self._labels.mode = "pan_zoom"  # a paint tool would paint on the click
            if not self._cue_connected_circle:
                viewer.layers.selection.events.active.connect(self._circle_cursor)
                self._cue_connected_circle = True
            self._circle_cursor()
        else:
            if self._cue_connected_circle:
                viewer.layers.selection.events.active.disconnect(self._circle_cursor)
                self._cue_connected_circle = False
            active = viewer.layers.selection.active
            if self._mode in ("delete", "select"):
                viewer.cursor.style = "cross"
            else:
                viewer.cursor.style = getattr(active, "cursor", "standard") if active is not None else "standard"

    _cue_connected_circle = False

    def _circle_cursor(self, _event=None) -> None:
        """A round cursor about the size of the circle that a click would place."""

        if not self._circle:
            return
        viewer = self.shell.viewer
        try:
            viewer.cursor.size = max(5, int(self.circle_size.value() * float(viewer.camera.zoom)))
            viewer.cursor.style = "circle"
        except Exception:  # noqa: BLE001 - an older napari: a cross is enough
            viewer.cursor.style = "cross"

    def _size_changed(self, _value=None) -> None:
        if not self._setting_size:
            self._size_edited_for = self.shell._labels_image_id
        self._circle_cursor()

    def _default_size(self) -> None:
        """Start the diameter at the median object size of this image, unless the user set it for this image."""

        image_id = self.shell._labels_image_id
        if self._size_edited_for is not None and self._size_edited_for == image_id:
            return
        controller = self.shell.controller
        current = controller.recall(image_id) if controller is not None and image_id is not None else None
        diameter = 20
        if current is not None and current.labels.size:
            labels = np.asarray(current.labels)
            if labels.ndim == 3:
                labels = labels.max(axis=0)
            areas = np.bincount(labels.ravel())[1:]
            areas = areas[areas > 0]
            if areas.size:
                diameter = int(round(2 * np.sqrt(float(np.median(areas)) / np.pi)))
        self._setting_size = True
        try:
            self.circle_size.setValue(min(max(diameter, self.circle_size.minimum()), self.circle_size.maximum()))
        finally:
            self._setting_size = False

    def _on_circle(self, viewer, event):
        """Click for a circle of the Size diameter; drag from the centre to set its radius. It adds an object or deletes the ones inside."""

        layer = self._labels
        if not self._circle or layer is None or layer not in viewer.layers:
            return
        if viewer.layers.selection.active is not layer or layer.mode != "pan_zoom":
            return
        if self.shell._tabs.currentWidget() is not self.shell._step_pages[2]:
            return
        start = np.asarray(layer.world_to_data(event.position), dtype=float)
        yield
        while event.type == "mouse_move":
            yield
        end = np.asarray(layer.world_to_data(event.position), dtype=float)
        radius = float(np.hypot(*(end - start)[-2:]))
        if radius < 1.5:
            radius = self.circle_size.value() / 2
        if self._circle == "delete":
            self._delete_in_circle(start, radius)
        else:
            self._place_circle(start, radius)

    def _delete_in_circle(self, center: np.ndarray, radius: float) -> None:
        """Delete every object lying entirely inside the circle (those crossing its edge stay); Undo brings them back."""

        controller = self.shell.require_controller()
        if controller is None or not self.shell._nav_ids:
            return
        if self.shell.is_busy() or self.shell.image_loading():
            self.shell.message("Wait for the current analysis to finish, then place the circle again.")
            return
        image_id = self.shell._nav_ids[self.shell._nav_index]
        if self.shell._labels_image_id != image_id:
            return
        angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        polygon = np.stack([center[-2] + radius * np.sin(angles), center[-1] + radius * np.cos(angles)], axis=1).tolist()

        def finish(outcome) -> None:
            result, count = outcome
            if result is None:
                self.shell.message("Run step 2 on this image first.")
                return
            self._edited(result)
            self.shell.message(f"Deleted {count} object{'s' if count != 1 else ''}." if count else "No object lies entirely inside the circle.")

        self.shell._start_job(lambda: controller.delete_objects_in_area(image_id, [polygon]), finish)

    def _place_circle(self, center: np.ndarray, radius: float) -> None:
        """Paint a round object with a new number on the pixels that are free, and record it."""

        layer = self._labels
        data = np.asarray(layer.data)
        if self.shell.image_loading():
            self.shell.message("Wait for the image to load, then place the circle again.")
            return
        # While a job runs (such as recording the last circle) the circle is recorded after it.
        cy, cx = float(center[-2]), float(center[-1])
        top, left = max(int(np.floor(cy - radius)), 0), max(int(np.floor(cx - radius)), 0)
        bottom, right = min(int(np.ceil(cy + radius)) + 1, data.shape[-2]), min(int(np.ceil(cx + radius)) + 1, data.shape[-1])
        if bottom <= top or right <= left:
            self._say("The circle is outside the image.")
            return
        yy, xx = np.ogrid[top:bottom, left:right]
        disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2
        index: tuple = ()
        if data.ndim == 3:
            plane = int(round(center[0]))
            if not 0 <= plane < data.shape[0]:
                return
            index = (plane,)
        free = disc & (data[index + (slice(top, bottom), slice(left, right))] == 0)
        if not free.any():
            self._say("Nothing to add there: that spot is already inside an object, or outside the image.")
            return
        label = self._next_label()
        ys, xs = np.nonzero(free)
        self._filling = True
        try:
            layer.data_setitem(tuple(np.full(ys.shape, i) for i in index) + (ys + top, xs + left), label)
        finally:
            self._filling = False
        image_id = self.shell._labels_image_id
        owner, closed = self._closed
        self._closed = (image_id, (closed if owner == image_id else set()) | {label})
        layer.selected_label = self._drawing_label = self._next_label()
        self._record_closed()

    def _next_label(self) -> int:
        """An object number not used on screen, nor by an object found in step 2 (deleted ones stay taken)."""

        layer = self._labels
        top = int(np.max(layer.data)) if layer.data.size else 0
        controller = self.shell.controller
        image_id = self.shell._labels_image_id
        current = controller.recall(image_id) if controller is not None and image_id is not None else None
        if current is not None and current.automated_labels.size:
            top = max(top, int(np.max(current.automated_labels)))
        return top + 1

    def _on_paint(self, _event=None) -> None:
        """After a brush stroke or polygon with the new object's number: check whether it closed an outline."""

        layer = self._labels
        QTimer.singleShot(0, self._show_unrecorded)  # after napari has finished the stroke
        if self._filling or layer is None or self._drawing_label is None:
            return
        label = int(layer.selected_label)
        if label != self._drawing_label or layer.mode not in ("paint", "polygon"):
            return
        polygon = layer.mode == "polygon"
        # After napari has finished the stroke.
        QTimer.singleShot(0, lambda: self._close_outline(label, polygon))

    def _close_outline(self, label: int, polygon: bool) -> None:
        """A closed outline becomes a new object: its inside is filled, it is recorded, and the next one gets a new number."""

        layer = self._labels
        if layer is None or layer not in self.shell.viewer.layers or label != self._drawing_label:
            return
        data = np.asarray(layer.data)
        inside = enclosed(data, label)
        if not polygon and inside is None:
            return  # an open line: drawing this object goes on
        if inside is not None:
            inside &= data == 0  # objects inside the outline stay
        if inside is not None and inside.any():
            self._filling = True
            try:
                layer.data_setitem(np.nonzero(inside), label)
            finally:
                self._filling = False
        image_id = self.shell._labels_image_id
        owner, closed = self._closed
        self._closed = (image_id, (closed if owner == image_id else set()) | {label})
        layer.selected_label = self._drawing_label = self._next_label()
        self._record_closed()

    def _record_closed(self) -> None:
        """Record the closed outlines of the image shown. Other painting waits for Record drawn edits."""

        controller = self.shell.controller
        image_id, closed = self._closed
        layer = self._labels
        if controller is None or not closed or image_id is None or layer is None or layer not in self.shell.viewer.layers:
            return
        if self.shell._job is not None and self.shell._batch is None and self.shell._labels_image_id == image_id:
            QTimer.singleShot(100, self._record_closed)  # recorded once the current job ends
            return
        if self.shell.is_busy() or self.shell.image_loading() or self.shell._labels_image_id != image_id:
            return  # recorded after the current job, or with Record drawn edits
        current = controller.recall(image_id)
        data = np.asarray(layer.data)
        if current is None or current.labels.shape != data.shape:
            return
        labels = set(closed)
        before = current.labels
        recorded = np.array(before, copy=True)
        for label in labels:
            recorded[data == label] = label

        def finish(result) -> None:
            owner, waiting = self._closed
            self._closed = (owner, waiting - labels)
            shell = self.shell
            still = shell._labels_image_id == image_id and shell._shown_image_id == image_id and not shell.image_loading()
            if not still or layer not in shell.viewer.layers:
                # Moved to another image meanwhile: stay there; its kept drawing now sits on the recorded objects.
                shell._experiment_panel.refresh_status()
                kept = self._pending.get(self._key(image_id))
                if kept is not None and kept[0].shape == before.shape and np.array_equal(kept[0], before):
                    if np.array_equal(kept[1], result.labels):
                        self._pending.pop(self._key(image_id), None)
                    else:
                        self._pending[self._key(image_id)] = (np.array(result.labels, copy=True), kept[1])
                    self._show_pending()
                self._say(f"Recorded {len(labels)} new object{'s' if len(labels) != 1 else ''}.")
                return
            now = np.array(layer.data, copy=True)
            self._edited(result)
            if now.shape == recorded.shape:
                # Drawing done while recording stays on screen.
                drawn = now != recorded
                if drawn.any():
                    data = np.array(layer.data, copy=True)
                    data[drawn] = now[drawn]
                    layer.data = data
            count = len(labels)
            self._say(f"Recorded {count} new object{'s' if count != 1 else ''}.")
            self._record_closed()

        self._say("")
        self.shell._start_job(lambda: controller.commit_drawn_labels(image_id, recorded), finish)

    def _say(self, text: str) -> None:
        self.record_status.setText(text)
        self.record_status.setVisible(bool(text))

    def _key(self, image_id: str) -> tuple[str, str]:
        controller = self.shell.controller
        return (controller.recipe.recipe_id or "" if controller is not None else "", image_id)

    def _show_pending(self) -> None:
        count = sum(1 for analysis, _image in self._pending if analysis == self._key("")[0])
        self.pending_note.setText(f"Not recorded yet: {count} image{'s' if count != 1 else ''}." if count else "")
        self.pending_note.setVisible(bool(count))
        self._show_unrecorded()

    def _drawing_on_shown_image(self) -> bool:
        """Drawing on the Objects layer (or kept for the image shown) that is not recorded yet."""

        image_id, layer = self.shell._labels_image_id, self._labels
        if image_id is None or layer is None or layer not in self.shell.viewer.layers:
            return False
        shown_id, base = self._shown if self._shown is not None else (None, None)
        if shown_id == image_id and base is not None:
            drawn = np.asarray(layer.data)
            return drawn.shape == base.shape and not np.array_equal(drawn, base)
        return self._key(image_id) in self._pending

    def _show_unrecorded(self) -> None:
        self.unrecorded_note.setVisible(self._drawing_on_shown_image())

    def _live_pending(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Drawing of this analysis not recorded yet that can still be recorded: made on the objects the image has now."""

        controller = self.shell.controller
        analysis = self._key("")[0]
        live = {}
        for (owner, image_id), (base, drawn) in list(self._pending.items()):
            if owner != analysis or controller is None:
                continue
            current = controller.recall(image_id, measure=False)
            if current is None or current.labels.shape != base.shape or not np.array_equal(current.labels, base):
                self._pending.pop((owner, image_id), None)  # the objects changed since: the drawing no longer applies
                continue
            live[image_id] = (base, drawn)
        return live

    def unrecorded_count(self) -> int:
        """How many images have drawing not recorded yet (the one on screen included)."""

        if self.shell.controller is None:
            return 0
        self.keep_drawing()
        return len(self._live_pending())

    def discard_unrecorded(self) -> None:
        """Forget all drawing not recorded yet, on screen too."""

        for image_id in list(self._live_pending()):
            self._discard_drawing(image_id)
        self._pending.clear()
        self._show_pending()

    def record_unrecorded(self) -> bool:
        """Record all drawing not recorded yet, now (only the drawn objects are measured, so it is quick).

        Used when the user moves to another image or tab, or starts a run or an export, so that drawing
        is never lost by accident. True when nothing is left unrecorded; when recording fails the drawing
        is kept and the reason is shown under the record buttons.
        """

        controller = self.shell.controller
        if controller is None:
            return True
        self.keep_drawing()
        todo = self._live_pending()
        if not todo:
            self._show_pending()
            return True
        if self.shell.is_busy():
            self._say("Not recorded: wait for the current analysis to finish.")
            return False
        shown = self.shell._labels_image_id
        recorded, failed, on_screen = [], [], None
        for image_id, (_base, drawn) in todo.items():
            try:
                result = controller.commit_drawn_labels(image_id, drawn)
            except Exception as exc:  # noqa: BLE001 - the drawing stays; the reason is shown
                failed.append(str(exc) or exc.__class__.__name__)
                continue
            recorded.append(image_id)
            self._pending.pop(self._key(image_id), None)
            if self._closed[0] == image_id:
                self._closed = (None, set())
            if image_id == shown:
                on_screen = result
        if recorded:
            self._edited(on_screen)
        self._show_pending()
        if failed:
            self._say(f"Not recorded: {failed[0]}")
            self.shell.message(f"Drawing was not recorded: {failed[0]}")
            return False
        self._say(f"Recorded the drawing on {len(recorded)} image{'s' if len(recorded) != 1 else ''}.")
        return True

    def keep_drawing(self) -> None:
        """Before the Objects layer changes: keep what was drawn on the image it shows."""

        controller = self.shell.controller
        image_id = self.shell._labels_image_id
        if controller is None or image_id is None or self._labels is None or self._labels not in self.shell.viewer.layers:
            return
        # Compared with the objects the layer was given, not the newest result: after Delete object
        # the result has already changed, and the old outline is not a drawing.
        shown_id, base = self._shown if self._shown is not None else (None, None)
        drawn = np.asarray(self._labels.data)
        if shown_id != image_id or drawn.shape != base.shape:
            return
        if np.array_equal(drawn, base):
            self._pending.pop(self._key(image_id), None)
        else:
            self._pending[self._key(image_id)] = (np.array(base, copy=True), np.array(drawn, copy=True))
        self._show_pending()

    def bring_back_drawing(self, image_id: str | None, layer) -> None:
        """After an image's objects are shown: put back drawing not recorded yet (if made on these objects)."""

        controller = self.shell.controller
        self._shown = (image_id, np.array(layer.data, copy=True)) if image_id is not None else None
        if image_id is None or controller is None:
            return
        key = self._key(image_id)
        kept = self._pending.get(key)
        current = controller.last_results.get(image_id)
        if kept is None or current is None:
            self._show_unrecorded()
            return
        base, drawn = kept
        if base.shape == current.labels.shape and np.array_equal(base, current.labels):
            layer.data = np.array(drawn, copy=True)
        else:
            self._pending.pop(key, None)  # the objects changed (run again, deleted, ...): the drawing no longer applies
        self._show_pending()

    def bind_labels(self, boundaries) -> None:
        self._labels = boundaries
        self._drawing_label = None
        self._set_circle(None)
        boundaries.events.paint.connect(self._on_paint)
        self.clear_selection()
        if not self._click_bound:
            # In delete mode a plain click on an object deletes it, whichever layer is active.
            self.shell.viewer.mouse_drag_callbacks.append(self._on_click)
            self.shell.viewer.mouse_drag_callbacks.append(self._on_circle)
            self._click_bound = True

    def clear_selection(self) -> None:
        self._say("")
        self.clear_picked()

    def clear_picked(self) -> None:
        """Forget the objects picked in select mode and remove their highlight."""

        self._selected = set()
        self.shell._drop(SELECTED_LAYER)
        if self._mode == "select":
            self._say("")

    def _pick(self, value: int, add: bool) -> None:
        """Select the clicked object (Shift+click adds or removes it); show it highlighted."""

        if add:
            self._selected ^= {value}
        else:
            self._selected = {value}
        self._show_picked()

    def _show_picked(self) -> None:
        shell = self.shell
        controller, viewer = shell.controller, shell.viewer
        current = controller.recall(shell._nav_ids[shell._nav_index]) if controller is not None and shell._nav_ids else None
        shell._drop(SELECTED_LAYER)
        if current is None or not self._selected or self._labels is None:
            self._say("")
            return
        chosen = np.fromiter(self._selected, dtype=np.int64)
        live = np.isin(current.labels, chosen)
        gone = np.isin(current.automated_labels, chosen) & (np.asarray(current.labels) == 0) if current.automated_labels.shape == current.labels.shape else np.zeros_like(live)
        mask = np.where(live, 1, np.where(gone, 2, 0)).astype(np.uint8)
        before = viewer.layers.selection.active
        layer = viewer.add_labels(
            mask,
            name=SELECTED_LAYER,
            scale=self._labels.scale,
            translate=self._labels.translate,
            opacity=0.7,
            colormap=DirectLabelColormap(color_dict={None: (0, 0, 0, 0), 0: (0, 0, 0, 0), 1: (1.0, 0.9, 0.0, 1.0), 2: (0.0, 0.9, 1.0, 1.0)}),
        )
        layer.editable = False
        shell._managed.add(layer.name)
        if before is not None and before in viewer.layers:
            viewer.layers.selection.active = before
        n_live, n_gone = len(np.unique(current.labels[live])) if live.any() else 0, len(np.unique(current.automated_labels[gone])) if gone.any() else 0
        self._say(f"{len(self._selected)} selected: {n_live} to delete (yellow), {n_gone} deleted, can be restored (cyan).")

    def _selected_ids(self) -> tuple[list[int], list[int]]:
        """(picked objects still present, picked objects that were deleted)."""

        shell = self.shell
        current = shell.controller.recall(shell._nav_ids[shell._nav_index])
        chosen = np.fromiter(self._selected, dtype=np.int64)
        present = np.unique(current.labels[np.isin(current.labels, chosen)]) if current is not None else []
        absent = sorted(self._selected - {int(item) for item in present})
        return [int(item) for item in present], absent

    def _on_click(self, viewer, event):
        if self._mode not in ("delete", "select") or self._circle:
            return
        start = tuple(event.position)
        shift = "Shift" in getattr(event, "modifiers", ())
        origin = np.asarray(getattr(event, "pos", None) if getattr(event, "pos", None) is not None else (0, 0), dtype=float)
        dragged = False
        yield
        while event.type == "mouse_move":
            # A few pixels of hand shake are still a click.
            moved = getattr(event, "pos", None)
            if moved is None or float(np.hypot(*(np.asarray(moved, dtype=float) - origin))) > 6:
                dragged = True
            yield
        if dragged or self._labels is None or self._labels not in viewer.layers:
            return
        if self.shell._tabs.currentWidget() is not self.shell._step_pages[2]:
            return
        active = viewer.layers.selection.active
        if active is not None and getattr(active, "mode", "pan_zoom") not in ("pan_zoom", "transform"):
            return  # drawing an area, painting or picking: the click belongs to that tool
        try:
            value = self._labels.get_value(start, view_direction=event.view_direction, dims_displayed=event.dims_displayed, world=True)
        except Exception:  # noqa: BLE001 - a click outside the image deletes nothing
            value = None
        if self._mode == "select":
            value = self._object_under(start, value)
            if value:
                self._pick(value, shift)
            elif not shift:
                self.clear_picked()
            return
        if isinstance(value, (int, np.integer)) and int(value) > 0:
            self.delete_object(int(value))

    def _object_under(self, position, value) -> int:
        """The object at a click: the one shown there, else a deleted one that was found there in step 2."""

        if isinstance(value, (int, np.integer)) and int(value) > 0:
            return int(value)
        shell = self.shell
        controller = shell.controller
        current = controller.recall(shell._nav_ids[shell._nav_index]) if controller is not None and shell._nav_ids else None
        if current is None or shell._labels_image_id != shell._nav_ids[shell._nav_index]:
            return 0
        index = tuple(int(round(float(item))) for item in self._labels.world_to_data(position))[-current.automated_labels.ndim:]
        if len(index) != current.automated_labels.ndim or any(i < 0 or i >= n for i, n in zip(index, current.automated_labels.shape)):
            return 0
        return int(current.automated_labels[index])

    def _delete_selected(self) -> None:
        self._act_on_selection(restore=False)

    def _restore_selected(self) -> None:
        self._act_on_selection(restore=True)

    def _act_on_selection(self, restore: bool) -> None:
        controller = self.shell.require_controller()
        if controller is None or not self.shell._nav_ids:
            return
        if not self._selected:
            self._say("Click an object first (Select objects).")
            return
        if self.shell.is_busy():
            self.shell.message("Wait for the current analysis to finish, then try again.")
            return
        image_id = self.shell._nav_ids[self.shell._nav_index]
        if self.shell._labels_image_id != image_id:
            self.shell.message("Wait for the image to finish loading, then try again.")
            return
        present, absent = self._selected_ids()
        ids = absent if restore else present
        if not ids:
            self._say("None of the selected objects is deleted." if restore else "All selected objects are already deleted.")
            return
        change = controller.restore_objects if restore else controller.delete_objects
        self.clear_picked()
        self.shell._start_job(lambda: change(image_id, ids), self._edited)

    def _edited(self, result) -> None:
        """After an edit: show it, and step 1's Status, since an edit clears an approval."""

        self.shell._experiment_panel.refresh_status()
        if result is not None:
            self.shell.show_result(result)
        self.update_actions()

    def delete_object(self, object_id: int) -> None:
        """Delete the clicked object at once; Undo brings it back."""

        controller = self.shell.require_controller()
        if controller is None or not self.shell._nav_ids:
            return
        if self.shell.is_busy():
            self.shell.message("Wait for the current analysis to finish, then click the object again.")
            return
        image_id = self.shell._nav_ids[self.shell._nav_index]
        if self.shell._labels_image_id != image_id:
            # The clicked number belongs to the objects on screen, not to an image still loading.
            self.shell.message("Wait for the image to finish loading, then click the object again.")
            return
        self.shell._start_job(lambda: controller.delete_object(image_id, object_id), self._edited)

    def _draw_area(self) -> None:
        if self.shell.require_controller() is None or not self.shell._nav_ids:
            return
        layer = self.shell.delete_area_layer()
        self.shell.viewer.layers.selection.active = layer
        layer.mode = "add_polygon"

    def _delete_in_area(self) -> None:
        self._area_edit(keep=False)

    def _keep_only(self) -> None:
        self._area_edit(keep=True)

    def _area_edit(self, keep: bool) -> None:
        controller = self.shell.require_controller()
        if controller is None or not self.shell._nav_ids:
            return
        layer = self.shell.viewer.layers[DELETE_AREA_LAYER] if DELETE_AREA_LAYER in self.shell.viewer.layers else None
        polygons = drawn_polygons(layer) if layer is not None else []
        if not polygons:
            self.shell.message("Click Draw area and outline the objects to keep first." if keep else "Click Draw area and outline the objects to delete first.")
            return
        image_id = self.shell._nav_ids[self.shell._nav_index]

        def finish(outcome) -> None:
            result, count = outcome
            self.shell._drop(DELETE_AREA_LAYER)
            if result is None:
                self.shell.message("Run step 2 on this image first.")
                return
            self._edited(result)
            if keep:
                self.shell.message(f"Deleted {count} object{'s' if count != 1 else ''} outside the area." if count else "Every object touches the area.")
            else:
                self.shell.message(f"Deleted {count} object{'s' if count != 1 else ''}." if count else "No object lies entirely inside the area.")

        change = controller.keep_objects_in_area if keep else controller.delete_objects_in_area
        self.shell._start_job(lambda: change(image_id, polygons), finish)

    def _undo(self) -> None:
        controller = self.shell.require_controller()
        if controller is None or not self.shell._nav_ids:
            return
        image_id = self.shell._nav_ids[self.shell._nav_index]
        if not controller.can_undo(image_id):
            self.shell.message("Nothing to undo: this image has no recorded edits.")
            return
        self.shell._start_job(lambda: controller.undo(image_id), self._edited)

    def _discard_drawing(self, image_id: str) -> None:
        """Forget drawing not recorded yet; on screen, the Objects layer goes back to what it was given."""

        self._pending.pop(self._key(image_id), None)
        if self._closed[0] == image_id:
            self._closed = (None, set())
        shown_id, base = self._shown if self._shown is not None else (None, None)
        if shown_id == image_id and self._labels is not None and self._labels in self.shell.viewer.layers:
            if np.asarray(self._labels.data).shape == base.shape:
                self._labels.data = np.array(base, copy=True)

    def _reset(self) -> None:
        """Back to the objects step 2 found for this image: recorded edits and unrecorded drawing go."""

        controller = self.shell.require_controller()
        if controller is None or not self.shell._nav_ids:
            return
        if self.shell.is_busy():
            self._say("Not reset: wait for the current analysis to finish.")
            return
        image_id = self.shell._nav_ids[self.shell._nav_index]
        self.keep_drawing()
        count = controller.edit_count(image_id)
        drawn = self._key(image_id) in self._pending
        if not count and not drawn:
            self._say("Nothing to reset: this image has no edits.")
            self.shell.message("Nothing to undo: this image has no edits or drawing.")
            return
        parts = [f"{count} edit{'s' if count != 1 else ''}"] if count else []
        if drawn:
            parts.append("drawing not recorded yet")
        answer = QMessageBox.question(
            self,
            "Undo all edits?",
            f"Remove {' and '.join(parts)} on this image and go back to the objects found in step 2? This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self._discard_drawing(image_id)
        self._show_pending()

        def finish(result) -> None:
            self._edited(result)
            self._say("Reset to the objects found in step 2.")

        self._say("")
        self.shell._start_job(lambda: controller.reset_edits(image_id), finish)

    def _reset_all(self) -> None:
        """Back to the objects step 2 found, on every image of this analysis."""

        controller = self.shell.require_controller()
        if controller is None:
            return
        if self.shell.is_busy():
            self._say("Not reset: wait for the current analysis to finish.")
            return
        self.keep_drawing()
        analysis = self._key("")[0]
        edited = [record.image_id for record in controller.experiment.images if controller.edit_count(record.image_id)]
        drawn = [image_id for owner, image_id in self._pending if owner == analysis]
        images = list(dict.fromkeys(edited + drawn))
        if not images:
            self._say("Nothing to reset: no image has edits.")
            self.shell.message("Nothing to reset: no image has edits or drawing.")
            return
        answer = QMessageBox.question(
            self,
            "Reset all images?",
            f"Remove every edit on {len(images)} image{'s' if len(images) != 1 else ''} and go back to the objects "
            "found in step 2? This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        for image_id in drawn:
            self._discard_drawing(image_id)
        self._show_pending()
        shown = self.shell._labels_image_id

        def reset_all():
            on_screen = None
            for image_id in edited:
                result = controller.reset_edits(image_id)
                if image_id == shown:
                    on_screen = result
            if on_screen is None and shown in drawn:
                on_screen = controller.recall(shown, measure=False)
            return on_screen

        def finish(on_screen) -> None:
            self._edited(on_screen)
            self._say(f"Reset {len(images)} image{'s' if len(images) != 1 else ''} to the objects found in step 2.")

        self._say("")
        self.shell._start_job(reset_all, finish)

    def _commit(self) -> None:
        controller = self.shell.require_controller()
        if controller is None or not self.shell._nav_ids:
            return
        image_id = self.shell._nav_ids[self.shell._nav_index]
        if self.shell.is_busy():
            self._say("Not recorded: wait for the current analysis to finish.")
            return
        if self.shell.image_loading() or self.shell._shown_image_id != image_id:
            self._say("Not recorded: wait for the image to finish loading.")
            return
        current = controller.recall(image_id)
        if "Objects" not in self.shell.viewer.layers or current is None:
            self._say("Not recorded: run step 2 on this image first.")
            return
        # A copy: painting can go on while the edits are saved.
        drawn = np.array(self.shell.viewer.layers["Objects"].data, copy=True)
        if drawn.shape != current.labels.shape:
            self._say("Not recorded: the objects on screen are not this image's. Show the image again, then draw.")
            return
        if np.array_equal(drawn, current.labels):
            self._say("Nothing to record: paint or erase in the Objects layer first.")
            self.shell.message("Nothing drawn to record.")
            return

        def finish(result) -> None:
            self._pending.pop(self._key(image_id), None)
            if self._closed[0] == image_id:
                self._closed = (None, set())
            self._edited(result)
            self._show_pending()
            self._say("Recorded.")

        self._say("")
        self.shell._start_job(lambda: controller.commit_drawn_labels(image_id, drawn), finish)

    def _commit_all(self) -> None:
        controller = self.shell.require_controller()
        if controller is None:
            return
        if self.shell.is_busy():
            self._say("Not recorded: wait for the current analysis to finish.")
            return
        if self.shell.image_loading():
            self._say("Not recorded: wait for the image to finish loading.")
            return
        self.keep_drawing()
        analysis = self._key("")[0]
        todo = {image_id: kept for (owner, image_id), kept in self._pending.items() if owner == analysis}
        if not todo:
            self._say("Nothing to record: paint or erase in the Objects layer first.")
            self.shell.message("Nothing drawn to record.")
            return
        shown = self.shell._labels_image_id

        def record_all():
            recorded, skipped, on_screen = [], [], None
            for image_id, (base, drawn) in todo.items():
                current = controller.recall(image_id)
                if current is None or current.labels.shape != base.shape or not np.array_equal(current.labels, base):
                    skipped.append(image_id)
                    continue
                result = controller.commit_drawn_labels(image_id, drawn)
                recorded.append(image_id)
                if image_id == shown:
                    on_screen = result
            return recorded, skipped, on_screen

        def finish(outcome) -> None:
            recorded, skipped, on_screen = outcome
            for image_id in recorded + skipped:
                self._pending.pop((analysis, image_id), None)
            if self._closed[0] in recorded + skipped:
                self._closed = (None, set())
            self._edited(on_screen)
            self._show_pending()
            text = f"Recorded {len(recorded)} image{'s' if len(recorded) != 1 else ''}."
            if skipped:
                text += f" {len(skipped)} skipped: their objects changed after you drew."
            self._say(text)

        self._say("")
        self.shell._start_job(record_all, finish)



class CutoffHistogram(QWidget):
    """Every object's value as a histogram, with the cutoff as a line. Drag the line, or click, to move it."""

    cutoff_dragged = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(80)
        self.setCursor(Qt.SizeHorCursor)
        self._values = np.zeros(0)
        self._low, self._high = 0.0, 1.0
        self._cutoff = 0.0
        self._at_least = False
        self._examples: tuple[np.ndarray, np.ndarray] = (np.zeros(0), np.zeros(0))
        self.draggable = True
        self.colors: tuple[str, str] | None = None  # (positive, negative); None: the classification colors

    def set_examples(self, positive, negative) -> None:
        """Values of the objects marked positive and negative: short ticks along the top."""

        self._examples = (np.asarray(positive, dtype=float), np.asarray(negative, dtype=float))
        self.update()

    def set_draggable(self, on: bool) -> None:
        self.draggable = on
        self.setCursor(Qt.SizeHorCursor if on else Qt.ArrowCursor)

    def set_data(self, values: np.ndarray, low: float, high: float, cutoff: float, comparison: str) -> None:
        values = np.asarray(values, dtype=float)
        self._values = values[np.isfinite(values)]
        self._low, self._high = float(low), float(high)
        self._cutoff = float(cutoff)
        self._at_least = comparison == "at_least"
        self.update()

    def set_cutoff(self, value: float) -> None:
        self._cutoff = float(value)
        self.update()

    def _plot_area(self):
        return 4, 4, max(1, self.width() - 8), max(1, self.height() - 8)

    def _x(self, value: float) -> float:
        left, _top, width, _height = self._plot_area()
        span = (self._high - self._low) or 1.0
        return left + (value - self._low) / span * width

    def _value(self, x: float) -> float:
        left, _top, width, _height = self._plot_area()
        fraction = min(1.0, max(0.0, (x - left) / width))
        return self._low + fraction * (self._high - self._low)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt name
        from qtpy.QtGui import QPainter, QPen

        painter = QPainter(self)
        left, top, width, height = self._plot_area()
        text_color = self.palette().color(self.foregroundRole())
        if self._values.size:
            counts, edges = np.histogram(np.clip(self._values, self._low, self._high), bins=48, range=(self._low, self._high))
            # Log heights: a few bright positives stay visible next to many dim negatives.
            heights = np.log1p(counts) / max(np.log1p(counts.max()), 1e-9)
            positive, negative = (QColor(color) for color in (self.colors or classification_colors()))
            for count, fraction, start, end in zip(counts, heights, edges[:-1], edges[1:]):
                if not count:
                    continue
                middle = (start + end) / 2
                past = middle >= self._cutoff if self._at_least else middle > self._cutoff
                x0, x1 = self._x(start), self._x(end)
                bar = max(1, int(fraction * height))
                painter.fillRect(int(x0), top + height - bar, max(1, int(x1 - x0) - 1), bar, positive if past else negative)
        pen = QPen(text_color)
        pen.setWidth(2)
        painter.setPen(pen)
        x = int(self._x(self._cutoff))
        painter.drawLine(x, top, x, top + height)
        for values, color in zip(self._examples, classification_colors()):
            pen = QPen(QColor(color))
            pen.setWidth(3)
            painter.setPen(pen)
            for value in values[np.isfinite(values)]:
                tick = int(self._x(min(max(float(value), self._low), self._high)))
                painter.drawLine(tick, top, tick, top + 10)
        painter.end()

    def _drag(self, event) -> None:
        position = event.position().x() if hasattr(event, "position") else event.x()
        value = self._value(position)
        self.set_cutoff(value)
        self.cutoff_dragged.emit(value)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt name
        if self._values.size and self.draggable:
            self._drag(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt name
        if self._values.size and self.draggable and event.buttons() & Qt.LeftButton:
            self._drag(event)


class ReviewPanel(QWidget):
    """Step 5: the cutoff of one marker (or of every marker), and Approve.

    Top to bottom: a banner when a change cleared approvals, then a scrolling area (Display objects by,
    the cutoff and where it applies, the counts, the Images table, the optional boxes, Advanced), and under
    it, always visible, the approval status with Approve.
    """

    def __init__(self, shell: CellQuantWindow):
        super().__init__()
        self.shell = shell
        self._labels = None
        self._fills = None
        self._undo_state: dict | None = None  # cutoffs and approvals before the change the banner reports
        self._undo_cleared: set[str] = set()
        self._context: tuple | None = None  # (experiment, analysis) this panel last showed
        self._scope_approved: bool | None = None  # "All images": were approved images included when it was chosen
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        # Said when a cutoff, example or minimum-percent change cleared approvals; Undo puts both back.
        self.cleared_banner = QWidget()
        banner = QHBoxLayout(self.cleared_banner)
        banner.setContentsMargins(0, 0, 0, 0)
        self.cleared_text = QLabel("")
        self.cleared_text.setWordWrap(True)
        self.cleared_text.setStyleSheet("QLabel { background: rgba(217, 164, 0, 0.25); border-radius: 4px; padding: 4px; }")
        self.undo_cleared = QPushButton("Undo")
        self.undo_cleared.setToolTip("Put back the cutoffs and the approvals as they were before this change.")
        self.undo_cleared.clicked.connect(self._undo_cleared_approvals)
        dismiss = QToolButton()
        dismiss.setText("✕")
        dismiss.setToolTip("Hide this message.")
        dismiss.clicked.connect(self._hide_banner)
        banner.addWidget(self.cleared_text, 1)
        banner.addWidget(self.undo_cleared)
        banner.addWidget(dismiss)
        self.cleared_banner.setVisible(False)
        outer.addWidget(self.cleared_banner)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # Takes whatever height is left, so the step page never needs a second scroll bar around this panel.
        self.scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.scroll.setMinimumHeight(90)
        content = QWidget()
        content.setMinimumWidth(0)
        self.scroll.setWidget(content)
        outer.addWidget(self.scroll, 1)
        layout = QVBoxLayout(content)
        self.display = QComboBox()
        self.display.currentIndexChanged.connect(lambda _index: self._display_changed())
        layout.addWidget(QLabel("Display objects by"))
        layout.addWidget(self.display)
        # A marker called by overlap: the other analysis's objects are drawn on the same image, and can be hidden here.
        self.show_other_objects = QCheckBox("Show objects")
        self.show_other_objects.setChecked(True)
        self.show_other_objects.setVisible(False)
        self.show_other_objects.toggled.connect(lambda on: self.shell.set_other_objects_visible(on))
        layout.addWidget(self.show_other_objects)
        # "All markers": every marker's cutoff at once, objects colored by their mix of markers.
        from cellquant.gui.combined_markers import CombinedMarkersView

        self.combined_box = QWidget()
        combined_slot = QVBoxLayout(self.combined_box)
        combined_slot.setContentsMargins(0, 0, 0, 0)
        self.combined = CombinedMarkersView(self)
        self.combined.set_slot(combined_slot)
        self.combined_box.setVisible(False)
        layout.addWidget(self.combined_box)
        # The cutoff, set like napari's opacity: drag the slider or type the number.
        from superqt import QLabeledDoubleSlider

        self.cutoff_label = QLabel("Cutoff")
        self.cutoff_label.setToolTip("Drag until the right objects are positive.")
        self.cutoff_label.setWordWrap(True)
        layout.addWidget(self.cutoff_label)
        # A class set by hand has no cutoff: this line takes the place of the cutoff tools.
        self.hand_note = QLabel("")
        self.hand_note.setWordWrap(True)
        self.hand_note.setVisible(False)
        layout.addWidget(self.hand_note)
        self.histogram = CutoffHistogram()
        self.histogram.cutoff_dragged.connect(lambda value: self.threshold_slider.setValue(value))
        layout.addWidget(self.histogram)
        self.threshold_slider = QLabeledDoubleSlider(Qt.Horizontal)
        self.threshold_slider.setRange(0.0, 1.0)
        self.threshold_slider.valueChanged.connect(self._slider_moved)
        self.threshold_slider.sliderReleased.connect(self._slider_released)
        layout.addWidget(self.threshold_slider)
        # Where a cutoff change goes: the image shown (the default), or every image.
        self.scope_row = QWidget()
        scope_line = QHBoxLayout(self.scope_row)
        scope_line.setContentsMargins(0, 0, 0, 0)
        self.scope = QComboBox()
        self.scope.addItem("This image", "this")
        self.scope.addItem("All images", "all")
        self.scope.setItemData(0, "A cutoff change applies to the image shown only (it gets its own cutoff).", Qt.ToolTipRole)
        self.scope.setItemData(1, "This image's cutoff goes to the other images now, and every later change here follows to them.", Qt.ToolTipRole)
        self.scope.activated.connect(lambda _index: self._scope_chosen())
        scope_line.addWidget(QLabel("Applies to:"))
        scope_line.addWidget(self.scope, 1)
        layout.addWidget(self.scope_row)
        self.cutoff_tools = QWidget()
        tools = QFormLayout(self.cutoff_tools)
        tools.setContentsMargins(0, 0, 0, 0)
        from cellquant.quicksetup import AUTO_METHODS

        self.auto_method = QComboBox()
        for value, text, tip in AUTO_METHODS:
            self.auto_method.addItem(text, value)
            self.auto_method.setItemData(self.auto_method.count() - 1, tip, Qt.ToolTipRole)
        self.auto_method.activated.connect(lambda _index: self._auto_method_chosen())
        self.auto_percent = QDoubleSpinBox()
        self.auto_percent.setRange(0.1, 99.9)
        self.auto_percent.setDecimals(1)
        self.auto_percent.setSuffix(" %")
        self.auto_percent.editingFinished.connect(self._auto_method_chosen)
        method_row = QHBoxLayout()
        method_row.addWidget(self.auto_method, 1)
        method_row.addWidget(self.auto_percent)
        tools.addRow("Auto", method_row)
        self.reset_cutoff = QPushButton("Reset cutoff")
        self.reset_cutoff.clicked.connect(self._reset_cutoff)
        tools.addRow(self.reset_cutoff)
        layout.addWidget(self.cutoff_tools)
        layout.addWidget(self._examples_box())
        # Recolor at most every 40 ms while dragging, with the latest value.
        self._pending_cutoff: float | None = None
        self._cutoff_timer = QTimer(self)
        self._cutoff_timer.setSingleShot(True)
        self._cutoff_timer.setInterval(40)
        self._cutoff_timer.timeout.connect(self._apply_pending_cutoff)
        layout.addWidget(self._pixel_level_box())
        self.counts = QLabel("Positive: 0\nNegative: 0\nPercent positive: —")
        self.counts.setWordWrap(True)  # the rule in words can be long
        layout.addWidget(self.counts)
        layout.addWidget(self._strip_box())
        # Optional boxes, closed until opened (or until something in them is in use).
        self.count_area_section = CollapsibleSection("Count area (optional)", self._count_area_box(), self._count_area_tip)
        layout.addWidget(self.count_area_section)
        # Previous / Next image go through only these images until "All included".
        queue = QWidget()
        queue_buttons = QHBoxLayout(queue)
        queue_buttons.setContentsMargins(0, 0, 0, 0)
        for text, mode, tip in (
            ("Needs a look", "flagged", "Previous / Next image go through only images with warnings."),
            ("Failed", "failed", "Previous / Next image go through only images that failed."),
            ("All included", "all", "Previous / Next image go through every included image again."),
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(lambda _checked=False, value=mode: self.shell._results_panel._filter_nav(value))
            queue_buttons.addWidget(button)
        self.queue_section = CollapsibleSection("Review queue", queue, "Make Previous / Next go through only the images that need a look, or only the failed ones.")
        layout.addWidget(self.queue_section)
        self.advanced_toggle = QCheckBox("Advanced")
        self.advanced_box = QGroupBox("Advanced")
        self.advanced_box.setVisible(False)
        self.advanced_toggle.toggled.connect(self.advanced_box.setVisible)
        advanced = QVBoxLayout(self.advanced_box)
        colors = QHBoxLayout()
        self.positive_color = QPushButton("Positive color")
        self.negative_color = QPushButton("Negative color")
        self.positive_color.setToolTip("Color of positive objects (at or past the cutoff) in the image.")
        self.negative_color.setToolTip("Color of negative objects in the image.")
        self.positive_color.clicked.connect(lambda: self._choose_color(positive=True))
        self.negative_color.clicked.connect(lambda: self._choose_color(positive=False))
        reset = QPushButton("Default colors")
        reset.setToolTip("Green for positive, magenta for negative (both easy to tell apart with color blindness).")
        reset.clicked.connect(self._reset_colors)
        for button in (self.positive_color, self.negative_color, reset):
            colors.addWidget(button)
        advanced.addLayout(colors)
        style = QHBoxLayout()
        style.addWidget(QLabel("Overlay"))
        self.overlay_style = QComboBox()
        self.overlay_style.addItem("Fill", "fill")
        self.overlay_style.addItem("Outline", "outline")
        self.overlay_style.setToolTip("Fill colors each whole object; Outline colors only its edge.")
        self.overlay_style.setCurrentIndex(1 if classification_outline() else 0)
        self.overlay_style.activated.connect(lambda _index: self._overlay_style_chosen())
        style.addWidget(self.overlay_style)
        style.addStretch(1)
        advanced.addLayout(style)
        self._show_colors()
        layout.addWidget(self.advanced_toggle)
        layout.addWidget(self.advanced_box)
        self.qc = QLabel("")
        self.qc.setWordWrap(True)
        layout.addWidget(self.qc)
        layout.addStretch(1)
        # Pinned under the scrolling area, so Approve is always in view.
        pinned = QWidget()
        bottom = QVBoxLayout(pinned)
        bottom.setContentsMargins(0, 4, 0, 0)
        self.status_line = QLabel("")
        self.status_line.setWordWrap(True)
        bottom.addWidget(self.status_line)
        buttons = QHBoxLayout()
        self.approve_button = QPushButton("Approve")
        self.approve_button.setMinimumHeight(30)
        self.approve_button.clicked.connect(lambda _checked=False: self._set_status("approved"))
        self.edit_cells = QPushButton("Override calls…")
        self.edit_cells.setToolTip("Select single objects and call them positive or negative by hand, whatever the cutoff.")
        self.edit_cells.clicked.connect(lambda _checked=False: self.shell.open_edit_cells())
        buttons.addWidget(self.approve_button, 1)
        buttons.addWidget(self.edit_cells, 1)
        bottom.addLayout(buttons)
        outer.addWidget(pinned)

    def _examples_box(self) -> QWidget:
        """Examples mode (chosen per marker in step 4): click objects positive or negative."""

        self.examples_box = QWidget()
        rows = QVBoxLayout(self.examples_box)
        rows.setContentsMargins(0, 0, 0, 0)
        line = QHBoxLayout()
        self.mark_positive = QPushButton("Mark +")
        self.mark_negative = QPushButton("Mark −")
        self.clear_examples = QPushButton("Clear examples")
        self.mark_positive.setToolTip("Then click objects you call positive. Click one again to unmark it. Press again or Esc to stop.")
        self.mark_negative.setToolTip("Then click objects you call negative. Click one again to unmark it. Press again or Esc to stop.")
        self.clear_examples.setToolTip("Unmark every example of this marker in this image. The cutoff stays.")
        for button, positive in ((self.mark_positive, True), (self.mark_negative, False)):
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, positive=positive: self._toggle_marking(positive))
            line.addWidget(button)
        self.clear_examples.clicked.connect(self._clear_examples)
        line.addWidget(self.clear_examples)
        rows.addLayout(line)
        self.examples_note = QLabel("")
        self.examples_note.setWordWrap(True)
        rows.addWidget(self.examples_note)
        self.examples_box.setVisible(False)
        self._marking: bool | None = None  # True: marking positive, False: negative, None: off
        self._marking_cue = False
        self._click_bound = False
        return self.examples_box

    def _examples_mode(self) -> bool:
        classification = self._current_classification()
        return classification is not None and classification.cutoff_by == "examples" and not self._hand_shown()

    def _hand_shown(self) -> bool:
        """The one marker shown is a class set by hand: it has no cutoff to move."""

        classification = self._current_classification()
        return classification is not None and guide.uses_hand(self.shell.controller.recipe, classification)

    def _show_step_hint(self, examples: bool) -> None:
        pages = getattr(self.shell, "_step_pages", None)
        card = getattr(pages[4], "todo_card", None) if pages else None
        if card is not None:
            hint = "<b>Mark +</b> and <b>Mark −</b> a few objects, then <b>Approve</b>." if examples else guide.STEPS[4].short
            card.setText(f"{hint} ⓘ")

    def _toggle_marking(self, positive: bool) -> None:
        self.set_marking(None if self._marking is positive else positive)

    def set_marking(self, positive: bool | None) -> None:
        """Click-to-mark on (positive or negative) or off: button pressed, cross cursor and a hint."""

        if positive is not None and not self._examples_mode():
            positive = None
        self._marking = positive
        self.mark_positive.setChecked(positive is True)
        self.mark_negative.setChecked(positive is False)
        viewer = self.shell.viewer
        on = positive is not None
        if on and self._labels is not None and self._labels in viewer.layers and self._labels.mode != "pan_zoom":
            self._labels.mode = "pan_zoom"  # a paint tool would paint on the click
        if on != self._marking_cue:
            if on:
                viewer.layers.selection.events.active.connect(self._cross_cursor)
            else:
                viewer.layers.selection.events.active.disconnect(self._cross_cursor)
            self._marking_cue = on
        if on:
            viewer.cursor.style = "cross"
            self.shell.message(f"Click objects you call {'positive' if positive else 'negative'}. Press the button again or Esc to stop.")
        else:
            active = viewer.layers.selection.active
            viewer.cursor.style = getattr(active, "cursor", "standard") if active is not None else "standard"

    def leave_marking(self) -> None:
        if self._marking is not None:
            self.set_marking(None)

    def _cross_cursor(self, _event=None) -> None:
        if self._marking is not None:
            self.shell.viewer.cursor.style = "cross"

    def _on_click(self, viewer, event):
        if self._marking is None:
            return
        start = tuple(event.position)
        dragged = False
        yield
        while event.type == "mouse_move":
            dragged = True
            yield
        if dragged or self._marking is None or self._labels is None or self._labels not in viewer.layers:
            return
        if self.shell._tabs.currentWidget() is not self.shell._step_pages[4]:
            return
        active = viewer.layers.selection.active
        if active is not None and getattr(active, "mode", "pan_zoom") not in ("pan_zoom", "transform"):
            return  # drawing a count area or measuring: the click belongs to that tool
        try:
            value = self._labels.get_value(start, view_direction=event.view_direction, dims_displayed=event.dims_displayed, world=True)
        except Exception:  # noqa: BLE001 - a click outside the image marks nothing
            value = None
        if isinstance(value, (int, np.integer)) and int(value) > 0:
            self.mark_object(int(value), self._marking)

    def mark_object(self, object_id: int, positive: bool) -> None:
        """Mark (or unmark) the clicked object and move this image's cutoff between the examples."""

        controller, classification, image_id = self.shell.controller, self._current_classification(), self._shown_image_id()
        if classification is None or image_id is None or self._hand_shown():
            return
        if self.shell.is_busy():
            self.shell.message("Wait for the current analysis to finish, then click the object again.")
            return
        if self.shell._labels_image_id != image_id:
            self.shell.message("Wait for the image to finish loading, then click the object again.")
            return
        old = classification.threshold_for(image_id)
        before = self._snapshot()
        try:
            result = controller.mark_example(classification.id, image_id, object_id, positive)
        except CellQuantError as exc:
            self.shell.message(str(exc))
            return
        new = self._current_classification().threshold_for(image_id)
        if not self._this_image_only() and new != old:
            # Applies to: All images: the cutoff the examples give goes to every image, like a slider move.
            cleared = list(controller.cleared_approvals)
            controller.apply_cutoff_to_all(classification.id, new, include_approved=self._all_include_approved())
            controller.cleared_approvals = sorted({*cleared, *controller.cleared_approvals})
            result = controller.classified_now(image_id)
        text = f"{classification.name} cutoff from the examples: {old:g} → {new:g}." if new != old else ""
        self._after_cutoff_change(result, text, before)

    def _clear_examples(self, _checked: bool = False) -> None:
        controller, classification, image_id = self.shell.controller, self._current_classification(), self._shown_image_id()
        if classification is None or image_id is None:
            return
        controller.clear_examples(classification.id, image_id)
        self.shell.show_classification(controller.classified_now(image_id))
        self.shell.message("Examples cleared. The cutoff stays.")

    def _show_examples(self, classification, image_id: str, result) -> None:
        """Examples mode: the counts of marks, where they sit on the histogram, and any the cutoff calls the other way."""

        controller = self.shell.controller
        examples = controller.cutoff_examples(classification.id, image_id)
        column = result.objects.set_index("object_id")[classification.measurement] if "object_id" in result.objects.columns else None
        value = lambda object_id: float(column.get(object_id, np.nan)) if column is not None else np.nan  # noqa: E731
        self.histogram.set_examples(
            [value(key) for key, positive in examples.items() if positive],
            [value(key) for key, positive in examples.items() if not positive],
        )
        positives = sum(examples.values())
        negatives = len(examples) - positives
        suggested, disagree = controller.example_cutoff(classification.id, image_id)
        lines = [f"Examples: {positives} +, {negatives} −"]
        if not positives or not negatives:
            lines.append("Mark at least one positive and one negative object.")
        elif suggested is not None and suggested != classification.threshold_for(image_id):
            lines.append(f"The examples suggest {suggested:g}; mark another object to use it.")
        if disagree:
            shown = ", ".join(str(item) for item in disagree[:8]) + (" …" if len(disagree) > 8 else "")
            lines.append(f"<span style='color:#e0533d'>Called the other way: object{'s' if len(disagree) != 1 else ''} {shown}</span>")
        self.examples_note.setText("<br>".join(lines))
        self.shell.show_examples(result, examples, disagree)

    def _strip_box(self) -> QGroupBox:
        """Percent positive in every image (or the ticked ones) at the current cutoffs."""

        self.strip = QGroupBox("Images ⓘ")
        box = QVBoxLayout(self.strip)
        self.strip_mode = QComboBox()
        self.strip_mode.addItem("All images", "all")
        self.strip_mode.addItem("Selected images", "selected")
        self.strip_mode.activated.connect(lambda _index: self._strip_mode_chosen())
        box.addWidget(self.strip_mode)
        self.strip_table = QTableWidget(0, 3)
        self.strip_table.setHorizontalHeaderLabels(["Image", "Positive", "%"])
        self.strip_table.horizontalHeaderItem(1).setToolTip("Positive / counted objects at the cutoff the image uses (* = its own cutoff).")
        self.strip_table.horizontalHeaderItem(2).setToolTip("Percent positive.")
        self.strip_table.verticalHeader().setVisible(False)
        self.strip_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.strip_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.strip_table.horizontalHeader().setStretchLastSection(False)
        self.strip_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.strip_table.setMaximumHeight(170)
        self.strip_table.itemChanged.connect(self._strip_ticked)
        self.strip_table.cellDoubleClicked.connect(self._strip_open)
        box.addWidget(self.strip_table)
        self.strip_total = QLabel("")
        box.addWidget(self.strip_total)
        self._strip_ticks: set[str] | None = None  # loaded per experiment
        self._strip_experiment = ""
        return self.strip

    def _strip_settings_key(self) -> str:
        return f"review/strip/{self.shell.controller.experiment.experiment_id}"

    def _load_strip_choice(self) -> None:
        """The mode and ticked images, remembered per experiment on this computer."""

        experiment_id = self.shell.controller.experiment.experiment_id
        if self._strip_experiment == experiment_id:
            return
        self._strip_experiment = experiment_id
        mode, ticks = "all", None
        try:
            settings = _settings()
            mode = str(settings.value(f"{self._strip_settings_key()}/mode", "all"))
            stored = settings.value(f"{self._strip_settings_key()}/ticked", None)
            if stored is not None:
                ticks = {str(item) for item in (stored if isinstance(stored, (list, tuple)) else [stored]) if item}
        except Exception:  # noqa: BLE001 - settings unreadable: all images
            pass
        self.strip_mode.setCurrentIndex(max(0, self.strip_mode.findData(mode)))
        self._strip_ticks = ticks

    def _save_strip_choice(self) -> None:
        try:
            settings = _settings()
            settings.setValue(f"{self._strip_settings_key()}/mode", self.strip_mode.currentData())
            settings.setValue(f"{self._strip_settings_key()}/ticked", sorted(self._strip_ticks or []))
        except Exception:  # noqa: BLE001 - not remembered this time
            pass

    def _strip_selected(self) -> bool:
        return self.strip_mode.currentData() == "selected"

    def strip_pool(self) -> list[str] | None:
        """The images Auto and Reset use for All images: None for every measured image."""

        if not self._strip_selected() or self.shell.controller is None:
            return None
        return [record.image_id for record in self.shell.controller.experiment.images if record.image_id in (self._strip_ticks or set())]

    def _strip_mode_chosen(self) -> None:
        if self._strip_selected() and self._strip_ticks is None:
            self._strip_ticks = {self._shown_image_id()} - {None}  # start from the image shown
        self._save_strip_choice()
        self._show_strip()

    def _strip_ticked(self, item) -> None:
        if item.column() != 0 or not self._strip_selected():
            return
        image_id = item.data(Qt.UserRole)
        ticks = set(self._strip_ticks or set())
        if item.checkState() == Qt.Checked:
            ticks.add(image_id)
        else:
            ticks.discard(image_id)
        if ticks != self._strip_ticks:
            self._strip_ticks = ticks
            self._save_strip_choice()
            self._show_strip()

    def _strip_open(self, row: int, _column: int) -> None:
        image_id = self.strip_table.item(row, 0).data(Qt.UserRole)
        if image_id not in self.shell._nav_ids:
            self.shell.message("That image is not in the Previous / Next list now (see Check: All included).")
        elif image_id != self._shown_image_id():
            self.shell._nav_index = self.shell._nav_ids.index(image_id)
            self.shell.show_current()

    def _show_strip(self) -> None:
        """One row per included image: positive / counted objects and percent positive at the cutoff it
        uses. Selected images: tick the images to show and to find the automatic cutoff from."""

        controller, classification = self.shell.controller, self._current_classification()
        self.strip.setVisible(classification is not None)
        if classification is None:
            return
        self._load_strip_choice()
        selected = self._strip_selected()
        included = [record for record in controller.experiment.images if record.include]
        counts = controller.positive_counts(classification.id, [record.image_id for record in included])
        shown = self._shown_image_id()
        table = self.strip_table
        table.blockSignals(True)
        try:
            table.setRowCount(len(included))
            total_positive = total_counted = 0
            for row, record in enumerate(included):
                ticked = record.image_id in (self._strip_ticks or set())
                name = QTableWidgetItem(record.sample_name or record.filename)
                name.setData(Qt.UserRole, record.image_id)
                name.setToolTip(record.relative_path or record.filename)
                if selected:
                    name.setFlags(name.flags() | Qt.ItemIsUserCheckable)
                    name.setCheckState(Qt.Checked if ticked else Qt.Unchecked)
                else:
                    name.setFlags(name.flags() & ~Qt.ItemIsUserCheckable)
                    name.setData(Qt.CheckStateRole, None)
                font = name.font()
                font.setBold(record.image_id == shown)
                name.setFont(font)
                own = classification.image_thresholds.get(record.image_id) is not None
                if record.image_id in counts:
                    positive, counted = counts[record.image_id]
                    count_text = f"{positive} / {counted}"
                    percent_text = f"{100 * positive / counted:.1f}" if counted else "—"
                    if not selected or ticked:
                        total_positive += positive
                        total_counted += counted
                else:
                    count_text, percent_text = "—", "—"
                cells = (name, QTableWidgetItem(count_text + (" *" if own else "")), QTableWidgetItem(percent_text))
                for column, cell in enumerate(cells):
                    if column:
                        cell.setTextAlignment(int(Qt.AlignRight | Qt.AlignVCenter))
                    if selected and not ticked:
                        cell.setForeground(self.palette().color(QPalette.Disabled, QPalette.Text))
                    table.setItem(row, column, cell)
            table.resizeColumnToContents(1)
            table.resizeColumnToContents(2)
        finally:
            table.blockSignals(False)
        overall = f"{100 * total_positive / total_counted:.1f}%" if total_counted else "—"
        scope = "Ticked images" if selected else "All images"
        self.strip_total.setText(f"{scope}: {total_positive} / {total_counted} positive ({overall})")

    def _count_area_box(self) -> QWidget:
        """Optional area to count in, drawn on the image after objects are found."""

        box = QWidget()
        self._count_area_tip = (
            "Count only objects whose center is inside the drawn area, for example to skip damaged tissue. "
            "Objects outside stay in objects.csv with in_count_area = False. No area: the whole image counts. "
            "Not the same as cropping in step 2, which limits where objects are found."
        )
        box.setToolTip(self._count_area_tip)
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        for text, slot, tip in (
            ("Draw", self._draw_count_area, "Draw polygons in the Count area layer: click the corners, double-click to finish."),
            ("Use for this image", lambda: self._use_count_area(every_image=False), "Count only inside the drawn area in this image."),
            ("Use for all images", lambda: self._use_count_area(every_image=True), "Count only inside the drawn area in every image, at the same pixel positions."),
            ("Clear", self._clear_count_area, "Remove this image's count area, so the whole image counts."),
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            row.addWidget(button)
        return box

    def _draw_count_area(self) -> None:
        if self.shell.require_controller() is None or not self.shell._nav_ids:
            return
        layer = self.shell.count_area_layer()
        self.shell.viewer.layers.selection.active = layer
        layer.mode = "add_polygon"

    def _use_count_area(self, every_image: bool) -> None:
        controller = self.shell.require_controller()
        if controller is None or not self.shell._nav_ids:
            return
        polygons = drawn_polygons(self.shell.viewer.layers[COUNT_AREA_LAYER]) if COUNT_AREA_LAYER in self.shell.viewer.layers else []
        if not polygons:
            self.shell.message("Click Draw and outline the area to count first.")
            return
        image_id = self.shell._nav_ids[self.shell._nav_index]
        targets = [record.image_id for record in controller.experiment.images] if every_image else [image_id]
        self._set_count_area(targets, polygons)
        self.shell.message(
            "Every image now counts only inside this area." if every_image else "This image now counts only inside this area."
        )

    def _clear_count_area(self) -> None:
        controller = self.shell.require_controller()
        if controller is None or not self.shell._nav_ids:
            return
        self._set_count_area([self.shell._nav_ids[self.shell._nav_index]], [])
        self.shell.message("This image counts the whole image again.")

    def _set_count_area(self, image_ids: list[str], polygons) -> None:
        controller = self.shell.controller
        image_id = self.shell._nav_ids[self.shell._nav_index]
        try:
            controller.set_count_area(image_ids, polygons)
        except CellQuantError as exc:
            self.shell.show_error(str(exc))
            return
        self.shell.show_count_area(controller.experiment.image(image_id))
        self.shell._experiment_panel.refresh_table()
        result = controller.last_results.get(image_id)
        if result is not None:
            self.shell.show_classification(result)

    def _pixel_level_box(self) -> QGroupBox:
        """Shown for a marker called by the percent of its pixels: the two numbers that decide it."""

        box = QGroupBox("Percent-of-object rule")
        form = QFormLayout(box)
        self.min_percent = QDoubleSpinBox()
        self.min_percent.setRange(0.0, 100.0)
        self.min_percent.setDecimals(1)
        self.min_percent.setSingleStep(1.0)
        self.min_percent.setSuffix(" %")
        self.min_percent.setKeyboardTracking(False)
        self.min_percent.setToolTip("An object is positive when at least this percent of its pixels pass the pixel level.")
        guide.add_range_tip(self.min_percent)
        self.min_percent.valueChanged.connect(self._min_percent_changed)
        self.pixel_level = QDoubleSpinBox()
        self.pixel_level.setRange(-1e12, 1e12)
        self.pixel_level.setDecimals(3)
        self.pixel_level.setToolTip("A pixel passes when its value is at or above this level (same units as the image).")
        self.use_high = QCheckBox("at most")
        self.pixel_level_high = QDoubleSpinBox()
        self.pixel_level_high.setRange(-1e12, 1e12)
        self.pixel_level_high.setDecimals(3)
        self.pixel_level_high.setToolTip("Optional: pixels brighter than this do not pass (for example saturated spots).")
        self.use_high.toggled.connect(self.pixel_level_high.setEnabled)
        self.pixel_level_high.setEnabled(False)
        high = QHBoxLayout()
        high.addWidget(self.use_high)
        high.addWidget(self.pixel_level_high)
        self.apply_level = QPushButton("Apply pixel level")
        self.apply_level.setToolTip("Measure this image again with the new pixel level. Objects and edits are kept.")
        self.apply_level.clicked.connect(self._apply_pixel_level)
        form.addRow("Min % of object", self.min_percent)
        form.addRow("Pixel level", self.pixel_level)
        form.addRow("Upper pixel level", high)
        form.addRow(self.apply_level)
        box.setVisible(False)
        self.level_box = box
        return box

    def _current_classification(self):
        controller = self.shell.controller
        classification_id = self.classification_id()
        if controller is None or not classification_id:
            return None
        return next((item for item in controller.recipe.classifications if item.id == classification_id), None)

    def other_analysis(self) -> dict | None:
        """The other analysis the marker shown is compared with (an entry of ``controller.overlap_choices()``), or None
        when the marker shown is not called by overlap."""

        controller, classification = self.shell.controller, self._current_classification()
        if controller is None or classification is None or not guide.uses_overlap(controller.recipe, classification):
            return None
        spec = next((m for m in controller.recipe.measurements if m.id == classification.measurement), None)
        return next((choice for choice in controller.overlap_choices() if spec is not None and choice["id"] == spec.objects_from), None)

    def _show_other_checkbox(self) -> dict | None:
        other = self.other_analysis()
        self.show_other_objects.setVisible(other is not None)
        if other is not None:
            self.show_other_objects.setText(f"Show {other['channel_name']} objects")
        return other

    def _current_percent_measurement(self):
        classification = self._current_classification()
        if classification is None:
            return None
        spec = next((m for m in self.shell.controller.recipe.measurements if m.id == classification.measurement), None)
        return spec if spec is not None and spec.statistic == "percent_above" else None

    def _show_level_box(self) -> None:
        spec = self._current_percent_measurement()
        self.level_box.setVisible(spec is not None)
        if spec is None:
            return
        classification = self._current_classification()
        for widget in (self.min_percent, self.pixel_level, self.pixel_level_high, self.use_high):
            widget.blockSignals(True)
        self.min_percent.setValue(classification.threshold_for(self._shown_image_id()))
        self.pixel_level.setValue(float(spec.pixel_level))
        self.use_high.setChecked(spec.pixel_level_high is not None)
        self.pixel_level_high.setEnabled(spec.pixel_level_high is not None)
        if spec.pixel_level_high is not None:
            self.pixel_level_high.setValue(float(spec.pixel_level_high))
        for widget in (self.min_percent, self.pixel_level, self.pixel_level_high, self.use_high):
            widget.blockSignals(False)

    def _min_percent_changed(self, value: float) -> None:
        classification = self._current_classification()
        if classification is None or classification.threshold_for(self._shown_image_id()) == float(value):
            return
        self._threshold_moved(float(value))

    def _apply_pixel_level(self) -> None:
        controller = self.shell.controller
        spec = self._current_percent_measurement()
        if controller is None or spec is None:
            return
        high = self.pixel_level_high.value() if self.use_high.isChecked() else None
        if high is not None and high < self.pixel_level.value():
            self.shell.message("The upper pixel level must be at least the pixel level.")
            return
        image_id = self.shell._nav_ids[self.shell._nav_index] if self.shell._nav_ids else None
        try:
            result = controller.update_pixel_levels(image_id, {spec.id: (self.pixel_level.value(), high)})
        except CellQuantError as exc:
            self.shell.show_error(str(exc))
            return
        controller.save()
        if result is not None:
            self.shell.show_classification(result)
        else:
            self._show_level_box()
        self.shell.message(
            "Pixel level changed. This image was measured again; other images use the new level when they are next run."
        )

    def refresh(self) -> None:
        return

    def show_no_result(self) -> None:
        """An image not run yet: no numbers left over from the previous image."""

        self.update_status_line()
        self.show_other_objects.setVisible(False)
        self.counts.setText("Not run yet.")
        self.qc.setText("")
        self.combined.show_no_result()
        self._show_strip()  # the bold row follows the image shown
        self.shell.refresh_edit_cells()

    def show_result(self, result) -> None:
        self.update_status_line()
        self.display.blockSignals(True)
        current = self.display.currentData()
        self.display.clear()
        self.display.addItem("Objects", "")
        shown = self.shell.controller.marker_names()  # a marker follows its channel when the user renames it
        for classification in self.shell.controller.recipe.classifications:
            self.display.addItem(shown.get(classification.id, classification.name), classification.id)
        if len(self.shell.controller.recipe.classifications) > 1:
            from cellquant.gui.combined_markers import ALL_MARKERS

            self.display.addItem("All markers", ALL_MARKERS)
            self.display.setItemData(
                self.display.count() - 1, "Every marker's cutoff at once; objects colored by the markers they are positive for.", Qt.ToolTipRole
            )
        index = self.display.findData(current)
        if index >= 0:
            self.display.setCurrentIndex(index)
        self.display.blockSignals(False)
        self.counts.setText("")  # filled in below when a marker is shown; clears "Not run yet."
        self._show_cutoff(result)
        area = "—" if result.qc.median_area is None else f"{result.qc.median_area:.2f}"
        border = result.qc.fraction_touching_border
        border_text = "—" if border != border else f"{100 * border:.1f}%"
        area_unit = "µm²" if result.spatial_unit == "um" else "px²"
        self.qc.setText(
            f"Objects: {result.qc.n_objects}\n"
            f"Median area: {area} {area_unit}\n"
            f"Touching border: {border_text}\n"
            f"Checks: {QC_WORDS.get(result.qc.status, result.qc.status)}"
        )
        self.shell.refresh_edit_cells(result)
        self.shell._set_other_objects(result)  # a marker called by overlap shows the other analysis's objects too

    def classification_id(self) -> str:
        """The one marker shown; empty for Objects and for All markers."""

        return "" if self.showing_all_markers() else str(self.display.currentData() or "")

    def showing_all_markers(self) -> bool:
        from cellquant.gui.combined_markers import ALL_MARKERS

        return self.display.currentData() == ALL_MARKERS

    def combined_moved(self) -> None:
        """All markers went to its own window or came back: step 5 shows it only while docked."""

        self.combined_box.setVisible(self.showing_all_markers() and not self.combined.popped_out())
        self._recolor()

    def bind_labels(self, boundaries, fills) -> None:
        self._labels = boundaries
        self._fills = fills
        if not self._click_bound:
            # While Mark + or Mark − is pressed, a plain click on an object marks it, whichever layer is active.
            self.shell.viewer.mouse_drag_callbacks.append(self._on_click)
            self._click_bound = True
        viewer = self.shell.viewer
        # Boundaries start shown, fills and IDs hidden; after that the layer eye icons decide.
        for name, visible in (("Objects", True), ("Object fills", False), ("Object IDs", False)):
            if name in viewer.layers:
                _set_layer(viewer.layers[name], visible=visible)

    def _show_cutoff(self, result) -> None:
        self._show_level_box()
        other = self._show_other_checkbox()
        all_markers = self.showing_all_markers()
        self.combined_box.setVisible(all_markers and not self.combined.popped_out())
        if all_markers or self.combined.popped_out():
            self.combined.show_result(result, self.shell.controller)
        classification_id = self.classification_id()
        examples = self._examples_mode()
        hand = self._hand_shown()
        cutoff = bool(classification_id) and not hand
        self.strip.setVisible(bool(classification_id))
        for widget in (self.cutoff_label, self.histogram, self.scope_row):
            widget.setVisible(cutoff)
        for widget in (self.threshold_slider, self.cutoff_tools):
            widget.setVisible(cutoff and not examples)
        self.examples_box.setVisible(cutoff and examples)
        self.hand_note.setVisible(hand)
        if hand:
            name = self.display.currentText()
            self.hand_note.setText(f"{name} is set by hand: it has no cutoff. Use Override calls… to put objects in it.")
        self.histogram.set_draggable(not examples)
        self.histogram.set_examples([], [])
        self._show_step_hint(examples)
        if not examples:
            self.leave_marking()
        if not classification_id:
            self.shell.show_examples(result, {}, [])
            return
        classification = next(item for item in self.shell.controller.recipe.classifications if item.id == classification_id)
        if classification.measurement not in result.objects.columns:
            self.shell.show_examples(result, {}, [])
            self._show_strip()  # no value for this marker here: the strip must not keep the last marker's numbers
            return
        image_id = result.provenance["image_id"]
        cutoff = classification.threshold_for(image_id)
        if not hand:  # a class set by hand has no slider or cutoff tools to fill
            values = result.objects[classification.measurement].to_numpy(dtype=float)
            percent_rule = self._current_percent_measurement() is not None or other is not None
            self._set_slider(values, cutoff, percent_rule, other)
            slider = self.threshold_slider
            self.histogram.set_data(values, slider.minimum(), slider.maximum(), cutoff, classification.comparison)
            self._show_cutoff_tools(classification, image_id, percent_rule)
        if examples:
            self._show_examples(classification, image_id, result)
        else:
            self.shell.show_examples(result, {}, [])
        counts = self.shell.controller.histogram(
            image_id, classification.measurement, cutoff, classification.comparison, classification.id
        )
        percent = counts["percent_positive"]
        percent_text = "—" if percent != percent else f"{percent:.1f}%"
        shown = self.shell.controller.recipe.for_image(image_id)  # this image's own cutoff, if it has one
        rule = guide.describe_rule(shown, next(item for item in shown.classifications if item.id == classification_id))
        self.counts.setText(
            f"Positive when: {rule}\n"
            f"Positive: {counts['positive']}\nNegative: {counts['negative']}\nUnmeasured: {int(counts['n_missing'])}\nPercent positive: {percent_text}"
        )
        self._show_strip()

    def _set_slider(self, values: np.ndarray, threshold: float, percent_rule: bool, other: dict | None = None) -> None:
        """Range: 0-100 % for the percent rule and for overlap, otherwise the objects' values (and the cutoff)."""

        default_tip = "Drag until the right objects are positive."
        self.cutoff_label.setToolTip(default_tip)
        if other is not None:
            low, high, decimals = 0.0, 100.0, 1
            self.cutoff_label.setText(f"Cutoff (min % of the object inside {other['channel_name']} objects)")
            self.cutoff_label.setToolTip(
                f"An object is positive when at least this percent of it (of its volume in 3D) lies inside an object "
                f"that the analysis \"{other['name']}\" found in this image. Drag, or type a number."
            )
        elif percent_rule:
            low, high, decimals = 0.0, 100.0, 1
            self.cutoff_label.setText("Cutoff (min % of object)")
        else:
            finite = np.asarray(values, dtype=float)
            finite = finite[np.isfinite(finite)]
            low = float(min(finite.min(), threshold)) if finite.size else min(0.0, threshold)
            high = float(max(finite.max(), threshold)) if finite.size else max(1.0, threshold)
            if high <= low:
                high = low + 1.0
            decimals = 0 if high - low >= 100 else 2
            self.cutoff_label.setText("Cutoff")
        slider = self.threshold_slider
        slider.blockSignals(True)
        slider.setDecimals(decimals)
        slider.setRange(low, high)
        slider.setSingleStep((high - low) / 100)
        slider.setValue(threshold)
        slider.blockSignals(False)

    def _show_cutoff_tools(self, classification, image_id: str, percent_rule: bool) -> None:
        """Auto method and Reset as stored for this marker and image."""

        self.auto_method.setCurrentIndex(max(0, self.auto_method.findData(classification.auto_method)))
        self.auto_percent.blockSignals(True)
        self.auto_percent.setValue(float(classification.auto_percent))
        self.auto_percent.blockSignals(False)
        self.auto_percent.setVisible(classification.auto_method == "top_percent")
        if not self.threshold_slider.isEnabled():
            return  # locked while a run uses the settings; unlocking restores them
        # The percent-of-cell rule's cutoff is a minimum percent: no automatic value for it.
        for widget in (self.auto_method, self.auto_percent, self.reset_cutoff):
            widget.setEnabled(not percent_rule)

    def _this_image_only(self) -> bool:
        """Cutoff changes go to the image shown, unless "Applies to: All images" is chosen (one marker shown)."""

        return self.scope.currentData() != "all" or self.showing_all_markers()

    def _all_include_approved(self) -> bool:
        """Under "All images": whether approved images were included when it was chosen (asked once, then kept)."""

        return self._scope_approved is not False

    def _set_scope(self, value: str) -> None:
        self.scope.blockSignals(True)
        self.scope.setCurrentIndex(max(0, self.scope.findData(value)))
        self.scope.blockSignals(False)
        if value != "all":
            self._scope_approved = None

    def _scope_chosen(self) -> None:
        """"All images": give the other images this image's cutoff now (asking about approved images); "This image": stop."""

        if self.scope.currentData() == "all":
            if not self._apply_to_all():
                self._set_scope("this")  # cancelled, or nothing to apply
        else:
            self._scope_approved = None

    def _display_changed(self) -> None:
        self._set_scope("this")  # the scope belongs to the marker whose cutoff was shown
        self._recolor()

    def _shown_image_id(self) -> str | None:
        if self.shell.controller is None or not self.shell._nav_ids:
            return None
        return self.shell._nav_ids[self.shell._nav_index]

    def _set_cutoff_value(self, classification_id: str, image_id: str, value: float):
        """Move the marker's cutoff to ``value`` for the image shown, or (Applies to: All images) for every image."""

        controller = self.shell.controller
        if self._this_image_only():
            return controller.update_thresholds(image_id, {classification_id: value}, this_image_only=True)
        controller.apply_cutoff_to_all(classification_id, value, include_approved=self._all_include_approved())
        return controller.classified_now(image_id)

    def _auto_method_chosen(self) -> None:
        """Remember the method and move the cutoff to its value, like a slider move: for this image only,
        or (Applies to: All images) for every image, from every measured image."""

        controller, classification, image_id = self.shell.controller, self._current_classification(), self._shown_image_id()
        if classification is None or image_id is None or self._hand_shown():
            return
        method, percent = str(self.auto_method.currentData()), round(self.auto_percent.value(), 1)
        self.auto_percent.setVisible(method == "top_percent")
        if method == classification.auto_method and (method != "top_percent" or percent == round(classification.auto_percent, 1)):
            return  # nothing changed (for example the % box lost focus)
        controller.set_auto_method(classification.id, method, percent)
        try:
            value, used = controller.auto_cutoff(
                classification.id, image_id, this_image_only=self._this_image_only(), pool=self.strip_pool()
            )
        except CellQuantError as exc:
            self.shell.message(f"{exc} The method is kept for later.")
            return
        old = classification.threshold_for(image_id)
        before = self._snapshot()
        result = self._set_cutoff_value(classification.id, image_id, value)
        source = "this image" if self._this_image_only() else f"{used} image{'s' if used != 1 else ''}"
        self._after_cutoff_change(result, f"{classification.name} cutoff ({self.auto_method.currentText()}, from {source}): {old:g} → {value:g}.", before)

    # -- the banner: approvals a cutoff change cleared, with Undo -------------------------------------

    def _snapshot(self) -> dict | None:
        """Cutoffs and approvals as they are now, for Undo. Only when an image is approved (only then can a change
        clear an approval), and not while a banner already holds the older state it would go back to."""

        controller = self.shell.controller
        if controller is None or self._undo_state is not None:
            return None
        if not any(record.processing_status == "approved" for record in controller.experiment.images):
            return None
        return controller.cutoff_state()

    def _show_cleared(self, before: dict | None, cleared: list[str]) -> None:
        if self._undo_state is None and before is not None:
            self._undo_state, self._undo_cleared = before, set()
        if self._undo_state is None:
            return
        self._undo_cleared |= set(cleared)
        count = len(self._undo_cleared)
        self.cleared_text.setText(f"Approval cleared for {count} image{'s' if count != 1 else ''} whose percent positive changed.")
        self.cleared_banner.setVisible(True)

    def _hide_banner(self, _checked: bool = False) -> None:
        self._undo_state, self._undo_cleared = None, set()
        self.cleared_banner.setVisible(False)

    def _undo_cleared_approvals(self, _checked: bool = False) -> None:
        """Put back the cutoffs and the approvals as they were before the change the banner reports."""

        controller, state = self.shell.controller, self._undo_state
        if controller is None or state is None:
            self._hide_banner()
            return
        if self.shell.is_busy():
            self.shell.message("Wait for the current analysis to finish, then click Undo again.")
            return
        try:
            result = controller.restore_cutoff_state(state, self._shown_image_id())
        except (CellQuantError, KeyError) as exc:
            self.shell.message(str(exc))
            self._hide_banner()
            return
        self._hide_banner()
        self._set_scope("this")
        controller.save()
        if result is not None:
            self.shell.show_classification(result)
        self.shell._experiment_panel.refresh_table()
        self.shell._refresh_plan()
        self.update_status_line()
        self.shell.refresh_guidance()
        self.shell.message("Cutoffs and approvals put back as they were.")

    def _after_cutoff_change(self, result, text: str = "", before: dict | None = None) -> None:
        """Save, show the new calls, and say (and show) which approvals the change cleared."""

        controller = self.shell.controller
        controller.save()
        if result is not None:
            self.shell.show_classification(result)
        kept = len(controller.kept_approvals)
        if kept:
            text = f"{text} {kept} approved image{'s keep their' if kept != 1 else ' keeps its'} cutoff.".strip()
        cleared = len(controller.cleared_approvals)
        if cleared:
            text = f"{text} Approval cleared for {cleared} image{'s' if cleared != 1 else ''} whose percent positive changed.".strip()
            self._show_cleared(before, list(controller.cleared_approvals))
            self.shell._experiment_panel.refresh_table()
            self.shell._refresh_plan()
            self.update_status_line()
            self.shell.refresh_guidance()
        if text:
            self.shell.message(text)

    def _apply_to_all(self, _checked: bool = False) -> bool:
        """This image's cutoff for the marker shown, for every image. Approved images are asked about.

        True when it was applied. The choice about approved images is kept for "Applies to: All images".
        """

        controller, classification, image_id = self.shell.controller, self._current_classification(), self._shown_image_id()
        if classification is None or image_id is None:
            self.shell.message("Choose a marker under Display objects by first.")
            return False
        if self._hand_shown():
            return False  # no cutoff to apply
        value = classification.threshold_for(image_id)
        approved = [
            record.image_id
            for record in controller.experiment.images
            if record.processing_status in ("approved", "reviewed") and record.image_id != image_id
        ]
        include_approved = self._ask_include_approved(classification.name, value, len(approved)) if approved else True
        if include_approved is None:
            return False
        before = self._snapshot()
        controller.apply_cutoff_to_all(classification.id, value, include_approved=include_approved)
        self._scope_approved = include_approved
        which = "every image" if include_approved else "every unapproved image"
        self._after_cutoff_change(controller.classified_now(image_id), f"{classification.name} cutoff {value:g} applied to {which}.", before)
        return True

    def _ask_include_approved(self, name: str, value: float | None, approved: int) -> bool | None:
        """Change the approved images too (True), only the unapproved ones (False), or nothing (None)."""

        box = QMessageBox(self)
        box.setWindowTitle("Apply to all images")
        count = f"{approved} other image{'s are' if approved != 1 else ' is'} approved"
        what = name if value is None else f"the {name} cutoff {value:g}"
        box.setText(f"Apply {what} to every image? {count}.")
        box.setInformativeText("Approved images whose percent positive changes will need approving again.")
        every = box.addButton("All images", QMessageBox.AcceptRole)
        unapproved = box.addButton("Unapproved images only", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(unapproved)
        box.exec()
        if box.clickedButton() not in (every, unapproved):
            return None
        return box.clickedButton() is every

    def _reset_cutoff(self, _checked: bool = False) -> None:
        """Back to the automatic cutoff: for this image's own objects, or (Applies to: All images) found
        again from every measured included image for every image."""

        controller, classification, image_id = self.shell.controller, self._current_classification(), self._shown_image_id()
        if classification is None or image_id is None or self._hand_shown():
            return
        this_image = self._this_image_only()
        if this_image and controller.experiment.image(image_id).processing_status == "approved":
            lines = [
                f"Set the {classification.name} cutoff to its automatic value ({self.auto_method.currentText()}) for this image?",
                "Approved images whose percent positive changes will need approving again.",
            ]
            answer = QMessageBox.question(self, "Reset cutoff", "\n".join(lines), QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        before = self._snapshot()
        try:
            if this_image:
                old, new, used = controller.reset_cutoff(classification.id, image_id, this_image_only=True, pool=self.strip_pool())
            else:
                old = classification.threshold_for(image_id)
                new, used = controller.auto_cutoff(classification.id, image_id, this_image_only=False, pool=self.strip_pool())
                controller.apply_cutoff_to_all(classification.id, new, include_approved=self._all_include_approved())
        except CellQuantError as exc:
            self.shell.message(str(exc))
            return
        source = "this image" if this_image else f"{used} image{'s' if used != 1 else ''}"
        said = (
            f"The {classification.name} cutoff is already its automatic value ({new:g}): nothing to reset."
            if this_image and old == new
            else f"{classification.name} cutoff (from {source}): {old:g} → {new:g}."
        )
        self._after_cutoff_change(controller.classified_now(image_id), said, before)

    def _slider_moved(self, value: float) -> None:
        self._pending_cutoff = float(value)
        if not self._cutoff_timer.isActive():
            self._cutoff_timer.start()

    def _apply_pending_cutoff(self) -> None:
        value, self._pending_cutoff = self._pending_cutoff, None
        if value is not None:
            self._threshold_moved(value, moving=True)

    def _slider_released(self) -> None:
        """The cutoff slider is let go: the last step applies now and every panel catches up."""

        self._cutoff_timer.stop()
        self._apply_pending_cutoff()
        self.shell.settle_cutoff()

    def _show_colors(self) -> None:
        positive, negative = classification_colors()
        for button, color in ((self.positive_color, positive), (self.negative_color, negative)):
            text = "white" if QColor(color).lightness() < 140 else "black"
            button.setStyleSheet(f"QPushButton {{ background: {color}; color: {text}; }}")

    def _choose_color(self, positive: bool) -> None:
        from qtpy.QtWidgets import QColorDialog

        current_positive, current_negative = classification_colors()
        chosen = QColorDialog.getColor(
            QColor(current_positive if positive else current_negative),
            self,
            "Color of positive objects" if positive else "Color of negative objects",
        )
        if not chosen.isValid():
            return
        if positive:
            save_classification_colors(chosen.name(), current_negative)
        else:
            save_classification_colors(current_positive, chosen.name())
        self._colors_changed()

    def _reset_colors(self) -> None:
        save_classification_colors(DEFAULT_POSITIVE_COLOR, DEFAULT_NEGATIVE_COLOR)
        self._colors_changed()

    def _overlay_style_chosen(self) -> None:
        save_classification_style(self.overlay_style.currentData() == "outline")
        self.shell.apply_classification_colors()

    def _colors_changed(self) -> None:
        self._show_colors()
        self.shell.apply_classification_colors()

    def _threshold_moved(self, value: float, moving: bool = False) -> None:
        classification_id = self.classification_id()
        if not classification_id or self._current_classification() is None or self._hand_shown():
            return  # the marker shown was removed in step 4, or is set by hand (no cutoff)
        self.set_cutoffs({classification_id: value}, moving=moving)

    def set_cutoffs(self, cutoffs: dict[str, float], moving: bool = False) -> None:
        """This image's cutoff for each marker given (the slider, or All markers' sliders). ``moving``: a slider is being dragged."""

        controller = self.shell.controller
        if controller is None or not self.shell._nav_ids:
            return
        hand = set(controller.recipe.hand_class_ids())  # no cutoff to set
        known = {item.id for item in controller.recipe.classifications if item.id not in hand}
        cutoffs = {key: value for key, value in cutoffs.items() if key in known}
        if not cutoffs:
            return
        image_id = self.shell._nav_ids[self.shell._nav_index]
        before = self._snapshot()
        if self._this_image_only():
            result = controller.update_thresholds(image_id, cutoffs, this_image_only=True)
        else:
            for classification_id, value in cutoffs.items():
                controller.apply_cutoff_to_all(classification_id, value, include_approved=self._all_include_approved())
            result = controller.classified_now(image_id)
        if controller.cleared_approvals or controller.kept_approvals:
            self._after_cutoff_change(result, "", before)
        elif result is not None:
            self.shell.show_classification(result, moving=moving)

    def redraw(self) -> None:
        self._recolor()

    def apply_all_markers_to_all(self) -> None:
        """All markers' Apply to all images: this image's cutoff for every marker, for every image."""

        controller, image_id = self.shell.controller, self._shown_image_id()
        if controller is None or image_id is None:
            return
        hand = set(controller.recipe.hand_class_ids())  # no cutoff to apply
        classifications = [item for item in controller.recipe.classifications if item.id not in hand]
        if not classifications:
            self.shell.message("No marker here has a cutoff.")
            return
        approved = [
            record.image_id
            for record in controller.experiment.images
            if record.processing_status in ("approved", "reviewed") and record.image_id != image_id
        ]
        include_approved = self._ask_include_approved("this image's cutoff for every marker", None, len(approved)) if approved else True
        if include_approved is None:
            return
        before = self._snapshot()
        kept, cleared = set(), set()
        for classification in classifications:
            controller.apply_cutoff_to_all(classification.id, classification.threshold_for(image_id), include_approved=include_approved)
            kept.update(controller.kept_approvals)
            cleared.update(controller.cleared_approvals)
        controller.kept_approvals, controller.cleared_approvals = sorted(kept), sorted(cleared)
        which = "every image" if include_approved else "every unapproved image"
        self._after_cutoff_change(controller.classified_now(image_id), f"This image's cutoffs for all {len(classifications)} markers applied to {which}.", before)

    def _recolor(self) -> None:
        controller = self.shell.controller
        if controller is None or not self.shell._nav_ids:
            return
        image_id = self.shell._nav_ids[self.shell._nav_index]
        result = controller.last_results.get(image_id)
        if result is not None:
            self.shell.show_classification(result)

    def _check_context(self) -> None:
        """Another experiment or analysis: "Applies to" goes back to This image and the banner goes."""

        controller = self.shell.controller
        context = (controller.experiment.experiment_id, controller.recipe.recipe_id) if controller is not None else None
        if context != self._context:
            self._context = context
            self._set_scope("this")
            self._hide_banner()
            self._sections_in_use = {"count_area": False, "queue": False}

    _sections_in_use: dict = {"count_area": False, "queue": False}

    def _open_sections_in_use(self) -> None:
        """A section whose contents are in use (a count area is set, a queue is active) opens itself, once."""

        controller = self.shell.controller
        if controller is None:
            return
        now = {
            "count_area": any(record.count_area for record in controller.experiment.images if record.include),
            "queue": bool(self.shell._nav_filter),
        }
        for key, section in (("count_area", self.count_area_section), ("queue", self.queue_section)):
            if now[key] and not self._sections_in_use.get(key):
                section.set_open(True)
        self._sections_in_use = now

    def update_status_line(self) -> None:
        controller = self.shell.controller
        self._check_context()
        self._open_sections_in_use()
        if controller is None or not self.shell._nav_ids:
            self.status_line.setText("")
            return
        included = [record for record in controller.experiment.images if record.include]
        done = sum(record.processing_status in ("approved", "reviewed") for record in included)
        current = controller.experiment.image(self.shell._nav_ids[self.shell._nav_index])
        state = "Approved" if current.processing_status in ("approved", "reviewed") else "Not checked"
        self.status_line.setText(f"{state} · {done} of {len(included)} approved")

    def _set_status(self, status: str) -> None:
        controller = self.shell.require_controller()
        if controller is None or not self.shell._nav_ids:
            return
        image_id = self.shell._nav_ids[self.shell._nav_index]
        if controller.experiment.image(image_id).processing_status not in ("analyzed", "needs_attention", "reviewed", "approved"):
            self.shell.message("Run this image first.")
            return
        controller.set_status(image_id, status)
        self._hide_banner()
        self.shell._autosave()
        self.shell._experiment_panel.refresh_table()
        self.shell._refresh_plan()
        self.update_status_line()
        self.shell.refresh_guidance()
        if not self.shell._footer._navigation[1].isEnabled():
            self.shell.message("Approved.")  # image navigation is locked while all analyses run
            return
        self.shell._show_note = "Approved."
        if not self._open_next_unchecked():
            self.shell._show_note = None
            self.shell.message("Approved. All images checked.")

    def _open_next_unchecked(self) -> bool:
        """Show the next image (after this one, wrapping round) that is not approved yet."""

        controller = self.shell.controller
        ids = self.shell._nav_ids
        for step in range(1, len(ids)):
            index = (self.shell._nav_index + step) % len(ids)
            if controller.experiment.image(ids[index]).processing_status not in ("approved", "reviewed"):
                self.shell._nav_index = index
                self.shell.show_current()
                return True
        return False


class ResultsPanel(QWidget):
    def __init__(self, shell: CellQuantWindow):
        super().__init__()
        self.shell = shell
        layout = QVBoxLayout(self)
        rows_label = QLabel("Result rows")
        rows_label.setToolTip("How many objects of one kind, among another.")
        layout.addWidget(rows_label)
        self.reports = QTableWidget(0, 2)
        self.reports.setHorizontalHeaderLabels(["Count", "Among"])
        self.reports.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.reports.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        layout.addWidget(self.reports)
        pick = QHBoxLayout()
        self.report_count = QComboBox()
        self.report_among = QComboBox()
        self.report_count.setToolTip("Which objects to count, for example OTX2+ or OTX2+ and VSX2-.")
        self.report_among.setToolTip("Out of which objects, for example all objects or Fluor+.")
        pick.addWidget(QLabel("Count"))
        pick.addWidget(self.report_count, 1)
        pick.addWidget(QLabel("among"))
        pick.addWidget(self.report_among, 1)
        layout.addLayout(pick)
        report_buttons = QHBoxLayout()
        add = QPushButton("Add result row")
        add.clicked.connect(self._add_report)
        remove = QPushButton("Remove result row")
        remove.clicked.connect(self._remove_report)
        report_buttons.addWidget(add)
        report_buttons.addWidget(remove)
        layout.addLayout(report_buttons)
        layout.addWidget(QLabel("This image"))
        self.phenotypes = QTableWidget(0, 3)
        self.phenotypes.setHorizontalHeaderLabels(["Kind of object", "Count", "Percent"])
        layout.addWidget(self.phenotypes)
        self.queue = QLabel("")
        self.queue.setWordWrap(True)
        layout.addWidget(self.queue)
        # Settings save automatically; loading them from an earlier export stays.
        settings = QHBoxLayout()
        load = QPushButton("Load settings…")
        load.setToolTip("Use the settings from a recipe.yaml file, for example from an earlier export.")
        load.clicked.connect(self._load_recipe)
        settings.addWidget(load)
        settings.addStretch(1)
        layout.addLayout(settings)
        # Summaries in the export: by group, and per biological unit (for example per retina). They are shown
        # in step 6's Export box (see ResultsSummary), since they decide which files an export writes.
        self.group_by = QComboBox()
        self.group_by.setToolTip("A column of step 1, for example Folder 1 (the condition). Export adds grouped_by_<column>.csv.")
        self.unit = QComboBox()
        self.unit.setToolTip(
            "The biological unit, for example the retina (by default the folder that holds the images). Export adds "
            "units_by_<column>.csv (each unit's images pooled) and, when grouped, grouped_by_<group>_equal_units.csv: "
            "the mean of the units' percents, so every retina counts once, with n units and SD."
        )

    def refresh(self) -> None:
        controller = self.shell.controller
        if controller is None:
            return
        names = controller.marker_names()
        self.reports.setRowCount(len(controller.recipe.reports))
        for row, report in enumerate(controller.recipe.reports):
            for column, expression in ((0, report.numerator), (1, report.denominator)):
                item = QTableWidgetItem(guide.readable_expression(expression, names))
                item.setData(Qt.UserRole, expression)
                self.reports.setItem(row, column, item)
        self._fill_report_choices(controller)
        self._fill_summary_options(controller)

    def _fill_report_choices(self, controller) -> None:
        """Each marker positive or negative, and pairs of two markers; 'all objects' for Among."""

        markers = controller.recipe.classifications
        shown = controller.marker_names()  # a marker follows its channel when the user renames it
        choices = []
        for item in markers:
            choices.append((f"{shown.get(item.id, item.name)}+", item.id))
            choices.append((f"{shown.get(item.id, item.name)}-", f"NOT {item.id}"))
        for first_index, first in enumerate(markers):
            for second in markers[first_index + 1 :]:
                for first_sign in ("+", "-"):
                    for second_sign in ("+", "-"):
                        expression = " AND ".join(
                            (item.id if sign == "+" else f"NOT {item.id}") for item, sign in ((first, first_sign), (second, second_sign))
                        )
                        choices.append((f"{shown.get(first.id, first.name)}{first_sign} and {shown.get(second.id, second.name)}{second_sign}", expression))
        for box, extra in ((self.report_count, []), (self.report_among, [("all objects", "all_objects")])):
            keep = box.currentData()
            box.blockSignals(True)
            box.clear()
            for text, value in [*extra, *choices]:
                box.addItem(text, value)
            box.setCurrentIndex(max(0, box.findData(keep)))
            box.blockSignals(False)

    def _fill_summary_options(self, controller) -> None:
        import pandas as pd

        from cellquant.storage import default_unit_column

        columns = list(controller.experiment.metadata_columns)
        default_unit = default_unit_column(pd.DataFrame(columns=columns))
        for box, first, keep in (
            (self.group_by, ("no grouping", None), self.group_by.currentData()),
            (self.unit, (f"automatic ({default_unit})" if default_unit else "automatic (none)", None), self.unit.currentData()),
        ):
            box.blockSignals(True)
            box.clear()
            box.addItem(*first)
            for column in columns:
                box.addItem(column, column)
            index = box.findData(keep)
            box.setCurrentIndex(index if index >= 0 else 0)
            box.blockSignals(False)
        summary = getattr(self.shell, "_results_summary", None)
        if summary is not None:
            summary.show_files()  # the files an export writes follow the choices

    def summary_options(self) -> dict:
        """``group_by`` and ``unit`` for exports, as chosen here (None: no grouping / the default unit)."""

        return {"group_by": self.group_by.currentData(), "unit": self.unit.currentData()}

    def write_reports(self) -> None:
        controller = self.shell.controller
        if controller is None:
            return
        data = controller.recipe.model_dump(mode="json")
        reports = []
        for row in range(self.reports.rowCount()):
            numerator = _expression_cell(self.reports.item(row, 0))
            denominator = _expression_cell(self.reports.item(row, 1))
            if numerator:
                reports.append({"numerator": numerator, "denominator": denominator or "all_objects"})
        data["reports"] = reports
        controller.set_recipe(data)

    def show_result(self, result) -> None:
        frame = self.shell.controller.named_class_counts(result)  # markers, and named mixes of them, under their names now
        self.phenotypes.setRowCount(len(frame))
        for row_index, row in enumerate(frame.itertuples(index=False)):
            kind = QTableWidgetItem(str(row.phenotype))
            if row.wording and row.wording != row.phenotype:
                kind.setToolTip(row.wording)  # a named mix: which markers it is positive and negative for
            self.phenotypes.setItem(row_index, 0, kind)
            self.phenotypes.setItem(row_index, 1, QTableWidgetItem(str(row.count)))
            self.phenotypes.setItem(row_index, 2, QTableWidgetItem(f"{row.percent_of_objects:.1f}"))

    def show_no_result(self) -> None:
        self.phenotypes.setRowCount(0)

    def show_queue(self, report) -> None:
        self.queue.setText(f"Last run, {len(report.jobs)} images: {run_outcome(report.completed, report.warnings, report.failed)}.")

    def _add_report(self) -> None:
        if self.report_count.currentData() is None:
            self.shell.message("Set up markers first (step 4): result rows count marker-positive objects.")
            return
        row = self.reports.rowCount()
        self.reports.insertRow(row)
        for column, box in ((0, self.report_count), (1, self.report_among)):
            item = QTableWidgetItem(box.currentText())
            item.setData(Qt.UserRole, box.currentData())
            self.reports.setItem(row, column, item)
        self.shell.message(f"Added {self.report_count.currentText()} among {self.report_among.currentText()}. It is in the results from the next run.")

    def _remove_report(self) -> None:
        row = self.reports.currentRow()
        if row < 0:
            self.shell.message("Click a result row first, then Remove result row.")
            return
        self.reports.removeRow(row)

    def _run_selected(self) -> None:
        ids = self.shell._experiment_panel.selected_ids()
        if not ids:
            self.shell.message("Select images in the list first (click, Ctrl-click or Shift-click), or use Run all images.")
            return
        self.shell.start_batch(ids)

    def _run_all(self) -> None:
        self.shell.start_batch(None)

    def _load_recipe(self) -> None:
        controller = self.shell.require_controller()
        if controller is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Load settings", str(controller.directory), "Settings (*.yaml *.yml *.json)")
        if not path:
            return
        try:
            controller.import_recipe(path)
        except Exception as exc:  # noqa: BLE001 - a wrong or damaged file must not close the window
            self.shell.show_error(f"These settings could not be loaded from {path}. {_error_text(exc)}")
            return
        self.shell._refresh_all()
        self.shell.message(f"Settings loaded from {path}.")

    def _filter_nav(self, mode: str) -> None:
        controller = self.shell.controller
        if controller is None:
            return
        included = [record for record in controller.experiment.images if record.include]
        if mode == "all":
            self.shell.set_nav_filter(None)
            return
        if mode == "failed":
            ids = [record.image_id for record in included if record.last_result == "Failure"]
            words = "failed images"
        else:
            ids = [
                record.image_id
                for record in included
                if record.processing_status == "needs_attention" and record.last_result != "Failure"
            ]
            words = "images that need a look"
        if not ids:
            self.shell.message(f"No {words} among the included images.")
            return
        self.shell.set_nav_filter(words, ids)


class AnalysisBar(QWidget):
    """Which analysis is shown, and adding, renaming and removing analyses.

    An analysis is one set of settings (for example the channel objects are found in) with its own
    results, edits and review state. Every analysis uses the experiment's images.
    """

    def __init__(self, shell: CellQuantWindow):
        super().__init__()
        self.shell = shell
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 2)
        top = QHBoxLayout()
        top.addWidget(QLabel("Analysis:"))
        self.choice = QComboBox()
        self.choice.setToolTip(
            "Each analysis has its own settings (for example which channel objects are found in) and its own "
            "results, for the same images. Choose one to see, change or run it."
        )
        self.choice.currentIndexChanged.connect(self._chosen)
        top.addWidget(self.choice, 1)
        # Also in the Analyses menu below; a button of its own so it can be found.
        self.plan_button = QPushButton("Plan…")
        self.plan_button.setToolTip(
            "Open the Plan: choose which images each analysis runs and which channel it finds objects in, "
            "for all images, a channel layout, a folder, or single images."
        )
        self.plan_button.clicked.connect(lambda: shell.show_plan())
        top.addWidget(self.plan_button)
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        for text, slot, tip in (
            (
                "Plan…",
                shell.show_plan,
                "Open the Plan: choose which images each analysis runs and which channel it finds objects in, "
                "for all images, a channel layout, a folder, or single images.",
            ),
            ("New analysis…", self._new, "A new analysis that starts with a copy of the current settings."),
            ("One per channel…", self._per_channel, "One analysis per channel: the current settings, finding objects in each channel."),
            ("Rename…", self._rename, "Rename the analysis shown."),
            ("Remove", self._remove, "Take the analysis shown off the list. Its saved results stay in the experiment folder."),
        ):
            action = menu.addAction(text)
            action.setToolTip(tip)
            action.triggered.connect(lambda _checked=False, slot=slot: slot())
            self.remove_button = action
            if text == "Plan…":
                self.plan_action = action
        menu_button = QToolButton()
        menu_button.setText("Analyses ▾")
        menu_button.setToolTip("Plan, add, rename or remove analyses.")
        menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu_button.setMenu(menu)
        top.addWidget(menu_button)
        layout.addLayout(top)
        self.refresh()

    def refresh(self) -> None:
        controller = self.shell.controller
        self.choice.blockSignals(True)
        self.choice.clear()
        if controller is not None:
            for item in controller.analyses():
                self.choice.addItem(item.name, item.recipe_id)
            self.choice.setCurrentIndex(max(self.choice.findData(controller.recipe.recipe_id), 0))
        self.choice.blockSignals(False)
        several = controller is not None and len(controller.analyses()) > 1
        self.remove_button.setEnabled(several)
        self.refresh_plan_button()
        summary = getattr(self.shell, "_results_summary", None)
        if summary is not None:
            summary.show_analysis_actions(several)
        setup = getattr(self.shell, "_marker_setup", None)
        if setup is not None:
            setup.refresh_overlap()  # step 4 lists the other analyses

    def refresh_plan_button(self) -> None:
        controller = self.shell.controller
        guide.gate(self.plan_button, controller is not None, "Open an experiment first (Start tab).")
        self.plan_action.setEnabled(controller is not None)

    def _chosen(self, _index: int) -> None:
        recipe_id = self.choice.currentData()
        if recipe_id:
            self.shell.switch_analysis(str(recipe_id))

    def _new(self) -> None:
        controller = self.shell.require_controller()
        if controller is None or self.shell.is_busy():
            return
        name, accepted = QInputDialog.getText(self, "New analysis", "Name:")
        if not accepted:
            return
        self.shell._panels_to_recipe()
        controller.add_analysis(name or "Analysis", activate=True)
        self.shell._refresh_all(keep_image=True)
        self.shell.message(
            f"New analysis '{controller.active_analysis().name}' (copy of the settings)."
        )
        self.shell.refresh_guidance()

    def _per_channel(self) -> None:
        controller = self.shell.require_controller()
        if controller is None or self.shell.is_busy():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("One analysis per channel")
        layout = QVBoxLayout(dialog)
        note = QLabel("Find objects in:")
        note.setToolTip(
            "Each ticked channel gets an analysis that finds objects in that channel, with the current "
            "settings otherwise (method, Z-stack mode, markers). A channel that already has one is not added again. "
            "Then click Run all analyses in step 6."
        )
        layout.addWidget(note)
        boxes = []
        for channel in controller.experiment.channels:
            box = QCheckBox(channel.channel_name)
            box.setChecked(True)
            box.setProperty("channel_index", channel.channel_index)
            boxes.append(box)
            layout.addWidget(box)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        self._channel_dialog = dialog  # for tests
        self._channel_boxes = boxes
        if dialog.exec() != QDialog.Accepted:
            return
        chosen = [int(box.property("channel_index")) for box in boxes if box.isChecked()]
        self.make_per_channel(chosen)

    def make_per_channel(self, channels: list[int]) -> None:
        controller = self.shell.controller
        if controller is None or not channels:
            return
        self.shell._panels_to_recipe()
        before = {item.recipe_id for item in controller.analyses()}
        ids = controller.analyses_for_channels(channels)
        added = [item.name for item in controller.analyses() if item.recipe_id not in before]
        self.refresh()
        self.shell.message(
            (f"Added {', '.join(added)}. " if added else "Every ticked channel already has an analysis. ")
            + f"{len(ids)} analyses cover these channels."
        )

    def _rename(self) -> None:
        controller = self.shell.require_controller()
        if controller is None:
            return
        item = controller.active_analysis()
        name, accepted = QInputDialog.getText(self, "Rename analysis", "Name:", text=item.name)
        if accepted and name.strip():
            controller.rename_analysis(item.recipe_id, name)
            self.refresh()

    def _remove(self) -> None:
        controller = self.shell.require_controller()
        if controller is None or self.shell.is_busy() or len(controller.analyses()) <= 1:
            return
        item = controller.active_analysis()
        answer = QMessageBox.question(
            self,
            "Remove analysis?",
            f"Remove '{item.name}'? Saved results stay in the experiment folder.",
        )
        if answer != QMessageBox.Yes:
            return
        controller.remove_analysis(item.recipe_id)
        self.shell._refresh_all(keep_image=True)
        self.shell.refresh_guidance()


class FooterScroll(QScrollArea):
    """The bottom bar scrolls sideways in a narrow window instead of cutting off buttons and text."""

    def __init__(self, footer: QWidget):
        super().__init__()
        self.setWidget(footer)
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        footer.installEventFilter(self)  # wrapped text or the log changes the height the bar needs

    def eventFilter(self, watched, event) -> bool:
        if watched is self.widget() and event.type() == QEvent.Type.LayoutRequest:
            QTimer.singleShot(0, self.fit_height)
        return False

    def _height(self) -> int:
        footer = self.widget()
        width = max(self.viewport().width(), footer.minimumSizeHint().width())
        layout = footer.layout()
        height = layout.heightForWidth(width) if layout.hasHeightForWidth() else footer.sizeHint().height()
        height = max(height, footer.minimumSizeHint().height())
        if footer.minimumSizeHint().width() > self.viewport().width():
            height += self.horizontalScrollBar().sizeHint().height()
        return height

    def fit_height(self) -> None:
        """Grow or shrink to the bar's height, plus the scroll bar when it shows."""

        height = self._height()
        if self.minimumHeight() != height:
            self.setMinimumHeight(height)
            self.updateGeometry()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.minimumHeight() != self._height():
            QTimer.singleShot(0, self.fit_height)

    def sizeHint(self):
        return QSize(self.widget().sizeHint().width(), self._height())

    def minimumSizeHint(self):
        return QSize(100, self._height())


class Footer(QWidget):
    def __init__(self, shell: CellQuantWindow):
        super().__init__()
        self.shell = shell
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        previous = QPushButton("◀ Previous image")
        next_image = QPushButton("Next image ▶")
        previous.setToolTip("Show the previous image in the experiment.")
        next_image.setToolTip("Show the next image in the experiment.")
        previous.clicked.connect(lambda: self._step(-1))
        next_image.clicked.connect(lambda: self._step(1))
        self._navigation = (previous, next_image)
        self._navigation_locked = False  # True while another analysis runs in the background (see set_navigation_enabled)
        self._position = (0, 0)  # (index, number of images) the buttons were last set for
        self.pause = QPushButton("Pause")
        self.resume = QPushButton("Resume")
        self.cancel = QPushButton("Cancel")
        self.pause.clicked.connect(self._pause)
        self.resume.clicked.connect(self._resume)
        self.cancel.clicked.connect(self._cancel)
        # Running starts in the step windows; this bar moves between images and follows a run.
        for button in (previous, next_image):
            row.addWidget(button)
        self.keep_awake = QCheckBox("Keep computer awake (recommended) ⓘ")
        self.keep_awake.setToolTip(
            "While a run is going, keep this computer and its screen on. Sleep pauses the run "
            "until someone wakes the computer, and on many laptops the screen turning off means sleep."
        )
        self.keep_awake.setChecked(keep_awake_preferred())
        self.keep_awake.setVisible(keep_awake.supported())
        self.keep_awake.toggled.connect(shell._keep_awake_toggled)
        self.all_channels = QCheckBox("Show all channels ⓘ")
        self.all_channels.setToolTip(
            "When a segmented image opens, show every channel. Off: only the segmented channel and "
            "the objects show; the other channels stay in the layer list, hidden. Applies the next "
            "time an image is shown."
        )
        self.all_channels.setChecked(show_all_channels_preferred())
        self.all_channels.toggled.connect(save_show_all_channels)
        self.cancel.setStyleSheet("QPushButton:enabled { color: #e05050; font-weight: bold; }")
        previous.setToolTip("Show the previous image in the experiment (Page Up).")
        next_image.setToolTip("Show the next image in the experiment (Page Down).")
        self._update_navigation_buttons()  # no experiment yet: nothing to step through
        from qtpy.QtGui import QKeySequence

        try:
            from qtpy.QtWidgets import QShortcut
        except ImportError:  # Qt 6 keeps it in QtGui
            from qtpy.QtGui import QShortcut
        window = shell.viewer.window._qt_window
        for key, button in ((QKeySequence("PgUp"), previous), (QKeySequence("PgDown"), next_image)):
            shortcut = QShortcut(key, window)
            shortcut.activated.connect(lambda button=button: button.click() if button.isEnabled() else None)
        # A, Delete and Ctrl+Z work while the CellQuant panel has focus, but not in a text or number box.
        dock = shell._dock
        for key, button in (
            ("A", shell._review_panel.approve_button),
            ("Ctrl+Z", shell._edit_panel.undo_button),
        ):
            shortcut = QShortcut(QKeySequence(key), dock)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(lambda button=button: self._panel_key(button))
        # Esc leaves click-to-delete in step 3.
        stop_delete = QShortcut(QKeySequence("Esc"), shell.viewer.window._qt_window)
        stop_delete.activated.connect(shell._edit_panel.leave_delete)
        stop_delete.activated.connect(shell._review_panel.leave_marking)
        self.failed_files: list[str] = []
        self.pause.setEnabled(False)
        self.resume.setEnabled(False)
        self.cancel.setEnabled(False)
        self.cancel.setToolTip("Stop the running analysis after the current step. Images already finished are kept.")
        self.pause.setToolTip("Pause a batch after the current step.")
        self.resume.setToolTip("Carry on with a paused batch.")
        self.position = QLabel("No image open.")
        self.units = QLabel("Units: pixels")
        self.progress = QProgressBar()
        self.progress.setMinimumWidth(80)
        self.time_left = QLabel("")
        self.time_left.setMinimumWidth(110)
        self.time_left.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._clock = None  # a TimeLeft while a run is going
        self._step_line: str | None = None  # the running step, shown with its time so far
        self._step_name: str | None = None
        self._step_since: float | None = None  # when a step of unknown length started
        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(1000)
        self._clock_timer.timeout.connect(self._show_time_left)
        self.status = QLabel("")
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(60)
        self.log.setMaximumHeight(160)
        self.log.setVisible(False)
        self.log_toggle = QPushButton("Log")
        self.log_toggle.setCheckable(True)
        self.log_toggle.setToolTip("Show or hide the full list of messages. The latest one is always shown beside the bar.")
        self.log_toggle.toggled.connect(self._show_log)
        # Long text wraps onto more lines in a narrow window instead of being cut off.
        for label in (self.position, self.units, self.status):
            label.setWordWrap(True)
        row.addWidget(self.position, 3)
        row.addWidget(self.units, 2)
        layout.addLayout(row)
        bar = QHBoxLayout()
        bar.addWidget(self.progress, 2)
        bar.addWidget(self.time_left)
        bar.addWidget(self.status, 3)
        for button in (self.pause, self.resume, self.cancel, self.log_toggle):
            bar.addWidget(button)
        bar.addWidget(self.all_channels)
        bar.addWidget(self.keep_awake)
        layout.addLayout(bar)
        layout.addWidget(self.log)

    def set_navigation_enabled(self, enabled: bool) -> None:
        self._navigation_locked = not enabled
        self._update_navigation_buttons()

    def _update_navigation_buttons(self) -> None:
        """Previous / Next image are off when there is no image before / after the one shown, and say why."""

        index, total = self._position
        previous, next_image = self._navigation
        none = "No included images (step 1)."
        guide.gate(previous, not self._navigation_locked and index > 0 and total > 0, none if total == 0 else "This is the first image.")
        guide.gate(next_image, not self._navigation_locked and index < total - 1, none if total == 0 else "This is the last image.")

    def set_position(self, index: int, total: int, filename: str, only: str | None = None) -> None:
        self._position = (index, total)
        self._update_navigation_buttons()
        if total == 0:
            self.position.setText("No included images (step 1).")
            return
        scope = f" ({only} only)" if only else ""
        self.position.setText(f"Image {index + 1} of {total}{scope}: {filename}")
        self.position.setToolTip(self.position.text())

    def set_units(self, unit: str, keep_detail: bool = False) -> None:
        """The units line; keep_detail keeps what follows it (for example 'Analyzed: …')."""

        separator = "   ·   "
        if keep_detail and separator in unit + self.units.text():
            current = self.units.text()
            if separator in current and separator not in unit:
                unit = unit + separator + current.split(separator, 1)[1]
        self.units.setText(f"Units: {unit}")
        self.units.setToolTip(self.units.text())

    def message(self, text: str) -> None:
        self._step_line = None  # the step line stops ticking once something else is said
        self.status.setText(text)
        self.status.setToolTip(text)
        self.log.append(text)
        from cellquant import errorlog

        try:
            errorlog.append_session_line(self.shell._experiment_directory(), text)
        except Exception:  # noqa: BLE001 - the session log is a convenience
            pass

    def _show_time_left(self) -> None:
        """Time left beside the progress bar, refreshed every second; how it is worked out is in its tooltip."""

        from cellquant.hardware import format_seconds

        if self._clock is None:
            self.time_left.setText("")
            self.time_left.setToolTip("")
            return
        left = self._clock.seconds_left()
        if left is None:
            text = "Estimating…"
        elif left < 1:
            text = "Finishing…"
        else:
            text = f"~{format_seconds(left)} left"
        self.time_left.setText(text)
        self.time_left.setToolTip(self._clock.detail())
        self._show_step_text()
        self._log_batch_notes()

    def _log_batch_notes(self) -> None:
        from cellquant.hardware import batch_notes

        for note in batch_notes():
            self.log.append(note)

    def _show_step_text(self) -> None:
        """The step line, with how long a step of unknown length (a whole 3D volume) has run so far."""

        import time

        from cellquant.progress import elapsed_text

        line = self._step_line
        if line is None:
            return
        since = self._step_since
        if since is not None and time.monotonic() - since >= 5:
            dots = "..." if line.endswith("...") else ""
            line = f"{line.removesuffix('...')}, {elapsed_text(time.monotonic() - since)} so far{dots}"
        self._step_text = line
        self.status.setText(line)

    def start_busy(self, batch: bool) -> None:
        from cellquant.progress import TimeLeft

        self._clock = TimeLeft()
        self._show_time_left()
        self._clock_timer.start()
        self.failed_files = []
        self._batch_index = 0
        self._batch_total = 0
        self._batch_name = ""
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        self.cancel.setEnabled(True)
        self.pause.setEnabled(batch)
        self.resume.setEnabled(False)

    def end_busy(self) -> None:
        self.progress.setRange(0, 1000)
        self.progress.setValue(1000 if self.progress.value() > 0 else 0)
        self.cancel.setEnabled(False)
        self.pause.setEnabled(False)
        self.resume.setEnabled(False)
        self._batch_total = 0
        self._clock_timer.stop()
        self._clock = None
        self._show_time_left()
        self._log_batch_notes()
        # A step line left over from the finished work would read as still running.
        if self.status.text() and self.status.text() == getattr(self, "_step_text", None):
            self.status.setText("")
        self._step_text = None
        self._step_line = None

    def show_step(self, text: str, fraction: float) -> None:
        """One step of the running analysis, e.g. 'Finding objects: slice 3 of 7'."""

        import time

        if fraction >= 0 or text != self._step_name:
            self._step_since = time.monotonic() if fraction < 0 else None
        self._step_name = text
        if self._clock is not None:
            self._clock.step(text, None if fraction < 0 else fraction)
            self._show_time_left()
        total = getattr(self, "_batch_total", 0)
        if total:
            done = (self._batch_index - 1 + max(fraction, 0.0)) / total
            self.progress.setRange(0, 1000)
            self.progress.setValue(int(round(1000 * done)))
            self._step_line = f"Image {self._batch_index} of {total} ({self._batch_name}): {text}"
            self._show_step_text()
            return
        if fraction < 0:
            self.progress.setRange(0, 0)  # busy: this step's length is unknown
        else:
            self.progress.setRange(0, 1000)
            self.progress.setValue(int(round(1000 * fraction)))
        self._step_line = text + "..."
        self._show_step_text()

    def update_progress(self, index: int, total: int, filename: str, status: str) -> None:
        from cellquant.progress import elapsed_text

        self._batch_index, self._batch_total, self._batch_name = index, total, filename
        self.progress.setRange(0, 1000)
        finished = status != "running"
        self.progress.setValue(int(round(1000 * (index if finished else index - 1) / max(total, 1))))
        if self._clock is not None:
            (self._clock.image_finished if finished else self._clock.image_started)(index, total)
            self._show_time_left()
        if finished:
            if status == "Failure":
                self.failed_files.append(filename)
            self._log_batch_notes()  # e.g. the 3D time split, before this image's line
            took = self._clock.last_image_seconds() if self._clock is not None else None
            timing = "" if took is None else f" in {elapsed_text(took)}"
            self.message(f"Image {index} of {total} ({filename}): {JOB_WORDS.get(status, status)}{timing}")
        else:
            self._step_line = None
            self.status.setText(f"Image {index} of {total} ({filename}): starting")

    def run_time_text(self) -> str:
        """' in 4 min 12 s' for the single image that just finished, or '' outside a run."""

        from cellquant.progress import elapsed_text

        if self._clock is None:
            return ""
        # Finishing an image restarts the clock for the next one, so the time of this one is the last finished.
        seconds = self._clock.last_image_seconds()
        seconds = self._clock.image_seconds() if seconds is None else seconds
        return " in under 1 s" if seconds < 1 else f" in {elapsed_text(seconds)}"  # not "in 0 s" for a quick image

    def _show_log(self, shown: bool) -> None:
        self.log.setVisible(shown)
        scroll = self.parentWidget().parentWidget() if self.parentWidget() is not None else None
        if isinstance(scroll, FooterScroll):
            scroll.fit_height()
        if shown:
            return
        # Give the image its height back: Qt keeps a docked window at its larger size otherwise.
        from qtpy.QtWidgets import QDockWidget, QMainWindow

        dock = self.parentWidget()
        while dock is not None and not isinstance(dock, QDockWidget):
            dock = dock.parentWidget()
        main = dock.parentWidget() if dock is not None else None
        if isinstance(main, QMainWindow) and not dock.isFloating():
            height = self.sizeHint().height() + dock.height() - self.height()  # plus the dock's own title bar
            dock.setMinimumHeight(0)  # napari fixed it at the height with the log open
            QTimer.singleShot(0, lambda: main.resizeDocks([dock], [height], Qt.Vertical))

    def _panel_key(self, button: QPushButton) -> None:
        from qtpy.QtWidgets import QAbstractSpinBox, QApplication, QLineEdit, QTextEdit

        if isinstance(QApplication.focusWidget(), (QLineEdit, QAbstractSpinBox, QTextEdit)):
            return
        if button.isEnabled() and button.isVisibleTo(self.shell._dock):
            button.click()

    def _step(self, delta: int) -> None:
        if not self.shell._nav_ids:
            self.message("No included images (step 1).")
            return
        target = self.shell._nav_index + delta
        if not 0 <= target < len(self.shell._nav_ids):
            self.message("This is the last image." if delta > 0 else "This is the first image.")
            return
        self.shell._nav_index = target
        self.shell.show_current()

    def _pause(self) -> None:
        self._set_paused(True)

    def _resume(self) -> None:
        self._set_paused(False)

    def _set_paused(self, paused: bool) -> None:
        worker = self.shell._batch
        if worker is None or worker.paused == paused:
            return
        worker.paused = paused
        self.pause.setEnabled(not paused)
        self.resume.setEnabled(paused)
        if self._clock is not None:
            self._clock.pause() if paused else self._clock.resume()

    def _cancel(self) -> None:
        worker = self.shell._batch or self.shell._job
        if worker is None:
            return
        worker.cancelled = True
        if self.shell._batch is not None:
            self.shell._batch.paused = False
        self.pause.setEnabled(False)
        self.resume.setEnabled(False)
        self.cancel.setEnabled(False)
        self.status.setText("Stopping after the current step...")


class FloatingHeader(QWidget):
    """Header of a panel popped out of the napari window: Minimize, Maximize, Restore size, Reset (dock back), Close.

    Drag it to move the panel; drop it on the napari window, double-click it or click Reset to dock it back.
    """

    def __init__(self, dock, closable: bool = True):
        super().__init__(dock)
        self.dock = dock
        self._before_maximize = None
        self._height_before_minimize: int | None = None
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 2, 4, 2)
        row.setSpacing(2)
        self.title = QLabel(dock.windowTitle())
        self.title.setStyleSheet("font-weight: bold;")
        row.addWidget(self.title, 1)
        self.buttons: dict[str, QPushButton] = {}
        for key, text, tip, slot in (
            ("minimize", "–", "Minimize", self.minimize),
            ("maximize", "□", "Maximize", self.maximize),
            ("restore", "❐", "Restore size", self.restore),
            ("reset", "⟲", "Reset", self.reset),
            ("close", "✕", "Close", dock.close),
        ):
            if key == "close" and not closable:
                continue
            button = QPushButton(text)
            button.setToolTip(tip)
            button.setFixedSize(26, 22)
            button.setFlat(True)
            button.clicked.connect(slot)
            row.addWidget(button)
            self.buttons[key] = button
        self._update_buttons()
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Drag to move. Double-click or click Reset to put the panel back in the napari window.")

    @property
    def minimized(self) -> bool:
        return self._height_before_minimize is not None

    @property
    def maximized(self) -> bool:
        return self._before_maximize is not None

    def minimize(self) -> None:
        """Fold the panel up to this header."""

        if self.minimized:
            return
        self._height_before_minimize = self.dock.height()
        self.dock.widget().hide()
        self.dock.resize(self.dock.width(), self.sizeHint().height())
        self._update_buttons()

    def maximize(self) -> None:
        """Fill the screen with the panel."""

        if self.maximized:
            return
        screen = self.dock.screen() if hasattr(self.dock, "screen") else None
        if screen is None:
            return
        self._unfold()
        self._before_maximize = self.dock.geometry()
        self.dock.setGeometry(screen.availableGeometry())
        self._update_buttons()

    def restore(self) -> None:
        """Undo Minimize or Maximize: back to the size the panel had before."""

        if self.minimized:
            self._unfold()
        elif self.maximized:
            self.dock.setGeometry(self._before_maximize)
            self._before_maximize = None
        self._update_buttons()

    def _unfold(self) -> None:
        if self.minimized:
            self.dock.widget().show()
            self.dock.resize(self.dock.width(), self._height_before_minimize)
            self._height_before_minimize = None

    def _update_buttons(self) -> None:
        changed = self.minimized or self.maximized
        self.buttons["minimize"].setEnabled(not self.minimized)
        self.buttons["maximize"].setEnabled(not self.maximized)
        self.buttons["restore"].setEnabled(changed)

    def reset(self) -> None:
        """Put the panel back where it was docked in the napari window."""

        self.forget_size()
        self.dock.setFloating(False)

    def forget_size(self) -> None:
        self._unfold()
        self._before_maximize = None
        self._update_buttons()


def floating_header(dock, closable: bool = True) -> FloatingHeader:
    """When a napari panel is popped out, give it a FloatingHeader in place of the plain system title bar."""

    header = FloatingHeader(dock, closable)
    header.hide()

    def apply() -> None:
        try:
            if not dock.isFloating():
                return
        except RuntimeError:
            return  # the panel was closed meanwhile
        from qtpy.QtWidgets import QApplication

        if QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            QTimer.singleShot(200, apply)  # still being dragged; changing the header now would drop it
            return
        if dock.titleBarWidget() is header:
            own_window(dock)  # Qt may have made it a napari tool window again (after a move, for one)
            return
        # napari swaps its own header in when the panel is shown; keep it from undoing this one.
        dock.blockSignals(True)
        try:
            # napari turns a popped-out panel's header sideways, down the left edge; keep it across the top.
            vertical = QDockWidget.DockWidgetFeature.DockWidgetVerticalTitleBar
            if dock.features() & vertical:
                dock.setFeatures(dock.features() & ~vertical)
            dock.setTitleBarWidget(header)
            header.show()
            own_window(dock)
            dock.show()
        finally:
            dock.blockSignals(False)

    def docked() -> None:
        header.forget_size()
        # napari picks the header direction for where the panel docks (across the top on the left or right).
        main = dock.parentWidget()
        orient = getattr(dock, "_set_title_orientation", None)
        if orient is not None and hasattr(main, "dockWidgetArea"):
            orient(main.dockWidgetArea(dock))
        if dock.titleBarWidget() is header:
            dock.setTitleBarWidget(None)
            header.hide()
            # napari puts its own docked header back when the panel is shown.
            restore = getattr(dock, "_on_visibility_changed", None)
            if restore is not None:
                restore(True)

    dock.topLevelChanged.connect(lambda floating: QTimer.singleShot(0, apply) if floating else docked())
    dock.visibilityChanged.connect(lambda visible: QTimer.singleShot(0, apply) if visible else None)
    header._window_watcher = WindowWatcher(lambda: QTimer.singleShot(0, apply), dock)
    dock.installEventFilter(header._window_watcher)
    return header


def keep_open(dock) -> None:
    """Keep a napari panel from being hidden by a stray click: no hide button, and closing a popped-out window docks it back.

    napari's Window menu can still hide and show it.
    """

    def hide_button() -> None:
        try:
            button = getattr(dock.titleBarWidget(), "hide_button", None)
        except RuntimeError:
            return  # the panel was deleted meanwhile
        if button is not None and not button.isHidden():
            button.hide()

    dock._keep_open = PanelGuard(dock, lambda: QTimer.singleShot(0, hide_button))
    dock.installEventFilter(dock._keep_open)
    hide_button()


class PanelGuard(QObject):
    """Turn a system close of the panel it watches into docking it back, and report when napari swaps the panel's header."""

    def __init__(self, dock, on_header):
        super().__init__(dock)
        self._dock = dock
        self._on_header = on_header

    def eventFilter(self, watched, event) -> bool:
        from qtpy.QtCore import QEvent

        # Only a close from the system (Alt+F4, the taskbar); napari's Window menu still hides it.
        if event.type() == QEvent.Close and event.spontaneous():
            event.ignore()
            if self._dock.isFloating():
                QTimer.singleShot(0, lambda: self._dock.setFloating(False))
            return True
        if event.type() in (QEvent.ChildAdded, QEvent.ChildPolished, QEvent.Show):
            self._on_header()
        return False


def own_window(dock) -> None:
    """Make a popped-out panel a window of its own, so it stays up when the napari window is minimized.

    Qt makes a popped-out panel a tool window owned by the napari window, and Windows hides owned windows
    whenever their owner is minimized. As its own window the panel also gets its own taskbar button.
    """

    kind = Qt.WindowType.WindowType_Mask
    flags = dock.windowFlags()
    geometry = None
    if flags & kind != Qt.WindowType.Window:
        geometry = dock.geometry()
        dock.setWindowFlags((flags & ~kind) | Qt.WindowType.Window)  # this hides it and makes a new native window
    dock.winId()  # make sure the native window exists
    handle = dock.windowHandle()
    if handle is not None and handle.transientParent() is not None:
        handle.setTransientParent(None)
        if sys.platform == "win32" and dock.isVisible():
            # Qt passes a new owner to Windows only when it next shows the window; drop it now.
            import ctypes

            ctypes.windll.user32.SetWindowLongPtrW(ctypes.c_void_p(int(dock.winId())), -8, None)  # GWLP_HWNDPARENT
    if geometry is not None:
        dock.setGeometry(geometry)
        dock.show()


class WindowWatcher(QObject):
    """Call a function when the widget it watches gets a new native window or is shown."""

    def __init__(self, on_change, parent=None):
        super().__init__(parent)
        self._on_change = on_change

    def eventFilter(self, watched, event) -> bool:
        from qtpy.QtCore import QEvent

        if event.type() in (QEvent.Type.WinIdChange, QEvent.Type.Show):
            self._on_change()
        return False


class CloseWatcher(QObject):
    """Call a function when the window it watches is about to close, while its widgets still exist.

    ``allow_close`` (optional) is asked first; when it says no, the window stays open.
    """

    def __init__(self, on_close, parent=None, allow_close=None):
        super().__init__(parent)
        self._on_close = on_close
        self._allow_close = allow_close

    def eventFilter(self, watched, event) -> bool:
        from qtpy.QtCore import QEvent

        if event.type() == QEvent.Close:
            if self._allow_close is not None and not self._allow_close():
                event.ignore()
                return True
            self._on_close()
        return False


class UnfinishedRunDialog(QDialog):
    """A run that stopped part-way: continue it, carry on with the finished images, or start it over."""

    def __init__(self, parent, name: str, done: int, total: int, cancelled: bool, folder: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("Unfinished run")
        self.choice: str | None = None
        why = (
            "it was cancelled"
            if cancelled
            else "CellQuant was closed, stopped unexpectedly or the computer restarted"
        )
        text = QLabel(
            f"The last run in <b>{html.escape(name)}</b> stopped after <b>{done} of {total}</b> images: {why}. "
            "Finished images are saved."
            + (f"<br><small>{html.escape(folder)}</small>" if folder else "")
        )
        self.setMinimumWidth(460)
        text.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(text)
        left = total - done
        buttons = [
            ("continue", f"Continue the run ({left} left)", "Run only the images that did not finish, starting after the last saved image."),
            ("analysis", "Continue with the analysis", "Keep the finished images and run nothing now. The rest can be run from step 2 later."),
            ("restart", f"Start over ({total} images)", "Run every image of this run again from the first."),
        ]
        for key, label, tip in buttons:
            button = QPushButton(label)
            button.setToolTip(tip)
            button.clicked.connect(lambda _checked=False, key=key: self._choose(key))
            layout.addWidget(button)
            if key == "continue":
                button.setDefault(True)
            if key == "restart":
                self.fresh = QCheckBox("Find objects again in finished images")
                self.fresh.setToolTip(
                    "Ticked: objects are found again in every image (slow).\n"
                    "Not ticked: finished images reuse their saved objects, so only the unfinished ones take long."
                )
                layout.addWidget(self.fresh)
        later = QPushButton("Not now")
        later.setToolTip("Decide later: CellQuant asks again the next time this experiment is opened.")
        later.clicked.connect(self.reject)
        layout.addWidget(later)

    def _choose(self, key: str) -> None:
        self.choice = key
        self.accept()


class WheelGuard(QObject):
    """Stop the mouse wheel from changing a dropdown or number box the user has not clicked.

    The wheel then scrolls the page under the pointer instead, so scrolling past a setting never changes it.
    """

    def eventFilter(self, watched, event) -> bool:
        from qtpy.QtCore import QEvent
        from qtpy.QtWidgets import QAbstractSpinBox

        if event.type() == QEvent.Wheel and isinstance(watched, (QComboBox, QAbstractSpinBox)) and not watched.hasFocus():
            event.ignore()  # passed on to the scroll area around it
            return True
        return False


class CallWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)
    # (step text, fraction 0-1 of this step, or -1 when its length is unknown)
    step = Signal(str, float)

    def __init__(self, fn, report: bool = False):
        super().__init__()
        self._fn = fn
        self._report = report
        self.cancelled = False

    def run(self) -> None:
        from cellquant import progress

        try:
            if self._report:
                with progress.reporting(
                    lambda text, fraction: self.step.emit(text, -1.0 if fraction is None else float(fraction)),
                    lambda: self.cancelled,
                ):
                    value = self._fn()
            else:
                value = self._fn()
            self.succeeded.emit(value)
        except Exception as exc:  # noqa: BLE001 - shown to the user, with the traceback in the CellQuant log
            self.failed.emit(_error_text(exc))


def _error_text(exc: BaseException) -> str:
    """A message for the red problem box. Unexpected errors name their type; the traceback goes to the CellQuant log."""

    from cellquant import errorlog

    errorlog.log_exception(exc)
    # These carry sentences written for the user; others (KeyError 'x', TypeError, ...) would read as noise.
    if isinstance(exc, OSError):
        return errorlog.os_error_text(exc)
    if isinstance(exc, (CellQuantError, ValueError, RuntimeError)) and not isinstance(exc, (KeyError, IndexError)):
        return str(exc.args[0] if exc.args else exc) or "The analysis failed."
    detail = str(exc) or "no details"
    return f"Unexpected error ({type(exc).__name__}: {detail}). {errorlog.LOG_POINTER}"


def _log_developer_error(exc: BaseException) -> None:
    """Kept for older callers; the traceback goes to the CellQuant log."""

    from cellquant import errorlog

    errorlog.log_exception(exc)


class _ProblemBridge(QObject):
    """Carries an unexpected error from any thread to the window's Problem box on the GUI thread."""

    raised = Signal(str)


class BatchWorker(QThread):
    progress = Signal(int, int, str, str)
    step = Signal(str, float)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        controller: AnalysisController,
        image_ids: list[str] | None,
        analyses: list[str] | None = None,
        *,
        work: list[tuple[str, list[str]]] | None = None,
        fresh: bool = False,
        continuing: bool = False,
    ):
        super().__init__()
        self.controller = controller
        self.image_ids = image_ids
        self.analyses = analyses
        self.work = work  # each analysis's images, when an unfinished run is continued or started over
        self.fresh = fresh
        self.continuing = continuing
        self.paused = False
        self.cancelled = False

    def run(self) -> None:
        def on_progress(index, total, filename, status):
            self.progress.emit(index, total, filename, status)

        def should_continue() -> bool:
            while self.paused and not self.cancelled:
                self.msleep(100)
            return not self.cancelled

        from cellquant import progress

        def stop_requested() -> bool:
            # Pausing waits here, between slices or steps, as well as between images.
            while self.paused and not self.cancelled:
                self.msleep(100)
            return self.cancelled

        try:
            with progress.reporting(
                lambda text, fraction: self.step.emit(text, -1.0 if fraction is None else float(fraction)),
                stop_requested,
            ):
                if self.work is not None:
                    report = self.controller.run_analyses(
                        work=self.work,
                        fresh=self.fresh,
                        continuing=self.continuing,
                        on_progress=on_progress,
                        should_continue=should_continue,
                    )
                elif self.analyses is not None:
                    report = self.controller.run_analyses(
                        self.analyses,
                        self.image_ids,
                        on_progress=on_progress,
                        should_continue=should_continue,
                    )
                else:
                    report = self.controller.run_images(
                        self.image_ids,
                        on_progress=on_progress,
                        should_continue=should_continue,
                    )
        except Exception as exc:  # noqa: BLE001 - the window must leave the running state whatever happened
            self.failed.emit(_error_text(exc))
            return
        self.finished_ok.emit(report)


def _is_positive_flag(value) -> bool:
    if isinstance(value, str):
        return value.strip().casefold() in {"true", "1", "positive"}
    if value is None:
        return False
    try:
        if isinstance(value, float) and np.isnan(value):
            return False
        return bool(value)
    except TypeError:
        return False


def _visible_crop(viewer) -> tuple[int, int, int, int] | None:
    if not viewer.layers:
        return None
    layer = viewer.layers[0]
    try:
        corners = np.asarray(layer.corner_pixels)
        y0 = int(np.floor(corners[0, -2]))
        x0 = int(np.floor(corners[0, -1]))
        y1 = int(np.ceil(corners[1, -2]))
        x1 = int(np.ceil(corners[1, -1]))
        return y0, y1, x0, x1
    except Exception:
        return None
