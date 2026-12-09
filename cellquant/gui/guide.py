"""Guidance for first-time users: the Start tab, numbered steps, hover help, quick marker setup.

The analysis panels in app.py stay as they are. Each is shown inside a step
page with a short "what to do here" box, a success check, and Back / Next
buttons. Next is disabled with a plain reason when the step is not finished.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qtpy.QtCore import Qt, QTimer, QUrl
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import (
    QAbstractSlider,
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from cellquant.errors import CellQuantError
from cellquant.quicksetup import (  # noqa: F401 - used by app.py
    DEFAULT_MIN_OVERLAP,
    DEFAULT_MIN_PERCENT,
    RULE_MEAN,
    RULE_HAND,
    RULE_OVERLAP,
    RULE_PERCENT,
    MarkerMerge,
    describe_rule,
    hand_classes,
    join_merges,
    marker_recipe,
    merge_marker_recipe,
    overlap_markers,
    starting_threshold,
    uses_hand,
    uses_overlap,
    uses_pixel_level,
)

# ---------------------------------------------------------------------------
# Words shown to the user


@dataclass(frozen=True)
class Step:
    number: int
    tab: str
    title: str
    todo: str
    success: str
    short: str = ""  # the one line shown; todo and success are its hover text

    @property
    def name(self) -> str:
        """The tab name without its number, e.g. "Find objects"."""
        return self.tab.split(" ", 1)[1]


STEPS = (
    Step(
        1,
        "1 Images",
        "Add your images",
        "On the <b>Start</b> tab, click <b>New experiment…</b> and choose two folders: the <b>image folder</b> (only read, never changed) "
        "and the <b>results folder</b> (where CellQuant saves its work; by default a new folder beside your images). "
        "That results folder is reloadable with <b>Open experiment…</b> on the Start tab — changes are saved automatically (no separate Save).<br>"
        "Every ND2 and TIFF in the image folder and its subfolders is listed. "
        "<b>Add folder…</b> and <b>Add images…</b> add more to the same experiment later.<br>"
        "Check the list: each image is shown with its folder path, slices, channels, pixel size and "
        "objective. Sample name and Folder columns identify the experimental condition.<br>"
        "When an image is open, the blue box shows its channel order, for example "
        "<i>Channel 1 = Green · Channel 2 = Red</i>. Channel names come from the file; "
        "do not rename them to label conditions.<br>"
        "Untick <i>Include</i> for any you do not want. <b>Add column…</b> adds a column of your own (for example Genotype) to the list.",
        "Every image you expect is listed once, with the right folder, and channel order is clear. "
        "Read the yellow notes above the list.",
        "Add images, then check the list.",
    ),
    Step(
        2,
        "2 Find objects",
        "Find the objects (nuclei or cells)",
        "Set <b>Default channel</b> to the nuclear channel (for example Channel 1 = Far Red). "
        "Images that need another channel: click <b>Different channel for some images…</b>, which opens the Plan.<br>"
        "<b>Method</b>: <i>Cellpose (AI model)</i>, which handles crowded or uneven nuclei well, "
        "or <i>Classical (fast, no GPU)</i>. Only the settings of the chosen method are shown.<br>"
        "If an included image is a Z-stack, <b>Z-stack mode</b> appears: "
        "<i>2D: one slice</i>, <i>2D: max projection</i>, <i>2D + stitching</i>, or <i>True 3D</i>. "
        "The blue box recommends one for this computer; every option stays available.<br>"
        "<b>Min size</b> in µm² drops debris. <b>Nucleus diameter</b> (default 6 µm; most nuclei are about 5–7 µm) "
        "appears only where it is used: with classic Cellpose, with Cellpose-SAM once <b>Resize to nucleus size</b> "
        "is ticked under <b>Advanced</b>, and in true 3D.<br>"
        "<b>Region of interest (optional)</b> can limit the search to part of each image.<br>"
        "The box at the top says whether an NVIDIA GPU was found and whether Cellpose will use it.<br>"
        "Click <b>Preview</b> to try the settings on the area you are looking at, then "
        "<b>Run this image</b>, or <b>Find objects in all images</b> once you are happy with the settings.",
        "Outlines sit on the nuclei, with few missed, merged, or split. If not, change the settings "
        "and run again. Zoom in to check. In 3D, move the slice slider under the image to check every slice.",
        "Pick the nuclear channel, <b>Preview</b>, then <b>Run this image</b>.",
    ),
    Step(
        3,
        "3 Fix outlines",
        "Fix the outlines",
        "Click <b>Delete objects</b>, then click each object to remove (debris, a bad outline); <b>Back</b> or Esc stops. "
        "<b>Select objects</b> picks several (Shift+click adds) to delete or restore together. "
        "To redraw outlines, select the <i>Objects</i> layer and paint or erase with napari's tools. Your drawing is recorded "
        "by itself when you move to another image or tab, run or export (<b>Record drawn edits</b> does it at once, and "
        "<i>Unrecorded drawing on this image</i> shows while some is waiting). <b>Delete circle</b> deletes the objects inside a circle you click or drag. <b>Add new objects</b> then <b>Circle</b>: click where an object is missing to add a round one (drag to set its size). <b>Undo</b> takes back the last edit, <b>Undo all</b> every edit on this image. "
        "The objects found in step 2 are kept; edits are saved as a list applied on top. "
        "Running step 2 again with new settings gives new objects, and these edits no longer apply to them.",
        "Each object is one nucleus: no debris, merges, or splits left. Skip this step if step 2 looked right.",
        "Pick a task: delete objects or add new ones.",
    ),
    Step(
        4,
        "4 Markers",
        "Choose the markers to count",
        "Tick the channels you want to count, then click <b>Set up markers</b>. CellQuant measures "
        "each marker's brightness inside every object and calls the object positive or negative. "
        "Choose how: by the object's <b>mean brightness</b>, or by the <b>percent of the object</b> whose "
        "pixels are at or above a pixel level (set the minimum percent here). "
        "It picks a starting cutoff (or pixel level); you check it in the next step.<br>"
        "With more than one analysis, <b>By overlap with another analysis</b> adds a marker for cells found as objects in two channels: "
        "an object is positive when at least the <b>Minimum overlap</b> of it lies inside an object the other analysis found, with no brightness cutoff.<br>"
        "Once markers exist there is no button: ticking or unticking a channel, or changing <b>Positive when</b> or "
        "<b>Min % of object</b>, applies by itself a moment later. Markers that stay keep their cutoffs, calls by hand and "
        "approvals; you are asked first only when something you made would be lost, and told exactly what. "
        "CellQuant never moves you to another step: click <b>Next</b> when you are ready.",
        "Every marker you want is listed. When it says <i>Markers measured</i>, Next opens step 5.",
        "Tick marker channels, then <b>Set up markers</b>.",
    ),
    Step(
        5,
        "5 Check",
        "Check the positive calls",
        "Objects glow <span style='color:#26bf59'><b>green</b></span> when positive and "
        "<span style='color:#d43fd4'><b>magenta</b></span> when negative (change the colors under the slider). "
        "Drag the <b>Cutoff</b> slider, or type a number beside it, to move the cutoff. <b>Applies to</b> says where it goes: "
        "<i>This image</i> (the default: the image gets its own cutoff, marked * in the Images table) or <i>All images</i> "
        "(this image's cutoff goes to the other images at once, asking first about approved ones, and every later change "
        "follows them until you choose <i>This image</i>). If you chose <b>Examples</b> in step 4, click <b>Mark +</b> or <b>Mark −</b> and click "
        "objects instead: the cutoff goes halfway between them. For the percent-of-object rule the slider is the minimum percent; change the "
        "pixel level below it and click <b>Apply pixel level</b>. For a marker called by overlap the slider is the minimum percent of the object inside the other "
        "analysis's objects, which are outlined in their own color (untick <b>Show … objects</b> to hide them). Click <b>Approve</b> (always at the bottom) when it looks right; it then opens the next image to check (key <b>A</b>). "
        "A cutoff change that clears approvals says so in a banner at the top, with <b>Undo</b>. "
        "Hover over a button to see what it does.",
        "The green objects are the ones you would call positive by eye.",
        "Drag <b>Cutoff</b> until green = positive, then <b>Approve</b>.",
    ),
    Step(
        6,
        "6 Results",
        "Run everything and save the results",
        "Click <b>Run all images</b> to apply the same settings to every image. "
        "Then, under <b>Export</b>, choose <b>Group by</b> and <b>Unit</b> if you want grouped tables (the list shows exactly "
        "which files will be written), click <b>Export results</b> and choose a folder: the results go into a new dated "
        "folder inside it (for example <i>2026-03-09_1405_Analysis_1</i>), so an earlier export is never overwritten. "
        "With several analyses in the list at the top, "
        "<b>Run all analyses</b> and <b>Export all analyses</b> do the same for each of them.",
        "The export folder has <i>objects.csv</i> (one row per object) and <i>image_summary.csv</i> "
        "(one row per image, with the percentages). Both open in a spreadsheet or R.",
        "<b>Run all images</b>, then <b>Export results</b>.",
    ),
)

# Hover help, in the spirit of CellQuant v1's help_text.py. Keys are
# (panel attribute on the window, widget attribute on the panel).
HELP = {
    ("_objects_panel", "channel"): "The channel whose signal marks every object, usually the nuclear stain. Labels show Channel N = the name from the file.",
    ("_objects_panel", "method"): "Cellpose (AI model): a trained model. Better for crowded or uneven nuclei; faster with an NVIDIA GPU.\nClassical: threshold and split touching objects. Fast, no GPU.",
    ("_objects_panel", "threshold_method"): "Automatic (Otsu) picks the brightness threshold automatically. Manual threshold uses the value below.",
    ("_objects_panel", "threshold"): "Brightness above which a pixel counts as part of an object (Manual threshold only), in the image's own units.",
    ("_objects_panel", "sigma"): "Smoothing before finding objects: the width of the blur in pixels (px). 1-2 helps with noisy images. 0 turns it off.",
    ("_objects_panel", "min_area"): "Remove found objects smaller than this (debris filter). Applied after segmentation. Its unit is the one under Size unit (in a 3D run, the object's largest cross-section). Defaults to 5 µm² when pixel size is known. 'none' keeps all sizes.",
    ("_objects_panel", "max_area"): "Remove found objects larger than this (clump filter). Applied after segmentation. Its unit is the one under Size unit. 'none' keeps all sizes.",
    ("_objects_panel", "area_unit"): "The unit of Min size and Max size: pixels (px²), or µm² (square micrometers; needs the pixel size). Choosing the other unit converts the two numbers with the pixel size of the image shown.",
    ("_objects_panel", "nucleus_diameter_um"): "Typical nucleus diameter in micrometers. Most nuclei are about 5–7 µm. Sizes the 3D smallest-object cutoff, and Cellpose's resizing (always with classic Cellpose; with Cellpose-SAM when Resize to nucleus size is on). This box is shown only when one of those applies.",
    ("_objects_panel", "watershed"): "Split touching objects. Try this if two nuclei come out as one.",
    ("_objects_panel", "cellpose_model"): "Which trained Cellpose model finds the objects. The first one listed is the usual choice. You can also type the path to a model you trained yourself.",
    ("_objects_panel", "diameter"): "Typical object width in pixels, the same in every image. Used to resize the image for classic models, for Cellpose-SAM when Resize is ticked, and to size the 3D smallest-object cutoff. 0 = use Nucleus diameter (µm) with each image's own pixel size.",
    ("_objects_panel", "resize_to_diameter"): "Off: Cellpose-SAM sees each image at its own size (fast, good for most nuclei). On: images are scaled so nuclei are about 30 px, from Nucleus diameter; slower for small nuclei. Ticking it shows Nucleus diameter (µm) in the main settings. Classic Cellpose always resizes.",
    ("_objects_panel", "flow"): "Checks that each object's outline matches the direction Cellpose predicted. Lower = stricter: drops oddly shaped or doubtful objects. Higher = keeps more. Try lowering it if odd, ragged objects appear. Not used in true 3D (Cellpose skips this check there).",
    ("_objects_panel", "cellprob"): "How sure Cellpose must be that a pixel is part of a cell. Higher = fewer, more confident objects: raise it (try 1 to 3) if dim empty areas or phantom patches get segmented. Lower = finds fainter objects: lower it (try -1 to -3) if real dim nuclei are missed. 0 is the default.",
    ("_objects_panel", "niter_3d"): "True 3D only. How many steps Cellpose takes to trace each object. More is slower but joins large or long objects better. 200 is Cellpose's default and was quick; 1000 is the Cellpose-SAM paper's setting and can take several times longer.",
    ("_objects_panel", "flow3d_smooth"): "True 3D only. Smooths Cellpose's 3D directions before objects are traced. Higher helps when objects break apart between slices. 0 turns it off; 2 is the Cellpose-SAM paper's setting.",
    ("_objects_panel", "min_voxels_3d"): "True 3D only. Objects smaller than this many voxels are removed. auto scales the Cellpose-SAM paper's cutoff to each image: about 7 % of a typical nucleus, from Nucleus diameter and the Z step.",
    ("_objects_panel", "tile_overlap_3d"): "True 3D only. Cellpose looks at the image in 256 px tiles; this is how much neighbouring tiles overlap. Lower = fewer tiles and faster on large images (a 2048 px wide image needs about a fifth fewer at 0.05), with a little more risk of seams where tiles meet. 0.1 is Cellpose's default.",
    ("_objects_panel", "min_size_px"): "Remove objects with fewer pixels than this, as Cellpose finds them. Higher = ignores more small specks. 15 is Cellpose's default; 0 keeps everything. Min size above (in µm² or pixels) also filters afterwards.",
    ("_objects_panel", "extra_channels"): "Cellpose-SAM only. Tick one or two more channels for Cellpose-SAM to read together with the source channel when it finds objects. A second stain of the same cells (nuclear or membrane) can sharpen outlines and help split touching cells. Caution: a marker you measure, used here, can tilt detection toward marker-positive cells and change % positive. Each image uses its channels of the same name; a channel an image lacks is skipped, with a warning. None ticked (the default): only the source channel is used.",
    ("_objects_panel", "augment"): "Cellpose reads the image several times (shifted and flipped) and averages the answers. Often gives cleaner, steadier outlines on noisy images, but takes several times longer. Off by default. Not used in true 3D.",
    ("_objects_panel", "engine_choice"): "The Cellpose installed here. Cellpose-SAM (4) is most accurate, best with a GPU; Classic Cellpose (3) is faster on the CPU. Only one is installed per environment; start CellQuant with the other to use it.",
    ("_review_panel", "display"): "Which marker to color by: green positive, magenta negative (colors can be changed).",
    ("_review_panel", "threshold_slider"): "The cutoff for this marker: objects at or past it are positive. Drag, or type a number. For the percent-of-object rule it is the minimum percent of each object's pixels that must pass the pixel level. For a marker called by overlap it is the minimum percent of the object (of its volume in 3D) that lies inside the other analysis's objects.",
    ("_review_panel", "show_other_objects"): "Shown while a marker called by overlap is displayed. Draws the objects of the other analysis on this image as outlines in their own color, so you can see what each object is compared with. Untick to hide them. They are only for looking: they cannot be edited here, and they are hidden again when you pick another marker or another step.",
    ("_marker_setup", "overlap_heading"): "Another way to call a marker positive, with no brightness cutoff: an object is positive when enough of it lies inside an object that another analysis found in the same image. Use it for cells that are found as objects in two channels. Shown only when the experiment has another analysis.",
    ("_marker_setup", "min_overlap"): "The least percent of an object (of its volume in 3D) that must lie inside an object of the other analysis for it to be positive. 50 % is the starting value. Changing it here changes it for the markers called by overlap; step 5 can change it per image.",
    ("_marker_setup", "reverse_overlap"): "Also give the other analysis a marker for its objects inside this analysis's objects, so the percentage can be read with either channel's objects as the whole. Applies to a marker you tick now; the other analysis is changed, you stay in this one.",
    ("_review_panel", "histogram"): "Every object's value in this image (log scale): green past the cutoff, magenta below. Drag the line, or click, to move the cutoff.",
    ("_review_panel", "auto_method"): "How the automatic cutoff is found, from this image's objects. Choosing one sets this image's cutoff now; Reset cutoff uses it again later. Hover each choice for what it does.",
    ("_review_panel", "auto_percent"): "Top N %: this percent of the brightest objects are called positive.",
    ("_review_panel", "scope"): "This image: a cutoff change applies to the image shown only. All images: this image's cutoff goes to the other images now (asking first when images are approved), and every later change follows to them until you choose This image.",
    ("_review_panel", "reset_cutoff"): "Back to the automatic cutoff (Auto method), found from this image's objects. Clears this image's approval if its percent positive changes.",
    ("_review_panel", "strip"): "Percent positive in each image at the cutoff it uses (* = its own cutoff), updated as you move the cutoff. Double-click an image to show it. Selected images: tick the images to count. Each marker is counted on its own; the export leaves out an object unmeasured for any marker, so with several markers its counts can be a little lower.",
    ("_review_panel", "strip_mode"): "All images: every included image. Selected images: only the ticked ones.",
    ("_review_panel", "min_percent"): "An object is positive when at least this percent of its pixels are at or above the pixel level.",
    ("_review_panel", "pixel_level"): "A pixel passes when its value is at or above this level (same units as the image). Click Apply pixel level to measure again.",
    ("_review_panel", "counts"): "Counts for this image at the current cutoff. Unmeasured objects are left out of all counts.",
    ("_objects_panel", "advanced_toggle"): "Show more settings: fill holes, smooth outlines, split touching objects and the Cellpose options.",
    ("_objects_panel", "fill_holes"): "Fill any hole inside an object, so every object is solid.",
    ("_objects_panel", "opening"): "Remove specks and thin bridges from each object: it is shrunk, then grown back, by this many pixels. 0 does nothing.",
    ("_objects_panel", "closing"): "Close small gaps in each object: it is grown, then shrunk back, by this many pixels. 0 does nothing.",
    ("_objects_panel", "watershed_distance"): "Smallest distance between two object centers, in pixels, for them to be split apart. Used when Watershed is on.",
    ("_objects_panel", "compactness"): "How round the pieces of a split object are kept: higher gives rounder pieces. 0 splits along the brightness alone.",
    ("_objects_panel", "crop_margin"): "How far around the positive area to also look for objects, in micrometers.",
    ("_review_panel", "advanced_toggle"): "Show the colors of positive and negative objects and whether they are filled or outlined.",
    ("_review_panel", "use_high"): "Also set an upper pixel level: pixels brighter than it do not count, for example saturated spots.",
    ("_measurements_panel", "meas_channel"): "The channel this measurement reads.",
    ("_measurements_panel", "region"): "Where to measure in each object: the whole object, a shrunk or grown copy of it, or a ring around it.",
    ("_measurements_panel", "distance"): "How far to shrink or grow the object, in pixels.",
    ("_measurements_panel", "inner"): "Where the ring starts, in pixels from the object's edge.",
    ("_measurements_panel", "outer"): "Where the ring ends, in pixels from the object's edge.",
    ("_measurements_panel", "background"): "Subtract a background level before measuring: one found for the whole image, or one found in a ring around each object.",
    ("_measurements_panel", "use_high"): "Also set an upper pixel level: pixels brighter than it do not count, for example saturated spots.",
    ("_measurements_panel", "class_name"): "The name of the new marker, for example OTX2.",
    ("_measurements_panel", "class_measurement"): "The measurement this marker is called from.",
    ("_measurements_panel", "class_threshold"): "The cutoff for the new marker, in the units of its measurement. Step 5 sets it with a slider.",
    ("_experiment_panel", "filter_box"): "Show only images whose file or sample name contains this text.",
    ("_experiment_panel", "table"): "Image: where the file is inside the folder you added (hover for the full path). Untick Include to leave an image out without deleting it. Sample names and Folder columns can be edited or pasted from a spreadsheet; results can be grouped by them.",
    ("_objects_panel", "z_stack"): (
        "2D: one slice — only that plane.\n"
        "2D: max projection — brightest value through all slices (nuclei at different depths can merge).\n"
        "2D + stitching — segment each slice, then join overlapping outlines into 3D objects.\n"
        "True 3D — segment the whole volume at once (slow; needs closely spaced slices).\n"
        "Times are estimates for this computer; ★ marks the recommendation."
    ),
    ("_experiment_panel", "show_type"): "Show only ND2 or only TIFF files in the list.",
    ("_experiment_panel", "pixel_z"): "Distance between slices of a Z-stack, in micrometers. Read from ND2 files; needed for 3D volumes.",
    ("_experiment_panel", "pixel_x"): "Pixel width in micrometers. Find it in the microscope software's image properties.",
    ("_experiment_panel", "pixel_y"): "Pixel height in micrometers. Usually the same as the width.",
}

BUTTON_HELP = {
    "Add images…": "Add image files (ND2 or TIFF) to the experiment. The files themselves are never changed.",
    "Add folder…": "Add the images in a folder you choose, including its subfolders. The files themselves are never changed.",
    "Add measurement": "Add the measurement chosen above, made in every object, to the Measurements table.",
    "Remove measurement": "Remove the measurement selected in the Measurements table, and the markers that use it.",
    "Add marker": "Add a marker with the name, measurement, cutoff and rule chosen above: every object is called positive or negative for it.",
    "Add result row": "Add the Count and Among choices above as a row of results.",
    "Remove result row": "Remove the row selected in the Result rows table.",
    "Preview": "Try the settings on the area you are looking at. Nothing is saved.",
    "Run": "Find objects in this image and measure them.",
    "Undo": "Undo the last edit. (Ctrl+Z)",
    "Undo all": "Remove every edit on this image, recorded or not, and go back to the objects found in step 2. Clears its approval. Cannot be undone.",
    "Delete objects": "Then click objects in the image to delete them. Undo brings the last one back. Back or Esc stops.",
    "Select objects": "Then click an object to select it (Shift+click adds more). Deleted objects can be selected where they were. Back or Esc stops.",
    "Delete selected": "Delete the selected objects that are still present. Undo brings them all back together.",
    "Restore selected": "Bring back the selected objects that were deleted. Undo takes them away again.",
    "Clear selection": "Unselect every object.",
    "Add new objects": "Show the buttons for drawing new objects.",
    "Draw new object": "Select the Objects layer with an unused number and napari's brush. Outline an object: when the outline closes, its inside is filled, it is recorded as a new object, and the next one gets a new number.",
    "Circle": "Click where an object is missing to add a round one there; drag to set its size. Each circle is recorded as a new object.",
    "Delete circle": "Click or drag a circle; every object entirely inside it is deleted. Undo brings them back.",
    "Back": "Return to the task choice.",
    "Draw area": "Outline objects to delete in the Delete area layer: click the corners, double-click to finish. Several areas are fine.",
    "Keep only": "Delete every object that does not touch the drawn area (use Draw area first); objects crossing its edge stay. Undo brings them all back.",
    "Delete in area": "Delete every object lying entirely inside the drawn area; objects crossing its edge stay. Undo brings them all back.",
    "Record drawn edits": "Save outlines you painted by hand in the Objects layer now. This also happens by itself when you move to another image or tab, run or export.",
    "Record all images": "Save what you painted on every image, including images you moved away from.",
    "Reset all images": "Remove every edit on every image and go back to the objects found in step 2. Clears their approvals. Cannot be undone.",
    "Approve": "Mark this image as checked and correct. Editing it later clears the approval. Opens the next unchecked image. (A)",
}


# ---------------------------------------------------------------------------
# Where the user is


@dataclass
class StepState:
    done: bool
    detail: str = ""
    blocker: str = ""  # why Next is disabled; empty when the user may continue
    hint: str = ""


def gate(button, ok: bool, reason: str) -> None:
    """Enable a button that can act now, or switch it off with the reason as its tooltip.

    The tooltip it had comes back when it can act again. Used for buttons whose state is known at
    once (an experiment is open, something is selected), so none is enabled only to do nothing.
    """

    normal = button.property("tooltip_when_enabled")
    if normal is None:
        normal = button.toolTip()
        button.setProperty("tooltip_when_enabled", normal)
    if button.isEnabled() != ok:
        button.setEnabled(ok)
    wanted = normal if ok else reason
    if button.toolTip() != wanted:
        button.setToolTip(wanted)


def step_states(window) -> list[StepState]:
    """Progress through the six steps, from state already in memory. No file access."""

    controller = window.controller
    if controller is None:
        first = StepState(False, "", "Try practice images, or New / Open experiment.")
        return [first] + [StepState(False, "", "Finish step 1 first.") for _ in STEPS[1:]]
    images = [record for record in controller.experiment.images if record.include]
    hint = ""
    if images and not all(record.pixel_size_x for record in images):
        hint = "Some images have no pixel size: sizes in pixels."
    states = [
        StepState(
            bool(images),
            f"{len(images)} image{'s' if len(images) != 1 else ''}" if images else "",
            "" if images else "Add at least one image.",
            hint,
        )
    ]
    results = [result for result in controller.last_results.values() if result is not None]
    analyzed_status = {"analyzed", "reviewed", "approved"}
    analyzed = [record for record in images if record.processing_status in analyzed_status]
    found = bool(results) or bool(analyzed)
    states.append(
        StepState(
            found,
            f"{len(analyzed) or len(results)} analyzed" if found else "",
            "" if found else "Run this image first.",
        )
    )
    markers = controller.recipe.classifications
    # Editing is optional: done once objects were edited or the user has moved on to markers.
    edited = any(controller.edits.get(record.image_id) for record in images)
    states.append(
        StepState(
            found and (edited or bool(markers)),
            "edited" if edited else "",
            "" if found else "Finish step 2 first.",
        )
    )
    shown = controller.marker_names()  # a marker follows its channel when the user renames it
    names = ", ".join(shown.get(item.id, item.name) for item in markers)
    states.append(StepState(bool(markers), names, "" if markers else "Set up at least one marker."))
    classified = any(all(item.id in result.objects.columns for item in markers) for result in results) if markers else False
    reviewed = [record for record in images if record.processing_status in {"reviewed", "approved"}]
    states.append(
        StepState(
            bool(reviewed),
            f"{len(reviewed)} checked" if reviewed else ("cutoffs set" if classified else ""),
            # Markers exist (step 4 shows its tick) but no result carries their columns yet: say what to do, not "step 4".
            "" if classified else ("Run this image again so its markers are measured." if markers else "Finish step 4 first."),
            "" if reviewed else "Approve images that look right.",
        )
    )
    exported = getattr(window, "_exported_to", None)
    states.append(StepState(bool(exported), f"saved to {Path(exported).name}" if exported else "", ""))
    return states


# ---------------------------------------------------------------------------
# Widgets


def add_range_tip(box, unit: str = "") -> None:
    """Append the spin box's own minimum and maximum to its hover text, so the two cannot disagree."""

    box.setProperty("range_unit", unit)  # apply_help re-adds the range after replacing the text
    shown = box.suffix() or (f" {unit}" if unit else "")
    low, high = f"{box.minimum():g}", f"{box.maximum():g}"
    line = f"Range: {low} to {high}{shown}"
    if box.specialValueText():
        line += f" ({low} = {box.specialValueText()})"
    tip = box.toolTip()
    box.setToolTip(f"{tip}\n{line}" if tip else line)


def _card(text: str, color: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.RichText)
    label.setStyleSheet(f"QLabel {{ background: {color}; border-radius: 6px; padding: 8px; }}")
    return label


_BLOCKER_STYLE = "QLabel { background: rgba(224, 138, 0, 0.18); border-radius: 4px; padding: 4px; font-weight: bold; }"


# Short names for the tab strip, so seven tabs fit the dock; hovering a tab gives the full name.
TAB_NAMES = {1: "Images", 2: "Find", 3: "Fix", 4: "Markers", 5: "Check", 6: "Results"}


def tab_text(step: Step, mark: str = "") -> str:
    """A tab's label: its number and short name, then ✓ (done) or → (next), e.g. "1 Images ✓"."""

    return f"{step.number} {TAB_NAMES.get(step.number, step.name)}{mark}"


def lock_note_text(blocked_after: int, blocker: str) -> str:
    """Why the later tabs are locked, e.g. "Steps 3-6 unlock after step 2: Run this image first."."""

    first, last = blocked_after + 1, len(STEPS)
    steps = f"Step {first}" if first == last else f"Steps {first}-{last}"
    verb = "unlocks" if first == last else "unlock"
    return f"{steps} {verb} after step {blocked_after}: {blocker}"


def _lock_note_label() -> QLabel:
    """The line under the tab strip that says why later tabs are locked (empty and hidden when none is)."""

    label = QLabel("")
    label.setWordWrap(True)
    label.setStyleSheet(_BLOCKER_STYLE)
    label.setVisible(False)
    return label


class StepPage(QWidget):
    """One numbered step: instructions, optional quick actions, the panel, and Back / Next."""

    def __init__(self, window, index: int, panel: QWidget, extra: QWidget | None = None, advanced: bool = False):
        super().__init__()
        self.window = window
        self.index = index
        step = STEPS[index]
        layout = QVBoxLayout(self)
        self.lock_note = _lock_note_label()
        layout.addWidget(self.lock_note)
        heading = QLabel(f"<b>{step.number}. {step.title}</b>")
        heading.setStyleSheet("font-size: 14px;")
        layout.addWidget(heading)
        # One line; the full instructions and the success check are its hover text.
        todo = _card(f"{step.short} ⓘ", "rgba(80, 120, 200, 0.18)")
        todo.setToolTip(f"<b>What to do</b><br>{step.todo}<br><br><b>Success check</b><br>{step.success}")
        self.todo_card = todo
        layout.addWidget(todo)
        if extra is not None:
            layout.addWidget(extra)
        self.panel_scroll = QScrollArea()
        self.panel_scroll.setWidgetResizable(True)
        self.panel_scroll.setFrameShape(QFrame.NoFrame)
        self.panel_scroll.setWidget(panel)
        self.panel_scroll.setMinimumWidth(0)
        panel.setMinimumWidth(0)
        from qtpy.QtWidgets import QSizePolicy
        expanding = getattr(getattr(QSizePolicy, "Policy", QSizePolicy), "Expanding")
        ignored = getattr(getattr(QSizePolicy, "Policy", QSizePolicy), "Ignored")
        self.panel_scroll.setSizePolicy(ignored, expanding)
        panel.setSizePolicy(ignored, expanding)
        if advanced:
            self.advanced_toggle = QCheckBox("Advanced")
            self.advanced_toggle.setToolTip("Show the settings of this step that most experiments do not need to change.")
            self.advanced_toggle.toggled.connect(self.panel_scroll.setVisible)
            self.panel_scroll.setVisible(False)
            layout.addWidget(self.advanced_toggle)
        layout.addWidget(self.panel_scroll, 1)
        if not advanced:
            layout.setStretchFactor(self.panel_scroll, 1)
        else:
            layout.addStretch(1)
        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("QLabel { background: rgba(217, 164, 0, 0.16); border-radius: 4px; padding: 4px; }")
        layout.addWidget(self.hint)
        bar = QHBoxLayout()
        self.back = QPushButton("← Back")
        self.back.setToolTip(f"Go back to step {index}: {STEPS[index - 1].name}." if index else "Go back to the Start tab.")
        self.back.clicked.connect(lambda: window.go_to_step(index - 1))
        self.blocker = QLabel("")
        self.blocker.setWordWrap(True)
        self.blocker.setStyleSheet(_BLOCKER_STYLE)
        self.next = QPushButton(f"Next: {STEPS[index + 1].name} →" if index + 1 < len(STEPS) else "Back to Start")
        self.next.setToolTip(f"Go to step {index + 2}: {STEPS[index + 1].name}." if index + 1 < len(STEPS) else "Go back to the Start tab.")
        self.next.clicked.connect(lambda: window.go_to_step(index + 1) if index + 1 < len(STEPS) else window.go_to_start())
        bar.addWidget(self.back)
        bar.addWidget(self.blocker, 1)
        bar.addWidget(self.next)
        layout.addLayout(bar)

    def set_lock_note(self, text: str) -> None:
        self.lock_note.setText(text)
        self.lock_note.setVisible(bool(text))

    def update_state(self, state: StepState) -> None:
        self.next.setEnabled(not state.blocker)
        self.blocker.setText(state.blocker)
        # Empty notes show no colored bar.
        self.blocker.setStyleSheet(_BLOCKER_STYLE if state.blocker else "")
        self.hint.setText(state.hint)
        self.hint.setVisible(bool(state.hint))


class StartPage(QScrollArea):
    """The Start tab. It scrolls when the window is too short for all of it, so it never sets how tall the CellQuant panel must be."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        body = QWidget()
        self.setWidget(body)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        layout = QVBoxLayout(body)
        self.lock_note = _lock_note_label()
        layout.addWidget(self.lock_note)
        title = QLabel("<h2>CellQuant</h2>")
        layout.addWidget(title)
        intro = _card("Work through the tabs left to right. ⓘ", "rgba(80, 120, 200, 0.18)")
        intro.setToolTip(
            "CellQuant finds nuclei (or cells) in fluorescence images and counts how many are "
            "positive for each marker, for one image or a whole experiment. "
            "Each tab says what to do; hover its blue line for details.<br>"
            "Add images in step 1, not by dragging them onto the image area: "
            "dragged images are not part of the experiment."
        )
        layout.addWidget(intro)
        self.buttons = QGroupBox("Start here")
        grid = QVBoxLayout(self.buttons)
        for text, tip, slot in (
            ("Try practice images", "Makes a small practice experiment with a known answer. The best first step.", window.start_practice),
            ("New experiment…", "Choose the folder with your images and a separate folder for the results.", window.new_experiment),
            ("Open experiment…", "Open a folder you used before. Your settings and results are kept.", window.open_experiment_dialog),
            ("Open a results folder in QuantAnalysis…", "Statistics and graphs of saved results (a results or export folder) in QuantAnalysis, "
             "without going through the steps.", window.analyze_results_folder),
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.setMinimumHeight(32)
            button.clicked.connect(slot)
            grid.addWidget(button)
        layout.addWidget(self.buttons)
        self.experiment = QLabel("")
        self.experiment.setWordWrap(True)
        layout.addWidget(self.experiment)
        steps = QGroupBox("Your progress")
        rows = QVBoxLayout(steps)
        self.rows: list[QLabel] = []
        for step in STEPS:
            label = QLabel("")
            label.setTextFormat(Qt.RichText)
            rows.addWidget(label)
            self.rows.append(label)
        layout.addWidget(steps)
        self.continue_button = QPushButton("Continue →")
        self.continue_button.setToolTip("Go to the next step you have not finished.")
        self.continue_button.setMinimumHeight(34)
        self.continue_button.clicked.connect(self._continue)
        layout.addWidget(self.continue_button)
        guide = QPushButton("Guide")
        guide.setToolTip("The full guide, with what to check at each step and fixes for common problems.")
        guide.clicked.connect(window.open_guide)
        layout.addWidget(guide)
        # Tools that have no step of their own, each with one home here (they are also in menus and docks).
        self.more_tools = QGroupBox("More tools")
        tools = QGridLayout(self.more_tools)
        self.tool_buttons: dict[str, QPushButton] = {}
        for position, (text, tip, action) in enumerate(
            (
                ("Plan…", "Choose which images each analysis runs and which channel it finds objects in. Needs an open experiment.", "show_plan"),
                ("Measure…", "Draw lines or shapes on the image to get length, area and volume, and export them to a CSV. Needs an open experiment.", "show_measure"),
                ("Output glossary…", "What every column of the exported files means.", "open_output_glossary"),
                ("Keyboard shortcuts…", "The keys that work in CellQuant.", "show_shortcuts"),
            )
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(lambda _checked=False, action=action: getattr(window, action)())
            tools.addWidget(button, position // 2, position % 2)
            self.tool_buttons[text] = button
        layout.addWidget(self.more_tools)
        layout.addStretch(1)
        self._next_index = 0

    def set_lock_note(self, text: str) -> None:
        self.lock_note.setText(text)
        self.lock_note.setVisible(bool(text))

    def update_state(self, states: list[StepState]) -> None:
        controller = self.window.controller
        if controller is None:
            self.experiment.setText("No experiment open.")
        else:
            images = controller.experiment.input_directory or "not set yet"
            self.experiment.setText(f"Experiment: <b>{controller.experiment.experiment_name}</b>")
            self.experiment.setToolTip(f"Images: {images}\nResults: {controller.directory}")
        self._next_index = next((index for index, state in enumerate(states) if not state.done), len(STEPS) - 1)
        for index, (step, state) in enumerate(zip(STEPS, states)):
            mark = "✓" if state.done else ("→" if index == self._next_index else "•")
            color = "#2fbf5a" if state.done else ("#5a8dee" if index == self._next_index else "#888")
            detail = f" <span style='color:#999'>({state.detail})</span>" if state.detail else ""
            self.rows[index].setText(f"<span style='color:{color}'><b>{mark}</b></span> {step.number}. {step.title}{detail}")
        target = STEPS[self._next_index]
        self.continue_button.setText(f"Continue: {target.number}. {target.title} →")
        self.continue_button.setEnabled(controller is not None)
        for name in ("Plan…", "Measure…"):
            self.tool_buttons[name].setEnabled(controller is not None)

    def _continue(self) -> None:
        self.window.go_to_step(self._next_index)


class MarkerSetup(QGroupBox):
    """Step 4: one measurement, one positive/negative call and one result per marker channel."""

    def __init__(self, window):
        super().__init__("Quick setup")
        self.window = window
        self.layout_ = QVBoxLayout(self)
        self.note = QLabel("Open an experiment first.")
        self.note.setWordWrap(True)
        self.layout_.addWidget(self.note)
        self.boxes_holder = QVBoxLayout()
        self.layout_.addLayout(self.boxes_holder)
        self.boxes: list[QCheckBox] = []
        rule_form = QFormLayout()
        self.rule = QComboBox()
        self.rule.addItem("mean brightness > cutoff", RULE_MEAN)
        self.rule.addItem("enough pixels bright", RULE_PERCENT)
        self.rule.setToolTip(
            "Mean brightness: one number per object, compared with a cutoff.\n"
            "Percent of the object: each pixel is compared with a pixel level; the object is positive when at least\n"
            "the minimum percent of its pixels are at or above that level. Useful when staining is patchy or\n"
            "only part of a nucleus is labeled. Both numbers can be changed later in step 5."
        )
        self.min_percent = QDoubleSpinBox()
        self.min_percent.setRange(0.0, 100.0)
        self.min_percent.setDecimals(1)
        self.min_percent.setSingleStep(5.0)
        self.min_percent.setSuffix(" %")
        self.min_percent.setValue(DEFAULT_MIN_PERCENT)
        self.min_percent.setToolTip("Minimum percent of an object's pixels that must be at or above the pixel level.")
        add_range_tip(self.min_percent)
        rule_form.addRow("Positive when", self.rule)
        rule_form.addRow("Min % of object", self.min_percent)
        self.rule.currentIndexChanged.connect(lambda _index: self._rule_changed())
        self.layout_.addLayout(rule_form)
        self._rule_changed()
        # Markers called by overlap with another analysis's objects: shown only when there is another analysis.
        self.overlap_section = QWidget()
        overlap_layout = QVBoxLayout(self.overlap_section)
        overlap_layout.setContentsMargins(0, 4, 0, 0)
        self.overlap_heading = QLabel("By overlap with another analysis")
        overlap_layout.addWidget(self.overlap_heading)
        self.overlap_holder = QVBoxLayout()
        overlap_layout.addLayout(self.overlap_holder)
        self.overlap_boxes: list[QCheckBox] = []
        overlap_form = QFormLayout()
        self.min_overlap = QDoubleSpinBox()
        self.min_overlap.setRange(0.0, 100.0)
        self.min_overlap.setDecimals(1)
        self.min_overlap.setSingleStep(5.0)
        self.min_overlap.setSuffix(" %")
        self.min_overlap.setValue(DEFAULT_MIN_OVERLAP)
        self.min_overlap.setToolTip("Minimum percent of an object that must lie inside an object of the other analysis.")
        add_range_tip(self.min_overlap)
        overlap_form.addRow("Minimum overlap", self.min_overlap)
        overlap_layout.addLayout(overlap_form)
        self.reverse_overlap = QCheckBox("Also add the reverse marker to that analysis")
        self.reverse_overlap.setToolTip(
            "The other analysis also gets a marker for its objects inside this analysis's objects, "
            "so the percentage can be read with either channel's objects as the whole."
        )
        overlap_layout.addWidget(self.reverse_overlap)
        self.overlap_section.setVisible(False)
        self.layout_.addWidget(self.overlap_section)
        self.button = QPushButton("Set up markers")
        self.button.setMinimumHeight(32)
        self.button.setToolTip("Measure each ticked channel inside every object, and count positives.")
        self.button.clicked.connect(self._apply)
        self.layout_.addWidget(self.button)
        # Once markers exist, ticking a channel or changing the rule applies by itself, a moment after the last change.
        self.auto_note = QLabel("Changes apply by themselves a moment after you make them.")
        self.auto_note.setWordWrap(True)
        self.auto_note.setVisible(False)
        self.layout_.addWidget(self.auto_note)
        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.setInterval(700)
        self._auto_timer.timeout.connect(self._auto_apply)
        self._rule_dirty = False  # the user picked another rule: kept markers that use a different one are rebuilt
        self._min_dirty = False  # the user typed another minimum percent: percent markers get it
        self._overlap_dirty = False  # an overlap box was ticked or unticked
        self._held: dict | None = None  # a channel change waiting while an overlap change is applied (see _hold_channel_change)
        self._restoring = False
        self._min_overlap_dirty = False  # the user typed another minimum overlap: overlap markers get it
        self.rule.activated.connect(lambda _index: self._changed(rule=True))
        self.min_percent.valueChanged.connect(lambda _value: self._changed(minimum=True))
        self.min_overlap.valueChanged.connect(lambda _value: self._overlap_changed(minimum=True))
        self.current = QLabel("")
        self.current.setWordWrap(True)
        self.layout_.addWidget(self.current)
        # Per marker: set the cutoff in step 5 with the slider, or by clicking example objects.
        self.modes = QWidget()
        self.modes_form = QFormLayout(self.modes)
        self.modes_form.setContentsMargins(0, 0, 0, 0)
        self.modes_title = QLabel("Set cutoff by ⓘ")
        self.modes_title.setToolTip(
            "Slider: drag the cutoff in step 5 (or pick an automatic method).\n"
            "Examples: in step 5 click a few objects you call positive and a few you call negative;\n"
            "the cutoff goes halfway between them. Change this any time: Back from step 5."
        )
        self.modes_form.addRow(self.modes_title)
        self.mode_boxes: list[QComboBox] = []
        self.modes.setVisible(False)
        self.layout_.addWidget(self.modes)

    def refresh(self) -> None:
        hand = getattr(self.window, "_hand_class_setup", None)
        if hand is not None:
            hand.refresh()  # the box under this one lists the classes set by hand
        self._auto_timer.stop()
        self._rule_dirty = self._min_dirty = self._overlap_dirty = self._min_overlap_dirty = False
        for box in self.boxes:
            box.setParent(None)
        self.boxes = []
        self._show_modes()
        controller = self.window.controller
        self.button.setEnabled(controller is not None)
        has_markers = self._has_channel_markers()
        self.button.setVisible(not has_markers)
        self.auto_note.setVisible(has_markers)
        self._show_overlap()
        if controller is None:
            return
        segmentation = controller.recipe.object_set.segmentation_channel
        existing = {item.channel for item in controller.recipe.measurements if item.statistic not in (RULE_OVERLAP, RULE_HAND)}
        for channel in controller.experiment.channels:
            if channel.channel_index == segmentation:
                continue
            box = QCheckBox(channel.channel_name)
            box.setToolTip("Count objects positive for this channel as a marker. Untick it to leave it out.")
            box.setProperty("channel_index", channel.channel_index)
            box.setChecked(channel.channel_index in existing or not existing)
            box.toggled.connect(lambda _on: self._changed())
            self.boxes.append(box)
            self.boxes_holder.addWidget(box)
        segment_name = next((c.channel_name for c in controller.experiment.channels if c.channel_index == segmentation), "")
        self.note.setText(
            f"Objects: <b>{segment_name}</b>. Markers to count:"
            if self.boxes
            else "Only one channel: no marker to count."
        )
        markers = controller.recipe.classifications
        shown = controller.marker_names()  # a marker follows its channel when the user renames it
        self.current.setText(
            "Markers: " + "; ".join(f"{shown.get(item.id, item.name)} ({describe_rule(controller.recipe, item)})" for item in markers)
            if markers
            else ""
        )
        if markers:
            percent = [item for item in markers if uses_pixel_level(controller.recipe, item)]
            self.rule.blockSignals(True)
            self.min_percent.blockSignals(True)
            self.rule.setCurrentIndex(self.rule.findData(RULE_PERCENT if percent else RULE_MEAN))
            if percent:
                self.min_percent.setValue(float(percent[0].threshold))
            self.rule.blockSignals(False)
            self.min_percent.blockSignals(False)
            self._rule_changed()
        self._restore_channel_change()

    def _has_channel_markers(self) -> bool:
        """True when some marker is called by a channel's brightness (not only by overlap with another analysis, or set by hand)."""

        controller = self.window.controller
        return controller is not None and any(
            not uses_overlap(controller.recipe, item) and not uses_hand(controller.recipe, item) for item in controller.recipe.classifications
        )

    def refresh_overlap(self) -> None:
        """The analyses changed (added, renamed, removed): the overlap section lists them as they are now."""

        self._show_overlap()

    def _show_overlap(self) -> None:
        """One tick box per other analysis (shown only when there is one), ticked when this analysis has the marker."""

        for box in self.overlap_boxes:
            self.overlap_holder.removeWidget(box)
            box.setParent(None)
            box.deleteLater()
        self.overlap_boxes = []
        controller = self.window.controller
        choices = controller.overlap_choices() if controller is not None else []
        self.overlap_section.setVisible(bool(choices))
        for choice in choices:
            box = QCheckBox(f'{choice["channel_name"]} objects (analysis "{choice["name"]}"{", removed" if choice["removed"] else ""})')
            box.setToolTip(
                "That analysis was removed, so this marker is blank in every image. Untick to take the marker away."
                if choice["removed"]
                else "Positive when at least the minimum overlap of an object lies inside an object that analysis found in the same image. "
                "No brightness cutoff is used."
            )
            box.setProperty("analysis_id", choice["id"])
            box.setChecked(bool(choice["marker"]))
            box.toggled.connect(lambda _on: self._overlap_changed())
            self.overlap_boxes.append(box)
            self.overlap_holder.addWidget(box)
        if controller is not None:
            made = [item for item in controller.recipe.classifications if uses_overlap(controller.recipe, item)]
            if made:
                self.min_overlap.blockSignals(True)
                self.min_overlap.setValue(float(made[0].threshold))
                self.min_overlap.blockSignals(False)

    def _show_modes(self) -> None:
        """One "Set cutoff by" choice per marker."""

        while self.modes_form.rowCount() > 1:
            self.modes_form.removeRow(1)
        self.mode_boxes = []
        controller = self.window.controller
        # A class set by hand has no cutoff, so no way to set one.
        markers = [item for item in controller.recipe.classifications if not uses_hand(controller.recipe, item)] if controller is not None else []
        for item in markers:
            box = QComboBox()
            box.addItem("Slider", "slider")
            box.addItem("Examples", "examples")
            box.setItemData(0, "Drag the cutoff in step 5.", Qt.ToolTipRole)
            box.setItemData(1, "Click positive and negative objects in step 5; the cutoff goes between them.", Qt.ToolTipRole)
            box.setToolTip("How this marker's cutoff is set in step 5: with a slider, or from examples you click.")
            box.setCurrentIndex(max(0, box.findData(item.cutoff_by)))
            box.setProperty("classification_id", item.id)
            box.activated.connect(lambda _index, box=box: self._mode_chosen(box))
            self.modes_form.addRow(controller.marker_names().get(item.id, item.name), box)
            self.mode_boxes.append(box)
        self.modes.setVisible(bool(markers))

    def _mode_chosen(self, box: QComboBox) -> None:
        controller = self.window.controller
        if controller is None:
            return
        classification_id, mode = str(box.property("classification_id")), str(box.currentData())
        if not any(item.id == classification_id and item.cutoff_by != mode for item in controller.recipe.classifications):
            return
        controller.set_cutoff_by(classification_id, mode)
        controller.save()
        self.window.cutoff_mode_changed()

    def _rule_changed(self) -> None:
        self.min_percent.setEnabled(self.rule.currentData() == RULE_PERCENT)

    def _apply(self) -> None:
        controller = self.window.require_controller()
        if controller is None:
            return
        chosen = [(int(box.property("channel_index")), box.text()) for box in self.boxes if box.isChecked()]
        if not chosen:
            self.window.message("Tick at least one marker channel.")
            return
        if self._has_channel_markers():
            self._auto_apply()  # markers exist: the same merge that runs by itself (a button press is not needed)
            return
        # Only markers called by overlap exist (or none): the first setup adds the channels' markers beside them.
        self.window.apply_marker_setup(chosen, rule=str(self.rule.currentData()), min_percent=self.min_percent.value())

    def _changed(self, rule: bool = False, minimum: bool = False) -> None:
        """A tick, the rule or the minimum percent changed: with markers already set up, apply it after a short pause."""

        if not self._has_channel_markers():
            return
        self._rule_dirty = self._rule_dirty or rule
        self._min_dirty = self._min_dirty or minimum
        if self._held is not None and not self._restoring:
            self._hold_channel_change()  # the user changed it again while it waits
        self._auto_timer.start()

    def flush(self) -> None:
        """Apply a change waiting for its pause now (the user is leaving this step)."""

        if self._auto_timer.isActive():
            self._auto_timer.stop()
            self._auto_apply()

    def _auto_apply(self) -> None:
        """Make the markers match the ticked channels, keeping what the user made for markers that stay."""

        window, controller = self.window, self.window.controller
        if controller is None or not (self._has_channel_markers() or self._overlap_dirty or self._min_overlap_dirty):
            return
        if window.is_busy():
            self._auto_timer.start()  # after the current analysis
            return
        if self._overlap_dirty or self._min_overlap_dirty:
            self._apply_overlap()
            return
        if not self._has_channel_markers():
            return
        self._held = None  # applied now
        chosen = [(int(box.property("channel_index")), box.text()) for box in self.boxes if box.isChecked()]
        if not chosen:
            window.message("Tick at least one marker channel: unticking every channel would remove all the markers.")
            self.refresh()  # the boxes go back to the markers that exist
            return
        rule_changed, min_changed = self._rule_dirty, self._min_dirty
        self._rule_dirty = self._min_dirty = False
        window._panels_to_recipe()
        rule, minimum = str(self.rule.currentData()), self.min_percent.value()
        shown = {int(box.property("channel_index")) for box in self.boxes}
        try:
            plan = merge_marker_recipe(
                controller.recipe.model_dump(mode="json"), chosen, shown, rule, minimum, reset_rule=rule_changed
            )
        except ValueError as exc:
            window.show_error(str(exc))
            return
        percent_names = [item.name for item in controller.recipe.classifications if uses_pixel_level(controller.recipe, item)]
        min_changed = min_changed and rule == RULE_PERCENT and bool(percent_names)
        if not plan.changes and not min_changed:
            return
        approved = [record.image_id for record in controller.experiment.images if record.processing_status in ("approved", "reviewed")]
        clear = bool(approved) and bool(plan.removed or plan.reset)
        lines = self.loss_lines(plan, len(approved) if clear else 0)
        if lines:
            answer = QMessageBox.question(
                self,
                "Change the markers?",
                "\n".join([*lines, "", "Continue?"]),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                self.refresh()  # the boxes go back to the markers that exist
                return
        window.apply_marker_merge(plan, clear_approvals=clear, min_percent=minimum if min_changed else None)

    def _overlap_changed(self, minimum: bool = False) -> None:
        """An overlap box or the minimum overlap changed: apply it after the same short pause as a channel tick."""

        controller = self.window.controller
        if controller is None or not self.overlap_boxes:
            return
        self._overlap_dirty = self._overlap_dirty or not minimum
        self._min_overlap_dirty = self._min_overlap_dirty or minimum
        self._auto_timer.start()

    def _apply_overlap(self) -> None:
        """Make the markers called by overlap match the ticked boxes, keeping what the user made for markers
        that stay; a changed minimum overlap goes to the overlap markers that stay. A channel tick or rule
        change still waiting for its pause is applied after this."""

        window, controller = self.window, self.window.controller
        minimum = self.min_overlap.value()
        min_changed = self._min_overlap_dirty
        self._overlap_dirty = self._min_overlap_dirty = False
        window._panels_to_recipe()
        choices = {choice["id"]: choice for choice in controller.overlap_choices()}
        todo = [
            (box, choices[str(box.property("analysis_id"))])
            for box in self.overlap_boxes
            if str(box.property("analysis_id")) in choices and box.isChecked() != bool(choices[str(box.property("analysis_id"))]["marker"])
        ]
        self._hold_channel_change()
        if not todo:
            if min_changed and any(uses_overlap(controller.recipe, item) for item in controller.recipe.classifications):
                window.apply_marker_merge(MarkerMerge(data=controller.recipe.model_dump(mode="json")), min_overlap=minimum)
            return
        plan, wanted = None, []
        try:
            for box, choice in todo:  # every box that changed, as one change
                step = controller.overlap_marker_plan(choice["id"], box.isChecked(), minimum, None if plan is None else plan.data)
                if box.isChecked() and step.added:
                    wanted.append(choice)
                plan = step if plan is None else join_merges(plan, step)
        except CellQuantError as exc:
            window.show_error(str(exc))
            self.refresh()
            return
        approved = [record.image_id for record in controller.experiment.images if record.processing_status in ("approved", "reviewed")]
        clear = bool(approved) and bool(plan.removed or plan.reset)
        lines = self.loss_lines(plan, len(approved) if clear else 0)
        if lines:
            answer = QMessageBox.question(
                self,
                "Change the markers?",
                "\n".join([*lines, "", "Continue?"]),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                self.refresh()  # the boxes go back to the markers that exist
                return
        also = ""
        if self.reverse_overlap.isChecked():
            for choice in wanted:
                try:
                    if controller.add_reverse_overlap_marker(choice["id"], minimum):
                        also += f' "{choice["name"]}" also has the reverse marker.'
                except (CellQuantError, OSError) as exc:
                    also += f" The reverse marker could not be added: {exc}"
        window.apply_marker_merge(plan, clear_approvals=clear, min_overlap=minimum if min_changed else None, note=also)

    def _hold_channel_change(self) -> None:
        """Remember the channel ticks, rule and minimum percent as the user left them, when a change to them is
        waiting for its pause: applying an overlap change shows the saved settings again (``refresh``), which
        would undo it. ``refresh`` puts it back on the boxes, and it is applied after the usual pause."""

        controller = self.window.controller
        self._held = None
        if controller is None or not self._has_channel_markers():
            return
        existing = {item.channel for item in controller.recipe.measurements if item.statistic not in (RULE_OVERLAP, RULE_HAND)}
        ticks = {int(box.property("channel_index")): box.isChecked() for box in self.boxes}
        if not (self._rule_dirty or self._min_dirty or any(on != (index in existing) for index, on in ticks.items())):
            return
        self._held = {
            "analysis": controller.recipe.recipe_id,
            "ticks": ticks,
            "rule": self.rule.currentData() if self._rule_dirty else None,
            "min_percent": self.min_percent.value() if self._min_dirty else None,
        }

    def _restore_channel_change(self) -> None:
        """Put a held channel change back on the boxes (never on another analysis's boxes)."""

        held, controller = self._held, self.window.controller
        if held is None:
            return
        if controller is None or controller.recipe.recipe_id != held["analysis"] or not self._has_channel_markers():
            self._held = None
            return
        self._restoring = True
        try:
            for box in self.boxes:
                on = held["ticks"].get(int(box.property("channel_index")))
                if on is not None and box.isChecked() != on:
                    box.setChecked(on)
            if held["rule"] is not None and self.rule.findData(held["rule"]) >= 0:
                self.rule.setCurrentIndex(self.rule.findData(held["rule"]))
            if held["min_percent"] is not None:
                self.min_percent.setValue(float(held["min_percent"]))
            self._changed(rule=held["rule"] is not None, minimum=held["min_percent"] is not None)
        finally:
            self._restoring = False

    @staticmethod
    def loss_lines(plan, approved: int) -> list[str]:
        """What the user made that changing the markers would lose, in words; empty when nothing is lost."""

        lines = []
        for name, count in plan.calls_lost.items():
            lines.append(f"{count} object{'s' if count != 1 else ''} you called by hand for {name} will lose those calls.")
        if plan.reports_lost:
            lines.append("These result rows you added use a marker that is removed, and will be removed too: " + "; ".join(plan.reports_lost) + ".")
        if plan.reset:
            lines.append(
                f"Changing the rule starts the cutoffs of {', '.join(plan.reset)} again"
                + (
                    "; cutoffs set for single images are dropped ("
                    + ", ".join(f"{name}: {count} image{'s' if count != 1 else ''}" for name, count in plan.own_cutoffs_lost.items())
                    + "). Calls by hand are kept."
                    if plan.own_cutoffs_lost
                    else ". Calls by hand are kept."
                )
            )
        if approved and lines:
            lines.append(f"{approved} approved image{'s' if approved != 1 else ''} will need approving again.")
        elif approved and plan.removed:
            lines.append(f"Removing {', '.join(plan.removed)}: {approved} approved image{'s' if approved != 1 else ''} will need approving again.")
        return lines


class HandClassSetup(QGroupBox):
    """Step 4: classes set by hand (no channel, no cutoff): add one, take one away, and whether objects may be in several."""

    def __init__(self, window):
        super().__init__("Classes set by hand (optional)")
        self.window = window
        layout = QVBoxLayout(self)
        self.note = QLabel("For groups you pick by eye, such as a tissue layer. No channel and no cutoff: every object starts outside the class.")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.rows_holder = QVBoxLayout()
        layout.addLayout(self.rows_holder)
        self.rows: list[QWidget] = []
        self.remove_buttons: list[QPushButton] = []
        self.add_button = QPushButton("Add class…")
        self.add_button.setToolTip("Name a class to fill by hand in step 5, for example a layer of the tissue.")
        self.add_button.clicked.connect(self._add)
        layout.addWidget(self.add_button)
        self.radios = QWidget()
        radio_layout = QVBoxLayout(self.radios)
        radio_layout.setContentsMargins(0, 0, 0, 0)
        self.one_class = QRadioButton("One class per object (a new call replaces the old one)")
        self.one_class.setToolTip("Putting an object in a class takes it out of the other classes set by hand.")
        self.overlapping = QRadioButton("Classes can overlap")
        self.overlapping.setToolTip("An object can be in several classes set by hand at once.")
        self.one_class.setChecked(True)
        radio_layout.addWidget(self.one_class)
        radio_layout.addWidget(self.overlapping)
        self.one_class.clicked.connect(lambda _checked: self._overlap_chosen(False))
        self.overlapping.clicked.connect(lambda _checked: self._overlap_chosen(True))
        self.radios.setVisible(False)
        layout.addWidget(self.radios)
        self.refresh()

    def refresh(self) -> None:
        for row in self.rows:
            self.rows_holder.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self.rows = []
        self.remove_buttons = []
        controller = getattr(self.window, "controller", None)  # None until an experiment is open (and while the window is built)
        self.setEnabled(controller is not None)
        classes = controller.hand_classes() if controller is not None else []
        if controller is not None:
            from cellquant.gui.combined_markers import mix_color

            ids = [item.id for item in controller.recipe.classifications]  # the colors step 5's All markers view uses
            for entry in classes:
                row = QWidget()
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(0, 0, 0, 0)
                chip = QLabel()
                chip.setFixedSize(14, 14)
                chip.setStyleSheet(f"background-color: {mix_color(1 << ids.index(entry['id']), ids)}; border: 1px solid #666;")
                row_layout.addWidget(chip)
                row_layout.addWidget(QLabel(entry["name"]), 1)
                remove = QPushButton("Remove")
                remove.setToolTip("Take this class away, with the objects put in it.")
                remove.setProperty("class_id", entry["id"])
                remove.clicked.connect(lambda _checked=False, class_id=entry["id"]: self._remove(class_id))
                row_layout.addWidget(remove)
                self.rows_holder.addWidget(row)
                self.rows.append(row)
                self.remove_buttons.append(remove)
        self.radios.setVisible(len(classes) >= 2)
        overlap = controller is not None and controller.recipe.hand_classes_overlap
        self.one_class.setChecked(not overlap)
        self.overlapping.setChecked(bool(overlap))

    def _after_change(self) -> None:
        window = self.window
        window._measurements_panel.refresh()
        window._results_panel.refresh()
        window._marker_setup.refresh()
        window._experiment_panel.refresh_status()
        window.markers_changed()
        self.refresh()

    def _add(self) -> None:
        window = self.window
        controller = window.require_controller()
        if controller is None:
            return
        name, accepted = QInputDialog.getText(self, "Add class", "Class name")
        if not accepted:
            return
        window._panels_to_recipe()
        try:
            plan = controller.hand_class_plan(add=name)
        except CellQuantError as exc:
            window.show_error(str(exc))
            return
        window.apply_marker_merge(plan)

    def _remove(self, class_id: str) -> None:
        window = self.window
        controller = window.controller
        if controller is None:
            return
        window._panels_to_recipe()
        plan = controller.hand_class_plan(remove=class_id)
        if not plan.removed:
            self.refresh()
            return
        name = plan.removed[0]
        if plan.calls_lost or plan.reports_lost:
            count = sum(plan.calls_lost.values())
            lines = [f"Remove the class {name}? {count} object{'s' if count != 1 else ''} put in it by hand go back to no class."]
            if plan.reports_lost:
                lines.append("These result rows you added use it, and will be removed too: " + "; ".join(plan.reports_lost) + ".")
            answer = QMessageBox.question(self, "Remove the class?", "\n".join(lines), QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        approved = [record.image_id for record in controller.experiment.images if record.processing_status in ("approved", "reviewed")]
        window.apply_marker_merge(plan, clear_approvals=bool(approved))

    def _overlap_chosen(self, overlap: bool) -> None:
        window = self.window
        controller = window.controller
        if controller is None or overlap == controller.recipe.hand_classes_overlap:
            return
        if not overlap:
            together = controller.hand_class_overlaps()
            if together:
                answer = QMessageBox.question(
                    self,
                    "One class per object?",
                    f"{together} object{'s are' if together != 1 else ' is'} in more than one class. Each stays in the first class listed and leaves the others. "
                    "Approved images whose counts change lose their approval.\n\nContinue?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    self.refresh()  # the radio goes back
                    return
        cleared = controller.set_hand_classes_overlap(overlap)
        controller.save()
        self._after_change()
        if cleared:
            window.message(f"{len(cleared)} image{'s' if len(cleared) != 1 else ''} lost approval because their counts changed.")


def _overlap_lines(result, recipe=None, names=None, table=None, apart=None) -> list[str]:
    """Objects positive for two or more markers (each set of markers, whatever the others are),
    except sets a report above already counts among all objects. ``apart``: names of classes set by
    hand that exclude each other; an empty set of two or more of them is not listed."""

    if table is None:
        table = getattr(result, "combination_counts", None)
    if table is None or table.empty or "phenotype" not in table.columns:
        return []
    reported = set()
    if recipe is not None:
        names = names or {item.id: item.name for item in recipe.classifications}
        for report in recipe.reports:
            if report.denominator.strip().casefold() not in {"all_objects", "all_measured_objects"}:
                continue
            parts = [part.strip() for part in re.split(r"\s+AND\s+", report.numerator.strip(), flags=re.IGNORECASE)]
            if not any(part.casefold().startswith("not ") for part in parts):
                reported.add(frozenset(names.get(part, part) for part in parts))
    lines = []
    for row in table.to_dict(orient="records"):
        markers = [part.removesuffix("+") for part in str(row["phenotype"]).split("|")]
        if len(markers) < 2 or frozenset(markers) in reported:
            continue
        if apart and not row["count"] and len(apart.intersection(markers)) >= 2:
            continue
        percent = row.get("percent_of_objects", float("nan"))
        percent_text = "—" if percent != percent else f"{percent:.1f}%"
        lines.append(f"Positive for {' and '.join(html.escape(name) for name in markers)}: <b>{row['count']}</b> ({percent_text} of counted objects)")
    return lines


class ResultsSummary(QScrollArea):
    """Step 6: the numbers for the image on screen, in words, and the main actions (run, export).

    It scrolls when the window is too short for all of it, rather than squeezing its parts over each other.
    """

    def __init__(self, window):
        super().__init__()
        self.window = window
        box = QGroupBox("Results")
        self.setWidget(box)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        layout = QVBoxLayout(box)
        self.summary = QLabel("No results yet.")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        layout.addWidget(self.summary)
        self.run_all = QPushButton("Run all images")
        self.run_all.setMinimumHeight(32)
        self.run_all.setToolTip("Run every included image with the current settings.")
        self.run_all.clicked.connect(lambda: window._results_panel._run_all())
        layout.addWidget(self.run_all)
        # Shown when the experiment has more than one analysis (the list at the top of the panel).
        self.run_analyses = QPushButton("Run all analyses")
        self.run_analyses.setMinimumHeight(32)
        self.run_analyses.setToolTip(
            "Run each analysis on the images ticked for it in the Plan (every included image unless you "
            "changed the Plan), one analysis after another."
        )
        self.run_analyses.clicked.connect(window.run_all_analyses)
        self.run_analyses.setVisible(False)
        layout.addWidget(self.run_analyses)
        # Export: what goes into the files (Group by, Unit), the files that will be written, and the buttons.
        self.export_box = QGroupBox("Export")
        export_layout = QVBoxLayout(self.export_box)
        choices = QFormLayout()
        panel = window._results_panel
        group_label = QLabel("Group by")
        group_label.setToolTip(panel.group_by.toolTip())
        unit_label = QLabel("Unit")
        unit_label.setToolTip(panel.unit.toolTip())
        choices.addRow(group_label, panel.group_by)
        choices.addRow(unit_label, panel.unit)
        export_layout.addLayout(choices)
        self.files_note = QLabel("")  # no word wrap: one file to a line, so its height is always right
        self.files_note.setTextFormat(Qt.RichText)
        # A list of up to ~6 lines is shown whole; a longer one (Export all analyses) scrolls instead of squeezing the page.
        self.files_scroll = QScrollArea()
        self.files_scroll.setWidget(self.files_note)
        self.files_scroll.setWidgetResizable(True)
        self.files_scroll.setFrameShape(QFrame.NoFrame)
        self.files_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        export_layout.addWidget(self.files_scroll)
        self._several = False
        panel.group_by.currentIndexChanged.connect(lambda _index: self.show_files())
        panel.unit.currentIndexChanged.connect(lambda _index: self.show_files())
        export = QPushButton("Export results…")
        export.setMinimumHeight(32)
        export.setToolTip("Choose a folder: the results are saved in a new dated folder inside it, so an earlier export is never overwritten.")
        export.clicked.connect(window.export_dialog)
        self.export_button = export
        analyze = QPushButton("Open in QuantAnalysis…")
        analyze.setMinimumHeight(32)
        analyze.setToolTip("Statistics and graphs of these results in QuantAnalysis: t tests, rank tests, SuperPlots.\n"
                           "It follows this experiment: change a cutoff or an approval and its tables update.")
        analyze.clicked.connect(lambda: window.open_quantanalysis())
        self.analyze = analyze
        row = QHBoxLayout()
        row.addWidget(export, 1)
        row.addWidget(analyze)
        export_layout.addLayout(row)
        # Shown when the experiment has more than one analysis (the list at the top of the panel).
        self.export_analyses = QPushButton("Export all analyses…")
        self.export_analyses.setToolTip(
            "Save each analysis's results in its own folder, plus all_analyses_image_summary.csv with every "
            "analysis's per-image numbers side by side, in a new dated folder inside the one you choose."
        )
        self.export_analyses.clicked.connect(window.export_all_dialog)
        self.export_analyses.setMinimumHeight(32)
        self.export_analyses.setVisible(False)
        export_layout.addWidget(self.export_analyses)
        layout.addWidget(self.export_box)
        self.show_files()
        self.batch = QLabel("")
        self.batch.setWordWrap(True)
        layout.addWidget(self.batch)
        self.open_folder = QPushButton("Open export folder")
        self.open_folder.setToolTip("Open the folder the results were just saved to.")
        self.open_folder.setVisible(False)
        self.open_folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(window._exported_to))))
        layout.addWidget(self.open_folder)

    def show_result(self, result, recipe) -> None:
        if result is None or result.reports is None or result.reports.empty:
            self.summary.setText("No results yet for this image.")
            self.summary.setToolTip("Set up markers (step 4) and run it.")
            return
        controller = getattr(self.window, "controller", None)
        names = controller.marker_names(recipe) if controller is not None else {item.id: item.name for item in recipe.classifications}
        lines = [f"<b>{result.provenance.get('filename', '')}</b>: {result.qc.n_objects} objects"]
        for row in result.reports.to_dict(orient="records"):
            percent = row["percent"]
            percent_text = "—" if percent != percent else f"{percent:.1f}%"
            lines.append(
                f"{_readable(row['numerator'], names)} among {_readable(row['denominator'], names)}: "
                f"<b>{row['count']}</b> of {row['denominator_count']} ({percent_text})"
            )
        overlaps = controller.named_phenotype_counts(result)[1] if controller is not None else None
        apart = set() if recipe.hand_classes_overlap else {names.get(item, item) for item in recipe.hand_class_ids()}
        lines.extend(_overlap_lines(result, recipe, names, overlaps, apart))
        if recipe.mix_names:  # the kinds of object the user named in step 5
            from cellquant.quantify import named_mix_reports

            for row in named_mix_reports(result.objects, list(recipe.classifications), recipe.mix_names):
                percent = row["percent"]
                percent_text = "—" if percent != percent else f"{percent:.1f}%"
                lines.append(f"{html.escape(row['name'])}: <b>{row['count']}</b> of {row['denominator_count']} ({percent_text})")
        unmeasured = int(result.summary.iloc[0].get("n_unmeasured", 0)) if not result.summary.empty and "n_unmeasured" in result.summary.columns else 0
        if unmeasured:
            lines.append(f"<span style='background-color:rgba(217,164,0,0.2)'>{unmeasured} unmeasured, left out.</span>")
        self.summary.setText("<br>".join(lines))

    def show_batch(self, report) -> None:
        from cellquant.gui.app import run_outcome

        text = f"{len(report.jobs)} images: {run_outcome(report.completed, report.warnings, report.failed)}."
        self.batch.setText(text)
        tips = []
        if report.warnings:
            tips.append("Check the ones that need a look in step 5.")
        if report.failed:
            tips.append("Why each one failed is in the red box at the top and in step 1's Status column.")
        self.batch.setToolTip(" ".join(tips))

    def show_files(self) -> None:
        """"Files that will be written": follows Group by and Unit (and the analyses, for Export all analyses)."""

        from cellquant.export_folder import export_files

        controller = self.window.controller
        panel = self.window._results_panel
        columns = list(controller.experiment.metadata_columns) if controller is not None else []

        def lines(files) -> str:
            return "<br>".join(f"• {html.escape(name)}" + (f" <i>({html.escape(when)})</i>" if when else "") for name, when in files)

        group_by, unit = panel.group_by.currentData(), panel.unit.currentData()
        text = f"<b>Files that will be written</b> (in a new dated folder)<br>{lines(export_files(group_by, unit, columns))}"
        if self._several:
            side = [item for item in export_files(group_by, unit, columns, all_analyses=True) if not item[0].startswith("<analysis name>/")]
            text += f"<br><b>Export all analyses</b> writes a folder for each analysis with those files, and<br>{lines(side)}"
        self.files_note.setText(text)
        self.files_scroll.setFixedHeight(min(self.files_note.sizeHint().height() + 4, 112))

    def show_analysis_actions(self, several: bool) -> None:
        self._several = several
        self.show_files()
        self.export_analyses.setVisible(several)
        self.run_analyses.setVisible(several)
        self.run_all.setText("Run all images (this analysis)" if several else "Run all images")

    def show_analyses(self, reports) -> None:
        lines = []
        for report in reports:
            from cellquant.gui.app import run_outcome

            text = f"<b>{report.analysis}</b>: {len(report.jobs)} images, {run_outcome(report.completed, report.warnings, report.failed)}"
            if report.cancelled:
                text += " (stopped)"
            lines.append(text)
        self.batch.setText("<br>".join(lines))
        self.batch.setToolTip("Choose an analysis at the top to check its images in step 5.")

    def show_exported(self, path) -> None:
        self.batch.setText(self.batch.text() + f"<br>Saved to <b>{path}</b>.")
        self.open_folder.setVisible(True)


def readable_expression(expression: str, names: dict[str, str]) -> str:
    """'class_1 AND NOT class_2' as 'OTX2+ and VSX2-'."""

    return _readable(expression, names)


def _readable(expression: str, names: dict[str, str]) -> str:
    text = str(expression).strip()
    if text.casefold() in {"all_objects", "all_measured_objects"}:
        return "all objects"
    parts = re.split(r"\s+AND\s+", text, flags=re.IGNORECASE)
    words = []
    for part in parts:
        negated = part.casefold().startswith("not ")
        token = part.split(None, 1)[1] if negated else part
        name = names.get(token.strip(), token.strip())
        words.append(f"{name}-" if negated else f"{name}+")
    return " and ".join(words)


class GuideDialog(QDialog):
    def __init__(self, parent, text: str, title: str = "CellQuant: step-by-step guide", modal: bool = True):
        super().__init__(parent)
        self.setModal(modal)
        self.setAttribute(Qt.WA_DeleteOnClose, not modal)
        self.setWindowTitle(title)
        self.resize(760, 820)
        layout = QVBoxLayout(self)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setMarkdown(text)
        layout.addWidget(browser)
        close = QPushButton("Close")
        close.setToolTip("Close the guide.")
        close.clicked.connect(self.accept)
        layout.addWidget(close)


def guide_text() -> str:
    path = Path(__file__).with_name("START_HERE.md")
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return "The guide file is missing. See docs/START_HERE.md in the CellQuant folder."


def glossary_text() -> str:
    path = Path(__file__).with_name("OUTPUT_GLOSSARY.md")
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return "The glossary file is missing. See docs/OUTPUT_GLOSSARY.md in the CellQuant folder."


def apply_help(window) -> None:
    for (panel_name, widget_name), text in HELP.items():
        panel = getattr(window, panel_name, None)
        widget = getattr(panel, widget_name, None) if panel is not None else None
        if widget is not None:
            widget.setToolTip(text)
            if widget.property("range_unit") is not None:
                add_range_tip(widget, widget.property("range_unit"))
            if widget.layout() is not None:
                # A slider with its value box: the slider and its number say the same as the whole.
                for part in widget.findChildren((QAbstractSlider, QLabel, QAbstractSpinBox, QLineEdit)):
                    if not part.toolTip():
                        part.setToolTip(text)
    for panel_name in ("_objects_panel", "_review_panel", "_experiment_panel", "_results_panel", "_measurements_panel"):
        panel = getattr(window, panel_name, None)
        if panel is None:
            continue
        for button in panel.findChildren(QPushButton):
            if button.text() in BUTTON_HELP and not button.toolTip():
                button.setToolTip(BUTTON_HELP[button.text()])


def start_refresh_timer(window) -> QTimer:
    """Refresh step states once a second. Reads only in-memory state."""

    # Parented to the CellQuant panel, so the timer stops when the panel is closed.
    timer = QTimer(window._tabs)
    timer.timeout.connect(window.refresh_guidance)
    timer.start(1000)
    return timer


def choose_practice_folder(parent) -> Path | None:
    default = Path.home() / "Documents"
    base = QFileDialog.getExistingDirectory(parent, "Choose where to put the practice experiment", str(default if default.is_dir() else Path.home()))
    if not base:
        return None
    folder = Path(base) / "CellQuant practice"
    counter = 2
    while folder.exists():
        folder = Path(base) / f"CellQuant practice {counter}"
        counter += 1
    return folder
