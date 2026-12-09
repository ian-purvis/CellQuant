"""Analysis controller.

The viewer calls this object. Segmentation, measurement, classification, and
summary each cache on their own inputs, and manual edits stay out of the recipe.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import threading
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from cellquant.__version__ import __version__
from cellquant.cache import StageCache, stage_key
from cellquant.edits import EditOperation, apply_edits, objects_inside, objects_outside, operations_from_diff
from cellquant.errors import CellQuantError, ImageLoadError
from cellquant.experiment import (
    IMAGE_STATE_FIELDS,
    AnalysisRecord,
    Experiment,
    PlanEntry,
    add_images,
    add_metadata_column,
    channel_warnings,
    create_experiment,
    load_experiment,
    save_experiment,
    set_channel_name,
)
from cellquant.image import Z_MODES, LoadedImage
from cellquant.inputs import load_record_display, load_record_image, resolve_source_path
from cellquant import progress
from cellquant.progress import AnalysisCancelled
from cellquant.pipeline import (
    ImageResult,
    apply_count_area,
    assemble_result,
    carry_segmentation_provenance,
    measurement_values,
    process_image,
    reclassify_result,
    remeasure_persisted_result,
    segmentation_details_of,
)
from cellquant.count_area import outside
from cellquant.quantify import (
    BY_HAND,
    class_names,
    classification_counts,
    hand_call,
    hand_calls,
    name_key,
    name_reports,
    named_mix_reports,
    overlap_sources,
    rename_in_expression,
    rename_object_columns,
    rename_recipe_markers,
    report_prefixes,
)
from cellquant.recipe import NO_MARKERS, ClassificationSpec, Recipe, load_recipe, mix_key, save_recipe
from cellquant.result_cache import ResultCache
from cellquant.segmentation import MAX_INPUT_CHANNELS, engine_signature, extra_channel_indices
from cellquant.storage import (
    RunLog,
    RunRecord,
    default_unit_column,
    equal_unit_summary,
    export_run_tables,
    file_fingerprint,
    finish_run,
    label_paths,
    grouped_summary,
    load_edits,
    persist_image_result,
    read_persisted_result,
    save_edits,
    save_run,
    start_run,
    unit_summary,
    write_segmented_channels,
)


@dataclass
class ImageJobResult:
    image_id: str
    filename: str
    status: str
    message: str
    qc_status: str | None = None


@dataclass
class BatchReport:
    run_id: str
    run_dir: str
    jobs: list[ImageJobResult] = field(default_factory=list)
    analysis: str = ""  # the analysis's name, when several analyses were run
    cancelled: bool = False

    @property
    def completed(self) -> int:
        return sum(job.status == "Success" for job in self.jobs)

    @property
    def warnings(self) -> int:
        return sum(job.status == "Warning" for job in self.jobs)

    @property
    def failed(self) -> int:
        return sum(job.status == "Failure" for job in self.jobs)


# Beside experiment.json while a batch runs; removed when the batch reaches its last image.
UNFINISHED_RUN_FILE = "unfinished_run.json"


@dataclass
class UnfinishedRun:
    """A batch that stopped before its last image: cancelled, closed, crashed or cut off by a restart."""

    work: list[tuple[str, list[str]]]  # (analysis, image ids) as planned, in order
    remaining: list[tuple[str, list[str]]]  # the same, without the images that finished
    cancelled: bool  # stopped with Cancel (otherwise CellQuant or the computer stopped)
    started: str

    @property
    def total(self) -> int:
        return sum(len(images) for _recipe_id, images in self.work)

    @property
    def left(self) -> int:
        return sum(len(images) for _recipe_id, images in self.remaining)

    @property
    def done(self) -> int:
        return self.total - self.left


def read_unfinished_run(directory: str | Path) -> dict | None:
    """The record of a batch that stopped part-way in this experiment folder, or None."""

    path = Path(directory) / UNFINISHED_RUN_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("work"), list):
        return None
    return data


# Loaded images kept for fast re-measuring after an edit. Only the most recent
# few are kept so a long batch does not hold every image in memory.
SESSION_IMAGE_LIMIT = 2
# Label images of other analyses kept in memory for markers called by overlap (their fingerprints are all kept).
OTHER_OBJECTS_LIMIT = 2


_DISPLAY_CACHE_IMAGES = 4
_DISPLAY_CACHE_BYTES = 2 * 1024**3


@dataclass
class Originals:
    """The original images of a results folder (see ``AnalysisController.find_originals``)."""

    found: list[str] = field(default_factory=list)  # image files to add
    missing: list[str] = field(default_factory=list)  # file names the folder lists that were not found
    needs_folder: bool = False  # ask where the originals are


@dataclass
class LoadReport:
    """What Load results did: images given objects, and what could not be used."""

    folder: str
    loaded: list[str] = field(default_factory=list)  # image ids
    notices: list[str] = field(default_factory=list)  # from adding the original images
    settings: list[str] = field(default_factory=list)  # settings changed to fit the masks
    problems: list[str] = field(default_factory=list)  # "<file>: <why>" for masks that did not fit
    missing: list[str] = field(default_factory=list)  # image files with no mask in the folder
    unmatched: int = 0  # masks that fit no image
    duplicates: int = 0  # images with more than one mask (the newest was used)


# Where objects that were not segmented by this experiment came from: a results folder, or a cluster run.
SEGMENTED_ELSEWHERE = ("loaded", "hpc")


def _files_by_name(root: Path, names: set[str]) -> dict[str, list[Path]]:
    """Every file under ``root`` whose lower-case name is in ``names``, by name."""

    found: dict[str, list[Path]] = {}
    for folder, folders, files in os.walk(root):
        folders[:] = [item for item in folders if not item.startswith(".")]
        for file in files:
            if file.lower() in names:
                found.setdefault(file.lower(), []).append(Path(folder) / file)
    return found


class AnalysisController:
    def __init__(self, experiment: Experiment):
        self.experiment = experiment
        self.directory = Path(experiment.directory)
        self.cache = StageCache(self.directory / ".cache")
        self.recipe = self._load_bound_recipe()
        self.edits: dict[str, list[EditOperation]] = {
            record.image_id: load_edits(self.directory, record.image_id) for record in experiment.images
        }
        self.current_image_id: str | None = experiment.images[0].image_id if experiment.images else None
        self.run_record: RunRecord | None = None
        self.run_dir: Path | None = None
        self.run_log: RunLog | None = None
        self.last_results: dict[str, ImageResult] = ResultCache()  # older results' masks are moved out of memory
        self._journal: dict | None = None  # the batch being run, as saved in UNFINISHED_RUN_FILE
        self._fresh_segmentation = False  # find objects again instead of reusing saved ones
        self._closing = False  # CellQuant is being closed during the batch
        self._written: dict[str, tuple] = {}  # image id -> (result, its edits, folder) last saved to the working folder
        # Images whose approval the last cutoff change cleared, and marker columns kept between cutoff moves.
        self.cleared_approvals: list[str] = []
        self.kept_approvals: list[str] = []  # approved images the last shared cutoff change left on their own
        self._column_cache: dict[tuple[str, str], tuple[tuple, np.ndarray]] = {}
        # Calls by hand per image, newest last: (marker id, that image's calls before), for Undo.
        # One entry per call by hand: the calls it replaced, [(marker id, calls before)] (a call into a
        # class set by hand can change several classes at once).
        self._call_history: dict[str, list[list[tuple[str, dict]]]] = {}
        self._table_paths: dict[str, Path] = {}  # where each image's saved table was found; reset on saving
        self._session_images: OrderedDict[str, LoadedImage] = OrderedDict()
        self._segmentation_ids: dict[str, str] = {}
        self._display_cache: OrderedDict[tuple, LoadedImage] = OrderedDict()
        self._display_lock = threading.Lock()
        self._ensure_analyses()

    @classmethod
    def create(cls, directory: str | Path, name: str, input_directory: str | Path | None = None) -> AnalysisController:
        return cls(create_experiment(directory, name, input_directory=input_directory))

    @classmethod
    def open(cls, directory: str | Path) -> AnalysisController:
        return cls(load_experiment(directory))

    def missing_images(self) -> list:
        """Image records whose file is not where the experiment recorded it."""

        missing = []
        for record in self.experiment.images:
            try:
                if not self.source_path(record).is_file():
                    missing.append(record)
            except (OSError, ValueError, CellQuantError):
                missing.append(record)
        return missing

    def relocate_images(self, root: str | Path) -> int:
        """Look for the missing images under ``root`` (by their folder-relative path, else by file name).

        Found images are re-pointed there, and ``root`` becomes the input folder when it fits.
        Returns how many images were found.
        """

        root = Path(root)
        if not root.is_dir():
            return 0
        missing = self.missing_images()
        if not missing:
            return 0
        by_name = None
        found = 0
        for record in missing:
            relative = (record.relative_path or "").replace("\\", "/")
            candidate = root.joinpath(*[part for part in relative.split("/") if part]) if relative else None
            if candidate is None or not candidate.is_file():
                if by_name is None:
                    by_name = _files_by_name(root, {r.filename.lower() for r in missing})
                options = by_name.get(record.filename.lower(), [])
                candidate = options[0] if len(options) == 1 else None  # two files with that name: not guessed
            if candidate is not None and candidate.is_file():
                record.source_path = str(candidate.resolve())
                found += 1
        if found:
            self.experiment.input_directory = str(root)
            self.save()
        return found

    def save(self) -> None:
        if getattr(self, "_unswapped_recipe", None) is not None:
            # Saving while one image is analyzed with its own channels: keep the analysis's settings.
            swapped, original = self.recipe, self._unswapped_recipe
            self.recipe, self._unswapped_recipe = original, None
            try:
                self.save()
            finally:
                self.recipe, self._unswapped_recipe = swapped, original
            return
        self._touch_recipe()
        self.recipe.recipe_name = self.active_analysis().name
        recipe_path = self._recipe_path()
        save_recipe(self.recipe, recipe_path)
        self.experiment.recipe_id = self.recipe.recipe_id
        active = self.active_analysis()
        active.latest_run_id = self.experiment.latest_run_id
        save_experiment(self.experiment)
        for image_id, edits in self.edits.items():
            save_edits(self.directory, image_id, edits)
        self._persist_open_results()

    def recall(self, image_id: str, *, measure: bool = True) -> ImageResult | None:
        """Return the in-memory result or the last saved result for this image.

        Objects loaded from a results folder are measured now, unless ``measure`` is False (then None).
        """

        if self.is_pending(image_id):
            if not measure:
                return None
            try:
                return self.measure_loaded(image_id)
            except CellQuantError:
                return None
        if image_id in self.last_results:
            result = self._at_current_cutoffs(image_id, self.last_results[image_id])
            self.last_results[image_id] = result
            return self._at_current_overlap(image_id, result) if measure else result
        for folder in self._result_folders():
            result = read_persisted_result(folder, image_id)
            if result is not None and not self._measured_at_other_size(image_id, result):
                result = self._at_current_cutoffs(image_id, self._with_count_area(image_id, result))
                self.last_results[image_id] = result
                return self._at_current_overlap(image_id, result) if measure else result
        return None

    # -- markers called by overlap with another analysis's objects ---------------------------------
    # Such a marker is the percent of each object inside the objects another analysis of the same
    # image last saved. A result remembers a fingerprint of those objects; when they change (that
    # analysis was run again or edited) the marker is measured again the next time the result is asked for.

    def overlap_analyses(self) -> list[str]:
        """Ids of the analyses whose objects this analysis's markers are compared with."""

        return overlap_sources(self.recipe.measurements)

    def objects_of(self, recipe_id: str, image_id: str) -> np.ndarray | None:
        """The objects (labels, with their edits) another analysis last saved for this image; None when
        it has none, or is this analysis or off the list."""

        import tifffile

        path = self._objects_path(recipe_id, image_id)
        if path is None:
            return None
        kept = self.__dict__.setdefault("_other_labels", OrderedDict())
        key = (recipe_id, image_id)
        stamp = self._objects_stamp(path)
        hit = kept.get(key)
        if hit is None or hit[0] != stamp:
            try:
                labels = np.asarray(tifffile.imread(path))
            except Exception:  # noqa: BLE001 - an unreadable mask is no mask
                return None
            kept[key] = hit = (stamp, labels)
        kept.move_to_end(key)
        while len(kept) > OTHER_OBJECTS_LIMIT:
            kept.popitem(last=False)
        return hit[1]

    def objects_digest(self, recipe_id: str, image_id: str) -> str:
        """A fingerprint of those objects' file (blank when there are none). Reads the file only when it changed."""

        path = self._objects_path(recipe_id, image_id)
        if path is None:
            return ""
        kept = self.__dict__.setdefault("_other_digests", {})
        stamp = self._objects_stamp(path)
        hit = kept.get((recipe_id, image_id))
        if hit is None or hit[0] != stamp:
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            except OSError:
                return ""
            kept[(recipe_id, image_id)] = hit = (stamp, digest)
        return hit[1]

    @staticmethod
    def _objects_stamp(path: Path) -> tuple:
        try:
            status = path.stat()
        except OSError:
            return (str(path), 0, 0)
        return (str(path), status.st_mtime_ns, status.st_size)

    def _objects_path(self, recipe_id: str, image_id: str) -> Path | None:
        """The saved mask (with edits) of another analysis for this image: open work, then its runs, newest first."""

        if recipe_id == self.recipe.recipe_id:
            return None
        try:
            item = self._analysis(recipe_id)
        except KeyError:
            return None
        for folder in self._folders_of(item):
            path = label_paths(folder, image_id)[0]
            if path.is_file():
                return path
        return None

    def _folders_of(self, item: AnalysisRecord) -> list[Path]:
        """Where an analysis that is not the active one keeps its saved results, in the order
        ``_result_folders`` gives the active one's."""

        runs = self.directory / "runs"
        try:
            signature = (item.latest_run_id, item.working_folder, runs.stat().st_mtime_ns)
        except OSError:
            signature = (item.latest_run_id, item.working_folder, 0)
        kept = self.__dict__.setdefault("_other_folders", {})
        hit = kept.get(item.recipe_id)
        if hit is not None and hit[0] == signature:
            return hit[1]
        folders = [self.directory / Path(item.working_folder)]
        latest = runs / item.latest_run_id if item.latest_run_id else None
        if latest is not None and latest.is_dir():
            folders.append(latest)
        others = {entry.recipe_id for entry in self.experiment.analyses if entry.recipe_id != item.recipe_id}
        earlier = []
        for run in runs.glob("*/run.json"):
            if latest is not None and run.parent == latest:
                continue
            try:
                data = json.loads(run.read_text(encoding="utf-8"))
                started, recipe_id = str(data.get("start_timestamp") or ""), data.get("recipe_id")
            except (OSError, ValueError):
                started, recipe_id = "", None
            if recipe_id == item.recipe_id or (item.owns_legacy and recipe_id not in others):
                earlier.append((started, run.parent))
        folders.extend(folder for _started, folder in sorted(earlier, key=lambda entry: entry[0], reverse=True))
        kept[item.recipe_id] = (signature, folders)
        return folders

    def overlap_choices(self) -> list[dict]:
        """The other analyses a marker of this one can be compared with, in list order: ``id``, ``name``,
        ``channel`` (where that analysis finds its objects), ``channel_name``, ``marker`` (the id of
        this analysis's marker compared with it, or blank) and ``removed``. An analysis that was removed
        is listed (last, ``removed`` True) only while this analysis still has a marker compared with it,
        so that marker can be taken away."""

        from cellquant.quicksetup import overlap_markers

        made = overlap_markers(self.recipe.model_dump(mode="json"))
        choices = []
        for item in self.analyses():
            if item.recipe_id == self.recipe.recipe_id:
                continue
            channel = int(self._recipe_of(item.recipe_id).object_set.segmentation_channel)
            choices.append(
                {
                    "id": item.recipe_id,
                    "name": item.name,
                    "channel": channel,
                    "channel_name": self._channel_name(channel),
                    "marker": str(made.get(item.recipe_id, {}).get("id", "")),
                    "removed": False,
                }
            )
        listed = {choice["id"] for choice in choices}
        for source, call in made.items():
            if source in listed or source == self.recipe.recipe_id:
                continue
            record = next((item for item in self.experiment.analyses if item.recipe_id == source), None)
            spec = next((item for item in self.recipe.measurements if item.id == call.get("measurement")), None)
            channel = int(spec.channel) if spec is not None else 0
            choices.append(
                {
                    "id": source,
                    "name": record.name if record is not None else "an analysis no longer in this experiment",
                    "channel": channel,
                    "channel_name": self._channel_name(channel),
                    "marker": str(call.get("id", "")),
                    "removed": True,
                }
            )
        return choices

    def overlap_marker_plan(self, recipe_id: str, on: bool, min_overlap: float | None = None, data: dict | None = None):
        """What adding (``on``) or taking away this analysis's marker compared with another analysis's
        objects does to its settings: a ``quicksetup.MarkerMerge`` (apply ``plan.data`` with set_recipe).
        ``data``: the settings to change instead of the current ones (the ``data`` of an earlier plan,
        for several changes at once; see ``quicksetup.join_merges``)."""

        from cellquant.quicksetup import DEFAULT_MIN_OVERLAP, add_overlap_marker, remove_overlap_marker

        data = self.recipe.model_dump(mode="json") if data is None else data
        if not on:
            return remove_overlap_marker(data, recipe_id)
        choice = next((item for item in self.overlap_choices() if item["id"] == recipe_id), None)
        if choice is None or choice["removed"]:
            raise CellQuantError("That analysis is not on the list.")
        return add_overlap_marker(
            data, recipe_id, choice["channel"], choice["channel_name"], DEFAULT_MIN_OVERLAP if min_overlap is None else float(min_overlap)
        )

    def hand_class_plan(self, *, add: str | None = None, remove: str | None = None, data: dict | None = None):
        """What adding a class set by hand (``add``: its name) or taking one away (``remove``: its id)
        does to the settings: a ``quicksetup.MarkerMerge`` (apply ``plan.data`` with set_recipe). ``data``
        as for ``overlap_marker_plan``."""

        from cellquant.quicksetup import add_hand_class, remove_hand_class

        data = self.recipe.model_dump(mode="json") if data is None else data
        if add is None:
            return remove_hand_class(data, str(remove))
        try:
            return add_hand_class(data, add)
        except ValueError as error:
            raise CellQuantError(str(error)) from error

    def hand_classes(self) -> list[dict]:
        """The classes set by hand, in order: id, name and how many objects each image has in it
        (``counts``: image id -> objects called into the class, those of open images checked against
        their objects)."""

        hand = set(self.recipe.hand_class_ids())
        rows = []
        for item in self.recipe.classifications:
            if item.id not in hand:
                continue
            counts = {}
            for image_id, marks in item.cell_calls.items():
                result = self.last_results.get(image_id)
                live = self._live_calls(marks, None if result is None else result.objects)
                counts[image_id] = sum(1 for positive in live.values() if positive)
            rows.append({"id": item.id, "name": item.name, "counts": counts})
        return rows

    def hand_class_overlaps(self) -> int:
        """Objects, over every image, that are in more than one class set by hand."""

        hand = set(self.recipe.hand_class_ids())
        seen: dict[tuple[str, str], int] = {}
        for item in self.recipe.classifications:
            if item.id in hand:
                for image_id, marks in item.cell_calls.items():
                    for key, mark in marks.items():
                        if mark.get("positive"):
                            seen[(image_id, str(key))] = seen.get((image_id, str(key)), 0) + 1
        return sum(1 for count in seen.values() if count > 1)

    def set_hand_classes_overlap(self, overlap: bool) -> list[str]:
        """Let the classes set by hand overlap, or not. Turning it off leaves each object that is in
        several classes in the first of them (in the settings' order) and takes it out of the rest;
        approved images whose counted results change lose their approval (returned, and in
        ``cleared_approvals``)."""

        overlap = bool(overlap)
        if overlap == self.recipe.hand_classes_overlap:
            return []
        data = self.recipe.model_dump(mode="json")
        data["hand_classes_overlap"] = overlap
        changed: set[str] = set()
        if not overlap:
            hand = set(self.recipe.hand_class_ids())
            taken: dict[str, set[str]] = {}
            for item in data["classifications"]:
                if item["id"] not in hand:
                    continue
                calls = item.get("cell_calls") or {}
                for image_id in list(calls):
                    mine = taken.setdefault(image_id, set())
                    kept = {key: mark for key, mark in calls[image_id].items() if str(key) not in mine}
                    mine.update(str(key) for key, mark in kept.items() if mark.get("positive"))
                    if len(kept) != len(calls[image_id]):
                        changed.add(image_id)
                    if kept:
                        calls[image_id] = kept
                    else:
                        del calls[image_id]
        counted = {
            image_id: _counted_numbers(self.classified_now(image_id))
            for image_id in changed
            if self.experiment.image(image_id).processing_status == "approved"
        }
        self.set_recipe(data)
        for image_id in changed:
            self._call_history.pop(image_id, None)  # an Undo must not bring an overlap back
        cleared = []
        for image_id, before in counted.items():
            if _counted_numbers(self.classified_now(image_id)) != before:
                cleared.append(image_id)
            else:
                self.experiment.image(image_id).approved_settings_sha256 = self._approval_fingerprint(image_id)
        self._clear_approvals(cleared, "Approval was cleared because an object left a class set by hand.")
        self.cleared_approvals = cleared
        return cleared

    def mix_names(self) -> dict[str, str]:
        """The names given to mixes of markers: ``recipe.mix_key`` of the positive markers -> name."""

        return dict(self.recipe.mix_names)

    def mix_name(self, positive_ids) -> str:
        """The name of the mix of exactly these positive markers ("" when it has none)."""

        return self.recipe.mix_names.get(mix_key(positive_ids, [item.id for item in self.recipe.classifications]), "")

    def set_mix_name(self, positive_ids, name: str) -> None:
        """Name the mix of exactly these positive markers (none: the objects negative for all); a blank
        name takes the name away. A label only: no result and no approval changes."""

        key = mix_key(positive_ids, [item.id for item in self.recipe.classifications])
        name = " ".join(str(name or "").split())
        data = self.recipe.model_dump(mode="json")
        names = dict(data.get("mix_names") or {})
        if not name:
            names.pop(key, None)
        else:
            if any(other.casefold() == name.casefold() for mix, other in names.items() if mix != key):
                raise CellQuantError(f"Another mix is already named {name}.")
            names[key] = name
        data["mix_names"] = names
        self.set_recipe(data)

    def class_rows(self, image_id: str) -> list[dict]:
        """This image's named mixes of markers, one row each: name, count, denominator_count, percent
        (see ``quantify.named_mix_reports``). Empty when no mix has a name or the image has no result."""

        result = self.last_results.get(image_id)
        if result is None or not self.recipe.mix_names:
            return []
        return named_mix_reports(result.objects, list(self.recipe.classifications), self.recipe.mix_names)

    def add_reverse_overlap_marker(self, recipe_id: str, min_overlap: float | None = None) -> bool:
        """Give another analysis the same kind of marker the other way round: its objects compared with
        this analysis's objects. Its settings file is changed; the active analysis is not. False when it
        already has that marker."""

        from cellquant.quicksetup import DEFAULT_MIN_OVERLAP, add_overlap_marker

        self._analysis(recipe_id)
        if recipe_id == self.recipe.recipe_id:
            return False
        path = self.directory / "recipes" / f"{recipe_id}.yaml"
        if not path.is_file():
            return False
        other = load_recipe(path)
        channel = int(self.recipe.object_set.segmentation_channel)
        plan = add_overlap_marker(
            other.model_dump(mode="json"),
            self.recipe.recipe_id,
            channel,
            self._channel_name(channel),
            DEFAULT_MIN_OVERLAP if min_overlap is None else float(min_overlap),
        )
        if not plan.changes:
            return False
        save_recipe(load_recipe(plan.data), path)
        return True

    def _other_objects(self, image_id: str) -> dict:
        """What ``process_image`` needs for this image's markers called by overlap ({} without any)."""

        sources = self.overlap_analyses()
        if not sources:
            return {}
        objects = {source: self.objects_of(source, image_id) for source in sources}
        digests = {source: self.objects_digest(source, image_id) if objects[source] is not None else "" for source in sources}
        return {"other_objects": objects, "other_digests": digests}

    def overlap_changed(self, image_id: str, result: ImageResult | None = None) -> bool:
        """True when a marker of this image's result was measured against objects of another analysis
        that have changed since (or were not there, and are now)."""

        sources = self.overlap_analyses()
        if not sources:
            return False
        result = self.last_results.get(image_id) if result is None else result
        stored = result.provenance.get("object_overlap") if result is not None else None
        if not isinstance(stored, dict):
            return False  # not measured with these markers yet (see lacks_markers)
        return any(str(stored.get(source, "")) != self.objects_digest(source, image_id) for source in sources)

    def _at_current_overlap(self, image_id: str, result: ImageResult) -> ImageResult:
        """The result with its overlap markers measured against the other analyses' objects as they
        are now. Measures again (never segments) only when those objects changed; when that is not
        possible here (the image file is away), the result is returned as it was saved."""

        if getattr(self, "_unswapped_recipe", None) is not None or not self.overlap_changed(image_id, result):
            return result
        busy = self.__dict__.setdefault("_overlap_busy", set())
        failed = self.__dict__.setdefault("_overlap_failed", {})
        now = {source: self.objects_digest(source, image_id) for source in self.overlap_analyses()}
        try:
            record = self.experiment.image(image_id)
        except KeyError:
            return result
        # Tried again when the other objects change once more, or the image file is linked again.
        now["image file"] = f"{record.source_path}|{record.relative_path}"
        if image_id in busy or failed.get(image_id) == now:
            return result
        busy.add(image_id)
        try:
            was_approved = record.processing_status == "approved"
            refreshed = self.measure_markers(image_id)
        except (CellQuantError, KeyError, OSError):
            failed[image_id] = now
            return result
        finally:
            busy.discard(image_id)
        failed.pop(image_id, None)
        if was_approved:
            record.processing_status = "analyzed"
            record.approved_settings_sha256 = ""
            record.last_message = "Approval was cleared because the objects this image's markers are compared with changed."
        return refreshed

    def _at_current_cutoffs(self, image_id: str, result: ImageResult) -> ImageResult:
        """The result classified at the cutoffs this image uses now (a cutoff set for all images
        reaches each saved image here). Only cutoffs and removed markers are brought up to date: a
        result whose markers differ in anything else stays as it was saved. Nothing is measured again."""

        if getattr(self, "_unswapped_recipe", None) is not None:
            return result  # in the middle of analyzing an image: it is classified there
        try:
            record = self.experiment.image(image_id)
        except KeyError:
            return result
        with self._image_settings(record):
            recipe = self.recipe
        wanted = [item.model_dump(mode="json") for item in recipe.classifications]
        stored = result.provenance.get("classification_definitions")
        if stored == wanted:
            return result
        # A class set by hand reads no pixel: one added since the result was saved needs no measuring.
        by_hand = set(recipe.hand_class_ids())
        if not _kept_but_cutoffs(stored, [item for item in wanted if item["id"] not in by_hand]):
            return result
        synced = self._with_hand_classes(result, recipe)
        if any(item.measurement not in synced.objects.columns for item in recipe.classifications):
            return result
        return self._reclassified(synced, recipe, reports=synced is not result)

    @staticmethod
    def _with_hand_classes(result: ImageResult, recipe: Recipe) -> ImageResult:
        """The result with the measurement column of each class set by hand that these settings have and
        it lacks (0 for every object, as measuring writes it), and without the column of a class these
        settings no longer have. Nothing is read from the image."""

        wanted = [item for item in recipe.measurements if item.statistic == BY_HAND]
        definitions = result.provenance.get("measurement_definitions")
        saved = [item for item in definitions or [] if isinstance(item, dict) and item.get("statistic") == BY_HAND]
        missing = [item for item in wanted if item.id not in result.objects.columns]
        stale = [str(item.get("id")) for item in saved if str(item.get("id")) not in {entry.id for entry in wanted}]
        if not missing and not stale:
            return result
        objects = result.objects.drop(columns=[column for column in stale if column in result.objects.columns])
        for item in missing:
            objects[item.id] = 0.0
        added = [item.model_dump(mode="json") for item in missing]
        provenance = dict(result.provenance)
        if isinstance(definitions, list):
            provenance["measurement_definitions"] = [item for item in definitions if not (isinstance(item, dict) and item.get("id") in stale)] + added
        settings = provenance.get("recipe")
        if isinstance(settings, dict):
            kept = [item for item in settings.get("measurements", []) if not (isinstance(item, dict) and item.get("id") in stale)]
            provenance["recipe"] = {**settings, "measurements": kept + added}
        return dataclasses.replace(result, objects=objects, provenance=provenance)

    @staticmethod
    def _reclassified(result: ImageResult, recipe: Recipe, *, reports: bool = False) -> ImageResult:
        """Classified at the recipe's cutoffs. The provenance keeps the settings the objects were found
        and measured with; only its markers change, so different settings still show as mixed.
        ``reports``: a class set by hand was added or taken away, which changes the result rows with it:
        the provenance takes the recipe's result rows too (they are what the summary was counted with)."""

        updated = reclassify_result(result, recipe)
        saved = result.provenance.get("recipe")
        if isinstance(saved, dict):
            merged = {**saved, "classifications": [item.model_dump(mode="json") for item in recipe.classifications]}
            if reports:
                merged["reports"] = [item.model_dump(mode="json") for item in recipe.reports]
            updated.provenance["recipe"] = merged
            try:
                updated.provenance["recipe_sha256"] = load_recipe(merged).content_hash()
            except Exception:  # noqa: BLE001 - settings saved by another version: keep their hash
                updated.provenance["recipe_sha256"] = result.provenance.get("recipe_sha256", "")
        return updated

    def _with_count_area(self, image_id: str, result: ImageResult) -> ImageResult:
        """The result counted in this image's current count area (saved results may predate it)."""

        try:
            record = self.experiment.image(image_id)
        except KeyError:
            return result
        return apply_count_area(result, record.count_area)

    def set_count_area(self, image_ids: list[str], polygons) -> None:
        """Count only objects inside these polygons (pixels, (row, column)) in these images. Empty: whole image.

        Nothing is segmented or measured again. An approval is cleared when the area changes.
        """

        from cellquant.count_area import clean

        area = clean(polygons)
        for image_id in image_ids:
            record = self.experiment.image(image_id)
            if record.count_area == area:
                continue
            record.count_area = area
            if record.processing_status == "approved":
                record.processing_status = "analyzed"
                record.last_message = "Approval was cleared because the count area changed."
            result = self.last_results.get(image_id)
            if result is not None:
                self.last_results[image_id] = apply_count_area(result, record.count_area)
        self.save()

    def set_view_angle(self, image_id: str, degrees: int) -> None:
        """Remember how this image is turned in the viewer. Display only: nothing is measured again."""

        record = self.experiment.image(image_id)
        if record.view_angle != degrees:
            record.view_angle = degrees
            self.save()

    def _result_folders(self) -> list[Path]:
        """Where saved results are looked for: open work, the latest run, then earlier runs, newest first.

        A run of one image does not hide the saved results of the others (for example, results
        imported from a cluster run after one image is run again here).
        """

        folders = [self._working_dir()]
        latest = self._latest_run_dir()
        if latest is not None and self._run_belongs_here(latest):
            folders.append(latest)
        earlier = []
        for run in (self.directory / "runs").glob("*/run.json"):
            if latest is not None and run.parent == latest:
                continue
            try:
                import json

                data = json.loads(run.read_text(encoding="utf-8"))
                started = str(data.get("start_timestamp") or "")
                recipe_id = data.get("recipe_id")
            except (OSError, ValueError):
                started, recipe_id = "", None
            if not self._recipe_belongs_here(recipe_id):
                continue  # another analysis's run
            earlier.append((started, run.parent))
        folders.extend(folder for _started, folder in sorted(earlier, key=lambda item: item[0], reverse=True))
        return folders

    def _latest_run_dir(self) -> Path | None:
        if self.run_dir is not None and self.run_dir.is_dir():
            return self.run_dir
        if self.experiment.latest_run_id:
            path = self.directory / "runs" / self.experiment.latest_run_id
            if path.is_dir():
                return path
        return None

    def _persist_open_results(self) -> None:
        """Save interactive results separately from the finished run snapshot."""

        destination = self._working_dir()
        self._table_paths.clear()  # a table saved here comes before older ones
        for relative in ("labels", "measurements", "classifications", "summaries", "provenance", "edits"):
            (destination / relative).mkdir(parents=True, exist_ok=True)
        for image_id, result in list(self.last_results.items()):
            edits = self._active_edits(image_id)
            if not self._saved_already(image_id, result, edits, destination):
                persist_image_result(destination, result, edits, self.input_channel_names(image_id, result))
                self._mark_saved(image_id, result, edits, destination)
                if isinstance(self.last_results, ResultCache):
                    self.last_results.trim()  # saving read back masks that were out of memory

    def _saved_already(self, image_id: str, result: ImageResult, edits: list[EditOperation], destination: Path) -> bool:
        """This very result, with these edits, was saved to ``destination`` and is still there: saving
        it again would write the same files (with many images open, every save rewrote every one)."""

        written = self._written.get(image_id)
        if written is None:
            return False
        reference, saved_edits, folder, stamp = written
        return (
            reference() is result
            and folder == destination
            and saved_edits == [item.model_dump(mode="json") for item in edits]
            and stamp == _file_stamp(destination, image_id)
        )

    def _mark_saved(self, image_id: str, result: ImageResult, edits: list[EditOperation], destination: Path) -> None:
        import weakref

        self._written[image_id] = (
            weakref.ref(result), [item.model_dump(mode="json") for item in edits], destination, _file_stamp(destination, image_id)
        )

    def add_image_paths(self, paths: list[str | Path], file_types: list[str] | tuple[str, ...] | None = None) -> list[str]:
        """Add files, or every image of the chosen types in folders and their subfolders."""

        if file_types is not None:
            if not list(file_types):
                raise ValueError("Choose at least one file type: ND2 or TIFF.")
            self.experiment.import_file_types = list(file_types)
        notices = add_images(self.experiment, paths, file_types=file_types or self.experiment.import_file_types)
        for record in self.experiment.images:
            self.edits.setdefault(record.image_id, [])
        if self.current_image_id is None and self.experiment.images:
            self.current_image_id = self.experiment.images[0].image_id
        self.save()
        return notices

    def channel_notices(self) -> list[str]:
        """Things to check about the listed images: channels, pixel sizes, Z-stacks."""

        from cellquant.experiment import image_notices

        return image_notices(self.experiment)

    def set_sample_name(self, image_id: str, name: str) -> None:
        self.experiment.image(image_id).sample_name = name

    def set_included(self, image_id: str, include: bool) -> None:
        record = self.experiment.image(image_id)
        record.include = include
        if not include:
            record.processing_status = "excluded"
        elif record.processing_status == "excluded":
            # Ticked again: back to what it was before it was left out.
            record.processing_status = "analyzed" if self.has_result(image_id) else "not_analyzed"

    def add_metadata_column(self, name: str) -> None:
        add_metadata_column(self.experiment, name)

    def set_metadata(self, image_id: str, column: str, value: str) -> None:
        if column not in self.experiment.metadata_columns:
            self.add_metadata_column(column)
        self.experiment.image(image_id).user_metadata[column] = value

    def set_channel_name(self, channel_index: int, name: str) -> None:
        set_channel_name(self.experiment, channel_index, name)

    def rename_channel(self, channel_index: int, name: str) -> None:
        """Give a channel the user's name (they renamed its layer in the viewer) and save it.

        Only the name shown and exported changes: files are still matched by the names stored in them,
        and the analysis settings are untouched, so nothing is measured again and no approval is lost.
        Markers named after the channel follow it (see ``marker_names``).
        """

        cleaned = str(name).strip()
        if not cleaned:
            raise CellQuantError("A channel needs a name.")
        channel = next((item for item in self.experiment.channels if item.channel_index == channel_index), None)
        if channel is None:
            raise CellQuantError(f"This experiment has no channel {channel_index + 1}.")
        if cleaned == channel.channel_name:
            return
        if any(item is not channel and str(item.channel_name).casefold() == cleaned.casefold() for item in self.experiment.channels):
            raise CellQuantError(f"Another channel is already called {cleaned}.")
        if channel.channel_name not in channel.earlier_names:
            channel.earlier_names.append(channel.channel_name)
        set_channel_name(self.experiment, channel_index, cleaned)
        self.save()

    def shown_channel_names(self, record) -> list[str]:
        """The channel names in this image's file as shown: a channel the user renamed under its new name.

        Matched to the experiment's channels by the names stored in the file (see ``display_channels``);
        the file's own names are kept for channels that were never renamed.
        """

        names = [str(name) for name in record.channel_names or ()]
        known = {channel.channel_index: channel for channel in self.experiment.channels}
        owners = self.display_channels(record, len(names))
        return [
            known[owner].channel_name if owner in known and known[owner].earlier_names else name
            for owner, name in zip(owners, names, strict=True)
        ]

    def named_phenotype_counts(self, result) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """The result's counts by kind of object, and by overlap, with each marker under its name now."""

        current = self.marker_names()
        saved = [
            (str(entry.get("id")), str(entry.get("name") or entry.get("id")))
            for entry in result.provenance.get("classification_definitions") or []
            if isinstance(entry, dict)
        ]
        names = [(name, current.get(marker, name)) for marker, name in saved]
        overlaps = getattr(result, "combination_counts", None)
        return (
            rename_object_columns(result.phenotype_counts, {}, names),
            rename_object_columns(overlaps, {}, names) if overlaps is not None else None,
        )

    def named_class_counts(self, result) -> pd.DataFrame:
        """The result's counts by kind of object, as step 6 lists them: a mix of markers the user named
        is under its name (``wording`` keeps the +/- wording). With names, a last row has all counted
        objects, and a mix of two classes set by hand that exclude each other is left out when empty."""

        import itertools

        frame = self.named_phenotype_counts(result)[0].copy()
        frame["wording"] = frame["phenotype"].astype(str) if len(frame) else []
        names = self.recipe.mix_names
        ids = [item.id for item in self.recipe.classifications]
        saved = [str(entry.get("id")) for entry in result.provenance.get("classification_definitions") or [] if isinstance(entry, dict)]
        if not names or saved != ids or len(frame) != 2 ** len(ids):
            return frame
        exclusive = set() if self.recipe.hand_classes_overlap else set(self.recipe.hand_class_ids())
        keep, labels = [], []
        for signs, wording, count in zip(itertools.product((1, -1), repeat=len(ids)), frame["wording"], frame["count"], strict=True):
            positive = [marker for marker, sign in zip(ids, signs, strict=True) if sign == 1]
            keep.append(int(count) > 0 or len(exclusive.intersection(positive)) < 2)
            labels.append(names.get(mix_key(positive, ids)) or wording)
        frame["phenotype"] = labels
        frame = frame.loc[keep].reset_index(drop=True)
        total = int(frame["count"].sum())
        every = {"phenotype": "All counted objects", "count": total, "percent_of_objects": 100.0 if total else float("nan"), "wording": ""}
        return pd.concat([frame, pd.DataFrame([every])], ignore_index=True)

    def marker_names(self, recipe: Recipe | None = None) -> dict[str, str]:
        """Each marker's name by its id, as shown and exported.

        Quick setup names a marker after its channel. When the channel is renamed afterwards the marker
        follows it; a marker the user gave another name keeps that name. The settings keep the name the
        marker was made with (changing it there would change the settings hash and unapprove images).
        """

        recipe = recipe or self.recipe
        channels = {item.channel_index: item for item in self.experiment.channels}
        reads = {item.id: int(item.channel) for item in recipe.measurements if item.statistic != BY_HAND}  # a class set by hand reads no channel
        names = {}
        for item in recipe.classifications:
            channel = channels.get(reads.get(item.measurement))
            renamed = channel is not None and item.name in channel.earlier_names
            names[item.id] = channel.channel_name if renamed else item.name
        return names

    def export_ids(self, recipe: Recipe | None = None) -> dict[str, str]:
        """Measurement and marker ids as an export writes them, where that differs: {id: exported id}.

        Quick setup makes ids from the channel's name (``af594_mean``, ``af594_pos``). After the channel
        is renamed, exports write them as quick setup would make them now (``otx2_mean``, ``otx2_pos``);
        the experiment keeps its ids, so saved results, approvals and settings hashes are untouched.
        Ids the user typed, and a new id that is already in use, are left alone.
        """

        from cellquant.quicksetup import channel_slug

        recipe = recipe or self.recipe
        channels = {item.channel_index: item for item in self.experiment.channels}
        reads = {item.id: int(item.channel) for item in recipe.measurements if item.statistic != BY_HAND}
        reads.update({item.id: reads.get(item.measurement) for item in recipe.classifications})
        taken = set(reads)
        ids: dict[str, str] = {}
        for item_id, index in reads.items():
            channel = channels.get(index)
            if channel is None or not channel.earlier_names:
                continue
            now = channel_slug(channel.channel_name, channel.channel_index)
            for earlier in sorted({channel_slug(name, channel.channel_index) for name in channel.earlier_names}, key=len, reverse=True):
                if earlier != now and (item_id == earlier or item_id.startswith(f"{earlier}_")):
                    new = now + item_id[len(earlier):]
                    if new not in taken:
                        ids[item_id] = new
                        taken.add(new)
                    break
        return ids

    def set_pixel_size(
        self,
        image_id: str,
        pixel_size_x: float | None,
        pixel_size_y: float | None,
        pixel_size_z: float | None = None,
    ) -> None:
        """Set µm per pixel in X and Y, and optionally the Z step in µm.

        An image with results whose sizes really change is out of date: its areas, volumes and lengths
        were computed with the old sizes. Its result is no longer offered, its approval is cleared and it
        shows as not run until it is run again (see ``pixel_size_makes_stale``, which the interface asks first).
        Setting the sizes it already has changes nothing."""

        record = self.experiment.image(image_id)
        stale = self.pixel_size_makes_stale(image_id, pixel_size_x, pixel_size_y, pixel_size_z)
        record.pixel_size_x = pixel_size_x
        record.pixel_size_y = pixel_size_y
        if pixel_size_z is not None:
            record.pixel_size_z = pixel_size_z or None
        if stale:
            self.last_results.pop(image_id, None)
            record.processing_status = "not_analyzed"
            record.approved_settings_sha256 = ""
            record.last_result = ""
            record.last_message = "Pixel size changed after this image was run: run it again to measure it at the new size."
        elif record.processing_status == "not_analyzed" and self.recall(image_id, measure=False) is not None:
            # The old size was typed back: the saved result fits again (it is not approved again).
            record.processing_status = "analyzed"
            record.last_message = "The pixel size is the one this image was run with again, so its saved result is back. Approve it again if it looks right."

    def pixel_size_makes_stale(self, image_id: str, pixel_size_x: float | None, pixel_size_y: float | None, pixel_size_z: float | None = None) -> bool:
        """True when setting these sizes (as ``set_pixel_size`` would) leaves the image's current result measured at other sizes."""

        record = self.experiment.image(image_id)
        z = record.pixel_size_z if pixel_size_z is None else (pixel_size_z or None)
        result = self.recall(image_id, measure=False)
        return result is not None and _measured_at_other_size(result.provenance, pixel_size_x, pixel_size_y, z)

    def _measured_at_other_size(self, image_id: str, result: ImageResult) -> bool:
        """True when this result was measured at pixel sizes the image no longer has (see the module function)."""

        try:
            record = self.experiment.image(image_id)
        except KeyError:
            return False
        return _measured_at_other_size(result.provenance, record.pixel_size_x, record.pixel_size_y, record.pixel_size_z)

    def set_status(self, image_id: str, status: str) -> None:
        record = self.experiment.image(image_id)
        record.processing_status = status
        record.approved_settings_sha256 = self._approval_fingerprint(image_id) if status == "approved" else ""

    def _approval_fingerprint(self, image_id: str) -> str:
        """Settings plus the number of edits: what an approval vouches for."""

        result = self.last_results.get(image_id)
        if result is not None:
            settings = result.provenance.get("recipe_sha256", "")
        else:
            with self._image_settings(self.experiment.image(image_id)):
                settings = self.recipe.content_hash()
        fingerprint = f"{settings}:{len(self._active_edits(image_id))}"
        # Only the calls still applied (their object is there), so a stale entry changes nothing.
        objects = result.objects if result is not None else None
        calls = {
            item.id: {str(key): positive for key, positive in self._live_calls(item.calls_for(image_id), objects).items()}
            for item in self.recipe.classifications
            if item.calls_for(image_id)
        }
        calls = {key: value for key, value in calls.items() if value}
        if calls:
            # Objects called by hand: what an approval vouches for, like the edits.
            digest = hashlib.sha256(json.dumps(calls, sort_keys=True).encode("utf-8")).hexdigest()[:16]
            fingerprint += f":calls-{digest}"
        if result is not None and result.provenance.get("crop_rectangles") and getattr(result.labels, "ndim", 2) == 3:
            # A Z-stack cropped to its region: approvals made before stacks were cropped no longer match.
            fingerprint += ":stack-crop"
        return fingerprint

    def set_recipe(self, recipe: Recipe | dict | str | Path) -> None:
        """Replace the active analysis's settings. The analysis keeps its identity (recipe id)."""

        if getattr(self, "_unswapped_recipe", None) is not None:
            raise CellQuantError("Wait for the current analysis to finish before changing the settings.")
        current = self.recipe.recipe_id if hasattr(self, "recipe") else None
        self.recipe = load_recipe(recipe)
        if current and self.experiment.analyses:
            self.recipe.recipe_id = current
        if not self.recipe.recipe_id:
            self.recipe.recipe_id = self.experiment.recipe_id or f"recipe_{self.experiment.experiment_id[-8:]}"
        self.recipe.software_version = self.recipe.software_version or __version__
        known = {item.id for item in self.recipe.classifications}
        for key in [key for key in self.recipe.mix_names if key != NO_MARKERS and not set(key.split("+")) <= known]:
            del self.recipe.mix_names[key]  # a mix of markers these settings no longer have

    def duplicate_recipe(self, name: str) -> Recipe:
        """A new analysis with a copy of these settings, made active. The current analysis is kept."""

        self.add_analysis(name or f"{self.active_analysis().name} copy", activate=True)
        return self.recipe

    def import_recipe(self, path: str | Path) -> Recipe:
        self.set_recipe(path)
        self.save()
        return self.recipe

    def export_recipe(self, path: str | Path, *, named: bool = False) -> None:
        """Write the settings. ``named``: as an export names them, so the file agrees with the tables
        beside it (a marker whose channel was renamed has the channel's name and the ids made from it;
        see ``marker_names`` and ``export_ids``). The settings themselves are the same."""

        self._touch_recipe()
        ids, names = (self.export_ids(), self.marker_names()) if named else ({}, {})
        if ids or any(names.get(item.id, item.name) != item.name for item in self.recipe.classifications):
            save_recipe(load_recipe(rename_recipe_markers(self.recipe.model_dump(mode="json"), ids, names)), path)
            return
        save_recipe(self.recipe, path)

    def set_included_many(self, image_ids: list[str], include: bool) -> None:
        for image_id in image_ids:
            self.set_included(image_id, include)

    def included_ids(self) -> list[str]:
        return [record.image_id for record in self.experiment.images if record.include]

    def run_image(self, image_id: str, *, persist: bool = True, new_run: bool = True) -> ImageResult:
        record = self.experiment.image(image_id)
        was_approved = record.processing_status == "approved"
        result = self._analyze(record)
        status, message = _job_status(result)
        self.last_results[image_id] = result
        unchanged = (
            was_approved
            and status == "Success"
            and record.approved_settings_sha256 == self._approval_fingerprint(image_id)
        )
        if not unchanged:
            if was_approved:
                record.last_message = "Approval was cleared: this image was analyzed again with different settings."
                if "stack-crop" in self._approval_fingerprint(image_id):
                    record.last_message += " Z-stacks are now cropped to the region of interest when that box is ticked."
                record.approved_settings_sha256 = ""
            record.processing_status = "needs_attention" if status != "Success" else "analyzed"
        record.last_result = status
        record.last_message = message or record.last_message
        self.last_results[image_id] = result
        if persist:
            progress.update("Saving results")
            self._ensure_run([record], fresh=new_run)
            assert self.run_dir is not None and self.run_record is not None and self.run_log is not None
            persist_image_result(self.run_dir, result, self._active_edits(image_id), self.input_channel_names(image_id, result))
            self._record_recipe_use(image_id, result)
            self.run_record.manual_edits[image_id] = [item.model_dump(mode="json") for item in self._active_edits(image_id)]
            self.run_record.input_hashes[image_id] = record.content_hash
            if message:
                self.run_log.write(record.filename, "result", message)
                if status == "Warning":
                    self.run_record.warnings.append(f"{record.filename}: {message}")
            self.experiment.latest_run_id = self.run_record.run_id
            if new_run:
                finish_run(self.run_dir, self.run_record, "completed")
            else:
                save_run(self.run_dir, self.run_record)  # a batch is finished by run_images, after its last image
            self.save()
        return result

    def run_images(
        self,
        image_ids: list[str] | None = None,
        *,
        on_progress=None,
        should_continue=None,
    ) -> BatchReport:
        selected = list(image_ids) if image_ids is not None else self.included_ids()
        records = [self.experiment.image(image_id) for image_id in selected]
        owner = self._start_journal([(self.recipe.recipe_id, selected)])
        report = None
        try:
            report = self._run_records(records, on_progress, should_continue)
        finally:
            self._end_journal(owner, finished=report is not None and not report.cancelled, cancelled=report is not None)
        return report

    def _run_records(self, records, on_progress, should_continue) -> BatchReport:
        self._ensure_run(records, fresh=True)
        assert self.run_dir is not None and self.run_record is not None and self.run_log is not None
        jobs: list[ImageJobResult] = []
        total = len(records)
        cancelled = False
        for index, record in enumerate(records, start=1):
            if should_continue is not None and not should_continue():
                self.run_log.write(record.filename, "batch", "Cancelled.")
                cancelled = True
                break
            if on_progress is not None:
                on_progress(index, total, record.filename, "running")
            try:
                result = self.run_image(record.image_id, persist=True, new_run=False)
            except AnalysisCancelled:
                # Stopped part-way through this image: nothing from it is kept; earlier images are.
                self.run_log.write(record.filename, "batch", "Cancelled during this image.")
                cancelled = True
                break
            except Exception as exc:
                message = exc.args[0] if exc.args else "Analysis failed."
                if not isinstance(exc, CellQuantError):
                    message = "Analysis failed."
                record.processing_status = "needs_attention"
                record.last_result = "Failure"
                record.last_message = str(message)
                self.run_log.write(record.filename, "batch", str(message), exc)
                self.run_record.errors.append(f"{record.filename}: {message}")
                jobs.append(ImageJobResult(record.image_id, record.filename, "Failure", str(message)))
                self._journal_done(record.image_id)
            else:
                self._journal_done(record.image_id)
                status, message = _job_status(result)
                jobs.append(
                    ImageJobResult(
                        record.image_id,
                        record.filename,
                        status,
                        message,
                        result.qc.status,
                    )
                )
            if on_progress is not None:
                on_progress(index, total, record.filename, jobs[-1].status)
        if cancelled:
            # Stopped early: never recorded as a finished run, whatever the finished images did.
            batch_status = "cancelled"
        elif jobs and all(job.status == "Failure" for job in jobs):
            batch_status = "failed"
        elif any(job.status == "Failure" for job in jobs):
            batch_status = "completed_with_failures"
        else:
            batch_status = "completed"
        finish_run(self.run_dir, self.run_record, batch_status)
        self.save()
        return BatchReport(
            self.run_record.run_id, str(self.run_dir), jobs, analysis=self.active_analysis().name, cancelled=cancelled
        )

    # -- unfinished runs ---------------------------------------------------------------------------
    # A batch is written down before its first image and crossed off image by image, so a batch that
    # stops part-way (Cancel, CellQuant closed, a crash or a restart of the computer) can be continued.

    def _start_journal(self, work: list[tuple[str, list[str]]], continuing: bool = False) -> bool:
        """Write down the batch about to run. False when a batch around this one already did.

        ``continuing``: the rest of an unfinished batch, crossed off in that batch's own record, so
        its count of images stays that of the whole batch if it stops again.
        """

        if self._journal is not None:
            return False
        from cellquant.storage import _now

        self._closing = False
        earlier = read_unfinished_run(self.directory) if continuing else None
        if earlier is not None:
            earlier["cancelled"], earlier["logged"] = False, False
            self._journal = earlier
            self._write_journal()
            return True

        self._journal = {
            "format": 1,
            "started": _now(),
            "work": [[recipe_id, list(images)] for recipe_id, images in work],
            "done": [],
            "cancelled": False,
            "logged": False,
        }
        self._write_journal()
        return True

    def _journal_done(self, image_id: str) -> None:
        if self._journal is None:
            return
        self._journal["done"].append([self.recipe.recipe_id, image_id])
        self._write_journal()

    def _end_journal(self, owner: bool, finished: bool, cancelled: bool = True) -> None:
        """A batch that reached its last image is crossed out; one that stopped stays, to be continued.

        ``cancelled``: stopped with Cancel (the run log says so); otherwise an error stopped it.
        """

        if not owner or self._journal is None:
            return
        journal, self._journal = self._journal, None
        if finished:
            self._unfinished_path().unlink(missing_ok=True)
            return
        if self._closing:
            cancelled = False  # stopped because CellQuant was closed (said in the run log), not with Cancel
        journal["cancelled"] = cancelled
        journal["logged"] = cancelled or self._closing  # the run log already says why it stopped
        self._journal = journal
        try:
            self._write_journal()
        finally:
            self._journal = None

    def _unfinished_path(self) -> Path:
        return self.directory / UNFINISHED_RUN_FILE

    def _write_journal(self) -> None:
        path = self._unfinished_path()
        temporary = path.with_suffix(".json.tmp")
        try:
            temporary.write_text(json.dumps(self._journal, indent=1), encoding="utf-8")
            temporary.replace(path)
        except OSError:
            pass  # a batch never stops because its record could not be written

    def has_unfinished_run(self) -> bool:
        return self._unfinished_path().is_file()

    def unfinished_run(self) -> UnfinishedRun | None:
        """The batch that stopped before its last image, with what is left of it, or None.

        The first time a batch stopped by a closed CellQuant, a crash or a restart is found, its run
        log says so.
        """

        data = read_unfinished_run(self.directory)
        if data is None:
            return None
        known = {item.recipe_id for item in self.analyses()}
        listed = {record.image_id for record in self.experiment.images}
        done = {(str(item[0]), str(item[1])) for item in data.get("done", []) if isinstance(item, list) and len(item) == 2}
        work = []
        for item in data["work"]:
            if not (isinstance(item, list) and len(item) == 2 and str(item[0]) in known and isinstance(item[1], list)):
                continue
            images = [str(image) for image in item[1] if str(image) in listed]
            if images:
                work.append((str(item[0]), images))
        remaining = [(recipe_id, [image for image in images if (recipe_id, image) not in done]) for recipe_id, images in work]
        remaining = [(recipe_id, images) for recipe_id, images in remaining if images]
        if not remaining:
            self.forget_unfinished_run()
            return None
        unfinished = UnfinishedRun(work, remaining, bool(data.get("cancelled")), str(data.get("started") or ""))
        self._mark_interrupted()
        if not data.get("logged"):
            self._log_interruption(unfinished)
            data["logged"] = True
            self._journal = data
            try:
                self._write_journal()
            finally:
                self._journal = None
        return unfinished

    def _log_interruption(self, unfinished: UnfinishedRun) -> None:
        run_dir = self._latest_run_dir()
        if run_dir is None:
            return
        try:
            RunLog(run_dir).write(
                "",
                "batch",
                f"The run stopped after {unfinished.done} of {unfinished.total} images: CellQuant was closed, "
                "stopped unexpectedly or the computer restarted. Finished images are kept.",
            )
        except OSError:
            pass

    def _mark_interrupted(self) -> None:
        """The run left "running" by a batch that never reached its end is recorded as interrupted."""

        run_dir = self._latest_run_dir()
        if run_dir is None or (self.run_dir is not None and run_dir == self.run_dir and self._journal is not None):
            return
        try:
            record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            if record.get("processing_status") == "running":
                record["processing_status"] = "interrupted"
                temporary = run_dir / "run.json.tmp"
                temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
                temporary.replace(run_dir / "run.json")
        except (OSError, ValueError):
            pass

    def forget_unfinished_run(self, note: str | None = None) -> None:
        """Stop offering to continue the unfinished batch; ``note`` goes to the run log."""

        if note:
            run_dir = self._latest_run_dir()
            if run_dir is not None:
                try:
                    RunLog(run_dir).write("", "batch", note)
                except OSError:
                    pass
        self._unfinished_path().unlink(missing_ok=True)

    def note_closing(self) -> None:
        """CellQuant is being closed during a run: say so in the run log, once, and not as a Cancel."""

        self._closing = True
        journal = self._journal
        if journal is not None:
            done, total = len(journal["done"]), sum(len(item[1]) for item in journal["work"])
            message = f"CellQuant was closed during the run, after {done} of {total} images. Finished images are kept."
            journal["logged"] = True
            self._write_journal()
        else:
            message = "CellQuant was closed during the run."
        if self.run_log is not None:
            try:
                self.run_log.write("", "batch", message)
            except OSError:
                pass

    def preview(self, image_id: str, crop: tuple[int, int, int, int] | None = None) -> np.ndarray:
        """Segment a crop. The result is not cached and is not a saved run."""

        record = self.experiment.image(image_id)
        loaded = self._load_record(record)
        height, width = loaded.shape_yx
        y0, y1, x0, x1 = crop or (0, height, 0, width)
        y0, y1 = _clamp(y0, y1, height)
        x0, x1 = _clamp(x0, x1, width)
        from dataclasses import replace

        from cellquant.pipeline import segment_channel

        # A 3D preview segments every slice of the visible area, so linking can be checked too.
        cropped = replace(loaded, data=np.ascontiguousarray(loaded.data[..., y0:y1, x0:x1]))
        with self._image_settings(record):
            labels = segment_channel(cropped, self.recipe, record_timing=False)
        full = np.zeros(loaded.spatial_shape, dtype=np.int32)
        full[..., y0:y1, x0:x1] = labels
        return full

    def update_thresholds(
        self, image_id: str, thresholds: dict[str, float], *, this_image_only: bool = False
    ) -> ImageResult | None:
        """Reclassify the current measurements. Segmentation is not repeated.

        A cutoff is shared by every image without a cutoff of its own; ``this_image_only`` gives
        this image its own. Other images pick up a shared cutoff when they are next shown or exported.
        Other approved images keep the cutoff they were approved with: a new shared cutoff gives each
        of them the old one as its own (see ``kept_approvals``). Reset cutoff (all images) is what changes them.
        An approved image whose percent positive changes loses its approval (see ``cleared_approvals``).
        """

        before = self.recipe
        data = self.recipe.model_dump(mode="json")
        known = {item["id"]: item for item in data["classifications"]}
        approved = [record.image_id for record in self.experiment.images if record.processing_status in ("approved", "reviewed")]
        kept = set()
        by_hand = set(self.recipe.hand_class_ids())
        for classification_id, threshold in thresholds.items():
            if classification_id not in known:
                raise KeyError(classification_id)
            if classification_id in by_hand:
                continue  # a class set by hand has no cutoff to move
            stored = known[classification_id].setdefault("image_thresholds", {})
            if this_image_only:
                stored[image_id] = float(threshold)
            elif float(threshold) != known[classification_id]["threshold"]:
                for other in approved:
                    if other != image_id and stored.get(other) is None:
                        stored[other] = known[classification_id]["threshold"]
                        kept.add(other)
                known[classification_id]["threshold"] = float(threshold)
        self.set_recipe(data)
        self.kept_approvals = sorted(kept)
        self.cleared_approvals = self._clear_changed_approvals(before, [image_id] if this_image_only else None)
        return self.classified_now(image_id)

    def set_starting_cutoffs(self, image_id: str, thresholds: dict[str, float]) -> ImageResult | None:
        """The first cutoff of markers just added to an experiment that was already being checked.

        A marker nobody has checked yet changes no call an approval vouches for, so no approval is cleared
        (and no image keeps a cutoff of its own). Every image shares these cutoffs until one is changed.
        """

        data = self.recipe.model_dump(mode="json")
        known = {item["id"]: item for item in data["classifications"]}
        by_hand = set(self.recipe.hand_class_ids())
        for classification_id, threshold in thresholds.items():
            if classification_id not in known:
                raise KeyError(classification_id)
            if classification_id not in by_hand:
                known[classification_id]["threshold"] = float(threshold)
        self.set_recipe(data)
        self.kept_approvals, self.cleared_approvals = [], []
        return self.classified_now(image_id)

    def lacks_markers(self, image_id: str) -> bool:
        """True when this image's result has no values for a marker of this analysis (it was run
        before the marker was set up)."""

        result = self.last_results.get(image_id)
        if result is None:
            return False
        with self._image_settings(self.experiment.image(image_id)):
            by_hand = set(self.recipe.hand_class_ids())  # nothing to measure: see _with_hand_classes
            wanted = {item.measurement for item in self.recipe.classifications if item.id not in by_hand}
        return not wanted <= set(result.objects.columns)

    def measure_markers(self, image_id: str) -> ImageResult:
        """Measure the markers in this image's saved objects, with its edits. Never segments."""

        record = self.experiment.image(image_id)
        prior = self.recall(image_id, measure=False)
        if prior is None:
            raise CellQuantError("Run this image first.")
        if self.recipe.hand_class_ids() and image_id not in self._session_images:
            # Only classes set by hand were added or taken away: there is nothing to read from the image.
            current = self.classified_now(image_id)
            with self._image_settings(record):
                measured = [item.model_dump(mode="json") for item in self.recipe.measurements]
                called = [item.model_dump(mode="json") for item in self.recipe.classifications]
            if (
                current is not None
                and current.provenance.get("measurement_definitions") == measured
                and current.provenance.get("classification_definitions") == called
            ):
                return current
        if image_id not in self._session_images:
            progress.update("Reading the image file")
            with self._image_settings(record):
                loaded = self._load_record(record)
            if loaded.spatial_shape != np.asarray(prior.automated_labels).shape:
                raise CellQuantError("This image's settings changed since it was run: run it again to measure its markers.")
            self._remember_image(image_id, loaded)
        progress.update("Measuring markers in each object")
        return self._remeasure_cached(image_id)

    def classified_now(self, image_id: str) -> ImageResult | None:
        """This image's result at its current cutoffs, whatever its saved markers looked like (the
        image a cutoff was set on; other images follow only cutoff changes, see _at_current_cutoffs)."""

        result = self.recall(image_id)
        if result is None or getattr(self, "_unswapped_recipe", None) is not None:
            return result
        with self._image_settings(self.experiment.image(image_id)):
            recipe = self.recipe
        wanted = [item.model_dump(mode="json") for item in recipe.classifications]
        if result.provenance.get("classification_definitions") == wanted:
            return result
        synced = self._with_hand_classes(result, recipe)
        if any(item.measurement not in synced.objects.columns for item in recipe.classifications):
            return result
        result = self._reclassified(synced, recipe, reports=synced is not result)
        self.last_results[image_id] = result
        return result

    def _clear_changed_approvals(self, before: Recipe, image_ids: list[str] | None = None) -> list[str]:
        """Clear the approval of each approved image (of ``image_ids``; None: all) whose number of
        positive objects (so its percent positive) differs between the ``before`` cutoffs and the
        current ones. Returns those images."""

        cleared = []
        for record in self.experiment.images:
            if record.processing_status != "approved" or (image_ids is not None and record.image_id not in image_ids):
                continue
            for item in self.recipe.classifications:
                old = next((entry for entry in before.classifications if entry.id == item.id), None)
                if old is None:
                    continue
                low, high = old.threshold_for(record.image_id), item.threshold_for(record.image_id)
                if low == high:
                    continue
                before_count = self._positive_count(record.image_id, item, low)
                # Approval vouches for the percent positive: only a change in the positive count clears it.
                if before_count is not None and before_count != self._positive_count(record.image_id, item, high):
                    cleared.append(record.image_id)
                    break
        self._clear_approvals(cleared, "Approval was cleared because the cutoff changed.")
        return cleared

    def _marker_column(self, image_id: str, measurement_id: str) -> np.ndarray | None:
        """One measurement of every counted object in the image (kept between cutoff moves)."""

        result = self.last_results.get(image_id)
        if result is not None:
            key = ("open", result.objects)  # compared by identity below
        else:
            path = self._table_paths.get(image_id)
            if path is None or not path.is_file():
                path = self._saved_table_path(image_id)
                if path is None:
                    return None
                self._table_paths[image_id] = path
            key = (str(path), (path.stat().st_mtime_ns, _canonical(self.experiment.image(image_id).count_area)))
        cache = self._column_cache
        hit = cache.get((image_id, measurement_id))
        if hit is not None and hit[0][0] == key[0] and (hit[0][1] is key[1] if key[0] == "open" else hit[0][1] == key[1]):
            return hit[1]
        if result is not None:
            table = result.objects
        else:  # only the columns needed: a cutoff move may read many saved tables
            wanted = {measurement_id, "excluded", "in_count_area", "centroid_x", "centroid_y"}
            table = self._in_current_count_area(image_id, pd.read_csv(path, usecols=lambda column: column in wanted), path)
        if measurement_id not in table.columns:
            return None
        if "excluded" in table.columns:
            table = table.loc[~table["excluded"].astype(str).str.lower().isin(["true", "1"])]
        values = table.loc[~outside(table), measurement_id].to_numpy(dtype=float)
        cache[(image_id, measurement_id)] = (key, values)
        return values

    def _in_current_count_area(self, image_id: str, table: pd.DataFrame, path: Path) -> pd.DataFrame:
        """A saved object table counted in the image's count area as it is now (the table may have been
        saved before the area changed). The same marking as apply_count_area; nothing is written."""

        from cellquant import count_area as areas
        from cellquant.regions import isotropic_pixel_size

        polygons = areas.clean(self.experiment.image(image_id).count_area)
        try:
            saved = json.loads((path.parent.parent / "provenance" / f"{path.stem}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        if polygons == (saved.get("count_area") or []) or "centroid_x" not in table.columns:
            return table  # the saved flags already match
        pixel_size = isotropic_pixel_size(saved.get("pixel_size_x_um"), saved.get("pixel_size_y_um"))
        return areas.mark_objects(table, polygons, pixel_size)

    def own_cutoff(self, image_id: str, classification_id: str) -> float | None:
        """This image's own cutoff for the marker, or None when it uses the shared one."""

        item = next((item for item in self.recipe.classifications if item.id == classification_id), None)
        return None if item is None else item.image_thresholds.get(image_id)

    def set_auto_method(self, classification_id: str, method: str, percent: float | None = None) -> None:
        """Remember how this marker's automatic cutoff is found. No cutoff changes."""

        self._needs_cutoff(classification_id)
        data = self.recipe.model_dump(mode="json")
        item = next(item for item in data["classifications"] if item["id"] == classification_id)
        item["auto_method"] = method
        if percent is not None:
            item["auto_percent"] = float(percent)
        self.set_recipe(data)

    def marker_values(self, classification_id: str, image_ids: list[str]) -> np.ndarray:
        """The marker's measurement for every counted object in these images (saved tables only)."""

        item = next(item for item in self.recipe.classifications if item.id == classification_id)
        values = []
        for image_id in image_ids:
            table = self._objects_table(image_id)
            if table is None or item.measurement not in table.columns:
                continue
            if "excluded" in table.columns:
                table = table.loc[~table["excluded"].astype(str).str.lower().isin(["true", "1"])]
            table = table.loc[~outside(table)]
            values.append(table[item.measurement].to_numpy(dtype=float))
        return np.concatenate(values) if values else np.zeros(0)

    def _objects_table(self, image_id: str) -> pd.DataFrame | None:
        """The image's object table: the open result's, else the saved one (labels are not read)."""

        result = self.last_results.get(image_id)
        if result is not None:
            return result.objects
        path = self._saved_table_path(image_id)
        return None if path is None else self._in_current_count_area(image_id, pd.read_csv(path), path)

    def _saved_table_path(self, image_id: str) -> Path | None:
        from cellquant.storage import _safe

        for folder in self._result_folders():
            path = folder / "measurements" / f"{_safe(image_id)}.csv"
            if path.is_file():
                return path
        return None

    def measured_images(self, classification_id: str) -> list[str]:
        """Included images whose object table has this marker's measurement."""

        item = next(item for item in self.recipe.classifications if item.id == classification_id)
        return [
            record.image_id
            for record in self.experiment.images
            if record.include
            and not self.is_pending(record.image_id)  # loaded objects not measured yet: no values
            and self._marker_column(record.image_id, item.measurement) is not None
        ]

    def auto_cutoff(
        self, classification_id: str, image_id: str, *, this_image_only: bool, pool: list[str] | None = None
    ) -> tuple[float, int]:
        """The marker's automatic cutoff, by its own method: from this image's objects, or from every
        measured included image (of ``pool``, when given). Returns (cutoff, number of images used)."""

        from cellquant.quicksetup import auto_threshold

        self._needs_cutoff(classification_id)
        item = next(item for item in self.recipe.classifications if item.id == classification_id)
        if this_image_only:
            usable = not self.is_pending(image_id) and self._marker_column(image_id, item.measurement) is not None
            images = [image_id] if usable else []
        else:
            images = [other for other in self.measured_images(classification_id) if pool is None or other in pool]
        values = self.marker_values(classification_id, images) if images else np.zeros(0)
        if not np.isfinite(values).any():
            if not images and pool is not None and not this_image_only:
                raise CellQuantError(
                    "No image is ticked." if not pool else f"None of the ticked images has {item.name} values yet: run them or tick others."
                )
            if not images:
                raise CellQuantError(f"No measured {item.name} values yet: run {'this image' if this_image_only else 'an image'} first.")
            raise CellQuantError(f"No counted objects have a value for {item.name}: check the objects and the count area.")
        used = sum(
            1 for other in images if (column := self._marker_column(other, item.measurement)) is not None and np.isfinite(column).any()
        )
        return auto_threshold(values, item.auto_method, item.auto_percent), used

    def reset_cutoff(
        self, classification_id: str, image_id: str, *, this_image_only: bool, pool: list[str] | None = None
    ) -> tuple[float, float, int]:
        """Put the cutoff back to its automatic value, by the marker's own method.

        This image only: its own cutoff becomes the automatic value for its own objects. All images:
        the shared cutoff is found again from every measured included image, and no image keeps its
        own. Approved images whose percent positive changes lose their approval (``cleared_approvals``).
        Returns (old, new, number of images the value came from).
        """

        item = next(item for item in self.recipe.classifications if item.id == classification_id)
        old = item.threshold_for(image_id)
        new, used = self.auto_cutoff(classification_id, image_id, this_image_only=this_image_only, pool=pool)
        before = self.recipe
        data = self.recipe.model_dump(mode="json")
        stored = next(entry for entry in data["classifications"] if entry["id"] == classification_id)
        if this_image_only:
            stored.setdefault("image_thresholds", {})[image_id] = new
        else:
            stored["threshold"] = new
            stored["image_thresholds"] = {}
        self.set_recipe(data)
        self.kept_approvals = []
        self.cleared_approvals = self._clear_changed_approvals(before, [image_id] if this_image_only else None)
        return old, new, used

    def positive_counts(self, classification_id: str, image_ids: list[str]) -> dict[str, tuple[int, int]]:
        """(positive, counted) objects per measured image at the cutoff each image uses now.
        Images without measured values are left out. Reads saved tables once, then from memory."""

        item = next(item for item in self.recipe.classifications if item.id == classification_id)
        counts = {}
        pending = self._pending()  # read once, not once per image
        for image_id in image_ids:
            if image_id in pending:
                continue
            count = self._positive_count(image_id, item, item.threshold_for(image_id))
            if count is not None:
                counts[image_id] = count
        return counts

    def _positive_count(self, image_id: str, item, cutoff: float) -> tuple[int, int] | None:
        """(positive, counted) objects of the image for the marker at ``cutoff``, with the objects
        called by hand counted as called. None when the image has no measured values."""

        values = self._marker_column(image_id, item.measurement)
        if values is None:
            return None
        marks = item.calls_for(image_id)
        if not marks:
            values = values[np.isfinite(values)]
            return int(_positive_calls(values, cutoff, item.comparison).sum()), int(values.size)
        frame = self._counted_frame(image_id, item.measurement)
        if frame is None:
            return None
        calls = hand_calls(marks, frame)
        values = frame[item.measurement].to_numpy(dtype=float)
        called = frame["object_id"].astype(int).isin(list(calls)).to_numpy()
        free = ~called & np.isfinite(values)
        positive = int(_positive_calls(values[free], cutoff, item.comparison).sum()) + sum(calls.values())
        return positive, int(free.sum() + called.sum())

    def _counted_frame(self, image_id: str, measurement_id: str) -> pd.DataFrame | None:
        """The counted objects of the image with what telling a called object apart needs."""

        result = self.last_results.get(image_id)
        if result is not None:
            table = result.objects
        else:
            path = self._table_paths.get(image_id) or self._saved_table_path(image_id)
            if path is None or not path.is_file():
                return None
            wanted = {measurement_id, "object_id", "area", "excluded", "in_count_area", "centroid_x", "centroid_y"}
            table = self._in_current_count_area(image_id, pd.read_csv(path, usecols=lambda column: column in wanted), path)
        if measurement_id not in table.columns or "object_id" not in table.columns:
            return None
        if "excluded" in table.columns:
            table = table.loc[~table["excluded"].astype(str).str.lower().isin(["true", "1"])]
        return table.loc[~outside(table)].drop(columns="excluded", errors="ignore")

    def cell_calls(self, image_id: str, classification_id: str) -> dict[int, bool]:
        """This image's objects called by hand for the marker (object id -> positive), those still there."""

        item = next((item for item in self.recipe.classifications if item.id == classification_id), None)
        result = self.last_results.get(image_id)
        if item is None or result is None:
            return {}
        return hand_calls(item.calls_for(image_id), result.objects)

    def is_hand_class(self, classification_id: str) -> bool:
        """True for a class set by hand: no channel is read and it has no cutoff."""

        return classification_id in self.recipe.hand_class_ids()

    def _needs_cutoff(self, classification_id: str) -> None:
        if self.is_hand_class(classification_id):
            name = next(item.name for item in self.recipe.classifications if item.id == classification_id)
            raise CellQuantError(f"{name} is set by hand: it has no cutoff.")

    def call_cells(
        self, image_id: str, classification_id: str, object_ids, positive: bool | None
    ) -> ImageResult | None:
        """Call these objects positive or negative for the marker by hand; None gives them back to the
        cutoff. Only this image changes, and no cutoff moves. One Undo (``undo_cell_calls``) takes the
        whole call back. An approval is cleared only when the counted results change.

        For a class set by hand, positive puts the objects in the class (``set_cell_class``); negative
        and None both take them out of it."""

        if self.is_hand_class(classification_id):
            if positive:
                return self.set_cell_class(image_id, classification_id, object_ids)
            return self._change_calls(image_id, {classification_id: (object_ids, None)})
        return self._change_calls(image_id, {classification_id: (object_ids, positive)})

    def set_cell_class(self, image_id: str, class_id: str | None, object_ids) -> ImageResult | None:
        """Put these objects in a class set by hand; None takes them out of every such class. Unless the
        classes can overlap (``recipe.hand_classes_overlap``), the objects leave the other classes set by
        hand in the same step. Markers with a cutoff are not touched. One Undo takes it all back."""

        hand = self.recipe.hand_class_ids()
        if class_id is not None and class_id not in hand:
            raise CellQuantError("That is not a class set by hand.")
        ids = [int(value) for value in object_ids]
        if class_id is None:
            changes = {other: (ids, None) for other in hand}
        else:
            changes = {class_id: (ids, True)}
            if not self.recipe.hand_classes_overlap:
                changes |= {other: (ids, None) for other in hand if other != class_id}
        return self._change_calls(image_id, changes)

    def _change_calls(self, image_id: str, changes: dict[str, tuple]) -> ImageResult | None:
        """Change the calls by hand of several markers at once (marker id -> (object ids, positive or
        None)), as one step for Undo."""

        result = self.classified_now(image_id)
        if result is None:
            raise CellQuantError("Run this image first.")
        data = self.recipe.model_dump(mode="json")
        known = {item["id"]: item for item in data["classifications"]}
        rows = result.objects.drop_duplicates("object_id").set_index("object_id", drop=False)
        replaced, changed = [], {}
        for classification_id, (object_ids, positive) in changes.items():
            if classification_id not in known:
                raise KeyError(classification_id)
            before = dict((known[classification_id].get("cell_calls") or {}).get(image_id, {}))
            calls = dict(before)
            for object_id in sorted({int(value) for value in object_ids}):
                if positive is None:
                    calls.pop(str(object_id), None)
                elif object_id in rows.index:
                    calls[str(object_id)] = hand_call(rows.loc[object_id], positive)
            if calls != before:
                replaced.append((classification_id, before))
                changed[classification_id] = calls
        if not changed:
            return result
        self._call_history.setdefault(image_id, []).append(replaced)
        return self._set_calls(image_id, data, changed)

    def clear_cell_calls(self, image_id: str, classification_id: str) -> ImageResult | None:
        """Give every object of this image back to the cutoff for the marker (for a class set by hand:
        empty the class). One Undo brings the calls back."""

        item = next((item for item in self.recipe.classifications if item.id == classification_id), None)
        if item is None:
            raise KeyError(classification_id)
        return self.call_cells(image_id, classification_id, [int(key) for key in item.calls_for(image_id)], None)

    def clear_all_cell_calls(self, image_id: str) -> ImageResult | None:
        """Take back every call by hand made on this image, for every marker and class. One Undo brings
        them back."""

        changes = {
            item.id: ([int(key) for key in item.calls_for(image_id)], None)
            for item in self.recipe.classifications
            if item.calls_for(image_id)
        }
        return self._change_calls(image_id, changes) if changes else self.last_results.get(image_id)

    def undo_cell_calls(self, image_id: str) -> ImageResult | None:
        """Take back the last call by hand made on this image."""

        history = self._call_history.get(image_id)
        if not history:
            return self.last_results.get(image_id)
        data = self.recipe.model_dump(mode="json")
        known = {item["id"] for item in data["classifications"]}
        calls = {classification_id: before for classification_id, before in history.pop() if classification_id in known}
        if not calls:
            return self.last_results.get(image_id)
        return self._set_calls(image_id, data, calls)

    def can_undo_cell_calls(self, image_id: str) -> bool:
        return bool(self._call_history.get(image_id))

    @staticmethod
    def _live_calls(marks: dict, objects: pd.DataFrame | None) -> dict[int, bool]:
        """Calls whose object is still there (all of them when no objects are at hand)."""

        if objects is None:
            return {int(key): bool(mark.get("positive")) for key, mark in marks.items()}
        return hand_calls(marks, objects)

    def _set_calls(self, image_id: str, data: dict, changed: dict[str, dict]) -> ImageResult | None:
        """Store this image's calls by hand (marker id -> its calls) in ``data`` and make it the settings."""

        current = self.last_results.get(image_id)
        for classification_id, calls in changed.items():
            if calls and current is not None:
                # Calls whose object moved or was deleted are dropped, not kept in the settings.
                live = hand_calls(calls, current.objects)
                calls = {key: mark for key, mark in calls.items() if int(key) in live}
            stored = next(item for item in data["classifications"] if item["id"] == classification_id).setdefault("cell_calls", {})
            if calls:
                stored[image_id] = calls
            else:
                stored.pop(image_id, None)
        counted = _counted_numbers(self.last_results.get(image_id))
        self.set_recipe(data)
        result = self.classified_now(image_id)
        record = self.experiment.image(image_id)
        if record.processing_status == "approved":
            # Approval vouches for the counted results: only a change in them clears it.
            if _counted_numbers(result) != counted:
                self._clear_approvals([image_id], "Approval was cleared because a cell was called by hand.")
            else:
                record.approved_settings_sha256 = self._approval_fingerprint(image_id)
        return result

    def apply_cutoff_to_all(self, classification_id: str, value: float, *, include_approved: bool) -> None:
        """One cutoff for every image: the shared cutoff becomes ``value`` and own cutoffs are dropped.
        Without ``include_approved``, approved images keep the cutoff they were approved with (as their
        own, see ``kept_approvals``). Approved images whose percent positive changes lose their approval."""

        self._needs_cutoff(classification_id)
        before = self.recipe
        data = self.recipe.model_dump(mode="json")
        stored = next(entry for entry in data["classifications"] if entry["id"] == classification_id)
        own = stored.get("image_thresholds") or {}
        kept = {}
        if not include_approved:
            for record in self.experiment.images:
                if record.processing_status in ("approved", "reviewed"):
                    previous = own.get(record.image_id)
                    kept[record.image_id] = stored["threshold"] if previous is None else previous
            kept = {image_id: cutoff for image_id, cutoff in kept.items() if float(cutoff) != float(value)}
        stored["threshold"] = float(value)
        stored["image_thresholds"] = kept
        self.set_recipe(data)
        self.kept_approvals = sorted(kept)
        self.cleared_approvals = self._clear_changed_approvals(before)

    def set_cutoff_by(self, classification_id: str, mode: str) -> None:
        """Set this marker's cutoff with the slider ("slider") or with clicked examples ("examples")."""

        self._needs_cutoff(classification_id)
        data = self.recipe.model_dump(mode="json")
        stored = next(entry for entry in data["classifications"] if entry["id"] == classification_id)
        stored["cutoff_by"] = mode
        self.set_recipe(data)

    def cutoff_examples(self, classification_id: str, image_id: str) -> dict[int, bool]:
        """Objects of this image marked positive (True) or negative (False) for this marker."""

        from cellquant.cutoff_examples import current_examples, load_examples

        result = self.last_results.get(image_id) or self.recall(image_id)
        if result is None:
            return {}
        marks = load_examples(self._working_dir(), image_id).get(classification_id, {})
        return current_examples(marks, result.objects)

    def mark_example(self, classification_id: str, image_id: str, object_id: int, positive: bool) -> ImageResult | None:
        """Mark an object positive or negative (the same mark again removes it), then give this image
        the cutoff the examples suggest. ``cleared_approvals`` as for a slider move."""

        from cellquant.cutoff_examples import current_examples, load_examples, mark, save_examples

        self._needs_cutoff(classification_id)
        result = self.last_results.get(image_id) or self.recall(image_id)
        if result is None:
            raise CellQuantError("Run this image first.")
        rows = result.objects.set_index("object_id")
        if object_id not in rows.index:
            raise CellQuantError(f"Object {object_id} is not in this image's results.")
        examples = load_examples(self._working_dir(), image_id)
        marks = {str(key): value for key, value in examples.get(classification_id, {}).items()}
        kept = current_examples(marks, result.objects)
        marks = {key: value for key, value in marks.items() if int(key) in kept}  # marks on objects gone are dropped
        if kept.get(object_id) is positive:
            marks.pop(str(object_id))
        else:
            marks[str(object_id)] = mark(rows.loc[object_id], positive)
        examples[classification_id] = marks
        save_examples(self._working_dir(), image_id, examples)
        return self._follow_examples(classification_id, image_id)

    def clear_examples(self, classification_id: str, image_id: str) -> None:
        """Forget this image's examples for this marker. The cutoff stays."""

        from cellquant.cutoff_examples import load_examples, save_examples

        examples = load_examples(self._working_dir(), image_id)
        if examples.pop(classification_id, None) is not None:
            save_examples(self._working_dir(), image_id, examples)

    def example_cutoff(self, classification_id: str, image_id: str) -> tuple[float | None, list[int]]:
        """The cutoff this image's examples suggest (None: not enough examples), and the marked
        objects this image's current cutoff calls the other way."""

        from cellquant.cutoff_examples import disagreeing, suggest_cutoff

        classification = next(item for item in self.recipe.classifications if item.id == classification_id)
        result = self.last_results.get(image_id) or self.recall(image_id)
        examples = self.cutoff_examples(classification_id, image_id)
        if result is None or not examples or classification.measurement not in result.objects.columns:
            return None, []
        column = result.objects.set_index("object_id")[classification.measurement]
        values = {object_id: float(column.get(object_id, np.nan)) for object_id in examples}
        suggested = suggest_cutoff(
            [values[key] for key, positive in examples.items() if positive],
            [values[key] for key, positive in examples.items() if not positive],
            classification.comparison,
        )
        return suggested, disagreeing(examples, values, classification.threshold_for(image_id), classification.comparison)

    def _follow_examples(self, classification_id: str, image_id: str) -> ImageResult | None:
        suggested, _disagree = self.example_cutoff(classification_id, image_id)
        classification = next(item for item in self.recipe.classifications if item.id == classification_id)
        if suggested is None or suggested == classification.threshold_for(image_id):
            self.cleared_approvals, self.kept_approvals = [], []
            return self.classified_now(image_id)
        return self.update_thresholds(image_id, {classification_id: suggested}, this_image_only=True)

    def use_shared_cutoff(self, classification_id: str, image_id: str) -> None:
        """This image drops its own cutoff and uses the shared one again."""

        before = self.recipe
        data = self.recipe.model_dump(mode="json")
        stored = next(entry for entry in data["classifications"] if entry["id"] == classification_id)
        stored.get("image_thresholds", {}).pop(image_id, None)
        self.set_recipe(data)
        self.kept_approvals = []
        self.cleared_approvals = self._clear_changed_approvals(before, [image_id])

    def clear_all_approvals(self, reason: str) -> list[str]:
        """Clear every approval (the markers changed under them). Returns the images that were approved."""

        approved = [record.image_id for record in self.experiment.images if record.processing_status == "approved"]
        self._clear_approvals(approved, reason)
        return approved

    def cutoff_state(self) -> dict:
        """The cutoffs of every marker and the approval of every image, to put back with ``restore_cutoff_state``
        (Undo of a cutoff change that cleared approvals)."""

        return {
            "recipe_id": self.recipe.recipe_id,
            "classifications": [item.model_dump(mode="json") for item in self.recipe.classifications],
            "approvals": {
                record.image_id: (record.processing_status, record.approved_settings_sha256, record.last_message)
                for record in self.experiment.images
            },
        }

    def restore_cutoff_state(self, state: dict, image_id: str | None = None) -> ImageResult | None:
        """Put back the cutoffs and approvals of ``cutoff_state``: the markers' cutoffs, then each image's approval
        as it was. Markers added since keep their cutoffs. Returns the result of ``image_id`` at the restored cutoffs."""

        if state.get("recipe_id") != self.recipe.recipe_id:
            raise CellQuantError("The cutoffs belong to another analysis: open it to undo.")
        data = self.recipe.model_dump(mode="json")
        before = {item["id"]: item for item in state["classifications"]}
        for entry in data["classifications"]:
            old = before.get(entry["id"])
            if old is None:
                continue
            for key in ("threshold", "image_thresholds"):
                if key in old:
                    entry[key] = old[key]
                else:
                    entry.pop(key, None)
        self.set_recipe(data)
        for record in self.experiment.images:
            kept = state["approvals"].get(record.image_id)
            if kept is not None:
                record.processing_status, record.approved_settings_sha256, record.last_message = kept
        self.cleared_approvals, self.kept_approvals = [], []
        return self.classified_now(image_id) if image_id else None

    def _clear_approvals(self, image_ids: list[str], reason: str) -> None:
        for image_id in image_ids:
            record = self.experiment.image(image_id)
            if record.processing_status == "approved":
                record.processing_status = "analyzed"
                record.approved_settings_sha256 = ""
                record.last_message = reason

    def delete_object(self, image_id: str, object_id: int) -> ImageResult:
        self._edit_and_remeasure(image_id, EditOperation.create(image_id, int(object_id), "delete"))
        return self.last_results[image_id]

    def restore_object(self, image_id: str, object_id: int) -> ImageResult:
        self._edit_and_remeasure(image_id, EditOperation.create(image_id, int(object_id), "restore"))
        return self.last_results[image_id]

    def delete_objects(self, image_id: str, object_ids) -> ImageResult | None:
        """Delete the chosen objects as one edit group: one Undo brings them all back."""

        return self._edit_group(image_id, object_ids, "delete")

    def restore_objects(self, image_id: str, object_ids) -> ImageResult | None:
        """Bring back chosen deleted objects as one edit group."""

        return self._edit_group(image_id, object_ids, "restore")

    def _edit_group(self, image_id: str, object_ids, operation: str) -> ImageResult | None:
        ids = sorted({int(item) for item in object_ids})
        if not ids:
            return self.recall(image_id)
        group = uuid.uuid4().hex[:12]
        operations = [EditOperation.create(image_id, object_id, operation, {"area": group}) for object_id in ids]
        self._edit_and_remeasure(image_id, *operations)
        return self.last_results[image_id]

    def delete_objects_in_area(self, image_id: str, polygons) -> tuple[ImageResult | None, int]:
        """Delete every object lying entirely inside the polygons. Returns the result and how many."""

        current = self.recall(image_id)
        if current is None:
            return None, 0
        object_ids = objects_inside(current.labels, polygons)
        if not object_ids:
            return current, 0
        # One area, one Undo: the deletions share an id.
        area = uuid.uuid4().hex[:12]
        operations = [EditOperation.create(image_id, object_id, "delete", {"area": area}) for object_id in object_ids]
        self._edit_and_remeasure(image_id, *operations)
        return self.last_results[image_id], len(object_ids)

    def keep_objects_in_area(self, image_id: str, polygons) -> tuple[ImageResult | None, int]:
        """Delete every object that does not touch the polygons. Returns the result and how many went."""

        current = self.recall(image_id)
        if current is None:
            return None, 0
        object_ids = objects_outside(current.labels, polygons)
        if not object_ids:
            return current, 0
        area = uuid.uuid4().hex[:12]  # one Undo brings them all back
        operations = [EditOperation.create(image_id, object_id, "delete", {"area": area}) for object_id in object_ids]
        self._edit_and_remeasure(image_id, *operations)
        return self.last_results[image_id], len(object_ids)

    def undo(self, image_id: str) -> ImageResult | None:
        edits = self.edits.get(image_id, [])
        active = self._active_edits(image_id)
        if not active:
            return self.last_results.get(image_id)
        last = active[-1]
        area = last.parameters.get("area")
        undone = [item for item in active if area and item.parameters.get("area") == area] or [last]
        # Remove those exact edits; edits made on other segmentations stay.
        for index in range(len(edits) - 1, -1, -1):
            if any(edits[index] is item for item in undone):
                del edits[index]
        save_edits(self.directory, image_id, edits)
        before = _counted_numbers(self.last_results.get(image_id))
        self._remeasure_cached(image_id)
        record = self.experiment.image(image_id)
        if record.processing_status == "approved":
            # Approval vouches for the counted results: only a change in them clears it.
            if _counted_numbers(self.last_results.get(image_id)) != before:
                self._clear_approvals([image_id], "Approval was cleared because an edit was undone.")
            else:
                record.approved_settings_sha256 = self._approval_fingerprint(image_id)
        return self.last_results.get(image_id)

    def can_undo(self, image_id: str) -> bool:
        """Whether Undo has an edit of this image to take back."""

        return bool(self._active_edits(image_id))

    def edit_count(self, image_id: str) -> int:
        """Edits this analysis made on the image, on any segmentation."""

        return len(self._active_edits(image_id, segmentation=""))

    def reset_edits(self, image_id: str) -> ImageResult | None:
        """Remove every edit this analysis made on the image: back to the objects step 2 found.

        Edits of other analyses stay. The approval is cleared. Returns the re-measured result.
        """

        removed = self._active_edits(image_id, segmentation="")
        if removed:
            edits = self.edits.get(image_id, [])
            self.edits[image_id] = [item for item in edits if not any(item is gone for gone in removed)]
            save_edits(self.directory, image_id, self.edits[image_id])
            record = self.experiment.image(image_id)
            if record.processing_status == "approved":
                record.processing_status = "analyzed"
                record.last_message = "Approval was cleared because the edits were reset."
        if self.recall(image_id, measure=False) is None:
            return None  # nothing measured yet: nothing to measure again
        if removed:
            self._remeasure_cached(image_id)
        return self.last_results.get(image_id)

    def commit_drawn_labels(self, image_id: str, drawn: np.ndarray) -> ImageResult:
        current = self.last_results.get(image_id)
        if current is None:
            current = self.run_image(image_id, persist=False, new_run=False)
        operations = operations_from_diff(current.labels, np.asarray(drawn), image_id)
        stamp = self._current_segmentation(image_id)
        for operation in operations:
            operation.segmentation = stamp
            operation.analysis = self.recipe.recipe_id or ""
        self.edits.setdefault(image_id, []).extend(operations)
        save_edits(self.directory, image_id, self.edits[image_id])
        # Only the drawn objects and their neighbours are measured again.
        self._remeasure_cached(image_id, only_changed=True)
        return self.last_results[image_id]

    def _current_segmentation(self, image_id: str) -> str:
        """Cache key of the segmentation on screen for this image, or blank when unknown."""

        if image_id in self._segmentation_ids:
            return self._segmentation_ids[image_id]
        result = self.recall(image_id)
        key = str(result.provenance.get("segmentation_key") or "") if result is not None else ""
        if key:
            self._segmentation_ids[image_id] = key
        return key

    def _active_edits(self, image_id: str, segmentation: str | None = None) -> list[EditOperation]:
        """Edits made on the current segmentation (and older edits with no segmentation recorded)."""

        current = self._segmentation_ids.get(image_id, "") if segmentation is None else segmentation
        analysis = self.recipe.recipe_id
        legacy = self._owns_legacy()
        # An edit belongs to the analysis it was made in; edits from before analyses existed belong
        # to the original analysis.
        edits = [item for item in self.edits.get(image_id, []) if item.analysis == analysis or (not item.analysis and legacy)]
        if not current:
            return edits
        return [item for item in edits if item.segmentation in (current, "")]

    def _edit_and_remeasure(self, image_id: str, *operations: EditOperation) -> None:
        for operation in operations:
            operation.segmentation = self._current_segmentation(image_id)
            operation.analysis = self.recipe.recipe_id or ""
        self.edits.setdefault(image_id, []).extend(operations)
        save_edits(self.directory, image_id, self.edits[image_id])
        record = self.experiment.image(image_id)
        if record.processing_status == "approved":
            record.processing_status = "analyzed"
            record.last_message = "Approval was cleared because an object was edited."
        self._remeasure_cached(image_id)

    def _remeasure_cached(self, image_id: str, *, only_changed: bool = False) -> ImageResult:
        """Re-measure from the image already in memory. Does not hash the file.

        ``only_changed`` measures again only the objects whose pixels (or neighbours) changed.
        """

        with self._image_settings(self.experiment.image(image_id)):
            return self._remeasure_cached_here(image_id, only_changed=only_changed)

    def _remeasure_cached_here(self, image_id: str, *, only_changed: bool = False) -> ImageResult:
        record = self.experiment.image(image_id)
        prior = self.last_results.get(image_id)
        loaded = self._session_images.get(image_id)
        if loaded is not None:
            self._session_images.move_to_end(image_id)
        if prior is None or loaded is None:
            saved = prior or self.recall(image_id)
            # An edit never segments again when the objects came from elsewhere (a cluster run):
            # it re-measures the saved labels, or explains why it cannot.
            from_elsewhere = saved is not None and saved.provenance.get("segmentation_origin") in SEGMENTED_ELSEWHERE
            result = self._analyze(record, allow_segmentation=not from_elsewhere)
            self.last_results[image_id] = result
            self._write_working(image_id, result)
            return result
        result = process_image(
            loaded,
            self.recipe,
            sample_name=record.sample_name,
            image_id=record.image_id,
            experiment_id=self.experiment.experiment_id,
            run_id=None,
            filename=record.filename,
            user_metadata=record.user_metadata,
            manual_edits=self._active_edits(image_id),
            automated_labels=prior.automated_labels,
            segmentation_details=_details_to_keep(prior),
            count_area=record.count_area,
            previous=prior if only_changed else None,
            **self._other_objects(image_id),
        )
        carry_segmentation_provenance(prior, result)
        self.last_results[image_id] = result
        self._write_working(image_id, result)
        return result

    def _remember_image(self, image_id: str, loaded: LoadedImage) -> None:
        self._session_images[image_id] = loaded
        self._session_images.move_to_end(image_id)
        while len(self._session_images) > SESSION_IMAGE_LIMIT:
            self._session_images.popitem(last=False)

    def _write_working(self, image_id: str, result: ImageResult) -> None:
        destination = self._working_dir()
        self._table_paths.pop(image_id, None)
        for relative in ("labels", "measurements", "classifications", "summaries", "provenance", "edits"):
            (destination / relative).mkdir(parents=True, exist_ok=True)
        edits = self._active_edits(image_id)
        persist_image_result(destination, result, edits, self.input_channel_names(image_id, result))
        self._mark_saved(image_id, result, edits, destination)

    def _record_recipe_use(self, image_id: str, result: ImageResult) -> None:
        if self.run_record is None:
            return
        used = getattr(self.run_record, "recipe_hashes", None)
        if used is None:
            self.run_record.recipe_hashes = {}
        self.run_record.recipe_hashes[image_id] = result.provenance.get("recipe_sha256", "")

    def update_pixel_levels(
        self,
        image_id: str | None,
        levels: dict[str, tuple[float, float | None]],
    ) -> ImageResult | None:
        """Change the pixel level (and optional upper level) of 'percent_above' measurements.

        ``levels`` maps a measurement id to ``(pixel_level, pixel_level_high or None)``.
        The image on screen is measured again from its current objects; segmentation is
        not repeated and manual edits are kept. Other images use the new level when they
        are next run or opened.
        """

        data = self.recipe.model_dump(mode="json")
        known = {item["id"]: item for item in data["measurements"]}
        for measurement_id, (low, high) in levels.items():
            item = known.get(measurement_id)
            if item is None:
                raise KeyError(measurement_id)
            if item.get("statistic") != "percent_above":
                raise CellQuantError(f"Measurement '{measurement_id}' does not use a pixel level.")
            item["pixel_level"] = float(low)
            item["pixel_level_high"] = None if high is None else float(high)
        self.set_recipe(data)
        if image_id is None or (image_id not in self.last_results and self.recall(image_id) is None):
            return None
        return self._remeasure_cached(image_id)

    def histogram(
        self,
        image_id: str,
        measurement_id: str,
        threshold: float,
        comparison: str = "above",
        classification_id: str | None = None,
    ) -> dict[str, float]:
        """Counts at ``threshold``. With ``classification_id``, objects called by hand for that marker
        count as called."""

        result = self.last_results.get(image_id)
        if result is None or measurement_id not in result.objects.columns:
            return {"positive": 0, "negative": 0, "percent_positive": float("nan"), "n_missing": 0}
        active = result.objects
        if "excluded" in active.columns:
            active = active.loc[~active["excluded"].astype(bool)]
        active = active.loc[~outside(active)]
        values = active[measurement_id].to_numpy(dtype=float)
        calls = self.cell_calls(image_id, classification_id) if classification_id else {}
        counted = set(active["object_id"].astype(int).tolist()) if calls else set()
        calls = {key: value for key, value in calls.items() if key in counted}
        if not calls:
            return classification_counts(values, threshold, comparison)
        called = active["object_id"].astype(int).isin(list(calls)).to_numpy()
        counts = classification_counts(values[~called], threshold, comparison)
        positive = int(counts["positive"]) + sum(calls.values())
        negative = int(counts["negative"]) + len(calls) - sum(calls.values())
        counts.update(positive=positive, negative=negative)
        counts["percent_positive"] = 100.0 * positive / (positive + negative) if positive + negative else float("nan")
        return counts

    def export(self, directory: str | Path, *, group_by: str | None = None, unit: str | None = None) -> Path:
        """Export this analysis. ``unit`` is the metadata column whose values are the biological units
        (for example the retina); by default the folder level that holds the images. ``units_by_<unit>.csv``
        pools each unit's images, and with ``group_by`` ``grouped_by_<group>_equal_units.csv`` gives each
        group's mean of its units' percents (every unit counts once), with n units and SD."""

        destination = Path(directory)
        results = self._results_for_export()
        if not results:
            raise CellQuantError("There are no results to export yet.")
        destination.mkdir(parents=True, exist_ok=True)
        objects = self.named_objects(results)
        summaries = self.named_summaries(results)
        objects.to_csv(destination / "objects.csv", index=False)
        summaries.to_csv(destination / "image_summary.csv", index=False)
        index_rows = [
            {
                "image_id": item.provenance.get("image_id"),
                "filename": item.provenance.get("filename"),
                "recipe_sha256": item.provenance.get("recipe_sha256"),
            }
            for item in results
        ]
        pd.DataFrame(index_rows).to_csv(destination / "settings_index.csv", index=False)
        write_segmented_channels(
            destination,
            [
                {
                    "image_id": str(item.provenance.get("image_id") or ""),
                    "image": str(item.provenance.get("filename") or ""),
                    "segmented_channel": names[0],
                    "extra_input_channels": ", ".join(names[1:]),
                }
                for item in results
                for names in [self.input_channel_names(str(item.provenance.get("image_id") or ""), item)]
            ],
        )
        hashes = self._settings_versions(results)
        self.export_recipe(destination / "recipe.yaml", named=True)
        mixed_note = destination / "mixed_settings.txt"
        if len(hashes) <= 1 and mixed_note.is_file():
            mixed_note.unlink()
        if len(hashes) > 1:
            (destination / "mixed_settings.txt").write_text(
                "These results were produced with more than one analysis settings version. "
                "settings_index.csv lists the settings hash for each image. "
                "recipe.yaml is the current analysis settings, not a single label for every row.\n",
                encoding="utf-8",
            )
        run_dir = self._latest_run_dir()
        if run_dir is not None and (run_dir / "run.json").is_file():
            (destination / "run.json").write_text((run_dir / "run.json").read_text(encoding="utf-8"), encoding="utf-8")
        if group_by:
            grouped_summary(summaries, group_by).to_csv(destination / f"grouped_by_{group_by}.csv", index=False)
        unit = unit or default_unit_column(summaries)
        for stale in destination.glob("units_by_*.csv"):
            stale.unlink()
        for stale in destination.glob("grouped_by_*_equal_units.csv"):
            stale.unlink()
        if unit and unit in summaries.columns:
            unit_summary(summaries, unit, group_by if group_by in summaries.columns else None).to_csv(
                destination / f"units_by_{unit}.csv", index=False
            )
            if group_by and group_by != unit:
                equal_unit_summary(summaries, group_by, unit).to_csv(
                    destination / f"grouped_by_{group_by}_equal_units.csv", index=False
                )
        return destination

    def named_summaries(self, results: list[ImageResult]) -> pd.DataFrame:
        """One row per image, as exports write it: each result row's columns are named for what was
        counted (``OTX2_pos_percent``), not by its position (``report_1_percent``, as saved runs keep it).

        A marker takes the name it has now (its channel's name unless the user named it), so a channel
        renamed after the run is exported under its new name. A marker these settings no longer have
        keeps the name it was saved with.
        """

        current = self.marker_names()
        ids = self.export_ids()
        frames = []
        for item in results:
            saved = {
                str(entry.get("id")): str(entry.get("name") or entry.get("id"))
                for entry in item.provenance.get("classification_definitions") or []
                if isinstance(entry, dict)
            }
            frame = name_reports(item.summary, {**saved, **current})
            if ids:  # the expressions name markers by the ids objects.csv has
                frame = frame.copy()
                for prefix in report_prefixes(frame.columns):
                    for column in (f"{prefix}_numerator", f"{prefix}_denominator_expression"):
                        frame[column] = frame[column].map(lambda text: rename_in_expression(text, ids))
            frames.append(self._with_named_mixes(frame, item, ids))
        return pd.concat(frames, ignore_index=True)

    def _with_named_mixes(self, frame: pd.DataFrame, result: ImageResult, ids: dict[str, str]) -> pd.DataFrame:
        """An image's exported summary row with one result row per named mix of markers
        (``<name>_count``, ``<name>_percent``…: the objects in exactly that mix, among all counted objects)."""

        rows = named_mix_reports(result.objects, list(self.recipe.classifications), self.recipe.mix_names)
        if not rows or len(frame) != 1:
            return frame
        frame = frame.copy()
        taken = {str(column) for column in frame.columns}
        for row in rows:
            base = key = name_key(row["name"])
            counter = 2
            while any(f"{key}{suffix}" in taken for suffix in ("_count", "_percent", "_denominator", "_numerator", "_denominator_expression")):
                key = f"{base}_{counter}"
                counter += 1
            values = {
                f"{key}_count": row["count"],
                f"{key}_percent": row["percent"],
                f"{key}_denominator": row["denominator_count"],
                f"{key}_numerator": rename_in_expression(row["numerator"], ids),
                f"{key}_denominator_expression": row["denominator"],
            }
            for column, value in values.items():
                frame[column] = [value]
                taken.add(column)
        return frame

    def named_objects(self, results: list[ImageResult]) -> pd.DataFrame:
        """One row per object, as exports write it: where a channel was renamed after its marker was
        set up, the marker's columns and the phenotype use the channel's name now (see ``export_ids``)."""

        ids = self.export_ids()
        current = self.marker_names()
        frames = []
        for item in results:
            saved = [
                (str(entry.get("id")), str(entry.get("name") or entry.get("id")))
                for entry in item.provenance.get("classification_definitions") or []
                if isinstance(entry, dict)
            ]
            names = [(name, current.get(marker, name)) for marker, name in saved]
            objects = item.objects
            markers = [spec.id for spec in self.recipe.classifications]
            if self.recipe.mix_names and all(marker in objects.columns for marker in markers):
                objects = objects.copy()
                position = objects.columns.get_loc("phenotype") + 1 if "phenotype" in objects.columns else len(objects.columns)
                objects.insert(position, "class_name", class_names(objects, markers, self.recipe.mix_names))
            # A class set by hand has nothing measured: its column of zeros is not exported.
            empty = [spec.id for spec in self.recipe.measurements if spec.statistic == BY_HAND and spec.id in objects.columns]
            frames.append(rename_object_columns(objects.drop(columns=empty) if empty else objects, ids, names))
        return pd.concat(frames, ignore_index=True)

    def _settings_versions(self, results: list[ImageResult]) -> set:
        """Distinct settings among these results. Channels that differ only because an image uses its own
        channels (a per-image choice, or another channel layout) do not count as different settings."""

        versions = set()
        for result in results:
            recipe = result.provenance.get("recipe")
            image_id = result.provenance.get("image_id")
            if not isinstance(recipe, dict) or image_id is None:
                versions.add(("hash", result.provenance.get("recipe_sha256")))
                continue
            try:
                record = self.experiment.image(str(image_id))
            except KeyError:
                versions.add(("hash", result.provenance.get("recipe_sha256")))
                continue
            used_parameters = recipe.get("object_set", {}).get("parameters") or {}
            used = (
                int(recipe.get("object_set", {}).get("segmentation_channel", -1)),
                tuple(int(item.get("channel", -1)) for item in recipe.get("measurements", [])),
                tuple(extra_channel_indices(used_parameters)),
            )
            with self._image_settings(record):
                expected = (
                    int(self.recipe.object_set.segmentation_channel),
                    tuple(int(item.channel) for item in self.recipe.measurements),
                    tuple(extra_channel_indices(self.recipe.object_set.parameters)),
                )
            try:
                normalized = load_recipe(
                    {
                        **recipe,
                        "object_set": {
                            **recipe.get("object_set", {}),
                            "segmentation_channel": 0,
                            # Nor are extra input channels found by name at another position in this image.
                            "parameters": _with_extra_channels(used_parameters, [], []),
                        },
                        "measurements": [{**item, "channel": 0} for item in recipe.get("measurements", [])],
                        # Nor is a cutoff set for one image (results are classified at the current cutoffs).
                        "classifications": [{**item, "threshold": 0.0} for item in recipe.get("classifications", [])],
                        # Crop channels mapped per image are not different settings either.
                        **({"crop": {**recipe["crop"], "channels": None}} if isinstance(recipe.get("crop"), dict) else {}),
                    }
                )
            except Exception:  # noqa: BLE001 - settings saved by another version: compare them as they are
                versions.add(("hash", result.provenance.get("recipe_sha256")))
                continue
            versions.add((normalized.content_hash(), used == expected))
        return versions

    def _results_for_export(self) -> list[ImageResult]:
        """Results for every included image: open ones first, then saved ones.

        The export uses only their tables, so each result is given back without its masks: a large
        experiment never has every mask in memory at once.
        """

        self.measure_all_loaded([record.image_id for record in self.experiment.images if record.include])
        folders = self._result_folders()
        results: list[ImageResult] = []
        for record in self.experiment.images:
            if not record.include:
                continue
            result = self.last_results.get(record.image_id)
            for folder in folders:
                if result is not None:
                    break
                result = read_persisted_result(folder, record.image_id)
                if result is not None and self._measured_at_other_size(record.image_id, result):
                    result = None  # out of date (the pixel size changed since): it must be run again
            if result is not None:
                # A marker compared with another analysis's objects is measured again when those changed since.
                result = self._at_current_overlap(record.image_id, result)
                result = apply_count_area(self._at_current_cutoffs(record.image_id, result), record.count_area)
                results.append(dataclasses.replace(result, labels=_NO_MASK, automated_labels=_NO_MASK))
                if isinstance(self.last_results, ResultCache):
                    self.last_results.trim()  # a changed cutoff or count area read this image's masks back
        return results

    def objects_for_export(self) -> pd.DataFrame:
        frames = [result.objects for result in self.last_results.values()]
        if not frames and self.experiment.latest_run_id:
            folder = self.directory / "runs" / self.experiment.latest_run_id / "measurements"
            frames = [pd.read_csv(path) for path in sorted(folder.glob("*.csv"))]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def remeasure_persisted_result(self, image_id: str) -> ImageResult:
        """Measure the saved objects of this image again, with the current edits. Never segments."""

        record = self.experiment.image(image_id)
        result = self._analyze(record, allow_segmentation=False)
        self.last_results[image_id] = result
        self._write_working(image_id, result)
        return result

    def find_originals(self, folder: str | Path, search: str | Path | None = None) -> Originals:
        """The original images of a results folder, for ``load_results``.

        The folder names them (a cluster package's images.csv, or the images CellQuant saved results
        for). Files that are no longer there, or every image when the folder names none, are looked
        for in ``search`` (or the package's image folder) by file name, or by the masks' names.
        """

        from cellquant.results_folder import find_image_files, listed_originals, mask_keys, package_settings

        folder = Path(folder)
        if not folder.is_dir():
            raise CellQuantError(f"{folder} is not a folder.")
        listed = listed_originals(folder)
        known = {os.path.normcase(record.source_path) for record in self.experiment.images}
        found = [source for source in listed if Path(source).is_file()]
        missing = [source for source in listed if not Path(source).is_file()]
        if search is None:
            image_folder = package_settings(folder).get("image_folder")
            if image_folder and Path(image_folder).is_dir() and (missing or not listed):
                search = image_folder
        if search is not None and Path(search).is_dir():
            if missing:
                names = {Path(source.replace("\\", "/")).name.lower() for source in missing}
                files = find_image_files(search, names=names, exclude=folder)
                for source in list(missing):
                    match = files.get(Path(source.replace("\\", "/")).name.lower())
                    if match is not None:
                        found.append(str(match))
                        missing.remove(source)
            if not listed:
                found.extend(str(path) for path in find_image_files(search, keys=mask_keys(folder), exclude=folder).values())
        found = [path for path in dict.fromkeys(found) if os.path.normcase(str(Path(path).resolve())) not in known]
        needs_folder = bool(missing) or (not listed and not found and not self.experiment.images)
        return Originals(found=found, missing=[Path(item.replace("\\", "/")).name for item in missing], needs_folder=needs_folder)

    def load_results(self, folder: str | Path, *, images: list[str] | None = None) -> LoadReport:
        """Use the masks in a results folder as the objects of this analysis's images. Never segments.

        ``images`` (from ``find_originals``) are added first. A cluster package's channel and Z handling
        become the settings; otherwise Z is set to fit the masks (flat masks: max projection; stacks:
        stitching). ``cellquant.results_folder`` describes the folder. Masks are only checked and
        attached here; markers are measured when an image is first opened or its results are needed.
        Masks that do not fit an image are reported, not used; earlier edits of a loaded image no longer apply.
        """

        import shutil

        from cellquant.results_folder import find_masks, mask_shape, package_settings

        folder = Path(folder)
        if not folder.is_dir():
            raise CellQuantError(f"{folder} is not a folder.")
        report = LoadReport(folder=str(folder))
        if images:
            progress.update("Adding the original images")
            report.notices = self.add_image_paths(images)
        records = list(self.experiment.images)
        skip = set()
        for record in records:
            try:
                skip.add(str(self.source_path(record)))
            except (OSError, ValueError, CellQuantError):
                pass  # a missing image: reported when it is opened
        progress.update("Finding the masks")
        match = find_masks(folder, records, skip=skip)
        report.unmatched, report.duplicates = len(match.unmatched), match.duplicates
        report.missing = [record.filename for record in records if record.image_id not in match.found]
        if not match.found:
            return report
        shapes: dict[str, tuple] = {}
        for image_id, mask in match.found.items():
            try:
                shapes[image_id] = mask_shape(mask.path)
            except Exception as exc:  # noqa: BLE001 - any unreadable file is reported
                report.problems.append(f"{self.experiment.image(image_id).filename}: {mask.path.name}: not a mask: {exc}")
        report.settings = self._settings_for_masks(package_settings(folder), list(shapes.values()))
        pending = self._pending()
        destination = self._working_dir() / "loaded"
        destination.mkdir(parents=True, exist_ok=True)
        for record in records:
            if record.image_id not in shapes:
                continue
            mask = match.found[record.image_id]
            wanted = self._expected_shape(record)
            if wanted is not None and shapes[record.image_id] != wanted:
                report.problems.append(f"{record.filename}: {mask.path.name}: {_shape_problem(shapes[record.image_id], wanted)}")
                continue
            copy = destination / f"{_safe_name(record.image_id)}.tif"
            shutil.copyfile(mask.path, copy)
            pending[record.image_id] = {"mask": copy.name, "source": str(mask.path)}
            self.last_results.pop(record.image_id, None)
            if record.processing_status == "approved":
                record.approved_settings_sha256 = ""
            record.processing_status = "analyzed"
            record.last_result = "Success"
            record.last_message = f"Objects loaded from {mask.path.name}; markers are measured when the image is opened."
            report.loaded.append(record.image_id)
        self._write_pending(pending)
        self.save()
        return report

    def _settings_for_masks(self, package: dict, shapes: list[tuple]) -> list[str]:
        """Set the channel and Z handling the masks were made with. Returns what changed, in plain words."""

        from cellquant.hardware import Z_OPTION_LABELS
        from cellquant.image import Z_MODES_3D

        data = self.recipe.model_dump(mode="json")
        changed = []
        mode = package.get("z_stack")
        if mode is None and shapes and any(record.z_planes > 1 for record in self.experiment.images):
            flat = sum(len(shape) == 2 for shape in shapes) >= len(shapes) / 2
            if flat and data["z_stack"] in Z_MODES_3D:
                mode = "max_projection"
            elif not flat and data["z_stack"] not in Z_MODES_3D:
                mode = "stitch_slices"
        if mode and mode != data["z_stack"]:
            data["z_stack"] = mode
            changed.append(f"Z-stack mode: {Z_OPTION_LABELS.get(mode, mode)}")
        name = str(package.get("channel") or "").casefold()
        if name:
            for channel in self.experiment.channels:
                if str(channel.channel_name).casefold() == name and channel.channel_index != data["object_set"]["segmentation_channel"]:
                    data["object_set"]["segmentation_channel"] = channel.channel_index
                    changed.append(f"channel: {channel.channel_name}")
                    break
        if changed:
            self.set_recipe(data)
        return changed

    def _expected_shape(self, record) -> tuple | None:
        """The label shape this image gets in step 2, from its file's description (None when unknown)."""

        from cellquant.image import Z_MODES_3D

        if len(record.dimensions) != 2:
            return None
        height, width = (int(value) for value in record.dimensions)
        if self.recipe.z_stack in Z_MODES_3D and record.z_planes > 1:
            return (int(record.z_planes), height, width)
        return (height, width)

    def _pending_path(self) -> Path:
        return self._working_dir() / "loaded" / "pending.json"

    def _pending(self) -> dict[str, dict]:
        """Loaded masks not measured yet: image id -> {"mask": file in loaded/, "source": where it came from}."""

        import json

        try:
            data = json.loads(self._pending_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write_pending(self, pending: dict) -> None:
        import json

        path = self._pending_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(pending, indent=1), encoding="utf-8")

    def is_pending(self, image_id: str) -> bool:
        """Objects were loaded for this image and its markers are not measured yet."""

        return image_id in self._pending()

    def has_result(self, image_id: str) -> bool:
        return self.is_pending(image_id) or self.recall(image_id, measure=False) is not None

    def measure_loaded(self, image_id: str) -> ImageResult:
        """Measure the markers in an image's loaded objects (once; later calls use the saved result)."""

        from cellquant.results_folder import read_mask

        pending = self._pending()
        entry = pending.get(image_id)
        if entry is None:
            result = self.recall(image_id, measure=False)
            if result is None:
                raise CellQuantError("No loaded objects for this image.")
            return result
        record = self.experiment.image(image_id)
        path = self._working_dir() / "loaded" / str(entry["mask"])
        try:
            result = self._load_mask(record, path, read_mask)
        except (CellQuantError, ValueError, OSError) as exc:
            record.processing_status = "needs_attention"
            record.last_result = "Failure"
            record.last_message = f"{Path(str(entry.get('source') or path)).name}: {exc.args[0] if exc.args else exc}"
            save_experiment(self.experiment)
            raise CellQuantError(record.last_message) from None
        result.provenance["segmentation_source"] = str(entry.get("source") or path)
        status, message = _job_status(result)
        if status != "Success":
            record.processing_status = "needs_attention"
            record.last_result = status
            record.last_message = message
        self.last_results[image_id] = result
        self._write_working(image_id, result)
        pending = self._pending()
        pending.pop(image_id, None)
        self._write_pending(pending)
        try:
            path.unlink()
        except OSError:
            pass
        save_experiment(self.experiment)
        return result

    def measure_all_loaded(self, image_ids: list[str] | None = None) -> None:
        """Measure every loaded image not measured yet (those that fail keep their message)."""

        pending = [image_id for image_id in self._pending() if image_ids is None or image_id in image_ids]
        for index, image_id in enumerate(pending):
            progress.update(f"Measuring markers in loaded objects: image {index + 1} of {len(pending)}", index, len(pending))
            try:
                self.measure_loaded(image_id)
            except (CellQuantError, KeyError):
                continue

    def _load_mask(self, record, path: Path, read_mask) -> ImageResult:
        with self._image_settings(record):
            loaded = self._load_record(record)
            signature, digest = self._fingerprint(record)
            record.file_signature = signature
            record.content_hash = digest
            try:
                labels = read_mask(path)
            except ValueError as exc:
                raise ValueError(f"not a mask: {exc}.") from None
            wanted = tuple(loaded.spatial_shape)
            if labels.shape != wanted:
                raise CellQuantError(_shape_problem(labels.shape, wanted))
            key = stage_key("loaded_segmentation", {"image_sha256": digest, "mask": file_fingerprint(path)[1]})
            self._segmentation_ids[record.image_id] = key
            result = process_image(
                loaded,
                self.recipe,
                sample_name=record.sample_name,
                image_id=record.image_id,
                experiment_id=self.experiment.experiment_id,
                run_id=self.run_record.run_id if self.run_record else None,
                filename=record.filename,
                user_metadata=record.user_metadata,
                manual_edits=[],
                automated_labels=labels,
                segmentation_details={"engine": {"engine": "loaded", "source": str(path)}},
                count_area=record.count_area,
                **self._other_objects(record.image_id),
            )
            result.provenance.update(
                {
                    "segmentation_key": key,
                    "segmentation_origin": "loaded",
                    "segmentation_source": str(path),
                    "segmentation_settings": segmentation_settings(self.recipe, loaded.z_index),
                    "segmentation_input_sha256": digest,
                    "segmentation_calibration": [record.pixel_size_x, record.pixel_size_y, record.pixel_size_z],
                }
            )
        self._remember_image(record.image_id, loaded)
        return result

    def _persisted_segmentation(self, record, loaded: LoadedImage, digest: str) -> ImageResult | None:
        """A saved segmentation made elsewhere (loaded from a results folder or a cluster run) that still
        fits this image and these settings."""

        if self.is_pending(record.image_id):
            return self.measure_loaded(record.image_id)  # raises when the loaded objects do not fit
        prior = self.last_results.get(record.image_id) or self.recall(record.image_id)
        if prior is None or prior.provenance.get("segmentation_origin") not in SEGMENTED_ELSEWHERE:
            return None
        provenance = prior.provenance
        wanted = segmentation_settings(self.recipe, loaded.z_index)
        same_settings = _canonical(provenance.get("segmentation_settings")) == _canonical(wanted)
        calibration = [record.pixel_size_x, record.pixel_size_y, record.pixel_size_z]
        same_calibration = _same_numbers(provenance.get("segmentation_calibration"), calibration)
        same_image = provenance.get("segmentation_input_sha256") == digest
        same_shape = tuple(prior.automated_labels.shape) == tuple(loaded.spatial_shape)
        return prior if same_settings and same_calibration and same_image and same_shape else None

    def _analyze(self, record, *, allow_segmentation: bool = True) -> ImageResult:
        with self._image_settings(record):
            analyzed = self._cached_analysis(record, remeasure=True, allow_segmentation=allow_segmentation)
        if analyzed is None:
            raise ImageLoadError("File could not be opened.")
        result, loaded = analyzed
        self._remember_image(record.image_id, loaded)
        return result

    def _cached_analysis(self, record, *, remeasure: bool, allow_segmentation: bool = True) -> tuple[ImageResult, LoadedImage] | None:
        progress.update("Reading the image file")
        try:
            loaded = self._load_record(record)
        except ImageLoadError:
            raise
        progress.update("Checking whether the file changed since the last run")
        signature, digest = self._fingerprint(record)
        record.file_signature = signature
        record.content_hash = digest
        persisted = None if self._fresh_segmentation else self._persisted_segmentation(record, loaded, digest)
        if persisted is not None:
            # Objects loaded from a results folder or a cluster run: measured again here without the segmentation engine.
            key = str(persisted.provenance.get("segmentation_key") or "")
            self._segmentation_ids[record.image_id] = key
            progress.update("Measuring markers in each object")
            result = remeasure_persisted_result(
                loaded,
                self.recipe,
                persisted,
                manual_edits=self._active_edits(record.image_id, key),
                sample_name=record.sample_name,
                image_id=record.image_id,
                experiment_id=self.experiment.experiment_id,
                run_id=self.run_record.run_id if self.run_record else self.experiment.latest_run_id,
                filename=record.filename,
                user_metadata=record.user_metadata,
                count_area=record.count_area,
                **self._other_objects(record.image_id),
            )
            return result, loaded
        if not allow_segmentation:
            raise CellQuantError(
                "These objects were loaded (from a results folder or a cluster run), but the image, its pixel sizes or the segmentation "
                "settings have changed since, so the saved objects no longer apply. Editing never segments again: "
                "restore the settings, or click Run to segment this image again on purpose."
            )
        segmentation_payload = {
            "image_sha256": digest,
            "position": record.position,
            "z_stack": self.recipe.z_stack,
            "z_index": self.recipe.z_index,
            "z_settings": {
                key: value
                for key, value in self.recipe.scientific_dict().items()
                if key in ("z_stitch_threshold", "z_scale_brightness", "z_min_slices")
            },
            "pixel_size_z": loaded.pixel_size_z if loaded.is_3d else None,
            "object_set": self.recipe.object_set.model_dump(mode="json"),
            # Engine, version and model: labels from Cellpose 3 are never reused under Cellpose 4.
            "engine": engine_signature(self.recipe.object_set.algorithm, self.recipe.object_set.parameters),
            "pixel_size_x": loaded.pixel_size_x,
            "pixel_size_y": loaded.pixel_size_y,
        }
        if self.recipe.z_stack == "full_3d" and loaded.is_3d:
            # Only here, so keys of the other Z modes do not change.
            from cellquant.segmentation import FULL_3D_FLOW_SMOOTH, FULL_3D_MIN_VOXELS, FULL_3D_NITER

            segmentation_payload["full_3d"] = [FULL_3D_NITER, FULL_3D_FLOW_SMOOTH, FULL_3D_MIN_VOXELS]
        cropping = self.recipe.crop is not None and self.recipe.crop.enabled
        crop_info: dict = {}
        rectangles = self._crop_rectangles(record, loaded, crop_info) if cropping else None
        if cropping:
            # Only when cropping is on, so keys of analyses without it do not change.
            segmentation_payload["crop"] = rectangles
        segmentation_id = stage_key("segmentation", segmentation_payload)
        # Starting a run over with "find objects again": the saved objects are not reused.
        automated = None if self._fresh_segmentation else self.cache.get_labels(segmentation_id)
        details = {} if self._fresh_segmentation else self.cache.get_meta(segmentation_id) or {}
        if automated is None or automated.shape != loaded.spatial_shape:
            if not remeasure:
                return None
            automated = None
        self._segmentation_ids[record.image_id] = segmentation_id
        edits = self._active_edits(record.image_id, segmentation_id)
        measurement_payload = {
            "segmentation": segmentation_id,
            "measurements": [item.model_dump(mode="json") for item in self.recipe.measurements],
            "edits": [item.model_dump(mode="json") for item in edits],
            "pixel_size_x": loaded.pixel_size_x,
            "pixel_size_y": loaded.pixel_size_y,
            "pixel_size_z": loaded.pixel_size_z if loaded.is_3d else None,
        }
        others = self._other_objects(record.image_id)
        if others:
            # Only with markers called by overlap, so keys of other analyses do not change.
            measurement_payload["object_overlap"] = dict(others["other_digests"])
        measurement_id = stage_key("measurement", measurement_payload)
        measured = self.cache.get_table(measurement_id)
        if automated is not None and measured is not None:
            final_labels = apply_edits(automated, edits)
            result = assemble_result(
                loaded=loaded,
                recipe=self.recipe,
                automated_labels=automated,
                labels=final_labels,
                measured=measured,
                measure_warnings=[],
                edits=edits,
                segmentation_details=details.get("segmentation_details", details),
                sample_name=record.sample_name,
                image_id=record.image_id,
                experiment_id=self.experiment.experiment_id,
                run_id=self.run_record.run_id if self.run_record else self.experiment.latest_run_id,
                filename=record.filename,
                user_metadata=record.user_metadata,
                count_area=record.count_area,
                object_overlap=measurement_payload.get("object_overlap"),
            )
            result.provenance["segmentation_key"] = segmentation_id
            return result, loaded
        if not remeasure:
            return None
        result = process_image(
            loaded,
            self.recipe,
            sample_name=record.sample_name,
            image_id=record.image_id,
            experiment_id=self.experiment.experiment_id,
            run_id=self.run_record.run_id if self.run_record else None,
            filename=record.filename,
            user_metadata=record.user_metadata,
            manual_edits=edits,
            automated_labels=automated,
            segmentation_details=(
                details.get("segmentation_details")
                if automated is not None or not cropping
                else {"crop_rectangles_given": rectangles, "crop_info_given": crop_info}
            ),
            count_area=record.count_area,
            **others,
        )
        self.cache.put_labels(segmentation_id, result.automated_labels)
        stored_details = _details_to_keep(result)
        self.cache.put_meta(segmentation_id, {"segmentation_details": stored_details})
        result.provenance["segmentation_key"] = segmentation_id
        self.cache.put_table(measurement_id, measurement_values(result, self.recipe))
        return result, loaded

    def _crop_rectangles(self, record, loaded: LoadedImage, info: dict | None = None):
        """Crop rectangles for this image (None: the full image, chosen for it or not possible)."""

        from cellquant.crop import regions_for

        info = {} if info is None else info
        entry = self._analysis(self.recipe.recipe_id).plan.get(record.image_id) if self.experiment.analyses else None
        if entry is not None and entry.full_image:
            info["note"] = "Cropping is off for this image (chosen in the Plan)."
            return None
        _mapped, missing = self._crop_mapping(record)
        if missing:
            # A region channel is missing from this image: segment it in full, with a warning.
            info["warning"] = (
                f"Cropping skipped: this image has no channel named '{missing[0]}' for the crop region, "
                "so the full image was segmented."
            )
            return None
        return regions_for(loaded, self.recipe, info)

    def _crop_mapping(self, record) -> tuple[list[int] | None, list[str]]:
        """The crop region channels in this image's own channel order, found by name like the markers.

        Returns (channels, missing names). Channels are None when cropping is off or a region
        channel is missing from this image.
        """

        from cellquant.crop import crop_channels

        analysis = getattr(self, "_unswapped_recipe", None) or self.recipe
        if analysis.crop is None or not analysis.crop.enabled:
            return None, []
        mapped, missing = [], []
        for channel in crop_channels(analysis):
            index, reason = self._map_channel(record, int(channel))
            if reason == "not in this image":
                missing.append(self._channel_name(int(channel)))
            mapped.append(index)
        return (None, missing) if missing else (mapped, [])

    def set_full_image(self, image_ids: list[str], full: bool, recipe_ids: list[str] | None = None) -> None:
        """Segment these images in full even when the analysis crops to the region of interest."""

        targets = [self._analysis(recipe_id) for recipe_id in (recipe_ids or [self.recipe.recipe_id])]
        for image_id in image_ids:
            self.experiment.image(image_id)
            for item in targets:
                entry = item.plan.get(image_id) or PlanEntry()
                entry.full_image = True if full else None
                self._store_entry(item, image_id, entry)
        self.save()

    def crop_warnings(self) -> list[str]:
        """Warnings about the channels chosen for cropping (see ``cellquant.crop.crop_channel_warnings``)."""

        from cellquant.crop import crop_channel_warnings

        recipe = getattr(self, "_unswapped_recipe", None) or self.recipe
        if recipe.crop is None or not recipe.crop.enabled:
            return []
        return crop_channel_warnings(recipe, {channel.channel_index: channel.channel_name for channel in self.experiment.channels})

    def _load_record(self, record) -> LoadedImage:
        return load_record_image(
            record,
            z_mode=self.recipe.z_stack,
            z_index=self.recipe.z_index,
            experiment_dir=self.directory,
        )

    def _load_display(self, record, result: ImageResult | None = None) -> LoadedImage:
        """The image as the viewer shows it.

        With a result: the way that result was segmented (a max projection, the
        one slice, or the stack), so its objects lie on what was processed.
        Without one: every Z slice, so the stack can be scrolled.

        The last few images are kept in memory, so going back to one (or to one
        read ahead by ``preload_display``) is instant.
        """

        mode, index = display_z(result)
        if mode is not None:
            kwargs = {"z_mode": mode, "z_index": index, "as_analyzed": True}
        else:
            kwargs = {"z_mode": self.recipe.z_stack, "z_index": self.recipe.z_index}
        try:
            stat = self.source_path(record).stat()
            key = (record.image_id, record.position, record.pixel_size_x, record.pixel_size_y, record.pixel_size_z,
                   stat.st_mtime_ns, stat.st_size, tuple(sorted(kwargs.items())))
        except OSError:
            key = None  # unreadable: let the loader report it
        if key is not None:
            with self._display_lock:
                hit = self._display_cache.get(key)
                if hit is not None:
                    self._display_cache.move_to_end(key)
                    return hit
        loaded = load_record_display(record, experiment_dir=self.directory, **kwargs)
        if key is not None:
            with self._display_lock:
                self._display_cache[key] = loaded
                self._display_cache.move_to_end(key)
                while len(self._display_cache) > _DISPLAY_CACHE_IMAGES or (
                    len(self._display_cache) > 1 and sum(v.data.nbytes for v in self._display_cache.values()) > _DISPLAY_CACHE_BYTES
                ):
                    self._display_cache.popitem(last=False)
        return loaded

    def preload_display(self, record, result: ImageResult | None = None) -> None:
        """Read an image ahead of time (call off the interface thread); errors are ignored."""

        try:
            self._load_display(record, result=result)
        except Exception:  # noqa: BLE001 - only a head start; the real load reports any problem
            pass

    def source_path(self, record) -> Path:
        """The image file this record reads (its own copy inside the experiment, when it has one)."""

        return resolve_source_path(record, self.directory)

    def _fingerprint(self, record) -> tuple[str, str]:
        path = self.source_path(record)
        stat = path.stat()
        signature = f"{stat.st_mtime_ns}:{stat.st_size}"
        if record.file_signature == signature and record.content_hash:
            return signature, record.content_hash
        return file_fingerprint(path)

    def _ensure_run(self, records, fresh: bool = False) -> None:
        if self.run_dir is not None and not fresh:
            return
        self._touch_recipe()
        channels = [self.input_channel_names(item.image_id) for item in records]
        record, run_dir = start_run(self.experiment, self.recipe, records, channels)
        self.run_record = record
        self.run_dir = run_dir
        self.run_log = RunLog(run_dir)
        self.experiment.latest_run_id = record.run_id
        extra = self.extra_channel_names()
        if extra:
            from cellquant.hardware import add_log_note

            add_log_note(extra_channels_log_line(extra, self.active_analysis().name))
        if any(item.z_planes > 1 for item in records):
            from cellquant.hardware import add_log_note, z_mode_log_line

            add_log_note(z_mode_log_line(self.recipe.z_stack, self.active_analysis().name))

    def _load_bound_recipe(self) -> Recipe:
        path = self._recipe_path()
        if path.is_file():
            recipe = load_recipe(path)
        else:
            recipe = Recipe(
                recipe_id=f"recipe_{self.experiment.experiment_id[-8:]}",
                recipe_name="Recipe",
                software_version=__version__,
                object_set={
                    "name": "Objects",
                    "segmentation_channel": 0,
                    "algorithm": "cellpose",
                    "parameters": {},
                },
            )
        if not recipe.recipe_id:
            recipe.recipe_id = f"recipe_{self.experiment.experiment_id[-8:]}"
        return recipe

    def _recipe_path(self) -> Path:
        recipe_id = self.recipe.recipe_id if hasattr(self, "recipe") and self.recipe.recipe_id else None
        if recipe_id is None and self.experiment.recipe_id:
            recipe_id = self.experiment.recipe_id
        name = recipe_id or "recipe"
        return self.directory / "recipes" / f"{name}.yaml"

    def _touch_recipe(self) -> None:
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc).isoformat()
        if not self.recipe.created_at:
            self.recipe.created_at = now
        self.recipe.modified_at = now
        self.recipe.software_version = __version__
        if not self.recipe.recipe_id:
            self.recipe.recipe_id = f"recipe_{self.experiment.experiment_id[-8:]}"

    # -- analyses: several settings (for example one per channel) on the same images ----------------

    def analyses(self) -> list[AnalysisRecord]:
        """The analyses on the list (removed ones are kept on file but not listed)."""

        return [item for item in self.experiment.analyses if not item.removed]

    def active_analysis(self) -> AnalysisRecord:
        self._ensure_analyses()
        for item in self.experiment.analyses:
            if item.recipe_id == self.recipe.recipe_id:
                return item
        # The settings were given a new identity from outside (an old-style recipe file): adopt it.
        item = self.experiment.analyses[0] if len(self.experiment.analyses) == 1 and not self.experiment.analyses[0].removed else None
        if item is not None:
            item.recipe_id = self.recipe.recipe_id or item.recipe_id
            return item
        item = AnalysisRecord(recipe_id=self.recipe.recipe_id, name=self._unique_name("Analysis"), working_folder=self._new_working_folder(self.recipe.recipe_id))
        self.experiment.analyses.append(item)
        return item

    def add_analysis(self, name: str, recipe: Recipe | dict | None = None, *, activate: bool = True) -> str:
        """Add an analysis of the same images: a copy of the current settings, or the settings given.

        Returns its id. Its results are kept apart from every other analysis's.
        """

        import uuid

        source = load_recipe(recipe) if recipe is not None else self.recipe
        new_id = f"recipe_{uuid.uuid4().hex[:8]}"
        data = source.model_dump(mode="json")
        name = self._unique_name(name.strip() or "Analysis")
        data.update(recipe_id=new_id, recipe_name=name, created_at=None, modified_at=None)
        created = load_recipe(data)
        save_recipe(created, self.directory / "recipes" / f"{new_id}.yaml")
        self.experiment.analyses.append(
            AnalysisRecord(recipe_id=new_id, name=name, working_folder=self._new_working_folder(new_id))
        )
        if activate:
            self.switch_analysis(new_id)
        else:
            self.save()
        return new_id

    def switch_analysis(self, recipe_id: str) -> None:
        """Make another analysis active: its settings, its results and its review state."""

        target = self._analysis(recipe_id)
        if recipe_id == self.recipe.recipe_id:
            return
        self.save()
        current = self.active_analysis()
        current.image_states = {
            record.image_id: {name: str(getattr(record, name) or "") for name in IMAGE_STATE_FIELDS}
            for record in self.experiment.images
        }
        current.latest_run_id = self.experiment.latest_run_id
        path = self.directory / "recipes" / f"{recipe_id}.yaml"
        restored_excluded = []
        self.recipe = load_recipe(path) if path.is_file() else self.recipe.model_copy(update={"recipe_id": recipe_id})
        self.recipe.recipe_id = recipe_id
        for record in self.experiment.images:
            state = target.image_states.get(record.image_id, {})
            record.processing_status = state.get("processing_status") or "not_analyzed"
            record.last_result = state.get("last_result", "")
            record.last_message = state.get("last_message", "")
            record.approved_settings_sha256 = state.get("approved_settings_sha256", "")
            if not record.include:
                record.processing_status = "excluded"
            elif record.processing_status == "excluded":
                restored_excluded.append(record)  # included again while another analysis was shown
        self.experiment.latest_run_id = target.latest_run_id
        self.experiment.recipe_id = recipe_id
        self.last_results.clear()
        self._session_images.clear()
        self._segmentation_ids = {}
        self.run_record = None
        self.run_dir = None
        self.run_log = None
        for record in restored_excluded:
            record.processing_status = "analyzed" if self.has_result(record.image_id) else "not_analyzed"
        self.save()

    def rename_analysis(self, recipe_id: str, name: str) -> None:
        item = self._analysis(recipe_id)
        name = name.strip()
        if not name:
            raise CellQuantError("An analysis needs a name.")
        if name != item.name:
            item.name = self._unique_name(name)
        if recipe_id == self.recipe.recipe_id:
            self.recipe.recipe_name = item.name
        self.save()

    def remove_analysis(self, recipe_id: str) -> None:
        """Take an analysis off the list. Its settings and results stay in the experiment folder."""

        if len(self.analyses()) <= 1:
            raise CellQuantError("An experiment keeps at least one analysis.")
        item = self._analysis(recipe_id)
        if recipe_id == self.recipe.recipe_id:
            other = next(entry for entry in self.analyses() if entry.recipe_id != recipe_id)
            self.switch_analysis(other.recipe_id)
        item.removed = True
        self.save()

    def analyses_for_channels(self, channels: list[int] | None = None) -> list[str]:
        """One analysis per channel: the current settings, finding objects in each channel in turn.

        A channel the current analysis (or another with the same settings) already finds objects in
        is not added again. Returns the ids of the analyses for these channels, in channel order.
        The active analysis does not change.
        """

        wanted = [channel.channel_index for channel in self.experiment.channels] if channels is None else list(channels)
        names = {channel.channel_index: channel.channel_name for channel in self.experiment.channels}
        base = self.recipe.model_dump(mode="json")
        ids = []
        for channel in wanted:
            data = dict(base)
            data["object_set"] = {**base["object_set"], "segmentation_channel": int(channel)}
            existing = self._analysis_with_settings(load_recipe({**data, "recipe_id": None}))
            if existing is not None:
                ids.append(existing)
                continue
            ids.append(self.add_analysis(f"Objects in {names.get(channel, f'channel {channel + 1}')}", data, activate=False))
        return ids

    def run_analyses(
        self,
        recipe_ids: list[str] | None = None,
        image_ids: list[str] | None = None,
        *,
        on_progress=None,
        should_continue=None,
        on_analysis=None,
        work: list[tuple[str, list[str]]] | None = None,
        fresh: bool = False,
        continuing: bool = False,
    ) -> list[BatchReport]:
        """Run each analysis over the same images, one after another. The active analysis is restored.

        ``on_progress(index, total, filename, status)`` counts across all analyses; ``filename`` is
        prefixed with the analysis name. ``on_analysis(index, total, name)`` is called as each starts.
        Stopping ends the current analysis's run (finished images are kept) and skips the rest.
        ``work`` gives each analysis's images instead; ``continuing``: they are the rest of the unfinished
        run. ``fresh`` finds the objects again instead of reusing saved ones.
        """

        if work is None:
            chosen = [item.recipe_id for item in self.analyses()] if recipe_ids is None else list(recipe_ids)
            for recipe_id in chosen:
                self._analysis(recipe_id)
            # Without a list of images, each analysis runs the images its plan ticks.
            work = [(recipe_id, list(image_ids) if image_ids is not None else self.planned_images(recipe_id)) for recipe_id in chosen]
        else:
            known = {item.recipe_id for item in self.analyses()}
            listed = {record.image_id for record in self.experiment.images}
            work = [(recipe_id, [image for image in images if image in listed]) for recipe_id, images in work if recipe_id in known]
        original = self.recipe.recipe_id
        work = self._sources_first([(recipe_id, images) for recipe_id, images in work if images])
        total = sum(len(images) for _recipe_id, images in work)
        reports: list[BatchReport] = []
        runs: dict[str, tuple] = {}  # analysis -> its run of this batch (folder, record, log)
        offset = 0
        owner = self._start_journal(work, continuing=continuing)
        stopped = False
        completed = False
        self._fresh_segmentation = fresh
        try:
            for position, (recipe_id, images) in enumerate(work):
                if should_continue is not None and not should_continue():
                    stopped = True
                    break
                self.switch_analysis(recipe_id)
                name = self.active_analysis().name
                if on_analysis is not None:
                    on_analysis(position + 1, len(work), name)

                def progress_across(index, _count, filename, status, offset=offset, label=name):
                    if on_progress is not None:
                        on_progress(offset + index, total, f"{label}: {filename}", status)

                offset += len(images)
                report = self.run_images(images, on_progress=progress_across, should_continue=should_continue)
                reports.append(report)
                runs[recipe_id] = (self.run_dir, self.run_record, self.run_log)
                if report.cancelled:
                    stopped = True
                    break
            if not stopped:
                self._measure_overlaps_again(work, reports, runs)
            completed = True  # reached the end, or stopped with Cancel; not an error
        finally:
            self._fresh_segmentation = False
            self._end_journal(owner, finished=completed and not stopped, cancelled=completed)
            if original and original != self.recipe.recipe_id and any(item.recipe_id == original for item in self.analyses()):
                self.switch_analysis(original)
        return reports

    def _overlap_sources_of(self, recipe_id: str) -> list[str]:
        try:
            return overlap_sources(self._recipe_of(recipe_id).measurements)
        except Exception:  # noqa: BLE001 - settings that cannot be read compare with nothing
            return []

    def _sources_first(self, work: list[tuple[str, list[str]]]) -> list[tuple[str, list[str]]]:
        """The analyses in an order that finds objects before a marker of another analysis is compared
        with them. Analyses that compare with each other keep their order (see _measure_overlaps_again)."""

        ids = [recipe_id for recipe_id, _images in work]
        needs = {recipe_id: [source for source in self._overlap_sources_of(recipe_id) if source in ids] for recipe_id in ids}
        if not any(needs.values()):
            return work
        ordered: list[tuple[str, list[str]]] = []
        left = list(work)
        while left:
            placed = {recipe_id for recipe_id, _images in ordered}
            ready = next((entry for entry in left if all(source in placed for source in needs[entry[0]])), left[0])
            ordered.append(ready)
            left.remove(ready)
        return ordered

    def _measure_overlaps_again(
        self,
        work: list[tuple[str, list[str]]],
        reports: list[BatchReport] | None = None,
        runs: dict[str, tuple] | None = None,
    ) -> None:
        """After a batch of several analyses: a marker compared with the objects of an analysis that ran
        later in the batch is measured again against the objects that analysis has now. The image's
        saved objects are used (nothing is found again), and its results in the run of this batch, its
        status and the batch's report are replaced, so nothing keeps saying the marker was not measured."""

        ids = [recipe_id for recipe_id, _images in work]
        fresh, self._fresh_segmentation = getattr(self, "_fresh_segmentation", False), False
        try:
            for position, (recipe_id, images) in enumerate(work):
                if not any(source in ids[position + 1 :] for source in self._overlap_sources_of(recipe_id)):
                    continue
                self.switch_analysis(recipe_id)
                run = (runs or {}).get(recipe_id)
                report = reports[position] if reports is not None and position < len(reports) else None
                if run is None or run[0] is None or report is None:
                    for index, image_id in enumerate(images):
                        progress.update(f"Measuring markers again: image {index + 1} of {len(images)}", index, len(images))
                        self.recall(image_id)
                    self.save()
                    continue
                self.run_dir, self.run_record, self.run_log = run
                jobs = {job.image_id: job for job in report.jobs}
                for index, image_id in enumerate(images):
                    job = jobs.get(image_id)
                    if job is None or job.status == "Failure":
                        continue
                    progress.update(f"Measuring markers again: image {index + 1} of {len(images)}", index, len(images))
                    record = self.experiment.image(image_id)
                    said = f"{record.filename}: {job.message}"
                    try:
                        result = self.run_image(image_id, persist=True, new_run=False)
                    except AnalysisCancelled:
                        raise
                    except Exception:  # noqa: BLE001 - what the run saved for this image stays
                        continue
                    if job.message and said in self.run_record.warnings:
                        self.run_record.warnings.remove(said)  # what the first pass said about this image
                    self.run_log.write(
                        record.filename, "markers", "Measured again: the objects its markers are compared with were found later in this batch."
                    )
                    job.status, job.message = _job_status(result)
                    job.qc_status = result.qc.status
                finish_run(self.run_dir, self.run_record, self.run_record.processing_status)
                self.save()
        finally:
            self._fresh_segmentation = fresh

    def export_all(self, directory: str | Path, *, group_by: str | None = None, unit: str | None = None) -> Path:
        """Export every analysis that has results, one folder each, and one table of all image summaries."""

        import re

        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        original = self.recipe.recipe_id
        summaries, skipped, used = [], [], set()
        try:
            for item in self.analyses():
                self.switch_analysis(item.recipe_id)
                slug = re.sub(r"[^A-Za-z0-9._-]+", "_", item.name).strip("_") or item.recipe_id
                while slug in used:
                    slug += "_"
                used.add(slug)
                if not self._results_for_export():
                    skipped.append(item.name)
                    continue
                folder = self.export(destination / slug, group_by=group_by, unit=unit)
                table = pd.read_csv(folder / "image_summary.csv")
                table.insert(0, "segmentation_channel", self._segmentation_channel_labels(table, item.recipe_id))
                table.insert(0, "analysis", item.name)
                summaries.append(table)
        finally:
            if original != self.recipe.recipe_id:
                self.switch_analysis(original)
        if not summaries:
            raise CellQuantError("There are no results to export yet.")
        combined = pd.concat(summaries, ignore_index=True)
        combined.to_csv(destination / "all_analyses_image_summary.csv", index=False)
        if group_by:
            grouped = [grouped_summary(frame.drop(columns=["analysis", "segmentation_channel"]), group_by).assign(analysis=frame["analysis"].iloc[0]) for frame in summaries]
            pd.concat(grouped, ignore_index=True).to_csv(destination / f"all_analyses_grouped_by_{group_by}.csv", index=False)
        note = destination / "analyses_not_exported.txt"
        if skipped:
            note.write_text("These analyses have no results yet, so they were not exported:\n" + "\n".join(skipped) + "\n", encoding="utf-8")
        elif note.is_file():
            note.unlink()
        return destination

    # -- plan: which images each analysis runs on, and per-image channels ------------------------

    def is_planned(self, image_id: str, recipe_id: str | None = None) -> bool:
        """Whether this analysis runs this image: included, and not unticked in its plan."""

        record = self.experiment.image(image_id)
        entry = self._analysis(recipe_id or self.recipe.recipe_id).plan.get(image_id)
        return bool(record.include) and not (entry is not None and entry.run is False)

    def planned_images(self, recipe_id: str | None = None) -> list[str]:
        return [record.image_id for record in self.experiment.images if self.is_planned(record.image_id, recipe_id)]

    def set_planned(self, image_ids: list[str], run: bool, recipe_ids: list[str] | None = None) -> None:
        """Tick (run=True) or untick these images in these analyses (all listed ones when not given).

        Ticking an image that is left out of the experiment also includes it again.
        """

        targets = [self._analysis(recipe_id) for recipe_id in (recipe_ids or [item.recipe_id for item in self.analyses()])]
        for image_id in image_ids:
            record = self.experiment.image(image_id)
            if run and not record.include:
                self.set_included(image_id, True)
            for item in targets:
                entry = item.plan.get(image_id) or PlanEntry()
                entry.run = None if run else False
                self._store_entry(item, image_id, entry)
        self.save()

    def set_plan_channel(self, image_ids: list[str], channel: int | None, recipe_ids: list[str] | None = None) -> None:
        """Find objects in ``channel`` (an index in each image's own channels) for these images only.

        ``None`` goes back to the analysis's channel. Applies to the active analysis unless others are given.
        """

        targets = [self._analysis(recipe_id) for recipe_id in (recipe_ids or [self.recipe.recipe_id])]
        for image_id in image_ids:  # check every image before changing any
            record = self.experiment.image(image_id)
            count = record.number_of_channels or len(record.channel_names) or len(self.experiment.channels)
            if channel is not None and not 0 <= int(channel) < max(count, 1):
                label = record.relative_path or record.filename
                raise CellQuantError(f"{label} has {count} channels; channel {int(channel) + 1} does not exist.")
        for image_id in image_ids:
            for item in targets:
                entry = item.plan.get(image_id) or PlanEntry()
                entry.channel = None if channel is None else int(channel)
                self._store_entry(item, image_id, entry)
        self.save()

    def image_channel_names(self, image_id: str) -> list[str]:
        """The channel names of this image: from its file, else the experiment's channel list by position."""

        record = self.experiment.image(image_id)
        if record.channel_names:
            return [str(name) for name in record.channel_names]
        listed = [channel.channel_name for channel in sorted(self.experiment.channels, key=lambda item: item.channel_index)]
        count = record.number_of_channels or len(listed)
        return [str(listed[i]) if i < len(listed) and listed[i] else f"Channel {i + 1}" for i in range(count)]

    def set_plan_channel_by_name(self, image_ids: list[str], name: str | None, recipe_ids: list[str] | None = None) -> list[str]:
        """Find objects in the channel called ``name`` in each of these images (its own position for each).

        ``None`` goes back to the analysis's channel. Returns the ids of images with no channel of
        that name; those are left unchanged. Applies to the active analysis unless others are given.
        """

        targets = [self._analysis(recipe_id) for recipe_id in (recipe_ids or [self.recipe.recipe_id])]
        found: dict[str, int | None] = {}
        missing: list[str] = []
        for image_id in image_ids:  # check every image before changing any
            if name is None:
                found[image_id] = None
                continue
            names = self.image_channel_names(image_id)
            if name in names:
                found[image_id] = names.index(name)
            else:
                missing.append(image_id)
        for image_id, channel in found.items():
            for item in targets:
                entry = item.plan.get(image_id) or PlanEntry()
                entry.channel = channel
                self._store_entry(item, image_id, entry)
        self.save()
        return missing

    def group_plan_channel(self, image_ids: list[str], recipe_id: str | None = None):
        """The channel name all these images are set to find objects in, ``None`` when none is set,
        ``"mixed"`` when they differ (or only some are set)."""

        plan = self._analysis(recipe_id or self.recipe.recipe_id).plan
        chosen = set()
        for image_id in image_ids:
            entry = plan.get(image_id)
            if entry is None or entry.channel is None:
                chosen.add(None)
                continue
            names = self.image_channel_names(image_id)
            chosen.add(names[entry.channel] if entry.channel < len(names) else f"Channel {entry.channel + 1}")
        if not chosen or chosen == {None}:
            return None
        return chosen.pop() if len(chosen) == 1 else "mixed"

    def segmentation_channel_for(self, image_id: str, recipe_id: str | None = None) -> tuple[int, str]:
        """The channel this analysis finds objects in for this image, and why.

        Reasons: ``"chosen for this image"``; ``"analysis"`` (the analysis's channel); ``"same name"``
        (the image lists that channel's name at another position); ``"not in this image"`` (its
        layout has no channel of that name, so the position is used: worth checking).
        """

        recipe_id = recipe_id or self.recipe.recipe_id
        record = self.experiment.image(image_id)
        entry = self._analysis(recipe_id).plan.get(image_id)
        if entry is not None and entry.channel is not None:
            return int(entry.channel), "chosen for this image"
        return self._map_channel(record, int(self._recipe_of(recipe_id).object_set.segmentation_channel))

    def _map_channel(self, record, index: int) -> tuple[int, str]:
        """A channel of the experiment's channel list, found in this image by its name in the file.

        Images with another channel layout (the same channels in another order) then use the right
        channel. When the image has no channel of that name, the position is kept.
        """

        reference = self._reference_channel_names()
        names = list(record.channel_names)
        if reference and names and names != reference and index < len(reference):
            wanted = reference[index]
            if wanted in names:
                found = names.index(wanted)
                return found, ("same name" if found != index else "analysis")
            return index, "not in this image"
        return index, "analysis"

    def display_channels(self, record, n_channels: int) -> list[int | None]:
        """For each channel position in this image's file: the experiment channel it is, or None.

        Matched by the names stored in the file, as for analysis, so an image with another channel
        layout shows each layer under the right name. None: the file names a channel the experiment's
        list does not have.
        """

        reference = self._reference_channel_names()
        names = list(record.channel_names)
        known = {channel.channel_index for channel in self.experiment.channels}
        if not reference or not names or names == reference:
            return [index if index in known else None for index in range(n_channels)]
        owners: list[int | None] = []
        for position in range(n_channels):
            name = names[position] if position < len(names) else None
            owners.append(reference.index(name) if name in reference else None)
        return owners

    def measurement_channels_for(self, image_id: str, recipe_id: str | None = None) -> dict[str, tuple[int, str]]:
        """For each measurement of this analysis: the channel it reads in this image, and why."""

        record = self.experiment.image(image_id)
        recipe = self._recipe_of(recipe_id or self.recipe.recipe_id)
        return {item.id: self._map_channel(record, int(item.channel)) for item in recipe.measurements}

    def plan_status(self, image_id: str, recipe_id: str | None = None) -> str:
        """For the Plan dock: 'not planned', 'not run', 'analyzed', 'reviewed', 'approved', 'needs attention' or 'failed'."""

        recipe_id = recipe_id or self.recipe.recipe_id
        if not self.is_planned(image_id, recipe_id):
            return "not planned"
        record = self.experiment.image(image_id)
        if recipe_id == self.recipe.recipe_id:
            status, last = record.processing_status, record.last_result
        else:
            state = self._analysis(recipe_id).image_states.get(image_id, {})
            status, last = state.get("processing_status", "not_analyzed"), state.get("last_result", "")
        if last == "Failure":
            return "failed"
        return {"not_analyzed": "not run", "excluded": "not run", "needs_attention": "needs attention"}.get(status, status)

    def _store_entry(self, item: AnalysisRecord, image_id: str, entry: PlanEntry) -> None:
        if entry.run is None and entry.channel is None and not entry.full_image:
            item.plan.pop(image_id, None)
        else:
            item.plan[image_id] = entry

    def _recipe_of(self, recipe_id: str) -> Recipe:
        if recipe_id == self.recipe.recipe_id:
            return self.recipe
        path = self.directory / "recipes" / f"{recipe_id}.yaml"
        if not path.is_file():
            return self.recipe
        stamp = path.stat().st_mtime_ns
        cache = self.__dict__.setdefault("_recipe_files", {})
        if cache.get(recipe_id, (None,))[0] != stamp:
            cache[recipe_id] = (stamp, load_recipe(path))
        return cache[recipe_id][1]

    def _reference_channel_names(self) -> list[str]:
        """File channel names of the layout the experiment's channel list was made from."""

        expected = len(self.experiment.channels)
        for record in self.experiment.images:
            if record.channel_names and len(record.channel_names) == expected:
                return list(record.channel_names)
        return []

    @contextmanager
    def _image_settings(self, record):
        """Analyze this image with its own channels: the segmentation channel chosen for it (or the
        channel of the same name), and each marker read from the channel of the same name."""

        if getattr(self, "_unswapped_recipe", None) is not None:
            yield  # already analyzing this image with its own channels: never map twice
            return
        from cellquant.crop import crop_channels

        crop_mapped, _missing = self._crop_mapping(record)
        channel, _reason = self.segmentation_channel_for(record.image_id)
        measured = {item.id: self._map_channel(record, int(item.channel))[0] for item in self.recipe.measurements}
        extra, skipped = self.extra_channels_for(record.image_id)
        own_cutoffs = self.recipe.for_image(record.image_id)  # each marker at this image's cutoff
        same = channel == self.recipe.object_set.segmentation_channel and all(
            measured[item.id] == item.channel for item in self.recipe.measurements
        ) and (crop_mapped is None or crop_mapped == crop_channels(self.recipe)) and own_cutoffs is self.recipe and (
            not skipped and extra == extra_channel_indices(self.recipe.object_set.parameters)
        )
        if same:
            yield
            return
        saved = self.recipe
        changed = own_cutoffs.model_copy(deep=True)
        changed.object_set.segmentation_channel = channel
        changed.object_set.parameters = _with_extra_channels(changed.object_set.parameters, extra, skipped)
        for item in changed.measurements:
            item.channel = measured[item.id]
        if crop_mapped is not None and changed.crop is not None:
            changed.crop.channels = list(crop_mapped)  # the region channels, by name in this image
        self.recipe = changed
        self._unswapped_recipe = saved
        try:
            yield
        finally:
            self.recipe = saved
            self._unswapped_recipe = None

    def segmented_channel_name(self, image_id: str, result: ImageResult | None = None) -> str:
        """The name, as the viewer shows it, of the channel this image's objects are found in.

        With a ``result``: the channel that result's objects were found in. Folder and file names,
        and ``segmented_channels.csv``, carry this name.
        """

        index = None
        if result is not None:
            try:
                index = int(result.provenance.get("segmentation_channel"))
            except (TypeError, ValueError):
                index = None
        try:
            record = self.experiment.image(image_id)
            if index is None:
                index, _reason = self.segmentation_channel_for(image_id)
            names = self.shown_channel_names(record) or self.image_channel_names(image_id)
        except Exception:  # noqa: BLE001 - an image the experiment no longer lists: the analysis's channel
            return self._channel_name(int(self.recipe.object_set.segmentation_channel) if index is None else index)
        return str(names[index]) if 0 <= index < len(names) and names[index] else f"Channel {index + 1}"

    def extra_channels_for(self, image_id: str, recipe_id: str | None = None) -> tuple[list[int], list[str]]:
        """The extra input channels of this analysis in this image, and the names of those it lacks.

        Cellpose-SAM reads them together with the image's source channel. Like the markers, each is
        found by its name in the file, so an image with another channel layout uses the right
        channel. Left out: a channel this image does not have (its name is returned, and the result
        carries a warning), and the image's own source channel. At most two are used.
        """

        recipe_id = recipe_id or self.recipe.recipe_id
        analysis = self._recipe_of(recipe_id)
        if recipe_id == self.recipe.recipe_id:
            analysis = getattr(self, "_unswapped_recipe", None) or analysis
        wanted = extra_channel_indices(analysis.object_set.parameters)
        if not wanted or analysis.object_set.algorithm != "cellpose":
            return [], []
        record = self.experiment.image(image_id)
        entry = self._analysis(recipe_id).plan.get(image_id) if self.experiment.analyses else None
        if entry is not None and entry.channel is not None:
            source = int(entry.channel)
        else:
            source = self._map_channel(record, int(analysis.object_set.segmentation_channel))[0]
        count = record.number_of_channels or len(record.channel_names or ()) or None
        mapped: list[int] = []
        missing: list[str] = []
        for wanted_index in wanted:
            index, reason = self._map_channel(record, wanted_index)
            if reason == "not in this image" or (count is not None and index >= count):
                missing.append(self._channel_name(wanted_index))
            elif index != source and index not in mapped:
                mapped.append(index)
        return mapped[: MAX_INPUT_CHANNELS - 1], missing

    def extra_channel_names(self, recipe_id: str | None = None) -> list[str]:
        """The names of this analysis's extra input channels ([] when it has none, or is not Cellpose)."""

        recipe_id = recipe_id or self.recipe.recipe_id
        analysis = self._recipe_of(recipe_id)
        if recipe_id == self.recipe.recipe_id:
            analysis = getattr(self, "_unswapped_recipe", None) or analysis
        if analysis.object_set.algorithm != "cellpose":
            return []
        return [self._channel_name(index) for index in extra_channel_indices(analysis.object_set.parameters)]

    def input_channel_names(self, image_id: str, result: ImageResult | None = None) -> list[str]:
        """The names of the channels this image's objects are found from: the source channel first,
        then any extra input channels. With a ``result``: the channels that result was found from.

        Folder and file names, and ``segmented_channels.csv``, carry these names.
        """

        names = [self.segmented_channel_name(image_id, result)]
        try:
            if result is not None:
                extra = [int(index) for index in result.provenance.get("segmentation_extra_channels") or ()]
            else:
                extra, _missing = self.extra_channels_for(image_id)
            record = self.experiment.image(image_id)
            shown = self.shown_channel_names(record) or self.image_channel_names(image_id)
        except Exception:  # noqa: BLE001 - an image the experiment no longer lists: only the source channel
            return names
        for index in extra:
            names.append(str(shown[index]) if 0 <= index < len(shown) and shown[index] else f"Channel {index + 1}")
        return names

    def _segmentation_channel_labels(self, table, recipe_id: str) -> list[str]:
        """The name of the channel objects were found in, per row: this image's own channel name."""

        labels = []
        for image_id in table["image_id"] if "image_id" in table.columns else [None] * len(table):
            try:
                index, reason = self.segmentation_channel_for(str(image_id), recipe_id)
                names = self.image_channel_names(str(image_id))
                if reason == "chosen for this image" and index < len(names):
                    labels.append(names[index])
                else:
                    labels.append(self._channel_name(self._recipe_of(recipe_id).object_set.segmentation_channel))
            except Exception:  # noqa: BLE001 - unknown image: fall back to the analysis's channel
                labels.append(self._channel_name(self._recipe_of(recipe_id).object_set.segmentation_channel))
        return labels

    def _channel_name(self, index: int) -> str:
        for channel in self.experiment.channels:
            if channel.channel_index == index:
                return channel.channel_name
        return f"Channel {index + 1}"

    def _ensure_analyses(self) -> None:
        """Experiments saved before analyses existed have one: the current settings and results."""

        if self.experiment.analyses or not hasattr(self, "recipe"):
            return
        name = self.recipe.recipe_name if self.recipe.recipe_name and self.recipe.recipe_name != "Recipe" else "Analysis 1"
        self.experiment.analyses.append(
            AnalysisRecord(
                recipe_id=self.recipe.recipe_id,
                name=name,
                working_folder="working",
                latest_run_id=self.experiment.latest_run_id,
                owns_legacy=True,
            )
        )

    def _analysis(self, recipe_id: str) -> AnalysisRecord:
        self._ensure_analyses()
        for item in self.analyses():
            if item.recipe_id == recipe_id:
                return item
        raise KeyError(recipe_id)

    def _analysis_with_settings(self, recipe: Recipe) -> str | None:
        wanted = recipe.content_hash()
        if self.recipe.content_hash() == wanted:
            return self.recipe.recipe_id
        for item in self.analyses():
            path = self.directory / "recipes" / f"{item.recipe_id}.yaml"
            if item.recipe_id != self.recipe.recipe_id and path.is_file() and load_recipe(path).content_hash() == wanted:
                return item.recipe_id
        return None

    def _owns_legacy(self) -> bool:
        """Whether the active analysis holds what was saved before analyses existed."""

        if not self.experiment.analyses:
            return True
        return self.active_analysis().owns_legacy

    def _recipe_belongs_here(self, recipe_id) -> bool:
        """Whether a saved run with this recipe id holds results of the active analysis."""

        if recipe_id == self.recipe.recipe_id:
            return True
        if not self._owns_legacy():
            return False
        # The original analysis also owns runs made before analyses existed (other or missing ids),
        # but never a run of another analysis, listed or removed.
        others = {item.recipe_id for item in self.experiment.analyses if item.recipe_id != self.recipe.recipe_id}
        return recipe_id not in others

    def _run_belongs_here(self, run_dir: Path) -> bool:
        import json

        try:
            recipe_id = json.loads((run_dir / "run.json").read_text(encoding="utf-8")).get("recipe_id")
        except (OSError, ValueError):
            return self._owns_legacy()
        return self._recipe_belongs_here(recipe_id)

    def _working_dir(self) -> Path:
        if not self.experiment.analyses:
            return self.directory / "working"
        return self.directory / Path(self.active_analysis().working_folder)

    @staticmethod
    def _new_working_folder(recipe_id: str) -> str:
        return f"analyses/{recipe_id}/working"

    def _unique_name(self, name: str) -> str:
        taken = {item.name for item in self.analyses()}
        if name not in taken:
            return name
        counter = 2
        while f"{name} ({counter})" in taken:
            counter += 1
        return f"{name} ({counter})"


def process_experiment(
    experiment_dir: str | Path,
    recipe: Recipe | dict | str | Path | None = None,
    image_ids: list[str] | None = None,
    on_progress=None,
) -> BatchReport:
    """Headless batch entry point. One image failure does not stop the rest."""

    controller = AnalysisController.open(experiment_dir)
    if recipe is not None:
        controller.set_recipe(recipe)
    return controller.run_images(image_ids, on_progress=on_progress)


# Marker fields that only set or choose cutoffs.
_CUTOFF_KEYS = ("threshold", "auto_method", "auto_percent", "image_thresholds", "cutoff_by", "cell_calls")


_NO_MASK = np.zeros((0, 0), dtype=np.int32)  # in place of the masks of a result given only for its tables


def _file_stamp(folder: Path, image_id: str) -> tuple | None:
    """When the image's saved table and mask in ``folder`` last changed (None: not there)."""

    from cellquant.storage import _safe, label_paths

    stamps = []
    for path in (folder / "measurements" / f"{_safe(image_id)}.csv", label_paths(folder, image_id)[0]):
        try:
            stat = path.stat()
        except OSError:
            return None
        stamps.append((stat.st_mtime_ns, stat.st_size))
    return tuple(stamps)


def _kept_but_cutoffs(stored, wanted: list[dict]) -> bool:
    """Whether the wanted marker definitions are the stored ones, in order, with some removed and
    cutoffs changed at most. Removing a marker only re-sorts the objects; nothing is measured."""

    if stored is None:
        return True  # saved before marker definitions were recorded: its table has the same markers
    if not isinstance(stored, list) or len(wanted) > len(stored):
        return False
    strip = lambda items: [{key: value for key, value in item.items() if key not in _CUTOFF_KEYS} for item in items]  # noqa: E731
    remaining = iter(strip(stored))
    return all(any(item == old for old in remaining) for item in strip(wanted))


def _counted_numbers(result: ImageResult | None) -> tuple | None:
    """Counted objects and each marker's positive count: what an approval vouches for."""

    if result is None:
        return None
    table = result.objects
    if "excluded" in table.columns:
        table = table.loc[~table["excluded"].astype(str).str.lower().isin(["true", "1"])]
    table = table.loc[~outside(table)]
    markers = [item.get("id") for item in result.provenance.get("classification_definitions") or []]
    return len(table), tuple(int((table[marker] == True).sum()) for marker in markers if marker in table.columns)  # noqa: E712


def _positive_calls(values: np.ndarray, cutoff: float, comparison: str) -> np.ndarray:
    return values >= cutoff if comparison == "at_least" else values > cutoff


_SEGMENTATION_SETTINGS = ("z_stack", "z_index", "z_stitch_threshold", "z_scale_brightness", "z_min_slices", "object_set")


def segmentation_settings(recipe, effective_z_index: int | None = None) -> dict:
    """The part of the settings that decides the objects (not measurements or thresholds)."""

    scientific = recipe.scientific_dict()
    settings = {key: scientific[key] for key in _SEGMENTATION_SETTINGS if key in scientific}
    if recipe.z_stack == "single_plane":
        settings["z_index"] = effective_z_index
    return settings


def _canonical(value) -> str:
    import json

    return json.dumps(value, sort_keys=True, default=str)


def _measured_at_other_size(provenance: dict, pixel_size_x: float | None, pixel_size_y: float | None, pixel_size_z: float | None) -> bool:
    """True when a result's recorded pixel sizes disagree with the sizes the image states.

    A size the image does not state (None) means "whatever the file says" and never makes a result out of date.
    X and Y count when stated; Z only for results analysed in 3D (a 2D result does not depend on the Z step).
    Results saved before sizes were recorded in them cannot be told, so they count as current."""

    if "pixel_size_x_um" not in provenance or "pixel_size_y_um" not in provenance:
        return False
    wanted = [("pixel_size_x_um", pixel_size_x), ("pixel_size_y_um", pixel_size_y)]
    if provenance.get("analysis_dimensions") == 3:
        wanted.append(("pixel_size_z_um", pixel_size_z))
    for key, stated in wanted:
        if stated is not None and not _same_numbers([provenance.get(key)], [stated]):
            return True
    return False


def _same_numbers(stored, current) -> bool:
    if not isinstance(stored, list) or len(stored) != len(current):
        return False
    for first, second in zip(stored, current, strict=True):
        if (first is None) != (second is None):
            return False
        if first is not None and abs(float(first) - float(second)) > 1e-9 * max(abs(float(first)), 1.0):
            return False
    return True


def _safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_." else "_" for character in value)


def _shape_problem(mask: tuple, wanted: tuple) -> str:
    """Why a mask does not fit the image as step 2 reads it."""

    if mask[-2:] != wanted[-2:]:
        return f"the mask is {mask[-1]} x {mask[-2]} pixels but the image is {wanted[-1]} x {wanted[-2]}."
    if len(mask) == 2:
        return (
            "the mask is flat (one plane) but step 2 reads this image as a stack. "
            "Set Z-stack mode to 2D: max projection or 2D: one slice, then load again."
        )
    if len(wanted) == 2:
        return (
            f"the mask has {mask[0]} planes but step 2 reads this image as one plane. "
            "Set Z-stack mode to 2D + stitching or True 3D, then load again."
        )
    return f"the mask has {mask[0]} planes but the image has {wanted[0]}."


def _job_status(result: ImageResult) -> tuple[str, str]:
    if result.qc.status == "success":
        return "Success", ""
    message = "; ".join(result.qc.warnings) or "Analysis completed with a warning."
    return "Warning", message


def _clamp(start: int, stop: int, limit: int) -> tuple[int, int]:
    start = max(0, min(int(start), limit))
    stop = max(start + 1, min(int(stop), limit)) if limit else start
    return start, stop


def _with_extra_channels(parameters: dict | None, extra: list[int], skipped: list[str]) -> dict:
    """Object-finding settings with these extra input channels (and the names of skipped ones);
    the keys are left out when empty, so settings without extra channels keep their content."""

    changed = {key: value for key, value in (parameters or {}).items() if key not in ("extra_channels", "extra_channels_skipped")}
    if extra:
        changed["extra_channels"] = [int(index) for index in extra]
    if skipped:
        changed["extra_channels_skipped"] = [str(name) for name in skipped]
    return changed


def extra_channels_log_line(names: list[str], analysis: str) -> str:
    """The Run log line that says a run finds objects from more than the source channel."""

    listed = " and ".join(names)
    return (
        f"Extra input channel{'s' if len(names) != 1 else ''} for this run ({analysis}): {listed}. "
        "Cellpose-SAM reads " + ("them" if len(names) != 1 else "it") + " together with each image's source channel."
    )


def _details_to_keep(result: ImageResult) -> dict:
    """Segmentation details that later measurements of the same labels still report."""

    return segmentation_details_of(result)


def display_z(result: ImageResult | None) -> tuple[str | None, int | None]:
    """The Z handling a result was segmented with, as (mode, slice); (None, None) when unknown or flat."""

    if result is None:
        return None, None
    provenance = result.provenance or {}
    mode = provenance.get("z_handling")
    if mode not in Z_MODES:
        return None, None
    index = provenance.get("z_index")
    return mode, int(index) if mode == "single_plane" and index is not None else None
