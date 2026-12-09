"""Typed analysis recipe.

A recipe stores scientific settings only. Manual edits and image paths belong
to an analysis run, not to the recipe.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from cellquant.errors import RecipeValidationError

RESERVED_COLUMN_NAMES = frozenset(
    {
        "experiment_id",
        "run_id",
        "sample_name",
        "image_id",
        "filename",
        "object_set",
        "object_id",
        "centroid_x",
        "centroid_y",
        "area",
        "phenotype",
        "excluded",
        "unmeasured",
        "centroid_z",
        "volume",
        "z_slices",
        "z_first",
        "z_last",
        "z_flag",
        "at_crop_edge",
        "area_unit",
        "volume_unit",
        "length_unit",
    }
)


class RegionSpec(BaseModel):
    """Where a measurement is taken relative to each segmented object."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["object", "eroded_object", "expanded_object", "ring"]
    distance_um: float | None = None
    distance_px: float | None = None
    inner_um: float | None = None
    inner_px: float | None = None
    outer_um: float | None = None
    outer_px: float | None = None

    @model_validator(mode="after")
    def _check_distances(self) -> RegionSpec:
        if self.type == "object":
            if any(
                value is not None
                for value in (
                    self.distance_um,
                    self.distance_px,
                    self.inner_um,
                    self.inner_px,
                    self.outer_um,
                    self.outer_px,
                )
            ):
                raise ValueError("An object region does not take a distance")
            return self
        if self.type in {"eroded_object", "expanded_object"}:
            _exactly_one_length(
                self.distance_um,
                self.distance_px,
                "distance_um or distance_px",
            )
            _non_negative(self.distance_um, "distance_um")
            _non_negative(self.distance_px, "distance_px")
            return self
        inner_unit = _exactly_one_length(self.inner_um, self.inner_px, "inner_um or inner_px")
        outer_unit = _exactly_one_length(self.outer_um, self.outer_px, "outer_um or outer_px")
        if inner_unit != outer_unit:
            raise ValueError("Ring inner and outer distances must use the same unit")
        _non_negative(self.inner_um, "inner_um")
        _non_negative(self.inner_px, "inner_px")
        _non_negative(self.outer_um, "outer_um")
        _non_negative(self.outer_px, "outer_px")
        inner = self.inner_um if inner_unit == "um" else self.inner_px
        outer = self.outer_um if outer_unit == "um" else self.outer_px
        if inner is None or outer is None or not inner < outer:
            raise ValueError("Ring inner distance must be less than the outer distance")
        return self


class BackgroundSpec(BaseModel):
    """How intensity statistics are corrected before classification."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["none", "global", "local_ring"] = "none"
    value: float | None = None
    inner_um: float | None = None
    inner_px: float | None = None
    outer_um: float | None = None
    outer_px: float | None = None

    @model_validator(mode="after")
    def _check(self) -> BackgroundSpec:
        if self.type == "none":
            return self
        if self.type == "global":
            return self
        _exactly_one_length(self.inner_um, self.inner_px, "inner_um or inner_px")
        _exactly_one_length(self.outer_um, self.outer_px, "outer_um or outer_px")
        inner_unit = "um" if self.inner_um is not None else "px"
        outer_unit = "um" if self.outer_um is not None else "px"
        if inner_unit != outer_unit:
            raise ValueError("Local-ring inner and outer distances must use the same unit")
        inner = self.inner_um if inner_unit == "um" else self.inner_px
        outer = self.outer_um if outer_unit == "um" else self.outer_px
        if inner is None or outer is None or not inner < outer:
            raise ValueError("Local-ring inner distance must be less than the outer distance")
        return self


class MeasurementSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str | None = None
    channel: int
    region: RegionSpec
    statistic: Literal[
        "mean",
        "median",
        "min",
        "max",
        "std",
        "integrated",
        "area",
        "equivalent_diameter",
        "centroid_x",
        "centroid_y",
        "percent_above",
        "object_overlap",
        "by_hand",
    ]
    background: BackgroundSpec = Field(default_factory=BackgroundSpec)
    # percent_above only: the percent (0-100) of the region's pixels whose value
    # (after background correction, if any) is at least pixel_level and, when
    # pixel_level_high is set, at most pixel_level_high.
    pixel_level: float | None = None
    pixel_level_high: float | None = None
    # object_overlap only: the analysis (its recipe_id) whose objects this one's objects are
    # compared with. The value is the percent (0-100) of the region's pixels (voxels in 3D) that lie
    # inside any object of that analysis, in the same image. ``channel`` is then the channel that
    # analysis finds its objects in (for display only; no pixel of it is read).
    objects_from: str | None = None
    # by_hand: nothing is measured (the value is 0 for every object). It stands behind a class set
    # by hand: a marker with no cutoff to move, positive only for the objects called by hand
    # (``ClassificationSpec.cell_calls``). ``channel`` is not read.

    @model_serializer(mode="wrap")
    def _drop_unused(self, handler):
        # Settings added later are left out when unused, so older recipes keep their hash.
        return _without_defaults(handler(self), {"pixel_level": None, "pixel_level_high": None, "objects_from": None})

    @model_validator(mode="after")
    def _check(self) -> MeasurementSpec:
        if self.channel < 0:
            raise ValueError("Measurement channel index must be >= 0")
        if not self.id:
            raise ValueError("Measurement id must not be empty")
        if self.id in RESERVED_COLUMN_NAMES:
            raise ValueError(f"Measurement id '{self.id}' is reserved")
        if self.statistic == "percent_above":
            if self.pixel_level is None or not math.isfinite(self.pixel_level):
                raise ValueError("'percent_above' needs a pixel level (pixel_level)")
            if self.pixel_level_high is not None and not self.pixel_level_high >= self.pixel_level:
                raise ValueError("pixel_level_high must be at least pixel_level")
        elif self.pixel_level is not None or self.pixel_level_high is not None:
            raise ValueError(f"A pixel level applies only to 'percent_above', not '{self.statistic}'")
        if self.statistic == "object_overlap":
            if not self.objects_from:
                raise ValueError("'object_overlap' needs the analysis whose objects to compare with (objects_from)")
            if self.background.type != "none":
                raise ValueError("Background correction does not apply to 'object_overlap'")
        elif self.objects_from is not None:
            raise ValueError(f"objects_from applies only to 'object_overlap', not '{self.statistic}'")
        if self.statistic == "by_hand" and self.background.type != "none":
            raise ValueError("Background correction does not apply to 'by_hand'")
        geometric = {"area", "equivalent_diameter", "centroid_x", "centroid_y"}
        if self.statistic in geometric and self.background.type != "none":
            raise ValueError(
                f"Background correction does not apply to '{self.statistic}'"
            )
        if self.statistic == "std" and self.background.type != "none":
            raise ValueError(
                "Background correction does not change standard deviation; "
                "set background type to none"
            )
        return self


class ClassificationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    measurement: str
    method: Literal["threshold"] = "threshold"
    threshold: float
    # "above": positive when value > threshold (equal is negative).
    # "at_least": positive when value >= threshold (for "at least N% of the pixels").
    comparison: Literal["above", "at_least"] = "above"
    positive_label: str = "positive"
    negative_label: str = "negative"
    # How the automatic cutoff is found (step 5 "Auto" and "Reset cutoff"); "top_percent" calls
    # the brightest auto_percent % of objects positive. Not part of the results.
    auto_method: Literal["otsu", "triangle", "li", "top_percent"] = "otsu"
    auto_percent: float = Field(default=10.0, gt=0.0, lt=100.0)
    # Cutoffs for single images (image id -> cutoff); every other image uses ``threshold``.
    image_thresholds: dict[str, float] = Field(default_factory=dict)
    # How the cutoff is set in step 5: the slider, or examples clicked positive or negative.
    cutoff_by: Literal["slider", "examples"] = "slider"
    # Objects called positive or negative by hand, overriding the cutoff for that object only:
    # image id -> {object id: {"positive": bool, "x": centroid_x, "y": centroid_y}}. The centroid
    # tells the called object from a new object with the same number after the image is run again.
    cell_calls: dict[str, dict[str, dict[str, Any]]] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def _drop_unused(self, handler):
        return _without_defaults(
            handler(self),
            {
                "comparison": "above",
                "auto_method": "otsu",
                "auto_percent": 10.0,
                "image_thresholds": {},
                "cutoff_by": "slider",
                "cell_calls": {},
            },
        )

    def threshold_for(self, image_id: str | None) -> float:
        """The cutoff this image uses: its own, or the shared one."""

        return float(self.image_thresholds.get(str(image_id), self.threshold)) if image_id else float(self.threshold)

    def calls_for(self, image_id: str | None) -> dict[str, dict[str, Any]]:
        """This image's objects called by hand (object id -> call)."""

        return dict(self.cell_calls.get(str(image_id), {})) if image_id else {}

    @model_validator(mode="after")
    def _check(self) -> ClassificationSpec:
        if not self.id:
            raise ValueError("Classification id must not be empty")
        if not self.name:
            raise ValueError("Classification name must not be empty")
        if self.id in RESERVED_COLUMN_NAMES:
            raise ValueError(f"Classification id '{self.id}' is reserved")
        return self


class ReportSpec(BaseModel):
    """A percentage defined as numerator / denominator over objects."""

    model_config = ConfigDict(extra="forbid")

    numerator: str
    denominator: str


class CropSpec(BaseModel):
    """Segment only rectangles around the region(s) holding the cells of interest (off by default).

    The region is everything on ``channels`` (combined with AND; None: the channels the reports'
    denominators use, e.g. the reporter) brighter than the background by ``sensitivity`` noise
    units, after smoothing at ``bin_um`` resolution: an inclusive mask, so dim positive cells are
    kept. It is grown by ``margin_um``; rectangles closer than ``merge_gap_um`` are merged. When the
    rectangles would cover more than ``max_fraction`` of the image, the image is not cropped.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    channels: list[int] | None = None
    margin_um: float = Field(default=50.0, ge=0.0)
    sensitivity: float = Field(default=3.0, gt=0.0)
    bin_um: float = Field(default=2.0, gt=0.0)
    nucleus_diameter_um: float = Field(default=6.5, gt=0.0)
    merge_gap_um: float = Field(default=100.0, ge=0.0)
    max_fraction: float = Field(default=0.7, gt=0.0, le=1.0)


class ObjectSetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "Objects"
    segmentation_channel: int
    algorithm: str
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> ObjectSetSpec:
        if self.segmentation_channel < 0:
            raise ValueError("Segmentation channel index must be >= 0")
        if not self.name:
            raise ValueError("Object set name must not be empty")
        if not self.algorithm:
            raise ValueError("Segmentation algorithm must not be empty")
        return self


class Recipe(BaseModel):
    """Serializable analysis configuration. Version 1 is the MVP schema."""

    model_config = ConfigDict(extra="forbid")

    recipe_version: Literal[1] = 1
    recipe_id: str | None = None
    recipe_name: str | None = None
    created_at: str | None = None
    modified_at: str | None = None
    software_version: str | None = None
    # How a Z-stack is analyzed. Ignored for single-plane images.
    #   max_projection: 2D, brightest value through all slices
    #   single_plane:   2D, one slice (z_index, 0-based; None = middle slice)
    #   stitch_slices:  3D, each slice segmented in 2D, then outlines in neighbouring
    #                   slices that overlap by at least z_stitch_threshold (IoU) are linked
    #   full_3d:        3D, the segmentation method works on the whole volume
    z_stack: Literal["max_projection", "single_plane", "stitch_slices", "full_3d"] = "max_projection"
    z_index: int | None = Field(default=None, ge=0)
    z_stitch_threshold: float = Field(default=0.25, gt=0.0, lt=1.0)
    # Brightness scaling (Cellpose) and automatic thresholds (classical) for 3D:
    # "stack" uses one scale for every slice; "slice" scales each slice on its own.
    z_scale_brightness: Literal["stack", "slice"] = "stack"
    # 3D objects found in fewer slices than this are removed (1 keeps all of them).
    z_min_slices: int = Field(default=1, ge=1)
    object_set: ObjectSetSpec
    # Crop to the region of interest before segmenting (2D analyses). Part of the fingerprint when on.
    crop: CropSpec | None = None
    measurements: list[MeasurementSpec] = Field(default_factory=list)
    classifications: list[ClassificationSpec] = Field(default_factory=list)
    reports: list[ReportSpec] = Field(default_factory=list)
    # Classes set by hand (markers whose measurement is ``by_hand``): False, an object is in one such
    # class at most, and calling it into a class takes it out of the others; True, the classes are
    # independent. Decides what a call does, never what was measured, so it is not in the hash.
    hand_classes_overlap: bool = False
    # Names the user gave to mixes of markers (``mix_key`` of the positive markers -> name), shown in
    # steps 5 and 6 and written to exports. Labels only: not in the hash.
    mix_names: dict[str, str] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def _drop_unused(self, handler):
        # Left out when unused, so recipes without them read the same in every version.
        return _without_defaults(handler(self), {"hand_classes_overlap": False, "mix_names": {}})

    @model_validator(mode="after")
    def _check_references(self) -> Recipe:
        measurement_ids = [item.id for item in self.measurements]
        _unique(measurement_ids, "measurement id")
        classification_ids = [item.id for item in self.classifications]
        _unique(classification_ids, "classification id")
        _unique([item.name for item in self.classifications], "classification name")
        for item in self.measurements:
            if item.objects_from and item.objects_from == self.recipe_id:
                raise ValueError(f"Measurement '{item.id}' compares this analysis's objects with themselves")
        known = set(measurement_ids)
        for item in self.classifications:
            if item.measurement not in known:
                raise ValueError(
                    f"Classification '{item.id}' references unknown measurement "
                    f"'{item.measurement}'"
                )
        return self

    def canonical_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def hand_class_ids(self) -> list[str]:
        """Ids of the classes set by hand, in order: the markers whose measurement is ``by_hand``."""

        by_hand = {item.id for item in self.measurements if item.statistic == "by_hand"}
        return [item.id for item in self.classifications if item.measurement in by_hand]

    def for_image(self, image_id: str) -> Recipe:
        """These settings as one image uses them: each marker at that image's cutoff, with only that
        image's objects called by hand."""

        if not any(item.image_thresholds or set(item.cell_calls) - {image_id} for item in self.classifications):
            return self
        copied = self.model_copy(deep=True)
        for item in copied.classifications:
            item.threshold = item.threshold_for(image_id)
            item.image_thresholds = {}
            item.cell_calls = {image_id: item.cell_calls[image_id]} if item.cell_calls.get(image_id) else {}
        return copied

    def content_hash(self) -> str:
        """Hash of the scientific settings only.

        Saving a recipe updates ``modified_at`` and ``software_version``. Those
        must not change the hash, or identical settings would look different.
        """

        payload = json.dumps(self.scientific_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def scientific_dict(self) -> dict[str, Any]:
        """Settings that change results. Timestamps and names used only for display are omitted."""

        return {
            "recipe_version": self.recipe_version,
            "z_stack": self.z_stack,
            "z_index": self.z_index,
            **(
                {
                    "z_stitch_threshold": self.z_stitch_threshold,
                    "z_scale_brightness": self.z_scale_brightness,
                    "z_min_slices": self.z_min_slices,
                }
                if self.z_stack in ("stitch_slices", "full_3d")
                else {}
            ),
            "object_set": self.object_set.model_dump(mode="json"),
            **({"crop": self.crop.model_dump(mode="json")} if self.crop is not None and self.crop.enabled else {}),
            "measurements": [item.model_dump(mode="json") for item in self.measurements],
            "classifications": [
                {key: value for key, value in item.model_dump(mode="json").items() if key not in _CUTOFF_CHOICES}
                for item in self.classifications
            ],
            "reports": [item.model_dump(mode="json") for item in self.reports],
        }


# Classification fields that only choose or hold cutoffs (the cutoff an image uses is in "threshold"),
# and calls made by hand: they change which objects are positive, never what is measured.
_CUTOFF_CHOICES = ("auto_method", "auto_percent", "image_thresholds", "cutoff_by", "cell_calls")


NO_MARKERS = "none"


def mix_key(positive_ids, order=None) -> str:
    """The key of a mix of markers in ``Recipe.mix_names``: the ids of the markers an object is positive
    for, joined by ``+`` in the settings' order (``order``: every marker id, in that order); ``none``
    for an object negative for all of them."""

    chosen = [str(item) for item in positive_ids]
    if order is not None:
        rank = {str(item): index for index, item in enumerate(order)}
        chosen = sorted(chosen, key=lambda item: rank.get(item, len(rank)))
    return "+".join(chosen) if chosen else NO_MARKERS


def load_recipe(source: Recipe | dict[str, Any] | str | Path) -> Recipe:
    """Load a recipe from a model, mapping, YAML/JSON string, or file path."""

    if isinstance(source, Recipe):
        return source
    if isinstance(source, dict):
        data = source
    else:
        text = source if isinstance(source, str) and not _looks_like_path(source) else None
        if text is None:
            path = Path(source)
            if not path.is_file():
                raise RecipeValidationError(f"Recipe file could not be opened: {path}")
            text = path.read_text(encoding="utf-8")
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise RecipeValidationError("Recipe file is not valid YAML or JSON") from exc
        if not isinstance(data, dict):
            raise RecipeValidationError("Recipe file must contain a mapping")
    try:
        return Recipe.model_validate(data)
    except Exception as exc:
        if isinstance(exc, RecipeValidationError):
            raise
        raise RecipeValidationError(f"Recipe is invalid: {exc}") from exc


def save_recipe(recipe: Recipe, path: str | Path) -> None:
    """Write a recipe as YAML. The file is the scientific configuration only."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = recipe.canonical_dict()
    destination.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )


def _looks_like_path(value: str) -> bool:
    if "\n" in value:
        return False
    return value.endswith((".yaml", ".yml", ".json")) or Path(value).is_file()


def _exactly_one_length(um: float | None, px: float | None, label: str) -> Literal["um", "px"]:
    if (um is None) == (px is None):
        raise ValueError(f"Specify exactly one of {label}")
    return "um" if um is not None else "px"


def _non_negative(value: float | None, label: str) -> None:
    if value is not None and value < 0:
        raise ValueError(f"{label} must be non-negative")


def _without_defaults(data: Any, defaults: dict[str, Any]) -> Any:
    if isinstance(data, dict):
        return {key: value for key, value in data.items() if not (key in defaults and value == defaults[key])}
    return data


def _unique(values: list[str], label: str) -> None:
    seen: set[str] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"Duplicate {label}: {value}")
        seen.add(value)
