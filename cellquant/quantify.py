"""Measurements, classifications, phenotypes, and image summaries.

These steps read an object table and a recipe. They do not rerun segmentation.
"""

from __future__ import annotations

import itertools
import math
import re

import numpy as np
import pandas as pd
from skimage.measure import regionprops

from cellquant.count_area import outside
from cellquant.errors import RecipeValidationError
from cellquant.recipe import NO_MARKERS, ClassificationSpec, MeasurementSpec, ReportSpec, mix_key
from cellquant.regions import create_measurement_region, ring_from_background

_INTENSITY_STATS = {"mean", "median", "min", "max", "integrated"}
OBJECT_OVERLAP = "object_overlap"
# The measurement behind a class set by hand: nothing is read, the value is 0 for every object.
BY_HAND = "by_hand"
OVERLAP_NOT_MEASURED = (
    "A marker compares these objects with the objects of another analysis, which has no objects for "
    "this image with the same Z handling: that marker is not measured here. Run that analysis on this image first."
)
_AND = re.compile(r"\s+AND\s+", flags=re.IGNORECASE)


def measure_objects(
    image: np.ndarray,
    labels: np.ndarray,
    measurements: list[MeasurementSpec],
    *,
    pixel_size: float | None,
    pixel_size_z: float | None = None,
    object_masks: dict[str, np.ndarray | None] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Measure every segmented object.

    ``image`` is ``(channels, y, x)`` with 2D labels, or ``(channels, z, y,
    x)`` with 3D labels. ``centroid_x``, ``centroid_y``, and ``area`` always
    describe the segmented object. In 3D, intensities use every voxel of the
    object; ``area`` is the largest cross-section (so size limits mean the
    same as in 2D) and the table also has ``centroid_z`` (µm; blank without a
    Z step), ``volume`` (µm³, blank without a Z step; voxels when the image
    has no pixel size), ``z_slices``, ``z_first`` and ``z_last`` (slice
    numbers, 1 = first). Other columns follow each measurement definition.
    Intensity background correction is

    corrected = region statistic − background statistic

    except integrated intensity, which subtracts background mean times the
    number of pixels in the measurement region.

    ``object_masks`` (analysis id -> array shaped like ``labels``, non-zero inside that analysis's
    objects; None when it has none for this image) serves the ``object_overlap`` measurements: the
    percent of each object's region inside the other analysis's objects. Without a mask the value is
    blank.
    """

    warnings: list[str] = []
    linear_scale = 1.0 if pixel_size is None else float(pixel_size)
    area_scale = linear_scale * linear_scale
    labels = np.asarray(labels)
    if labels.ndim == 3:
        frame = _base_table_3d(labels, pixel_size, pixel_size_z)
    else:
        frame = _base_table(labels, linear_scale, area_scale)
    # In 3D, region distances along Z are measured in XY pixels.
    z_scale = 1.0
    if labels.ndim == 3 and pixel_size_z and pixel_size:
        z_scale = float(pixel_size_z) / float(pixel_size)
    if not measurements or frame.empty:
        return frame, warnings

    region_cache: dict[str, np.ndarray] = {}
    ring_cache: dict[str, np.ndarray] = {}
    global_cache: dict[tuple[int, str], float] = {}

    unknown_sources: list[str] = []
    for spec in measurements:
        if spec.statistic == BY_HAND:
            frame[spec.id] = 0.0  # a class set by hand: no pixel is read (see classify_objects for its calls)
            continue
        if spec.statistic != OBJECT_OVERLAP:
            _require_channel(image, spec.channel, f"Measurement '{spec.id}'")
        region_labels = _cached_region(
            region_cache,
            labels,
            spec,
            pixel_size,
            z_scale,
        )
        if spec.statistic == OBJECT_OVERLAP:
            mask = (object_masks or {}).get(str(spec.objects_from))
            if mask is not None and tuple(np.shape(mask)) != tuple(labels.shape):
                mask = None
            if mask is None and spec.objects_from not in unknown_sources:
                unknown_sources.append(str(spec.objects_from))
            frame[spec.id] = _object_overlap(frame["object_id"].to_numpy(), region_labels, mask)
            continue
        channel = np.asarray(image[spec.channel], dtype=np.float64)
        if spec.statistic == "percent_above":
            frame[spec.id] = _percent_above(
                frame["object_id"].to_numpy(),
                region_labels,
                channel,
                labels,
                spec,
                pixel_size,
                z_scale,
                ring_cache,
                global_cache,
                warnings,
            )
            continue
        values, missing = _statistic_by_object(
            frame["object_id"].to_numpy(),
            region_labels,
            channel,
            spec.statistic,
            linear_scale,
            area_scale,
        )
        if missing:
            warnings.append(
                f"Measurement '{spec.id}' has no pixels for object"
                + ("s " if len(missing) > 1 else " ")
                + _id_list(missing)
                + "."
            )
        if spec.background.type == "global":
            background = _global_background(
                global_cache,
                channel,
                labels,
                spec,
                warnings,
            )
            values = _apply_scalar_background(
                values,
                background,
                spec.statistic,
                region_labels,
                frame["object_id"].to_numpy(),
            )
        elif spec.background.type == "local_ring":
            ring = _cached_ring(ring_cache, labels, spec, pixel_size, z_scale)
            background_values, ring_missing = _statistic_by_object(
                frame["object_id"].to_numpy(),
                ring,
                channel,
                "mean" if spec.statistic == "integrated" else spec.statistic,
                linear_scale,
                area_scale,
            )
            if ring_missing:
                warnings.append(
                    f"Measurement '{spec.id}' has no local-ring pixels for object"
                    + ("s " if len(ring_missing) > 1 else " ")
                    + _id_list(ring_missing)
                    + "."
                )
            if spec.statistic == "integrated":
                counts = _pixel_counts(region_labels, frame["object_id"].to_numpy())
                values = values - background_values * counts
            else:
                values = values - background_values
        frame[spec.id] = values
    if unknown_sources:
        warnings.append(OVERLAP_NOT_MEASURED)
    return frame, warnings


def overlap_sources(measurements) -> list[str]:
    """The analyses (ids) whose objects ``object_overlap`` measurements compare with, in order of first use."""

    sources: list[str] = []
    for spec in measurements:
        if spec.statistic == OBJECT_OVERLAP and spec.objects_from and spec.objects_from not in sources:
            sources.append(str(spec.objects_from))
    return sources


def _object_overlap(object_ids: np.ndarray, region_labels: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Percent (0-100) of each object's region pixels (voxels) that lie inside the other analysis's objects.

    ``100 * inside / pixels`` as one division of whole numbers, so "at least N%" is exact at the
    boundary. Blank when there is no mask, or the object has no region pixels.
    """

    n = len(object_ids)
    result = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or mask is None:
        return result
    flat = np.asarray(region_labels).ravel()
    top = int(max(int(flat.max(initial=0)), int(np.max(object_ids, initial=0)))) + 1
    counts = np.bincount(flat, minlength=top).astype(np.int64)
    inside = np.bincount(flat[np.asarray(mask).ravel() > 0], minlength=top).astype(np.int64)
    ids = np.asarray(object_ids, dtype=np.int64)
    valid = counts[ids] > 0
    result[valid] = (100 * inside[ids][valid]) / counts[ids][valid]
    return result


def classify_objects(
    table: pd.DataFrame,
    classifications: list[ClassificationSpec],
) -> pd.DataFrame:
    """Add one boolean column per classification. Equality is negative,
    except with ``comparison: at_least`` (equality is positive).

    An object with no measurement value is never called negative. Its
    classification stays missing and the ``unmeasured`` column is True. Such
    objects stay in the table but are left out of every count in
    ``summarize_image``. Changing a threshold only requires this step.

    Objects called by hand (``cell_calls`` of the table's image) take that call
    instead of the cutoff's, and ``<marker>_by_hand`` is True for them. The
    column is added only for markers with calls in this image.
    """

    output = table.copy()
    image_id = _table_image_id(output)
    for spec in classifications:
        if spec.measurement not in output.columns:
            raise RecipeValidationError(
                f"Classification '{spec.id}' references unknown measurement "
                f"'{spec.measurement}'."
            )
        values = output[spec.measurement].to_numpy(dtype=float)
        column = pd.Series(pd.NA, index=output.index, dtype="boolean")
        finite = np.isfinite(values)
        column.loc[finite] = _positive(values[finite], spec.threshold, spec.comparison)
        output[spec.id] = column
        calls = hand_calls(spec.calls_for(image_id), output)
        if calls:
            rows = output["object_id"].astype(int).map(calls)
            by_hand = rows.notna().to_numpy()
            output.loc[by_hand, spec.id] = rows[by_hand].astype(bool).to_numpy()
            output[f"{spec.id}_by_hand"] = by_hand
    ids = [spec.id for spec in classifications]
    output["unmeasured"] = _unmeasured_mask(output, ids) if ids else np.zeros(len(output), dtype=bool)
    return output


def hand_calls(marks: dict, objects: pd.DataFrame) -> dict[int, bool]:
    """The calls whose object is still there (same number, not deleted, about the same place):
    object id -> positive."""

    if not marks or "object_id" not in objects.columns:
        return {}
    frame = objects
    if "excluded" in frame.columns:
        frame = frame.loc[~frame["excluded"].astype(str).str.lower().isin(["true", "1"])]
    rows = frame.drop_duplicates("object_id").set_index("object_id")
    kept = {}
    for key, mark in marks.items():
        try:
            object_id = int(key)
            row = rows.loc[object_id]
        except (KeyError, ValueError, TypeError):
            continue
        if _same_place(mark, row):
            kept[object_id] = bool(mark.get("positive"))
    return kept


def hand_call(row: pd.Series, positive: bool) -> dict:
    """One object's call by hand, with its centroid (see ``hand_calls``)."""

    return {"positive": bool(positive), "x": float(row["centroid_x"]), "y": float(row["centroid_y"])}


def count_by_hand(table: pd.DataFrame) -> int:
    """Counted objects with at least one marker called by hand."""

    columns = [column for column in table.columns if str(column).endswith("_by_hand")]
    if table.empty or not columns:
        return 0
    flagged = table[columns].fillna(False).astype(bool).any(axis=1).to_numpy()
    if "excluded" in table.columns:
        flagged = flagged & ~table["excluded"].fillna(False).astype(bool).to_numpy()
    flagged = flagged & ~outside(table)
    return int(flagged.sum())


def mix_keys(table: pd.DataFrame, classification_ids: list[str]) -> pd.Series:
    """Each object's mix of markers as ``recipe.mix_key`` writes it (the markers it is positive for);
    blank for an object with a marker that could not be measured, or when the table lacks a marker."""

    ids = [str(item) for item in classification_ids]
    if table.empty or not ids or any(item not in table.columns for item in ids):
        return pd.Series("", index=table.index, dtype="string")
    states = np.column_stack([_states(table[item]) for item in ids])
    keys = [
        "" if (row == 0).any() else mix_key([item for item, state in zip(ids, row, strict=True) if state == 1])
        for row in states
    ]
    return pd.Series(keys, index=table.index, dtype="string")


def class_names(table: pd.DataFrame, classification_ids: list[str], names: dict[str, str]) -> pd.Series:
    """Each object's class: the name the user gave its mix of markers (``names``: mix key -> name), blank
    for a mix without a name."""

    keys = mix_keys(table, classification_ids)
    known = {str(key): str(value) for key, value in (names or {}).items() if str(value).strip()}
    return keys.map(lambda key: known.get(key, "")).astype("string")


def named_mix_reports(
    table: pd.DataFrame, classifications: list[ClassificationSpec], names: dict[str, str]
) -> list[dict]:
    """One result row per named mix of markers: how many counted objects are in exactly that mix, among
    all counted objects. Each row has the fields of ``summarize_image``'s reports, plus ``name``; the
    numerator spells the mix out (``a_pos AND NOT b_pos``). A name whose markers these settings lack is
    left out."""

    ids = [spec.id for spec in classifications]
    if not names or not ids or any(item not in table.columns for item in ids):
        return []
    counted, n_unmeasured = _counted_objects(table, classifications)
    keys = mix_keys(counted, ids)
    rows = []
    for key, name in names.items():
        positive = [] if key == NO_MARKERS else str(key).split("+")
        if not str(name).strip() or any(item not in ids for item in positive) or mix_key(positive, ids) != key:
            continue
        count = int((keys == key).sum())
        rows.append(
            {
                "name": str(name).strip(),
                "numerator": " AND ".join(item if item in positive else f"NOT {item}" for item in ids),
                "denominator": "all_objects",
                "count": count,
                "denominator_count": len(counted),
                "n_unmeasured": n_unmeasured,
                "percent": _percent(count, len(counted)) if len(counted) else float("nan"),
            }
        )
    return rows


def name_key(name: str) -> str:
    """A class name as a column prefix: anything but letters, digits and ``_`` becomes ``_`` (as ``report_key``)."""

    return re.sub(r"\W+", "_", str(name)).strip("_") or "class"


def _table_image_id(table: pd.DataFrame) -> str | None:
    if "image_id" not in table.columns or table.empty:
        return None
    values = table["image_id"].dropna().unique()
    return str(values[0]) if len(values) == 1 else None


def _same_place(mark: dict, row: pd.Series) -> bool:
    if "x" not in mark or "y" not in mark or "centroid_x" not in row.index:
        return True
    area = float(row.get("area", np.nan))
    # Within half the object's radius (same units as the table, so µm or px alike).
    tolerance = 0.5 * np.sqrt(area / np.pi) if np.isfinite(area) and area > 0 else 1.0
    distance = np.hypot(float(row["centroid_x"]) - float(mark["x"]), float(row["centroid_y"]) - float(mark["y"]))
    return bool(distance <= max(tolerance, 1e-6))


def count_unmeasured(table: pd.DataFrame) -> int:
    """Objects that could not be measured. Deleted objects and objects outside the count area are not counted."""

    if table.empty or "unmeasured" not in table.columns:
        return 0
    flagged = table["unmeasured"].fillna(False).astype(bool).to_numpy()
    if "excluded" in table.columns:
        flagged = flagged & ~table["excluded"].fillna(False).astype(bool).to_numpy()
    flagged = flagged & ~outside(table)
    return int(flagged.sum())


def _positive(values: np.ndarray, threshold: float, comparison: str = "above") -> np.ndarray:
    if comparison == "at_least":
        return values >= threshold
    return values > threshold


def classification_counts(values: np.ndarray, threshold: float, comparison: str = "above") -> dict[str, float]:
    """Counts used by an interactive threshold control."""

    array = np.asarray(values, dtype=float)
    finite = np.isfinite(array)
    positive = _positive(array, threshold, comparison) & finite
    negative = ~_positive(array, threshold, comparison) & finite
    n_positive = int(positive.sum())
    n_negative = int(negative.sum())
    classified = n_positive + n_negative
    percent = float("nan") if classified == 0 else 100.0 * n_positive / classified
    return {
        "positive": n_positive,
        "negative": n_negative,
        "percent_positive": percent,
        "n_missing": int((~finite).sum()),
    }


def generate_phenotypes(
    table: pd.DataFrame,
    classifications: list[ClassificationSpec],
) -> pd.DataFrame:
    """Add a mutually exclusive phenotype string for every object.

    Names are joined with ``|``, for example ``A+|B-|C+``. A missing
    classification is marked ``?``.
    """

    output = table.copy()
    if not classifications:
        output["phenotype"] = ""
        return output
    pieces = []
    for spec in classifications:
        flags = output[spec.id]
        rendered = []
        for value in flags.tolist():
            if value is pd.NA or value is None or (isinstance(value, float) and math.isnan(value)):
                rendered.append(f"{spec.name}?")
            elif bool(value):
                rendered.append(f"{spec.name}+")
            else:
                rendered.append(f"{spec.name}-")
        pieces.append(pd.Series(rendered, index=output.index, dtype="string"))
    phenotype = pieces[0]
    for piece in pieces[1:]:
        phenotype = phenotype + "|" + piece
    output["phenotype"] = phenotype
    return output


def summarize_image(
    table: pd.DataFrame,
    reports: list[ReportSpec],
    classifications: list[ClassificationSpec],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Summaries computed only from the object table.

    Objects the user deleted, and objects that could not be measured for any
    classification, are left out of every count and denominator. The number
    left out for lack of a measurement is reported as ``n_unmeasured``.

    Returns the requested report table, mutually exclusive phenotype counts,
    and positive-combination counts.
    """

    warnings: list[str] = []
    table, n_unmeasured = _counted_objects(table, classifications)
    if n_unmeasured:
        warnings.append(
            f"{n_unmeasured} object{'s' if n_unmeasured != 1 else ''} could not be measured "
            f"and {'were' if n_unmeasured != 1 else 'was'} left out of all counts."
        )
    report_rows = []
    for index, report in enumerate(reports, start=1):
        numerator = _expression_mask(table, report.numerator, classifications)
        denominator = _expression_mask(table, report.denominator, classifications)
        denominator_count = int(denominator.sum())
        count = int((numerator & denominator).sum())
        percent = float("nan") if denominator_count == 0 else 100.0 * count / denominator_count
        report_rows.append(
            {
                "report": f"report_{index}",
                "numerator": report.numerator,
                "denominator": report.denominator,
                "count": count,
                "denominator_count": denominator_count,
                "n_unmeasured": n_unmeasured,
                "percent": percent,
            }
        )
    exclusive, combination = _phenotype_tables(table, classifications, warnings)
    return pd.DataFrame(report_rows), exclusive, combination, warnings


def expression_classifications(expression: str, classifications: list[ClassificationSpec]) -> set[str]:
    """Ids of the classifications one report expression uses (none for all_objects)."""

    needed: set[str] = set()
    text = expression.strip()
    if not text or text.casefold() in {"all_objects", "all_measured_objects"}:
        return needed
    for token in _AND.split(text):
        try:
            needed.add(_token_column(token.strip(), classifications)[1])
        except RecipeValidationError:
            continue
    return needed


def image_summary_row(
    *,
    sample_name: str,
    filename: str,
    image_id: str,
    n_objects: int,
    qc_status: str,
    reports: pd.DataFrame,
    metadata: dict | None = None,
    n_unmeasured: int = 0,
    count_area: float | None = None,
    n_called_by_hand: int = 0,
    count_area_unit: str | None = None,
) -> pd.DataFrame:
    row: dict[str, object] = {
        "sample_name": sample_name,
        "filename": filename,
        "image_id": image_id,
        "total_objects": n_objects,
    }
    if count_area is not None:
        row["count_area"] = count_area  # in the object table's area unit (µm² or px²)
        if count_area_unit:
            row["count_area_unit"] = count_area_unit
    row |= {
        "n_unmeasured": n_unmeasured,
        "n_called_by_hand": n_called_by_hand,
        "qc_status": qc_status,
    }
    for key, value in (metadata or {}).items():
        row[str(key)] = value
    for record in reports.to_dict(orient="records"):
        key = str(record["report"])
        row[f"{key}_count"] = record["count"]
        row[f"{key}_percent"] = record["percent"]
        row[f"{key}_denominator"] = record["denominator_count"]
        row[f"{key}_numerator"] = record["numerator"]
        row[f"{key}_denominator_expression"] = record["denominator"]
    return pd.DataFrame([row])


REPORT_SUFFIXES = ("_count", "_percent", "_denominator", "_numerator", "_denominator_expression")
_EVERY_OBJECT = {"all_objects", "all_measured_objects"}


def report_prefixes(columns) -> list[str]:
    """The reports of an image summary, by column prefix: ``report_1`` in a saved run, ``OTX2_pos`` in an export.

    A report is recognised by its ``<prefix>_numerator`` column beside ``<prefix>_percent``.
    """

    names = [str(column) for column in columns]
    known = set(names)
    return [
        name[: -len("_numerator")]
        for name in names
        if name.endswith("_numerator") and f"{name[: -len('_numerator')]}_percent" in known
    ]


def report_columns(columns) -> set[str]:
    """Every column that belongs to a report (see ``report_prefixes``)."""

    known = {str(column) for column in columns}
    return {f"{prefix}{suffix}" for prefix in report_prefixes(columns) for suffix in REPORT_SUFFIXES} & known


def report_key(numerator: object, denominator: object, names: dict[str, str]) -> str:
    """A report named for what it counts: ``OTX2_pos``, ``OTX2_pos_and_PAX6_neg``, ``OTX2_pos_of_mCherry_pos``.

    ``names`` gives each marker's name by its id (a marker is named after its channel unless the user
    named it). The name keeps its capitals; anything but letters, digits and ``_`` becomes ``_``, so
    the column loads unchanged in R, Python and spreadsheets. "Among all objects" adds nothing.
    """

    def part(expression: object) -> str:
        text = str(expression).strip()
        if not text or text.casefold() in _EVERY_OBJECT | {"nan", "none"}:
            return ""
        words = []
        for token in _AND.split(text):
            token = token.strip()
            negated = token.casefold().startswith("not ")
            marker = token.split(None, 1)[1].strip() if negated else token
            label = re.sub(r"\W+", "_", str(names.get(marker) or re.sub(r"_pos$", "", marker))).strip("_")
            words.append(f"{label or 'marker'}_{'neg' if negated else 'pos'}")
        return "_and_".join(words)

    counted = part(numerator) or "all_objects"
    among = part(denominator)
    return f"{counted}_of_{among}" if among else counted


def name_reports(summary: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """An image summary with its report columns named for what was counted (see ``report_key``).

    Saved runs number their reports (``report_1_percent``): the number is only a position, and says
    nothing in a table read outside CellQuant. Each summary names its columns from its own
    expressions, so images analyzed with other result rows never share a column by position. Two
    reports that would get one name are told apart with ``_2``, ``_3``…
    """

    renames: dict[str, str] = {}
    taken = {str(column) for column in summary.columns} - report_columns(summary.columns)
    for prefix in report_prefixes(summary.columns):
        expressions = []
        for column in (f"{prefix}_numerator", f"{prefix}_denominator_expression"):
            values = summary[column].dropna() if column in summary.columns else []
            expressions.append(str(values.iloc[0]) if len(values) else "")
        base = key = report_key(expressions[0], expressions[1], names)
        counter = 2
        while any(f"{key}{suffix}" in taken for suffix in REPORT_SUFFIXES):
            key = f"{base}_{counter}"
            counter += 1
        for suffix in REPORT_SUFFIXES:
            if f"{prefix}{suffix}" in summary.columns:
                renames[f"{prefix}{suffix}"] = f"{key}{suffix}"
                taken.add(f"{key}{suffix}")
    return summary.rename(columns=renames) if renames else summary


def rename_in_expression(expression: object, ids: dict[str, str], names: dict[str, str] | None = None) -> object:
    """A report expression (``af594_pos AND NOT pax6_pos``) with its markers renamed: ``ids`` by id,
    ``names`` by name (an expression may use either). Anything else is returned as it is."""

    if not isinstance(expression, str) or not expression.strip() or expression.strip().casefold() in _EVERY_OBJECT:
        return expression
    words = []
    for token in _AND.split(expression.strip()):
        token = token.strip()
        negated = token.casefold().startswith("not ")
        marker = token.split(None, 1)[1].strip() if negated else token
        marker = ids.get(marker) or (names or {}).get(marker) or marker
        words.append(f"NOT {marker}" if negated else marker)
    return " AND ".join(words)


def rename_recipe_markers(data: dict, ids: dict[str, str], names: dict[str, str]) -> dict:
    """Recipe data with measurement and marker ids renamed (``ids``: old id -> new id) and markers
    shown under ``names`` (marker id, before renaming -> name). Every reference follows: a marker's
    measurement and the result rows' expressions. Nothing else changes."""

    out = {**data}
    old_names = {str(item.get("name")): names[str(item.get("id"))] for item in data.get("classifications") or [] if str(item.get("id")) in names}
    old_names = {old: new for old, new in old_names.items() if old != new}
    out["measurements"] = [{**item, "id": ids.get(item.get("id"), item.get("id"))} for item in data.get("measurements") or []]
    out["classifications"] = [
        {
            **item,
            "id": ids.get(item.get("id"), item.get("id")),
            "name": names.get(str(item.get("id")), item.get("name")),
            "measurement": ids.get(item.get("measurement"), item.get("measurement")),
        }
        for item in data.get("classifications") or []
    ]
    out["reports"] = [
        {
            **item,
            "numerator": rename_in_expression(item.get("numerator"), ids, old_names),
            "denominator": rename_in_expression(item.get("denominator"), ids, old_names),
        }
        for item in data.get("reports") or []
    ]
    return out


def rename_object_columns(objects: pd.DataFrame, ids: dict[str, str], names: list[tuple[str, str]]) -> pd.DataFrame:
    """An object table with measurement and marker columns renamed (``ids``: old column -> new, a
    marker's ``<id>_by_hand`` with it) and ``phenotype`` written with the markers' names now.

    ``names`` lists the table's markers in order as (name the phenotype was written with, name now).
    """

    renames = {}
    for old, new in ids.items():
        for suffix in ("", "_by_hand"):
            if f"{old}{suffix}" in objects.columns and f"{new}{suffix}" not in objects.columns:
                renames[f"{old}{suffix}"] = f"{new}{suffix}"
    out = objects.rename(columns=renames) if renames else objects
    if "phenotype" in out.columns and any(old != new for old, new in names):
        def rewritten(value):
            parts = str(value).split("|")
            if len(parts) != len(names):
                return value  # not these markers' phenotype: left as it was written
            pieces = []
            for part, (old, new) in zip(parts, names, strict=True):
                if not part.startswith(old) or len(part) != len(old) + 1:
                    return value
                pieces.append(f"{new}{part[-1]}")
            return "|".join(pieces)

        if out is objects:
            out = objects.copy()
        present = out["phenotype"].notna()
        mapping = {value: rewritten(value) for value in out.loc[present, "phenotype"].unique()}
        out.loc[present, "phenotype"] = out.loc[present, "phenotype"].map(mapping).astype(out["phenotype"].dtype)
    return out


def _counted_objects(
    table: pd.DataFrame,
    classifications: list[ClassificationSpec],
) -> tuple[pd.DataFrame, int]:
    """Objects that count, and how many were left out for lack of a measurement.

    Deleted objects and objects outside the count area are dropped without being counted as unmeasured.
    """

    if table.empty:
        return table, 0
    keep = np.ones(len(table), dtype=bool)
    if "excluded" in table.columns:
        keep &= ~table["excluded"].fillna(False).astype(bool).to_numpy()
    keep &= ~outside(table)
    columns = [spec.id for spec in classifications if spec.id in table.columns]
    unmeasured = _unmeasured_mask(table, columns) if columns else np.zeros(len(table), dtype=bool)
    n_unmeasured = int((keep & unmeasured).sum())
    return table.loc[keep & ~unmeasured].reset_index(drop=True), n_unmeasured


def add_unit_columns(frame: pd.DataFrame, pixel_size: float | None, pixel_size_z: float | None) -> pd.DataFrame:
    """Add ``area_unit`` and ``length_unit`` (and ``volume_unit`` for 3D tables) beside the columns they describe, saying what each image's numbers are in."""

    frame = frame.copy()
    frame.insert(frame.columns.get_loc("area") + 1, "area_unit", "px2" if pixel_size is None else "um2")
    last_position = "centroid_z" if "centroid_z" in frame.columns else "centroid_y"
    frame.insert(frame.columns.get_loc(last_position) + 1, "length_unit", "px" if pixel_size is None else "um")
    if "volume" in frame.columns:
        unit = "voxels" if pixel_size is None else "um3" if pixel_size_z else ""  # blank: no Z step, so no volume
        frame.insert(frame.columns.get_loc("volume") + 1, "volume_unit", unit)
    return frame


def _base_table(labels: np.ndarray, linear_scale: float, area_scale: float) -> pd.DataFrame:
    rows = []
    for prop in regionprops(np.asarray(labels)):
        centroid_y, centroid_x = prop.centroid
        rows.append(
            {
                "object_id": int(prop.label),
                "centroid_x": float(centroid_x) * linear_scale,
                "centroid_y": float(centroid_y) * linear_scale,
                "area": float(prop.area) * area_scale,
            }
        )
    frame = pd.DataFrame(rows, columns=["object_id", "centroid_x", "centroid_y", "area"])
    if not frame.empty:
        frame = frame.sort_values("object_id").reset_index(drop=True)
    return frame


def _base_table_3d(labels: np.ndarray, pixel_size: float | None, pixel_size_z: float | None) -> pd.DataFrame:
    from cellquant.volume import largest_cross_section, object_z_extent

    columns = ["object_id", "centroid_x", "centroid_y", "centroid_z", "area", "volume", "z_slices", "z_first", "z_last"]
    linear = 1.0 if pixel_size is None else float(pixel_size)
    largest = largest_cross_section(labels)
    extent = object_z_extent(labels)
    rows = []
    for prop in regionprops(labels):
        object_id = int(prop.label)
        centroid_z, centroid_y, centroid_x = prop.centroid
        if pixel_size is None:
            volume = float(prop.area)  # voxels: the image has no pixel size
        elif pixel_size_z:
            volume = float(prop.area) * linear * linear * float(pixel_size_z)
        else:
            volume = float("nan")
        count, first, last = extent[object_id]
        rows.append(
            {
                "object_id": object_id,
                "centroid_x": float(centroid_x) * linear,
                "centroid_y": float(centroid_y) * linear,
                "centroid_z": float(centroid_z) * float(pixel_size_z) if pixel_size_z else float("nan"),
                "area": float(largest[object_id]) * linear * linear,
                "volume": volume,
                "z_slices": int(count),
                "z_first": int(first) + 1,
                "z_last": int(last) + 1,
            }
        )
    frame = pd.DataFrame(rows, columns=columns)
    if not frame.empty:
        frame = frame.sort_values("object_id").reset_index(drop=True)
    return frame


def _cached_region(cache, labels, spec: MeasurementSpec, pixel_size: float | None, z_scale: float = 1.0) -> np.ndarray:
    key = spec.region.model_dump_json()
    if key not in cache:
        cache[key] = create_measurement_region(labels, spec.region, pixel_size=pixel_size, z_scale=z_scale)
    return cache[key]


def _cached_ring(cache, labels, spec: MeasurementSpec, pixel_size: float | None, z_scale: float = 1.0) -> np.ndarray:
    key = spec.background.model_dump_json()
    if key not in cache:
        cache[key] = ring_from_background(labels, spec.background, pixel_size=pixel_size, z_scale=z_scale)
    return cache[key]


def _global_background(cache, channel, labels, spec: MeasurementSpec, warnings: list[str]) -> float:
    if spec.background.value is not None:
        return float(spec.background.value)
    key = (spec.channel, "median_outside")
    if key in cache:
        return cache[key]
    outside = labels == 0
    if np.any(outside):
        value = float(np.median(channel[outside]))
    else:
        value = float(np.percentile(channel, 10))
        warnings.append(
            f"Measurement '{spec.id}' has no background pixels, so global background "
            "uses the 10th percentile of the channel."
        )
    cache[key] = value
    return value


def _apply_scalar_background(values, background, statistic, region_labels, object_ids):
    if statistic == "integrated":
        counts = _pixel_counts(region_labels, object_ids)
        return values - background * counts
    return values - background


def _statistic_by_object(
    object_ids: np.ndarray,
    region_labels: np.ndarray,
    channel: np.ndarray,
    statistic: str,
    linear_scale: float,
    area_scale: float,
) -> tuple[np.ndarray, list[int]]:
    if statistic in _INTENSITY_STATS or statistic == "std":
        properties = {
            int(prop.label): prop
            for prop in regionprops(region_labels, intensity_image=channel)
        }
    else:
        properties = {int(prop.label): prop for prop in regionprops(region_labels)}
    values = np.empty(len(object_ids), dtype=np.float64)
    missing: list[int] = []
    for index, object_id in enumerate(object_ids):
        prop = properties.get(int(object_id))
        if prop is None:
            values[index] = np.nan
            missing.append(int(object_id))
            continue
        values[index] = _property_statistic(prop, statistic, linear_scale, area_scale)
    return values, missing


def _property_statistic(prop, statistic: str, linear_scale: float, area_scale: float) -> float:
    if statistic in ("area", "equivalent_diameter"):
        # 3D: the largest cross-section, so the value means the same as in 2D.
        pixels = float(prop.area) if prop.image.ndim == 2 else float(prop.image.sum(axis=(1, 2)).max())
        if statistic == "area":
            return pixels * area_scale
        return float(math.sqrt(4.0 * pixels * area_scale / math.pi))
    if statistic == "centroid_x":
        return float(prop.centroid[-1]) * linear_scale
    if statistic == "centroid_y":
        return float(prop.centroid[-2]) * linear_scale
    intensity = getattr(prop, "image_intensity", None)
    if intensity is None:
        intensity = prop.intensity_image
    pixels = intensity[prop.image]
    if statistic == "mean":
        return float(prop.intensity_mean)
    if statistic == "median":
        return float(np.median(pixels))
    if statistic == "min":
        return float(prop.intensity_min)
    if statistic == "max":
        return float(prop.intensity_max)
    if statistic == "std":
        return float(np.std(pixels))
    if statistic == "integrated":
        return float(np.sum(pixels))
    raise RecipeValidationError(f"Unknown measurement statistic '{statistic}'.")


def _percent_above(
    object_ids: np.ndarray,
    region_labels: np.ndarray,
    channel: np.ndarray,
    labels: np.ndarray,
    spec: MeasurementSpec,
    pixel_size: float | None,
    z_scale: float,
    ring_cache: dict,
    global_cache: dict,
    warnings: list[str],
) -> np.ndarray:
    """Percent (0-100) of each object's region pixels that pass the pixel level.

    A pixel passes when ``value - background >= pixel_level`` and, if set,
    ``value - background <= pixel_level_high``. Background is 0 (none), the
    global value, or the median of the object's local ring. The percent is
    ``100 * passing / pixels`` computed as one division of whole numbers, so a
    classification "at least N%" is exact at the boundary. Objects with no
    region pixels, any non-finite pixel, or no ring pixels are left blank.
    """

    n = len(object_ids)
    result = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return result
    order = np.argsort(object_ids)
    sorted_ids = np.asarray(object_ids)[order]
    flat_regions = region_labels.ravel()
    positions = np.flatnonzero(flat_regions)
    region_ids = flat_regions[positions]
    slots = np.searchsorted(sorted_ids, region_ids)
    slots = np.clip(slots, 0, n - 1)
    known = sorted_ids[slots] == region_ids
    positions, slots = positions[known], order[slots[known]]
    values = channel.ravel()[positions]

    background = np.zeros(n, dtype=np.float64)
    if spec.background.type == "global":
        background[:] = _global_background(global_cache, channel, labels, spec, warnings)
    elif spec.background.type == "local_ring":
        ring = _cached_ring(ring_cache, labels, spec, pixel_size, z_scale)
        background, ring_missing = _statistic_by_object(object_ids, ring, channel, "median", 1.0, 1.0)
        if ring_missing:
            warnings.append(
                f"Measurement '{spec.id}' has no local-ring pixels for object"
                + ("s " if len(ring_missing) > 1 else " ")
                + _id_list(ring_missing)
                + "."
            )
    corrected = values - background[slots]
    finite = np.isfinite(corrected)
    passing = finite & (corrected >= float(spec.pixel_level))
    if spec.pixel_level_high is not None:
        passing &= corrected <= float(spec.pixel_level_high)
    counts = np.bincount(slots, minlength=n).astype(np.int64)
    good = np.bincount(slots, weights=finite, minlength=n).astype(np.int64)
    positive = np.bincount(slots[passing], minlength=n).astype(np.int64)
    valid = (counts > 0) & (good == counts) & np.isfinite(background)
    result[valid] = (100 * positive[valid]) / counts[valid]
    missing = [int(object_ids[index]) for index in np.flatnonzero(counts == 0)]
    if missing:
        warnings.append(
            f"Measurement '{spec.id}' has no pixels for object"
            + ("s " if len(missing) > 1 else " ")
            + _id_list(missing)
            + "."
        )
    return result


def _pixel_counts(region_labels: np.ndarray, object_ids: np.ndarray) -> np.ndarray:
    counts = np.zeros(len(object_ids), dtype=np.float64)
    present = {int(value): count for value, count in zip(*np.unique(region_labels, return_counts=True))}
    for index, object_id in enumerate(object_ids):
        counts[index] = float(present.get(int(object_id), 0))
    return counts


def _phenotype_tables(
    table: pd.DataFrame,
    classifications: list[ClassificationSpec],
    warnings: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_objects = len(table)
    if not classifications:
        empty = pd.DataFrame(columns=["phenotype", "count", "percent_of_objects"])
        return empty, empty.copy()
    if len(classifications) > 6:
        warnings.append(
            "More than 6 classifications were defined, so exhaustive phenotype "
            "combinations were not expanded. Requested reports were still calculated."
        )
        return (
            pd.DataFrame(columns=["phenotype", "count", "percent_of_objects"]),
            pd.DataFrame(columns=["phenotype", "count", "percent_of_objects"]),
        )
    exclusive_rows = []
    states = {spec.id: _states(table[spec.id]) for spec in classifications}
    for signs in itertools.product((1, -1), repeat=len(classifications)):
        mask = np.ones(n_objects, dtype=bool)
        name_parts = []
        for spec, sign in zip(classifications, signs, strict=True):
            mask &= states[spec.id] == sign
            name_parts.append(f"{spec.name}{'+' if sign == 1 else '-'}")
        count = int(mask.sum())
        exclusive_rows.append(
            {
                "phenotype": "|".join(name_parts),
                "count": count,
                "percent_of_objects": _percent(count, n_objects),
            }
        )
    combination_rows = []
    for size in range(1, len(classifications) + 1):
        for subset in itertools.combinations(classifications, size):
            mask = np.ones(n_objects, dtype=bool)
            for spec in subset:
                mask &= states[spec.id] == 1
            count = int(mask.sum())
            combination_rows.append(
                {
                    "phenotype": "|".join(f"{spec.name}+" for spec in subset),
                    "count": count,
                    "percent_of_objects": _percent(count, n_objects),
                }
            )
    return pd.DataFrame(exclusive_rows), pd.DataFrame(combination_rows)


def _expression_mask(
    table: pd.DataFrame,
    expression: str,
    classifications: list[ClassificationSpec],
) -> np.ndarray:
    text = expression.strip()
    if text.casefold() in {"all_objects", "all_measured_objects"}:
        return np.ones(len(table), dtype=bool)
    if not text:
        raise RecipeValidationError("A report expression must not be empty.")
    mask = np.ones(len(table), dtype=bool)
    for token in _AND.split(text):
        negated, column = _token_column(token.strip(), classifications)
        if column not in table.columns:
            raise RecipeValidationError(
                f"Report expression references unknown classification '{token.strip()}'."
            )
        state = _states(table[column])
        mask &= state == (-1 if negated else 1)
    return mask


def _token_column(token: str, classifications: list[ClassificationSpec]) -> tuple[bool, str]:
    negated = token.casefold().startswith("not ")
    name = token.split(None, 1)[1].strip() if negated else token
    return negated, _resolve_classification(name, classifications)


def _unmeasured_mask(table: pd.DataFrame, columns: list[str]) -> np.ndarray:
    mask = np.zeros(len(table), dtype=bool)
    for column in columns:
        if column in table.columns:
            mask |= _states(table[column]) == 0
    return mask


def _states(series: pd.Series) -> np.ndarray:
    """1 positive, -1 negative, 0 unmeasured. Missing values are not negative."""

    output = np.empty(len(series), dtype=np.int8)
    for index, value in enumerate(series.tolist()):
        if _is_missing(value):
            output[index] = 0
        elif bool(value):
            output[index] = 1
        else:
            output[index] = -1
    return output


def _is_missing(value: object) -> bool:
    if value is pd.NA or value is None:
        return True
    if isinstance(value, str) and value.strip().casefold() in {"", "nan", "none", "<na>", "unmeasured"}:
        return True
    try:
        return bool(isinstance(value, float) and math.isnan(value))
    except TypeError:
        return False


def _resolve_classification(token: str, classifications: list[ClassificationSpec]) -> str:
    by_id = {item.id: item.id for item in classifications}
    by_name = [item.id for item in classifications if item.name == token]
    found = by_id.get(token)
    if found is not None and by_name and found not in by_name:
        raise RecipeValidationError(
            f"Report token '{token}' matches both a classification id and a different name."
        )
    if found is not None:
        return found
    if len(by_name) == 1:
        return by_name[0]
    raise RecipeValidationError(f"Unknown classification '{token}' in a report.")


def _percent(count: int, total: int) -> float:
    if total == 0:
        return float("nan")
    return 100.0 * count / total


def _require_channel(image: np.ndarray, index: int, label: str) -> None:
    if index < 0 or index >= image.shape[0]:
        raise RecipeValidationError(
            f"{label} uses channel index {index}, but the image has {image.shape[0]} channels."
        )


def _id_list(object_ids: list[int]) -> str:
    shown = object_ids[:8]
    text = ", ".join(str(item) for item in shown)
    if len(object_ids) > len(shown):
        return text + ", ..."
    return text
