"""Classes set by hand: markers with no channel and no cutoff, positive only for the objects put in
them; one class per object unless the classes may overlap; names for mixes of markers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cellquant.controller import AnalysisController
from cellquant.errors import CellQuantError
from cellquant.quantify import class_names, measure_objects, mix_keys, named_mix_reports
from cellquant.quicksetup import add_hand_class, describe_rule, hand_classes, remove_hand_class, uses_hand
from cellquant.recipe import NO_MARKERS, MeasurementSpec, load_recipe, mix_key
from tests.test_m0_followup import _recipe, _three_runs


def _with_classes(tmp_path: Path, *names: str) -> tuple[AnalysisController, list[str]]:
    controller, ids = _three_runs(tmp_path)
    for name in names:
        controller.set_recipe(controller.hand_class_plan(add=name).data)
    return controller, ids


def _column(result, column):
    return result.objects.set_index("object_id")[column].to_dict()


def test_settings_without_hand_classes_are_written_and_hashed_as_before():
    recipe = load_recipe(_recipe())
    data = recipe.model_dump(mode="json")
    assert "mix_names" not in data and "hand_classes_overlap" not in data
    before = recipe.content_hash()
    named = load_recipe({**data, "mix_names": {"class_a": "GREEN"}, "hand_classes_overlap": True})
    assert named.content_hash() == before  # labels and the way calls are made, never what was measured
    assert named.model_dump(mode="json")["mix_names"] == {"class_a": "GREEN"}


def test_a_by_hand_measurement_reads_nothing_and_is_zero():
    labels = np.zeros((6, 6), dtype=np.int32)
    labels[1:3, 1:3] = 1
    labels[4:6, 4:6] = 2
    image = np.full((1, 6, 6), 900.0)
    spec = MeasurementSpec(id="layer_hand", name="Layer", channel=7, region={"type": "object"}, statistic="by_hand")
    table, warnings = measure_objects(image, labels, [spec], pixel_size=None)  # channel 7 does not exist: it is never read
    assert warnings == [] and table["layer_hand"].tolist() == [0.0, 0.0]
    with pytest.raises(ValueError):
        MeasurementSpec(id="x", name="x", channel=0, region={"type": "object"}, statistic="by_hand", background={"type": "global_median"})


def test_adding_and_removing_a_class_in_the_settings():
    data = load_recipe(_recipe()).model_dump(mode="json")
    plan = add_hand_class(data, "  FAR   RED ")
    assert plan.added == ["FAR RED"] and [item["id"] for item in hand_classes(plan.data)] == ["far_red_pos"]
    recipe = load_recipe(plan.data)
    assert recipe.hand_class_ids() == ["far_red_pos"]
    made = recipe.classifications[-1]
    assert uses_hand(recipe, made) and describe_rule(recipe, made) == "set by hand"
    assert not uses_hand(recipe, recipe.classifications[0])
    rows = [(item.numerator, item.denominator) for item in recipe.reports]
    assert ("far_red_pos", "all_objects") in rows and ("class_a AND far_red_pos", "all_objects") in rows
    with pytest.raises(ValueError):
        add_hand_class(plan.data, "far red")
    with pytest.raises(ValueError):
        add_hand_class(plan.data, "  ")
    second = add_hand_class(plan.data, "WHITE")
    # Two classes set by hand get no result row as a pair.
    assert not any("far_red_pos" in item["numerator"] and "white_pos" in item["numerator"] for item in second.data["reports"])
    second.data["mix_names"] = {"far_red_pos": "Layer 1", "white_pos": "Layer 2", NO_MARKERS: "RED"}
    second.data["classifications"][-2]["cell_calls"] = {"img": {"1": {"positive": True, "x": 1.0, "y": 1.0}}}
    gone = remove_hand_class(second.data, "far_red_pos")
    assert gone.removed == ["FAR RED"] and gone.calls_lost == {"FAR RED": 1}
    left = load_recipe(gone.data)
    assert left.hand_class_ids() == ["white_pos"] and "far_red_hand" not in [item.id for item in left.measurements]
    assert left.mix_names == {"white_pos": "Layer 2", NO_MARKERS: "RED"}
    assert not any("far_red_pos" in item.numerator for item in left.reports)
    assert remove_hand_class(gone.data, "class_a").removed == []  # not a class set by hand


def test_a_new_class_needs_no_image_read_and_every_object_starts_outside(tmp_path: Path, monkeypatch):
    controller, ids = _three_runs(tmp_path)
    hash_before = controller.recall(ids[0]).provenance["recipe_sha256"]
    controller._session_images.clear()
    monkeypatch.setattr(controller, "_load_record", lambda record: pytest.fail("the image was read"))
    controller.set_recipe(controller.hand_class_plan(add="WHITE").data)
    assert not controller.lacks_markers(ids[0])
    result = controller.measure_markers(ids[0])
    assert _column(result, "white_pos") == {1: False, 2: False}
    assert _column(result, "white_hand") == {1: 0.0, 2: 0.0}
    assert result.provenance["recipe_sha256"] != hash_before
    assert "white_pos" in {item["id"] for item in result.provenance["classification_definitions"]}
    assert any("white_pos" in str(value) for value in result.summary.filter(like="_numerator").iloc[0])
    out = controller.export(tmp_path / "out")
    assert not (out / "mixed_settings.txt").exists()
    # Taking the class away brings the tables back to what they were.
    controller.set_recipe(controller.hand_class_plan(remove="white_pos").data)
    result = controller.classified_now(ids[0])
    assert "white_pos" not in result.objects.columns and "white_hand" not in result.objects.columns
    assert result.provenance["recipe_sha256"] == hash_before


def test_a_class_has_no_cutoff(tmp_path: Path):
    controller, ids = _with_classes(tmp_path, "WHITE")
    assert controller.is_hand_class("white_pos") and not controller.is_hand_class("class_a")
    controller.update_thresholds(ids[0], {"white_pos": -5.0, "class_a": 300})
    item = next(item for item in controller.recipe.classifications if item.id == "white_pos")
    assert item.threshold == 0.5 and item.image_thresholds == {}
    for change in (
        lambda: controller.auto_cutoff("white_pos", ids[0], this_image_only=True),
        lambda: controller.reset_cutoff("white_pos", ids[0], this_image_only=False),
        lambda: controller.apply_cutoff_to_all("white_pos", 0.0, include_approved=True),
        lambda: controller.set_auto_method("white_pos", "otsu"),
        lambda: controller.set_cutoff_by("white_pos", "examples"),
        lambda: controller.mark_example("white_pos", ids[0], 1, True),
    ):
        with pytest.raises(CellQuantError, match="set by hand"):
            change()
    assert _column(controller.classified_now(ids[0]), "white_pos") == {1: False, 2: False}


def test_one_class_per_object_and_one_undo_per_call(tmp_path: Path):
    controller, ids = _with_classes(tmp_path, "FAR RED", "WHITE")
    first = ids[0]
    result = controller.set_cell_class(first, "far_red_pos", [1, 2])
    assert _column(result, "far_red_pos") == {1: True, 2: True}
    assert _column(result, "class_a") == {1: True, 2: False}  # a marker with a cutoff keeps its own call
    result = controller.set_cell_class(first, "white_pos", [2])
    assert _column(result, "far_red_pos") == {1: True, 2: False} and _column(result, "white_pos") == {1: False, 2: True}
    assert controller.cell_calls(first, "far_red_pos") == {1: True}  # no negative call is kept
    assert [row["counts"] for row in controller.hand_classes()] == [{first: 1}, {first: 1}]
    assert controller.hand_class_overlaps() == 0
    result = controller.undo_cell_calls(first)  # both classes go back in one step
    assert _column(result, "far_red_pos") == {1: True, 2: True} and _column(result, "white_pos") == {1: False, 2: False}
    result = controller.set_cell_class(first, None, [1])
    assert _column(result, "far_red_pos") == {1: False, 2: True}
    # The plain call does the same for a class: positive puts in, negative and "use cutoff" take out.
    assert _column(controller.call_cells(first, "white_pos", [1], True), "white_pos") == {1: True, 2: False}
    assert _column(controller.call_cells(first, "white_pos", [1], False), "white_pos") == {1: False, 2: False}
    assert controller.cell_calls(first, "white_pos") == {}
    with pytest.raises(CellQuantError):
        controller.set_cell_class(first, "class_a", [1])
    controller.call_cells(first, "class_a", [2], True)
    result = controller.clear_all_cell_calls(first)
    assert _column(result, "far_red_pos") == {1: False, 2: False} and _column(result, "class_a") == {1: True, 2: False}
    assert _column(controller.undo_cell_calls(first), "far_red_pos") == {1: False, 2: True}
    # Other images are untouched.
    assert _column(controller.classified_now(ids[1]), "far_red_pos") == {1: False, 2: False}


def test_classes_may_overlap_and_turning_that_off_keeps_the_first_class(tmp_path: Path):
    controller, ids = _with_classes(tmp_path, "FAR RED", "WHITE")
    first, second = ids[0], ids[1]
    assert controller.set_hand_classes_overlap(True) == []
    controller.set_cell_class(first, "far_red_pos", [1, 2])
    result = controller.set_cell_class(first, "white_pos", [2])
    assert _column(result, "far_red_pos") == {1: True, 2: True} and _column(result, "white_pos") == {1: False, 2: True}
    controller.set_cell_class(second, "white_pos", [1])
    assert controller.hand_class_overlaps() == 1
    for image_id in (first, second):
        controller.set_status(image_id, "approved")
    assert controller.set_hand_classes_overlap(False) == [first]
    result = controller.classified_now(first)
    assert _column(result, "far_red_pos") == {1: True, 2: True} and _column(result, "white_pos") == {1: False, 2: False}
    assert controller.experiment.image(first).processing_status != "approved"
    assert controller.experiment.image(second).processing_status == "approved"  # nothing of it changed
    assert controller.hand_class_overlaps() == 0 and not controller.can_undo_cell_calls(first)


def test_a_call_into_a_class_clears_an_approval_only_when_counts_change(tmp_path: Path):
    controller, ids = _with_classes(tmp_path, "WHITE")
    first = ids[0]
    controller.set_status(first, "approved")
    controller.set_cell_class(first, None, [1])  # nothing to take out
    assert controller.experiment.image(first).processing_status == "approved"
    controller.set_cell_class(first, "white_pos", [1])
    assert controller.experiment.image(first).processing_status != "approved"


def test_mix_keys_and_class_names():
    table = pd.DataFrame(
        {
            "object_id": [1, 2, 3, 4],
            "a": pd.array([True, False, True, pd.NA], dtype="boolean"),
            "b": pd.array([False, False, True, True], dtype="boolean"),
        }
    )
    assert mix_key(["b", "a"], ["a", "b"]) == "a+b" and mix_key([]) == NO_MARKERS
    assert mix_keys(table, ["a", "b"]).tolist() == ["a", NO_MARKERS, "a+b", ""]  # unmeasured: no mix
    names = {"a": "GREEN", NO_MARKERS: "RED", "b+a": "wrong order", "gone": "x"}
    assert class_names(table, ["a", "b"], names).tolist() == ["GREEN", "RED", "", ""]
    assert mix_keys(table, ["a", "missing"]).tolist() == [""] * 4


def test_named_mixes_are_counted_among_counted_objects():
    recipe = load_recipe(_recipe())
    table = pd.DataFrame(
        {
            "object_id": [1, 2, 3, 4, 5],
            "class_a": pd.array([True, True, False, False, pd.NA], dtype="boolean"),
            "class_b": pd.array([True, False, False, False, False], dtype="boolean"),
            "excluded": [False, False, False, True, False],
        }
    )
    rows = named_mix_reports(table, recipe.classifications, {"class_a": "GREEN", NO_MARKERS: "RED", "class_c": "gone"})
    assert [(row["name"], row["count"], row["denominator_count"], row["n_unmeasured"]) for row in rows] == [
        ("GREEN", 1, 3, 1),
        ("RED", 1, 3, 1),
    ]
    assert rows[0]["numerator"] == "class_a AND NOT class_b" and rows[0]["percent"] == pytest.approx(100 / 3)
    assert named_mix_reports(table, recipe.classifications, {}) == []


def test_naming_a_mix_changes_no_result_and_no_approval(tmp_path: Path):
    controller, ids = _with_classes(tmp_path, "WHITE")
    first = ids[0]
    controller.set_cell_class(first, "white_pos", [2])
    controller.set_status(first, "approved")
    fingerprint = controller.experiment.image(first).approved_settings_sha256
    hashed = controller.recipe.content_hash()
    controller.set_mix_name(["white_pos"], " WHITE ")
    controller.set_mix_name([], "RED")
    controller.set_mix_name(["class_b", "class_a"], "Both")
    assert controller.mix_names() == {"white_pos": "WHITE", NO_MARKERS: "RED", "class_a+class_b": "Both"}
    assert controller.mix_name(["class_b", "class_a"]) == "Both" and controller.mix_name(["class_a"]) == ""
    assert controller.recipe.content_hash() == hashed
    assert controller.experiment.image(first).processing_status == "approved"
    assert controller.experiment.image(first).approved_settings_sha256 == fingerprint
    with pytest.raises(CellQuantError):
        controller.set_mix_name(["class_a"], "white")
    controller.set_mix_name(["class_a", "class_b"], "")
    assert "class_a+class_b" not in controller.mix_names()
    rows = {row["name"]: (row["count"], row["denominator_count"]) for row in controller.class_rows(first)}
    assert rows == {"WHITE": (1, 2), "RED": (0, 2)}
    # A name whose class is taken away goes with it; the others stay.
    controller.set_recipe(controller.hand_class_plan(remove="white_pos").data)
    assert controller.mix_names() == {NO_MARKERS: "RED"}
    # Names are saved with the analysis.
    controller.save()
    again = AnalysisController.open(controller.directory)
    assert again.mix_names() == {NO_MARKERS: "RED"}


def test_exports_have_named_classes_and_no_empty_measurement(tmp_path: Path):
    controller, ids = _with_classes(tmp_path, "FAR RED", "WHITE")
    first = ids[0]
    controller.set_cell_class(first, "white_pos", [2])
    controller.set_mix_name(["white_pos"], "WHITE")
    controller.set_mix_name([], "RED / none")
    out = controller.export(tmp_path / "out")
    summary = pd.read_csv(out / "image_summary.csv").set_index("image_id")
    assert summary.loc[first, "WHITE_count"] == 1 and summary.loc[first, "WHITE_percent"] == 50
    assert summary.loc[first, "WHITE_denominator"] == 2 and summary.loc[first, "WHITE_denominator_expression"] == "all_objects"
    assert summary.loc[first, "WHITE_numerator"].endswith("NOT far_red_pos AND white_pos")
    assert summary.loc[ids[1], "RED_none_count"] == 1 and summary.loc[first, "RED_none_count"] == 0
    assert summary.loc[first, "WHITE_pos_count"] == 1  # the class's own row: every object in it, whatever else it is
    objects = pd.read_csv(out / "objects.csv")
    mine = objects.loc[objects["image_id"] == first].set_index("object_id")
    assert mine["class_name"].fillna("").to_dict() == {1: "", 2: "WHITE"}
    assert mine["white_pos_by_hand"].to_dict() == {1: False, 2: True}
    assert list(objects.columns).index("class_name") == list(objects.columns).index("phenotype") + 1
    assert "white_hand" not in objects.columns and "far_red_hand" not in objects.columns
    assert not (out / "mixed_settings.txt").exists()
    # Without names, exports are as before.
    for key in list(controller.mix_names()):
        controller.set_mix_name([] if key == NO_MARKERS else key.split("+"), "")
    out = controller.export(tmp_path / "plain")
    assert "class_name" not in pd.read_csv(out / "objects.csv").columns
    assert "WHITE_count" not in pd.read_csv(out / "image_summary.csv").columns


def test_step_6_lists_named_mixes_under_their_names(tmp_path: Path):
    controller, ids = _with_classes(tmp_path, "FAR RED", "WHITE")
    first = ids[0]
    plain = controller.named_class_counts(controller.classified_now(first))
    assert len(plain) == 16 and plain["phenotype"].tolist() == plain["wording"].tolist()  # no name: as before
    controller.set_cell_class(first, "white_pos", [2])
    controller.set_mix_name(["white_pos"], "WHITE")
    controller.set_mix_name([], "RED")
    table = controller.named_class_counts(controller.classified_now(first))
    rows = {row.phenotype: (row.count, row.wording) for row in table.itertuples()}
    assert rows["WHITE"] == (1, "A-|B-|FAR RED-|WHITE+") and rows["RED"][0] == 0
    assert rows["A+|B+|FAR RED-|WHITE-"] == (1, "A+|B+|FAR RED-|WHITE-")  # a mix without a name keeps its wording
    assert table.iloc[-1]["phenotype"] == "All counted objects" and table.iloc[-1]["count"] == 2
    # Two classes that exclude each other have no objects in common: those empty rows are left out.
    assert not any("FAR RED+|WHITE+" in wording for wording in table["wording"]) and len(table) == 12 + 1
    controller.set_hand_classes_overlap(True)
    assert len(controller.named_class_counts(controller.classified_now(first))) == 16 + 1
