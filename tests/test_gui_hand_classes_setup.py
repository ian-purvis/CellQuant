"""Step 4's box for classes set by hand: add, remove, one class per object or overlapping, and the rest of step 4 with them.

Needs napari, Qt and OpenGL (a desktop, or xvfb-run with Mesa). Skipped when napari is missing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

napari = pytest.importorskip("napari")

from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtWidgets import QInputDialog, QMessageBox  # noqa: E402

from cellquant.quicksetup import add_hand_class, hand_classes, merge_marker_recipe  # noqa: E402
from tests.test_gui_crop import _events, _wait, open_window  # noqa: E402,F401
from tests.test_workflow import _recipe, _write_squares  # noqa: E402


def _controller(tmp_path: Path, markers: bool = True):
    from cellquant.controller import AnalysisController

    image = tmp_path / "a.tif"
    _write_squares(image)
    controller = AnalysisController.create(tmp_path / "experiment", "Hand classes")
    controller.add_image_paths([image])
    recipe = _recipe()
    if not markers:
        recipe.update({"measurements": [], "classifications": [], "reports": []})
    controller.set_recipe(recipe)
    controller.save()
    return controller


def _shell(tmp_path: Path, open_window, markers: bool = True):  # noqa: F811
    controller = _controller(tmp_path, markers)
    shell = open_window(controller.directory)
    _events(0.3)
    shell.run_current()
    assert _wait(shell, 120)
    return shell


def _add(shell, monkeypatch, name: str) -> None:
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *args, **kwargs: (name, True)))
    shell._hand_class_setup.add_button.click()
    assert _wait(shell)
    _events(0.3)


def _answer(monkeypatch, answer, asked: list[str]) -> None:
    def question(parent, title, text, *args, **kwargs):
        asked.append(text)
        return answer

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))


def _names(shell) -> list[str]:
    return [item["name"] for item in shell.controller.hand_classes()]


def test_the_box_adds_a_class_and_refuses_a_second_with_the_same_name(tmp_path: Path, open_window, monkeypatch):  # noqa: F811
    shell = _shell(tmp_path, open_window)
    box, controller = shell._hand_class_setup, shell.controller
    assert box.title() == "Classes set by hand (optional)" and box.isEnabled() and not box.rows and not box.radios.isVisibleTo(box)
    image_id = controller.experiment.images[0].image_id
    controller.set_status(image_id, "approved")
    _add(shell, monkeypatch, "Layer 1")
    assert _names(shell) == ["Layer 1"] and len(box.rows) == 1
    assert controller.experiment.image(image_id).processing_status == "approved"  # adding a class keeps the approval
    assert "layer_1_pos" in shell.controller.recall(image_id).objects.columns
    assert not controller.lacks_markers(image_id)
    errors: list[str] = []
    monkeypatch.setattr(shell, "show_error", errors.append)
    _add(shell, monkeypatch, "layer 1")
    assert errors and "already" in errors[-1] and _names(shell) == ["Layer 1"]
    _add(shell, monkeypatch, "   ")
    assert len(errors) == 2 and _names(shell) == ["Layer 1"]
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *args, **kwargs: ("", False)))
    box.add_button.click()  # Cancel in the name window: nothing changes
    assert _names(shell) == ["Layer 1"] and len(errors) == 2
    assert not box.radios.isVisibleTo(box)  # one class: nothing to overlap
    _add(shell, monkeypatch, "Layer 2")
    assert box.radios.isVisibleTo(box) and box.one_class.isChecked()


def test_removing_a_class_asks_when_objects_were_put_in_it(tmp_path: Path, open_window, monkeypatch):  # noqa: F811
    shell = _shell(tmp_path, open_window)
    box, controller = shell._hand_class_setup, shell.controller
    image_id = controller.experiment.images[0].image_id
    _add(shell, monkeypatch, "Layer 1")
    _add(shell, monkeypatch, "Layer 2")
    controller.set_cell_class(image_id, "layer_1_pos", [1])
    box.refresh()
    asked: list[str] = []
    _answer(monkeypatch, QMessageBox.No, asked)
    box.remove_buttons[0].click()
    assert len(asked) == 1 and "Layer 1" in asked[0] and "1 object" in asked[0] and _names(shell) == ["Layer 1", "Layer 2"]
    _answer(monkeypatch, QMessageBox.Yes, asked)
    box.remove_buttons[0].click()
    assert _wait(shell)
    _events(0.3)
    assert _names(shell) == ["Layer 2"] and len(box.rows) == 1
    assert "layer_1_pos" not in controller.recall(image_id).objects.columns
    # An empty class goes without a question.
    before = len(asked)
    box.remove_buttons[0].click()
    assert _wait(shell)
    assert len(asked) == before and _names(shell) == [] and not box.rows


def test_the_radios_change_the_setting_and_ask_only_when_objects_are_in_two_classes(tmp_path: Path, open_window, monkeypatch):  # noqa: F811
    shell = _shell(tmp_path, open_window)
    box, controller = shell._hand_class_setup, shell.controller
    image_id = controller.experiment.images[0].image_id
    _add(shell, monkeypatch, "Layer 1")
    _add(shell, monkeypatch, "Layer 2")
    asked: list[str] = []
    _answer(monkeypatch, QMessageBox.Yes, asked)
    box.overlapping.click()
    assert controller.recipe.hand_classes_overlap and not asked and box.overlapping.isChecked()
    controller.set_cell_class(image_id, "layer_1_pos", [1, 2])
    controller.set_cell_class(image_id, "layer_2_pos", [2])
    assert controller.hand_class_overlaps() == 1
    _answer(monkeypatch, QMessageBox.No, asked)
    box.one_class.click()
    assert len(asked) == 1 and asked[0].startswith("1 object is in more than one class.")
    assert controller.recipe.hand_classes_overlap and controller.hand_class_overlaps() == 1 and box.overlapping.isChecked()  # Cancel: back
    controller.set_status(image_id, "approved")
    said: list[str] = []
    monkeypatch.setattr(shell, "message", said.append)
    _answer(monkeypatch, QMessageBox.Yes, asked)
    box.one_class.click()
    assert not controller.recipe.hand_classes_overlap and controller.hand_class_overlaps() == 0 and box.one_class.isChecked()
    assert controller.experiment.image(image_id).processing_status != "approved" and said and "lost approval" in said[-1]
    # With no object in two classes the switch back asks nothing.
    box.overlapping.click()
    count = len(asked)
    box.one_class.click()
    assert len(asked) == count and not controller.recipe.hand_classes_overlap
    from cellquant.controller import AnalysisController

    assert AnalysisController.open(controller.directory).recipe.hand_classes_overlap is False  # saved


def test_ticking_and_unticking_channels_keeps_the_classes_their_calls_and_rows(tmp_path: Path, open_window, monkeypatch):  # noqa: F811
    shell = _shell(tmp_path, open_window)
    setup, controller = shell._marker_setup, shell.controller
    image_id = controller.experiment.images[0].image_id
    _answer(monkeypatch, QMessageBox.Yes, [])  # unticking B loses a result row made by hand
    _add(shell, monkeypatch, "Layer 1")
    controller.set_cell_class(image_id, "layer_1_pos", [1])
    controller.set_hand_classes_overlap(True)
    data = controller.recipe.model_dump(mode="json")
    data["mix_names"] = {"layer_1_pos+class_a": "Named mix"}
    controller.set_recipe(data)
    rows_before = [item.numerator for item in controller.recipe.reports if "layer_1_pos" in item.numerator]
    assert rows_before
    # The Modes rows have none for a class set by hand.
    assert [box.property("classification_id") for box in setup.mode_boxes] == ["class_a", "class_b"]
    assert "Layer 1 (set by hand)" in setup.current.text()
    for tick in (False, True):
        box = next(box for box in setup.boxes if int(box.property("channel_index")) == 2)
        box.setChecked(tick)
        _events(1.4)
        assert _wait(shell)
        _events(0.3)
        recipe = controller.recipe
        assert len(recipe.classifications) == (3 if tick else 2)  # B is back, under its channel name, when ticked
        assert controller.hand_classes() and controller.cell_calls(image_id, "layer_1_pos") == {1: True}
        assert recipe.hand_classes_overlap and recipe.mix_names == {"layer_1_pos+class_a": "Named mix"}
        assert [item.numerator for item in recipe.reports if item.numerator == "layer_1_pos"] == ["layer_1_pos"]
        assert any(m.statistic == "by_hand" for m in recipe.measurements)
    assert _names(shell) == ["Layer 1"]


def test_the_merge_keeps_classes_calls_rows_and_names():
    data = _recipe()
    data = add_hand_class(data, "Layer 1").data
    data["classifications"][-1]["cell_calls"] = {"img": {"1": {"positive": True}}}
    data["hand_classes_overlap"] = True
    data["mix_names"] = {"layer_1_pos+class_a": "Named"}
    plan = merge_marker_recipe(data, [(1, "A")], {1, 2})  # channel 2 unticked
    assert [item["id"] for item in plan.data["classifications"]] == ["class_a", "layer_1_pos"]
    assert hand_classes(plan.data)[0]["cell_calls"] == {"img": {"1": {"positive": True}}}
    assert plan.data["hand_classes_overlap"] is True and plan.data["mix_names"] == {"layer_1_pos+class_a": "Named"}
    assert plan.removed == ["B"] and not plan.calls_lost
    assert {"numerator": "layer_1_pos", "denominator": "all_objects"} in plan.data["reports"]
    again = merge_marker_recipe(plan.data, [(1, "A"), (2, "B")], {1, 2})
    assert [item["id"] for item in again.data["classifications"]][-1] == "b_pos" and len(hand_classes(again.data)) == 1


def test_a_first_setup_with_classes_set_by_hand_keeps_them(tmp_path: Path, open_window, monkeypatch):  # noqa: F811
    shell = _shell(tmp_path, open_window, markers=False)
    controller = shell.controller
    image_id = controller.experiment.images[0].image_id
    assert not controller.recipe.classifications and shell._hand_class_setup.isEnabled()
    _add(shell, monkeypatch, "Layer 1")
    controller.set_cell_class(image_id, "layer_1_pos", [1])
    setup = shell._marker_setup
    assert not setup._has_channel_markers() and setup.button.isVisibleTo(setup)  # a class set by hand is no channel marker
    assert setup.modes_form.rowCount() == 1 and not setup.mode_boxes  # no cutoff row for it
    setup.button.click()
    assert _wait(shell)
    _events(0.5)
    assert _wait(shell)
    ids = [item.id for item in controller.recipe.classifications]
    assert "layer_1_pos" in ids and "class_a" not in ids and len(ids) == 4  # the channels' markers beside it
    assert controller.cell_calls(image_id, "layer_1_pos") == {1: True} and setup._has_channel_markers()


def test_an_analysis_with_only_classes_set_by_hand_reaches_step_5(tmp_path: Path, open_window, monkeypatch):  # noqa: F811
    shell = _shell(tmp_path, open_window, markers=False)
    controller = shell.controller
    _add(shell, monkeypatch, "Layer 1")
    shell.refresh_guidance()
    assert [m.statistic for m in controller.recipe.measurements] == ["by_hand"]
    assert shell._tabs.isTabEnabled(shell._tabs.indexOf(shell._step_pages[4]))
    shell.go_to_step(4)
    _events(0.5)
    assert shell._tabs.currentWidget() is shell._step_pages[4]
    assert shell._tabs.isTabEnabled(shell._tabs.indexOf(shell._step_pages[5]))
    assert shell._hand_class_setup.rows


def test_the_advanced_tables_show_a_class_and_write_it_back_unchanged(tmp_path: Path, open_window, monkeypatch):  # noqa: F811
    shell = _shell(tmp_path, open_window)
    controller, panel = shell.controller, shell._measurements_panel
    image_id = controller.experiment.images[0].image_id
    _add(shell, monkeypatch, "Layer 1")
    controller.set_cell_class(image_id, "layer_1_pos", [1])
    panel.refresh()
    before = controller.recipe.model_dump(mode="json")
    row = next(row for row in range(panel.table.rowCount()) if panel.table.item(row, 0).text() == "layer_1_hand")
    assert panel.table.item(row, 3).text() == "set by hand"
    class_row = next(row for row in range(panel.classes.rowCount()) if panel.classes.item(row, 0).text() == "Layer 1")
    assert panel.classes.item(class_row, 2).text() == "set by hand" and not panel.classes.item(class_row, 2).flags() & Qt.ItemIsEditable
    assert panel.class_measurement.findData("layer_1_hand") < 0  # not offered for a new marker
    shell._panels_to_recipe()
    assert controller.recipe.model_dump(mode="json") == before
    assert controller.cell_calls(image_id, "layer_1_pos") == {1: True}
