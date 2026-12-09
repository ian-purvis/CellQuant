"""Step 5 with classes set by hand: the Override calls window sets objects to a class or a call in every
view (number keys too), All markers lists the classes and names mixes, and a class shown alone has no
cutoff tools.

Needs napari and Qt; skipped without napari.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

napari = pytest.importorskip("napari")

from tests.test_gui_crop import _events, _wait, open_window  # noqa: E402,F401
from tests.test_workflow import _recipe, _write_squares  # noqa: E402


def _experiment(tmp_path: Path, recipe: dict, classes=("FAR RED", "WHITE")):
    from cellquant.controller import AnalysisController

    images = []
    for name, shift in (("a.tif", 0), ("b.tif", 8)):
        images.append(tmp_path / name)
        _write_squares(images[-1], shift=shift)
    controller = AnalysisController.create(tmp_path / "experiment", "Hand classes")
    controller.add_image_paths(images)
    controller.set_recipe(recipe)
    for name in classes:
        controller.set_recipe(controller.hand_class_plan(add=name).data)
    controller.save()
    return controller


def _open_step5(shell, display):
    shell.run_current()
    assert _wait(shell, 120)
    shell.go_to_step(4)
    shell._tabs.setCurrentWidget(shell._step_pages[4])
    panel = shell._review_panel
    panel.display.setCurrentIndex(panel.display.findData(display))
    _events(0.2)
    return panel


def _counts(view) -> dict[str, int]:
    return {view.table.item(row, 2).text(): int(view.table.item(row, 4).text()) for row in range(view.table.rowCount())}


def _row(view, text: str) -> int:
    return next(row for row in range(view.table.rowCount()) if view.table.item(row, 2).text() == text)


def test_mix_rows_leave_out_overlaps_of_exclusive_classes():
    from cellquant.gui import combined_markers as cm

    # Bits 1 and 2 are classes set by hand that exclude each other.
    rows = cm.mix_rows(np.array([0b001, 0b011, 0b000]), 3, exclusive=0b110)
    assert [mask for mask, _c, _p in rows] == [1, 2, 4, 0b011, 0b101, 0]
    # Old data with an object in both is still listed.
    rows = cm.mix_rows(np.array([0b110, 0b000]), 3, exclusive=0b110)
    assert 0b110 in [mask for mask, _c, _p in rows] and 0b111 not in [mask for mask, _c, _p in rows]
    assert [mask for mask, _c, _p in cm.mix_rows(np.array([0]), 3)] == [1, 2, 4, 0b011, 0b101, 0b110, 0b111, 0]


def test_override_calls_with_classes_in_all_markers(tmp_path: Path, open_window, monkeypatch):  # noqa: F811
    from qtpy.QtCore import QSettings, Qt
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QMessageBox

    from cellquant.gui import combined_markers
    from cellquant.gui.combined_markers import ALL_MARKERS, NAME_PLACEHOLDER

    store = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    monkeypatch.setattr(combined_markers, "_settings", lambda: store)
    controller = _experiment(tmp_path, _recipe())
    shell = open_window(controller.directory)
    panel = _open_step5(shell, ALL_MARKERS)
    controller = shell.controller
    image_id = shell._nav_ids[shell._nav_index]
    view = panel.combined

    # All markers: sliders only for the markers with a cutoff; the classes in a box of their own.
    assert set(view._rows) == {"class_a", "class_b"}
    assert view.hand_box.isVisibleTo(panel) and view.hand_box.title() == "Classes set by hand"
    assert [count.text() for _chip, count in view._hand_lines.values()] == ["0 objects", "0 objects"]
    assert view.COLUMNS == ("Show", "Color", "Objects", "Name", "Count", "%")
    # Two classes that exclude each other: no mix with both is listed.
    both = (1 << 2) | (1 << 3)
    assert not any(mask & both == both for mask in view._table_masks)

    view.hand_override.click()  # the same window as the step 5 button
    window = shell._edit_cells
    _events(0.2)
    assert window.isVisible() and window.windowTitle() == "Override calls"
    assert "Marker shown" not in window.marker_line.text()
    assert list(window.class_buttons) == ["far_red_pos", "white_pos", None]
    assert window.class_buttons["far_red_pos"].text() == "FAR RED  1" and window.class_buttons[None].text() == "No class  0"
    assert set(window.marker_buttons) == {"class_a", "class_b"}
    assert [button.text() for button in window.marker_buttons["class_b"]] == ["Positive", "Negative", "Use cutoff"]

    # Select all: every counted object.
    window.select_every.click()
    assert window.selected == {1, 2}
    window.class_buttons["far_red_pos"].click()
    _events(0.2)
    assert controller.hand_classes()[0]["counts"] == {image_id: 2}
    assert view._hand_lines["far_red_pos"][1].text() == "2 objects"
    counts = _counts(view)
    assert counts["A + B + FAR RED"] == 1 and counts["FAR RED only"] == 1
    # Into WHITE: out of FAR RED in the same step.
    window.set_selection({2})
    window.class_buttons["white_pos"].click()
    _events(0.2)
    assert controller.cell_calls(image_id, "far_red_pos") == {1: True} and controller.cell_calls(image_id, "white_pos") == {2: True}
    assert [count.text() for _chip, count in view._hand_lines.values()] == ["1 object", "1 object"]
    counts = _counts(view)
    assert counts["FAR RED only"] == 0 and counts["WHITE only"] == 1
    assert window.called_table.rowCount() == 2
    assert {window.called_table.item(row, 1).text() for row in range(2)} == {"FAR RED", "WHITE"}
    assert "2 objects called by hand in this image" in window.counts.text()
    # No class.
    window.set_selection({1})
    window.class_buttons[None].click()
    _events(0.2)
    assert controller.cell_calls(image_id, "far_red_pos") == {}
    assert view._hand_lines["far_red_pos"][1].text() == "0 objects"

    # A marker with a cutoff is called from its own row while All markers is shown.
    window.set_selection({2})
    window.marker_buttons["class_a"][0].click()
    _events(0.2)
    assert controller.cell_calls(image_id, "class_a") == {2: True}
    assert controller.recipe.classifications[0].threshold_for(image_id) == 200
    # call_selected acts on the marker shown only: none here.
    window.call_selected(False)
    assert controller.cell_calls(image_id, "class_a") == {2: True} and "Choose a marker" in window.status.text()

    # Number keys: only while this window is in front.
    window.set_selection({1})
    window.raise_()
    window.activateWindow()
    _events(0.3)
    if window.isActiveWindow():
        QTest.keyClick(window, Qt.Key_2)
    else:  # no window manager to give the window the keys: call the shortcut's handler as the key does
        monkeypatch.setattr(window, "isActiveWindow", lambda: True)
        window.number_key(2)
    _events(0.2)
    assert controller.cell_calls(image_id, "white_pos") == {1: True, 2: True}
    window.number_key(0)
    _events(0.2)
    assert controller.cell_calls(image_id, "white_pos") == {2: True}
    window.set_selection(set())
    window.number_key(1)
    assert window.status.text() == "Select objects first." and controller.cell_calls(image_id, "far_red_pos") == {}
    # Another window in front: a number key there does nothing here.
    from qtpy.QtWidgets import QApplication, QWidget

    window.set_selection({1})
    other = QWidget()
    other.show()
    other.activateWindow()
    _events(0.3)
    if QApplication.activeWindow() is other:
        QTest.keyClick(other, Qt.Key_1)
        _events(0.1)
        assert controller.cell_calls(image_id, "far_red_pos") == {}
    other.close()
    _events(0.1)
    # Where real focus cannot be given (no window manager), the handler's own guard is what keeps it out.
    monkeypatch.setattr(window, "isActiveWindow", lambda: False)
    window.number_key(1)
    assert controller.cell_calls(image_id, "far_red_pos") == {}
    monkeypatch.undo()
    monkeypatch.setattr(combined_markers, "_settings", lambda: store)
    from qtpy.QtGui import QShortcut

    keys = [item for item in window.findChildren(QShortcut) if item.key().toString() in {str(n) for n in range(10)}]
    assert len(keys) == 10 and all(item.context() == Qt.ShortcutContext.WindowShortcut for item in keys)

    # Undo takes back the last call; Clear hand calls takes back every one, after asking.
    window.undo_button.click()
    _events(0.2)
    assert controller.cell_calls(image_id, "white_pos") == {1: True, 2: True}
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **_kw: asked.append(args[2]) or QMessageBox.Yes)
    window.clear_button.click()
    _events(0.2)
    assert asked == ["Take back every call by hand in this image, for every marker and class?"]
    assert all(not controller.cell_calls(image_id, item.id) for item in controller.recipe.classifications)
    assert "0 objects called by hand in this image" in window.counts.text()
    window.undo_button.click()
    _events(0.2)
    assert controller.cell_calls(image_id, "class_a") == {2: True} and controller.cell_calls(image_id, "white_pos") == {1: True, 2: True}

    # The Name column: saved in the settings, a name used twice is refused, the placeholder is never a name.
    row = _row(view, "Negative for all")
    name = view.table.item(row, 3)
    assert name.text() == "" and name.flags() & Qt.ItemIsEditable
    assert not view.table.item(row, 2).flags() & Qt.ItemIsEditable and not view.table.item(row, 4).flags() & Qt.ItemIsEditable
    assert view.table.itemDelegateForColumn(3) is not None and NAME_PLACEHOLDER == "type a name"
    name.setText("  RED ")
    assert controller.mix_names() == {"none": "RED"} and name.text() == "RED"
    other = view.table.item(_row(view, "WHITE only"), 3)
    other.setText("red")
    assert controller.mix_names() == {"none": "RED"} and other.text() == ""
    other.setText("GREEN")
    assert controller.mix_names() == {"none": "RED", "white_pos": "GREEN"}
    calls = []
    monkeypatch.setattr(controller, "set_mix_name", lambda *args: calls.append(args))
    panel.redraw()  # filling the table again from the settings changes no name
    _events(0.1)
    assert calls == [] and view.table.item(_row(view, "WHITE only"), 3).text() == "GREEN"
    monkeypatch.setattr(controller, "set_mix_name", type(controller).set_mix_name.__get__(controller))
    view.table.item(_row(view, "WHITE only"), 3).setText("")
    assert controller.mix_names() == {"none": "RED"}
    assert NAME_PLACEHOLDER not in controller.mix_names().values()

    # Classes allowed to overlap: their mixes are listed again.
    controller.set_hand_classes_overlap(True)
    panel.redraw()
    _events(0.1)
    assert any(mask & both == both for mask in view._table_masks)

    # The other image: not run yet, then its own counts.
    shell._nav_index = 1
    shell.show_current()
    _wait(shell)
    _events(0.3)
    assert [count.text() for _chip, count in view._hand_lines.values()] == ["—", "—"]
    shell.run_current()
    assert _wait(shell, 120)
    _events(0.3)
    assert [count.text() for _chip, count in view._hand_lines.values()] == ["0 objects", "0 objects"]
    window.close()
    _events(0.1)


def test_a_class_shown_alone_has_no_cutoff_tools(tmp_path: Path, open_window):  # noqa: F811
    from cellquant.gui.combined_markers import ALL_MARKERS

    controller = _experiment(tmp_path, _recipe())
    shell = open_window(controller.directory)
    panel = _open_step5(shell, "class_a")
    controller = shell.controller
    image_id = shell._nav_ids[shell._nav_index]
    assert panel.histogram.isVisibleTo(panel) and panel.threshold_slider.isVisibleTo(panel) and not panel.hand_note.isVisibleTo(panel)
    # "Applies to: All images" on a marker with a cutoff, then a class: the scope goes back to This image.
    panel.scope.setCurrentIndex(panel.scope.findData("all"))
    panel.display.setCurrentIndex(panel.display.findData("far_red_pos"))
    _events(0.2)
    assert panel.scope.currentData() == "this"
    for widget in (panel.histogram, panel.threshold_slider, panel.cutoff_tools, panel.scope_row, panel.examples_box, panel.cutoff_label):
        assert not widget.isVisibleTo(panel)
    assert panel.hand_note.isVisibleTo(panel)
    assert panel.hand_note.text() == "FAR RED is set by hand: it has no cutoff. Use Override calls… to put objects in it."
    controller.set_cell_class(image_id, "far_red_pos", [2])
    shell.show_classification(controller.classified_now(image_id))
    assert "Positive: 1" in panel.counts.text() and "Negative: 1" in panel.counts.text()
    data = np.asarray(shell.viewer.layers["Objects"].data)
    overlay = np.asarray(shell.viewer.layers["Classification"].data)
    assert set(np.unique(overlay[data == 2]).tolist()) == {2} and set(np.unique(overlay[data == 1]).tolist()) == {1}
    # Nothing tries to move the class's cutoff (each of these raises in the controller for a class).
    panel._threshold_moved(3.0)
    panel.set_cutoffs({"far_red_pos": 3.0, "class_a": 150.0})
    panel._reset_cutoff()
    panel._auto_method_chosen()
    assert panel._apply_to_all() is False
    item = next(item for item in controller.recipe.classifications if item.id == "far_red_pos")
    assert item.threshold == 0.5 and item.image_thresholds == {}
    assert controller.recipe.classifications[0].threshold_for(image_id) == 150.0
    # The next image, with the class still shown.
    shell._nav_index = 1
    shell.show_current()
    _wait(shell)
    _events(0.3)
    assert panel.hand_note.isVisibleTo(panel) and not panel.threshold_slider.isVisibleTo(panel)
    shell.run_current()
    assert _wait(shell, 120)
    _events(0.3)
    assert panel.hand_note.isVisibleTo(panel) and not panel.threshold_slider.isVisibleTo(panel)
    assert "Positive: 0" in panel.counts.text()
    # All markers' Apply to all images skips the classes; back to a marker with a cutoff restores its tools.
    panel.display.setCurrentIndex(panel.display.findData(ALL_MARKERS))
    _events(0.2)
    panel.apply_all_markers_to_all()
    panel.display.setCurrentIndex(panel.display.findData("class_b"))
    _events(0.2)
    assert panel.histogram.isVisibleTo(panel) and panel.threshold_slider.isVisibleTo(panel) and panel.scope_row.isVisibleTo(panel)
    assert not panel.hand_note.isVisibleTo(panel)


def test_many_markers_fit_in_the_window(tmp_path: Path, open_window):  # noqa: F811
    from cellquant.gui.combined_markers import ALL_MARKERS

    recipe = _recipe()
    recipe["classifications"] += [
        {"id": f"class_{letter}", "name": letter.upper(), "measurement": "marker_a_mean", "threshold": 100 + index}
        for index, letter in enumerate("cdef")
    ]
    controller = _experiment(tmp_path, recipe, classes=("FAR RED",))
    shell = open_window(controller.directory)
    _open_step5(shell, ALL_MARKERS)
    shell.open_edit_cells()
    window = shell._edit_cells
    _events(0.2)
    assert len(window.marker_buttons) == 6 and list(window.class_buttons) == ["far_red_pos", None]
    # The rows scroll inside the box (past about seven) instead of pushing the tables out of the window.
    assert window.set_scroll.height() <= 240 and window.minimumSizeHint().height() < 1000
    assert all(button.isVisibleTo(window) for row in window.marker_buttons.values() for button in row)
    window.set_selection({1})
    window.marker_buttons["class_f"][1].click()
    _events(0.2)
    assert shell.controller.cell_calls(shell._nav_ids[shell._nav_index], "class_f") == {1: False}
    window.close()
    _events(0.1)


def test_step_6_lists_named_mixes(tmp_path: Path, open_window):  # noqa: F811
    from cellquant.gui.combined_markers import ALL_MARKERS

    controller = _experiment(tmp_path, _recipe())
    shell = open_window(controller.directory)
    panel = _open_step5(shell, ALL_MARKERS)
    controller = shell.controller
    image_id = controller.current_image_id
    far_red, white = controller.recipe.hand_class_ids()
    objects = controller.last_results[image_id].objects
    cutoff_markers = [item.id for item in controller.recipe.classifications if item.id not in (far_red, white)]
    negative = ~objects[cutoff_markers].astype(bool).any(axis=1)
    object_id = int(objects.loc[negative, "object_id"].iloc[0])  # negative for every marker with a cutoff
    controller.set_cell_class(image_id, white, [object_id])
    shell.show_result(controller.last_results[image_id])
    _events(0.2)
    summary = shell._results_summary.summary
    assert "Positive for FAR RED and WHITE" not in summary.text()  # classes that exclude each other: nothing to list
    view = panel.combined
    item = view.table.item(_row(view, "WHITE only"), view.NAME_COLUMN)
    item.setText("Layer W")  # as typing a name does
    _events(0.2)
    assert controller.mix_name([white]) == "Layer W"
    assert "Layer W: <b>1</b> of" in summary.text()
    table = shell._results_panel.phenotypes
    kinds = [table.item(row, 0).text() for row in range(table.rowCount())]
    assert "Layer W" in kinds and kinds[-1] == "All counted objects"
    assert table.item(kinds.index("Layer W"), 0).toolTip().endswith("WHITE+")
