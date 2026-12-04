"""Reset channel display (under napari's layer controls): color, contrast limits, opacity, gamma and blending go back to how the image was loaded.

Needs napari and Qt; skipped without napari.
"""

from __future__ import annotations

from pathlib import Path

import pytest

napari = pytest.importorskip("napari")

from tests.test_gui_crop import _wait, open_window  # noqa: E402,F401
from tests.test_workflow import _recipe, _write_squares  # noqa: E402


def _shell(tmp_path: Path, open_window):  # noqa: F811
    from cellquant.controller import AnalysisController

    image = tmp_path / "a.tif"
    _write_squares(image)
    controller = AnalysisController.create(tmp_path / "experiment", "Colors")
    controller.add_image_paths([image])
    controller.set_recipe(_recipe())
    controller.save()
    shell = open_window(controller.directory)
    shell.run_current()
    assert _wait(shell, 120)
    return shell


def test_reset_channel_display(tmp_path: Path, open_window):  # noqa: F811
    shell = _shell(tmp_path, open_window)
    box = shell._view_box
    layers = box._image_layers()
    layer, other = layers[0], layers[1:]
    button = box.reset_buttons[layer]
    controls = shell.viewer.window._qt_viewer.controls.widgets[layer]
    assert button.parentWidget() is controls  # with the opacity, contrast and color controls
    loaded = {
        "opacity": layer.opacity, "gamma": layer.gamma, "blending": layer.blending,
        "limits": tuple(layer.contrast_limits), "colormap": layer.colormap.name,
    }

    assert not button.isEnabled()  # still as loaded
    layer.opacity = 0.3
    assert button.isEnabled()  # a change in napari is noticed at once
    layer.gamma = 2.0
    layer.blending = "translucent"
    layer.contrast_limits = (layer.contrast_limits_range[0], layer.contrast_limits_range[1] / 2)
    layer.colormap = "magenta"
    for image in other:
        image.opacity = 0.4
    button.click()
    assert (layer.opacity, layer.gamma, layer.blending) == (loaded["opacity"], loaded["gamma"], loaded["blending"])
    assert tuple(layer.contrast_limits) == loaded["limits"]
    assert layer.colormap.name == loaded["colormap"]
    assert not button.isEnabled()
    assert all(image.opacity == 0.4 for image in other)  # only this channel
    assert all(box.reset_buttons[image].isEnabled() for image in other)
