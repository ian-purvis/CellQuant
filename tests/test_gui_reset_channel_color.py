"""Reset channel display: color, contrast limits, opacity, gamma and blending go back to how the image was loaded.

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


def test_reset_channel_color(tmp_path: Path, open_window):  # noqa: F811
    shell = _shell(tmp_path, open_window)
    box = shell._view_box
    layer = box._image_layers()[0]
    original = layer.colormap.name

    shell.viewer.layers.selection = {layer}
    assert not box.reset_color.isEnabled()  # still as loaded
    layer.colormap = "magenta"
    assert box.reset_color.isEnabled()  # picking a color in napari is noticed at once
    box.reset_color.click()
    assert layer.colormap.name == original
    assert not box.reset_color.isEnabled()


def test_reset_channel_display(tmp_path: Path, open_window):  # noqa: F811
    shell = _shell(tmp_path, open_window)
    box = shell._view_box
    layer = box._image_layers()[0]
    loaded = {
        "opacity": layer.opacity, "gamma": layer.gamma, "blending": layer.blending,
        "limits": tuple(layer.contrast_limits), "colormap": layer.colormap.name,
    }
    other = [image for image in box._image_layers() if image is not layer]

    shell.viewer.layers.selection = {layer}
    layer.opacity = 0.3
    layer.gamma = 2.0
    layer.blending = "translucent"
    layer.contrast_limits = (layer.contrast_limits_range[0], layer.contrast_limits_range[1] / 2)
    layer.colormap = "magenta"
    assert box.reset_color.isEnabled()
    box.reset_color.click()
    assert (layer.opacity, layer.gamma, layer.blending) == (loaded["opacity"], loaded["gamma"], loaded["blending"])
    assert tuple(layer.contrast_limits) == loaded["limits"]
    assert layer.colormap.name == loaded["colormap"]
    assert not box.reset_color.isEnabled()

    # Only the selected channel is reset; with none selected, every channel is.
    for image in [layer, *other]:
        image.opacity = 0.4
    shell.viewer.layers.selection = {layer}
    box.reset_color.click()
    assert layer.opacity == loaded["opacity"]
    assert all(image.opacity == 0.4 for image in other)
    shell.viewer.layers.selection = set()
    assert box.reset_color.isEnabled() == bool(other)
    box.reset_color.click()
    assert all(image.opacity == 1.0 for image in other)
