from types import SimpleNamespace

from src.ml.dino.config import DinoEnvConfig
from src.ml.dino.roi import resolve_roi


def test_resolve_roi_uses_matching_window(headless):
    win = SimpleNamespace(title="Dino - Google Chrome", left=10, top=20, width=300, height=100)
    headless["pygetwindow"].getAllWindows.return_value = [win]
    roi = resolve_roi(DinoEnvConfig())
    assert roi == {"left": 10, "top": 20, "width": 300, "height": 100}


def test_resolve_roi_falls_back_without_match(headless):
    headless["pygetwindow"].getAllWindows.return_value = [SimpleNamespace(title="Terminal")]
    cfg = DinoEnvConfig()
    assert resolve_roi(cfg) == cfg.roi


def test_resolve_roi_falls_back_on_error(headless):
    headless["pygetwindow"].getAllWindows.side_effect = RuntimeError("no display")
    cfg = DinoEnvConfig()
    assert resolve_roi(cfg) == cfg.roi
