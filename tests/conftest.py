import importlib
import sys
from unittest.mock import MagicMock

import pytest

DISPLAY_MODULES = ("pyautogui", "pynput", "mss", "pygetwindow")


@pytest.fixture
def headless(monkeypatch):
    """디스플레이가 필요한 모듈을 목으로 바꿔 화면 없이 import 할 수 있게 한다."""
    stubs = {name: MagicMock(name=name) for name in DISPLAY_MODULES}
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)

    def load(module_name):
        monkeypatch.delitem(sys.modules, module_name, raising=False)
        return importlib.import_module(module_name)

    stubs["load"] = load
    return stubs
