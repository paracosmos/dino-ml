import pytest


@pytest.fixture
def play(headless):
    mod = headless["load"]("src.ml.sl.play")
    mod.pyautogui.reset_mock()
    return mod


def test_jump_fires_when_ready_and_above_threshold(play):
    jump_cd, ducking = play.act(p_jump=0.9, p_duck=0.0, jump_cd=0, ducking=False)
    assert jump_cd == play.JUMP_COOLDOWN_FRAMES
    assert ducking is False
    play.pyautogui.keyDown.assert_called_once_with("space")


def test_jump_releases_duck_first(play):
    _, ducking = play.act(p_jump=0.9, p_duck=0.9, jump_cd=0, ducking=True)
    assert ducking is False
    play.pyautogui.keyUp.assert_any_call("down")


def test_cooldown_blocks_jump_and_counts_down(play):
    jump_cd, _ = play.act(p_jump=0.99, p_duck=0.0, jump_cd=5, ducking=False)
    assert jump_cd == 4
    play.pyautogui.keyDown.assert_not_called()


def test_duck_hysteresis(play):
    assert play.update_duck(play.DUCK_ON_TH, ducking=False) is True
    assert play.update_duck(play.DUCK_OFF_TH, ducking=True) is True
    assert play.update_duck(play.DUCK_OFF_TH - 0.01, ducking=True) is False
    assert play.update_duck(play.DUCK_ON_TH - 0.01, ducking=False) is False


def test_key_helpers(play):
    play.tap_space()
    play.duck_down(True)
    play.duck_down(False)
    play.pyautogui.keyDown.assert_any_call("down")
    play.pyautogui.keyUp.assert_any_call("down")
