import numpy as np
import pytest

from src.ml.dino.config import DinoEnvConfig


@pytest.fixture
def env_mod(headless, monkeypatch):
    mod = headless["load"]("src.ml.dino.dino_env")
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    return mod


def _make_env(env_mod, brightness, frame_skip=1):
    cfg = DinoEnvConfig(frame_skip=frame_skip)
    env = env_mod.DinoEnv(cfg)
    frame = np.full((cfg.roi_height, cfg.roi_width, 4), brightness, dtype=np.uint8)
    env.sct.grab.return_value = frame
    return env, cfg


def test_reset_returns_stacked_obs(env_mod):
    env, cfg = _make_env(env_mod, brightness=0)
    obs, info = env.reset()
    assert obs.shape == (cfg.obs_size, cfg.obs_size, cfg.n_stack)
    assert info == {}
    assert env.steps_alive == 0


def test_step_alive_accumulates_reward(env_mod):
    env, cfg = _make_env(env_mod, brightness=0, frame_skip=3)
    env.reset()
    _, reward, terminated, truncated, info = env.step(0)
    assert reward == pytest.approx(cfg.reward_alive * 3)
    assert terminated is False
    assert truncated is False
    assert info["steps"] == 3


def test_step_dead_terminates(env_mod):
    env, cfg = _make_env(env_mod, brightness=255, frame_skip=3)
    env.reset()
    _, reward, terminated, _, info = env.step(0)
    assert terminated is True
    assert reward == pytest.approx(cfg.reward_death)
    assert info["steps"] == 0


@pytest.mark.parametrize("action,key", [(1, "space"), (2, "down")])
def test_act_presses_key(env_mod, action, key):
    env, _ = _make_env(env_mod, brightness=0)
    env_mod.pyautogui.press.reset_mock()
    env._act(action)
    env_mod.pyautogui.press.assert_called_once_with(key)


def test_noop_presses_nothing(env_mod):
    env, _ = _make_env(env_mod, brightness=0)
    env_mod.pyautogui.press.reset_mock()
    env._act(0)
    env_mod.pyautogui.press.assert_not_called()


def test_close_releases_capture(env_mod):
    env, _ = _make_env(env_mod, brightness=0)
    env.close()
    env.sct.close.assert_called_once()
