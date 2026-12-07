from unittest.mock import MagicMock


def test_evaluate_summarizes_episodes(headless, monkeypatch):
    mod = headless["load"]("src.ml.rl.eval")

    env = MagicMock()
    env.reset.return_value = ("obs", {})
    # 에피소드 1: 2 스텝, 에피소드 2: 1 스텝
    env.step.side_effect = [
        ("obs", 1.0, False, False, {}),
        ("obs", -100.0, True, False, {}),
        ("obs", 5.0, False, True, {}),
    ]
    model = MagicMock()
    model.predict.return_value = (0, None)

    monkeypatch.setattr(mod, "DinoEnv", lambda: env)
    monkeypatch.setattr(mod.PPO, "load", lambda _path: model)

    summary = mod.evaluate("dummy", n_episodes=2)

    assert summary["episodes"] == 2
    assert summary["length"]["min"] == 1
    assert summary["length"]["max"] == 2
    assert summary["return"]["min"] == -99.0
    assert summary["return"]["max"] == 5.0
    env.close.assert_called_once()
