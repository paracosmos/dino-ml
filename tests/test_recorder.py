from src.ml.dino.action_spec import DinoAction


def test_key_state_labels(headless):
    rec = headless["load"]("src.ml.sl.recorder")
    key = rec.keyboard.Key
    ks = rec.KeyState()
    assert ks.label() == int(DinoAction.NOOP)

    ks.on_press(key.down)
    assert ks.label() == int(DinoAction.DUCK)

    ks.on_press(key.space)
    assert ks.label() == int(DinoAction.JUMP)

    ks.on_release(key.space)
    assert ks.label() == int(DinoAction.DUCK)

    ks.on_release(key.down)
    assert ks.label() == int(DinoAction.NOOP)


def test_recorder_cfg_defaults(headless):
    rec = headless["load"]("src.ml.sl.recorder")
    cfg = rec.RecorderCfg()
    assert 0.0 <= cfg.noop_keep_prob <= 1.0
    assert cfg.label_shift_frames >= 0
