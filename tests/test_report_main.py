import numpy as np

from src.ml.sl import report


def test_report_main_prints_distribution(tmp_path, monkeypatch, capsys):
    np.savez(tmp_path / "dino_sl_dataset.npz", label=np.array([0, 0, 1, 2]))
    monkeypatch.chdir(tmp_path)
    report.main()
    out = capsys.readouterr().out
    assert "dataset size: 4" in out
    assert "NOOP" in out
