import pytest

from shotlab.config import Config, apply_overrides, load_toml, to_toml


def test_overrides_coerce_types():
    cfg = apply_overrides(
        Config(),
        [
            "phases.min_wrist_speed=3.5",
            "pose.pose_fps=120",
            "pose.refine_release=false",
            "metrics.height_cm=152",
            "video.standard_fps=30,60",
        ],
    )
    assert cfg.phases.min_wrist_speed == 3.5
    assert cfg.pose.pose_fps == 120.0
    assert cfg.pose.refine_release is False
    assert cfg.metrics.height_cm == 152.0
    assert cfg.video.standard_fps == (30.0, 60.0)


def test_unknown_keys_rejected():
    with pytest.raises(KeyError):
        apply_overrides(Config(), ["phases.nope=1"])
    with pytest.raises(KeyError):
        apply_overrides(Config(), ["nosection.x=1"])
    with pytest.raises(ValueError):
        apply_overrides(Config(), ["phases.min_wrist_speed"])


def test_toml_roundtrip(tmp_path):
    cfg = Config()
    cfg.phases.min_wrist_speed = 2.5
    cfg.metrics.height_cm = 140.0
    p = tmp_path / "c.toml"
    p.write_text(to_toml(cfg), encoding="utf-8")
    cfg2 = load_toml(Config(), p)
    assert cfg2.to_dict() == cfg.to_dict()
