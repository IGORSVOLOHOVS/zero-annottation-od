"""The keyless demo: synthetic images -> MockBackend -> build-dataset, no model, no GPU, no network."""

import json

from zeod import cli
from zeod.demo import make_synthetic_images, recorded_responder


def test_synthetic_images_have_recorded_answers(tmp_path):
    truth = make_synthetic_images(tmp_path, n=4, seed=1)

    assert sorted(p.name for p in tmp_path.glob("*.png")) == [f"hard_hat_workers{i}.png" for i in range(4)]
    assert all(truth[stem] for stem in truth)
    answer = json.loads(recorded_responder(truth)(tmp_path / "hard_hat_workers0.png"))
    assert answer == truth["hard_hat_workers0"]
    assert {d["label"] for dets in truth.values() for d in dets} <= {"helmet", "no_helmet"}


def _run(argv, capsys):
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    return json.loads(out[: out.rindex("}") + 1])


def test_demo_subcommand_builds_a_dataset(tmp_path, capsys):
    out_dir = tmp_path / "demo"
    stats = _run(["demo", "--out", str(out_dir), "--images", "8"], capsys)

    assert stats["n_total_labeled"] == 8
    assert stats["n_valid"] == 8
    assert stats["n_train"] + stats["n_val"] == 8
    assert sum(stats["class_counts"].values()) > 0
    assert (out_dir / "labels_raw.json").exists()
    assert (out_dir / "dataset" / "data.yaml").exists()


def test_demo_flag_is_the_same_as_the_subcommand_and_repeatable(tmp_path, capsys):
    out_dir = tmp_path / "demo"
    first = _run(["--demo", "--out", str(out_dir)], capsys)
    second = _run(["--demo", "--out", str(out_dir)], capsys)
    assert first == second
    assert first["n_total_labeled"] == 8
