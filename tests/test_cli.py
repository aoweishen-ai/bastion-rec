import json
import os

from bastion.cli import main


def test_command_line_end_to_end(tmp_path):
    out = str(tmp_path / "bench")
    common = ["--preset", "smoke", "--max-requests", "16", "--calibration-requests", "16"]
    assert main(["benchmark", *common, "--seeds", "2021", "--output", out,
                 "--sasrec-epochs", "2", "--quiet", "--systems", "TIGER", "TIGER-SC",
                 "BASTION", "BASTION-U-iso", "BASTION-R", "router-entropy",
                 "--ablations", "no-voting"]) == 0
    report = open(os.path.join(out, "REPORT.md"), encoding="utf-8").read()
    for name in ("TIGER", "BASTION", "BASTION-R", "SASRec", "Popularity", "ablation:no-voting"):
        assert f"| {name} |" in report
    run = os.path.join(out, "seed-2021")
    analysis = json.load(open(os.path.join(run, "eval-test", "analysis.json")))
    assert abs(sum(analysis["allocation_shares"].values()) - 1.0) < 1e-9

    menu = str(tmp_path / "menu.json")
    assert main(["measure-costs", "--preset", "smoke", "--run", run, "--requests", "4",
                 "--warmup", "1", "--output", menu]) == 0
    assert len(json.load(open(menu))["menu"]) == 12

    assert main(["evaluate", *common, "--run", run, "--menu", menu, "--budget-ms", "12",
                 "--systems", "BASTION", "BASTION-noGRPO", "router-difficulty",
                 "--output", str(tmp_path / "eval")]) == 0
    assert os.path.exists(tmp_path / "eval" / "summary.md")

    assert main(["frontier", *common, "--run", run, "--budgets", "8", "12",
                 "--tiger-beams", "5", "20", "--sc-samples", "2", "--tv-beams", "10",
                 "--bag-at", "10", "--output", str(tmp_path / "frontier")]) == 0
    frontier = json.load(open(tmp_path / "frontier" / "frontier.json"))
    assert set(frontier["operating_points"]) == {"BASTION", "TIGER", "TIGER-SC", "TIGER-TV"}


def test_prepare_score_and_compare(tmp_path):
    splits = str(tmp_path / "splits")
    assert main(["prepare", "--dataset", "synthetic", "--output", splits]) == 0
    from bastion.bench.splits import load_splits

    dataset = load_splits(splits)
    for seed in (0, 1):
        path = tmp_path / f"preds{seed}.jsonl"
        with open(path, "w", encoding="utf-8") as handle:
            for user, target in enumerate(dataset.test_target):
                items = list(range(seed, seed + 10))
                handle.write(json.dumps({"user": user, "items": items}) + "\n")
        for name, file in (("first-ten", path),):
            assert main(["score", "--splits", splits, "--predictions", str(file),
                         "--name", name, "--output", str(tmp_path / f"seed{seed}")]) == 0
        assert main(["baseline", "--splits", splits, "--models", "popularity",
                     "--output", str(tmp_path / f"seed{seed}")]) == 0
    assert main(["compare", "--results", str(tmp_path / "seed0"), str(tmp_path / "seed1"),
                 "--reference", "Popularity", "--output", str(tmp_path / "cmp")]) == 0
    rows = json.load(open(tmp_path / "cmp.json"))
    assert rows[0]["system_a"] == "first-ten" and rows[0]["seeds"] == 2
